"""Reference values for the progressive GAN, written from the paper (Karras et al. 2018, arXiv 1710.10196).

Usage: python progressive_gan_reference.py <output directory>

The authors' code is under a non-commercial licence and was not read. This follows table 2, sections 2 to 4 and appendix
A.1 in PyTorch and float64: nearest-neighbour doubling, average pooling, leaky rectifiers of slope 0.2, He's constant
sqrt(2 / fan-in) at run time (1 / fan-in under the linear output layers), pixelwise normalization, the standard deviation
over the batch as an extra map, and the Wasserstein loss with the drift term. The random points of the gradient penalty
cannot be shared with another program, so the training runs leave it out; its value and gradient are given separately for
real images against themselves, where every point is the image. Every new size starts with fresh optimizers.
"""

import json
import math
import pathlib
import sys

import torch
import torch.nn.functional as F

torch.set_default_dtype(torch.float64)
torch.set_num_threads(2)


def width(level, largest, budget):
    return max(1, min(largest, budget >> (level + 1)))


def layer(inputs, outputs, kernel):
    shape = [outputs, inputs] + ([kernel, kernel] if kernel else [])
    return [(torch.round(torch.randn(shape) * 1e4) / 1e4).requires_grad_(), (torch.round(torch.randn(outputs) * 1e3) / 1e4).requires_grad_()]


def apply(p, x, gain=math.sqrt(2)):
    w = p[0] * gain / math.sqrt(p[0][0].numel())
    if w.dim() == 2:
        return x @ w.t() + p[1]
    return F.conv2d(x, w, p[1], padding=w.shape[2] // 2 if w.shape[2] % 2 else 0)


def pixel_norm(x):
    return x / torch.sqrt((x ** 2).mean(1, keepdim=True) + 1e-8)


def up(x):
    return F.interpolate(x, scale_factor=2, mode="nearest")


def generate(g, z, level, alpha, c):
    act = lambda x: pixel_norm(F.leaky_relu(x, c["slope"]))
    x = act(apply(g[0][0], pixel_norm(z)).view(len(z), -1, 4, 4))
    x = act(apply(g[0][1], x))
    for i in range(1, level + 1):
        before = x
        x = act(apply(g[i][1], act(apply(g[i][0], up(x)))))
    image = apply(g[level][2], x, 1.0)
    return image if alpha == 1 else (1 - alpha) * up(apply(g[level - 1][2], before, 1.0)) + alpha * image


def judge(d, score, x, level, alpha, c):
    act = lambda x: F.leaky_relu(x, c["slope"])
    h = act(apply(d[level][0], x))
    for i in range(level, 0, -1):
        h = F.avg_pool2d(act(apply(d[i][2], act(apply(d[i][1], h)))), 2)
        if i == level and alpha < 1:
            h = (1 - alpha) * act(apply(d[i - 1][0], F.avg_pool2d(x, 2))) + alpha * h
    group = c["group"] or len(h)
    y = h.view(group, -1, *h.shape[1:])
    y = torch.sqrt(((y - y.mean(0, keepdim=True)) ** 2).mean(0) + 1e-8).mean([1, 2, 3])
    h = torch.cat([h, y.repeat(group).view(-1, 1, 1, 1).expand(-1, 1, 4, 4)], 1)
    h = act(apply(d[0][2], act(apply(d[0][1], h))))
    return apply(score, h.flatten(1), 1.0)


def flat(values):
    return [float(f"{float(v):.10g}") for v in values.detach().reshape(-1)]


def run(seed, stages, **changes):
    torch.manual_seed(seed)
    c = dict(latent=5, channels=3, max_level=2, g=4, d=3, budget=16, slope=0.2, group=0, rate=0.001, beta1=0.0, beta2=0.99, drift=0.001,
             average=0.9, batch=4)
    c.update(changes)
    w = lambda i, largest: width(i, largest, c["budget"])
    top = c["max_level"]
    g = [[layer(c["latent"], 16 * w(0, c["g"]), 0) if i == 0 else layer(w(i - 1, c["g"]), w(i, c["g"]), 3),
          layer(w(i, c["g"]), w(i, c["g"]), 3), layer(w(i, c["g"]), c["channels"], 1)] for i in range(top + 1)]
    d = [[layer(c["channels"], w(i, c["d"]), 1), layer(w(i, c["d"]) + (i == 0), w(i, c["d"]), 3),
          layer(w(0, c["d"]), w(0, c["d"]), 4) if i == 0 else layer(w(i, c["d"]), w(i - 1, c["d"]), 3)] for i in range(top + 1)]
    score = layer(w(0, c["d"]), 1, 0)
    # Per level in the order the library registers them.
    params_g = [t for level in g for part in level for t in part]
    params_d = [t for level in d for part in level for t in part] + score
    weights = lambda ps: [v for p in ps for v in flat(p)]
    result = {"options": c, "beforeG": weights(params_g), "beforeD": weights(params_d), "steps": []}
    average = [p.detach().clone() for p in params_g]
    opt = lambda ps: torch.optim.Adam(ps, lr=c["rate"], betas=(c["beta1"], c["beta2"]), eps=1e-8)
    trained = None
    for level, alpha in stages:
        if level != trained:
            opt_g, opt_d, trained = opt(params_g), opt(params_d), level
        z = torch.round(torch.randn(c["batch"], c["latent"]) * 1e3) / 1e3
        x = torch.round((torch.rand(c["batch"], c["channels"], 4 << top, 4 << top) * 2 - 1) * 1e2) / 1e2
        real = F.avg_pool2d(x, 1 << (top - level)) if level < top else x
        if alpha < 1:
            real = (1 - alpha) * up(F.avg_pool2d(real, 2)) + alpha * real
        fake = generate(g, z, level, alpha, c).detach()
        on_real, on_fake = judge(d, score, real, level, alpha, c), judge(d, score, fake, level, alpha, c)
        loss_d = on_fake.mean() - on_real.mean() + c["drift"] * (on_real ** 2).mean()
        opt_d.zero_grad(set_to_none=False)
        loss_d.backward()
        opt_d.step()
        loss_g = -judge(d, score, generate(g, z, level, alpha, c), level, alpha, c).mean()
        opt_g.zero_grad(set_to_none=False)
        loss_g.backward()
        opt_g.step()
        with torch.no_grad():
            average = [a * c["average"] + p * (1 - c["average"]) for a, p in zip(average, params_g)]
        result["steps"].append({"level": level, "alpha": alpha, "z": flat(z), "x": flat(x), "lossD": float(loss_d.detach()),
                                "lossG": float(loss_g.detach()), "afterG": weights(params_g), "afterD": weights(params_d)})
    with torch.no_grad():
        for p, a in zip(params_g, average):
            p.copy_(a)
    level, alpha = stages[-1]
    z = torch.round(torch.randn(3, c["latent"]) * 1e3) / 1e3
    images = generate(g, z, level, alpha, c)
    result.update(z=flat(z), images=flat(F.interpolate(images, scale_factor=1 << (top - level), mode="nearest")))
    points = real.clone().requires_grad_()
    slope = torch.autograd.grad(judge(d, score, points, level, alpha, c).sum(), points, create_graph=True)[0]
    penalty = ((torch.sqrt((slope ** 2).sum([1, 2, 3]) + 1e-12) - 1) ** 2).mean()
    grads = torch.autograd.grad(penalty, params_d, allow_unused=True)
    result.update(penaltyImages=flat(real), penalty=float(penalty.detach()),
                  penaltyGradient=[v for p, q in zip(params_d, grads) for v in flat(torch.zeros_like(p) if q is None else q)])
    return result


target = pathlib.Path(sys.argv[1]) / "progressive_gan_reference.json"
data = {
    "growing": run(1, [(0, 1.0), (0, 1.0), (1, 0.0), (1, 0.5), (1, 1.0)]),
    "groups_fading": run(2, [(2, 0.25), (2, 0.5)], group=2, slope=0.1, channels=1, beta1=0.5, beta2=0.9, drift=0.05, rate=0.01, average=0.5),
}
target.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
print(target.name, target.stat().st_size, {k: [(round(s["lossD"], 4), round(s["lossG"], 4)) for s in v["steps"]] for k, v in data.items()})
w = lambda i: width(i, 512, 8192)
print(sum([513 * 8192] + [w(i - 1) * w(i) * 9 + w(i) for i in range(1, 9)] + [w(i) * w(i) * 9 + w(i) + 3 * w(i) + 3 for i in range(9)]) - 0)
print(sum([4 * w(i) + (w(i) + (i == 0)) * w(i) * 9 + w(i) + (w(0) * w(0) * 16 + w(0) if i == 0 else w(i) * w(i - 1) * 9 + w(i - 1)) for i in range(9)]) + 513)
