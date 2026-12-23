"""Reference values for DCGAN from the authors' face model.

Usage: python dcgan_reference.py <output directory>

The authors' code (Newmu/dcgan_code, faces/train_uncond_dcgan.py and lib/{ops,updates}.py, MIT licence) needs Theano and
Python 2, so gen, discrim, batchnorm and Adam are restated here in PyTorch, line for line, in float64. Theano's
convolutions flip their kernels and PyTorch's do not; that only renames the weights. One iteration is a discriminator step
followed by a generator step on the same batch, where the script alternates between them from batch to batch.
"""

import json
import pathlib
import sys

import torch
import torch.nn.functional as F

torch.set_default_dtype(torch.float64)
torch.set_num_threads(2)


def batchnorm(x, g, b, e=1e-8):
    axes = [0, 2, 3] if x.dim() == 4 else [0]
    shape = [1, -1, 1, 1] if x.dim() == 4 else [1, -1]
    u = x.mean(axes, keepdim=True)
    s = ((x - u) ** 2).mean(axes, keepdim=True)
    return (x - u) / torch.sqrt(s + e) * g.view(shape) + b.view(shape)


def gen(z, p, c):
    k = c["kernel"]
    h = torch.relu(batchnorm(z @ p[0], p[1], p[2])).view(len(z), -1, c["height"] >> c["stages"], c["width"] >> c["stages"])
    at = 3
    for stage in range(c["stages"]):
        h = F.conv_transpose2d(h, p[at], stride=2, padding=(k - 1) // 2, output_padding=k % 2)
        if stage == c["stages"] - 1:
            return torch.tanh(h)
        h = torch.relu(batchnorm(h, p[at + 1], p[at + 2]))
        at += 3


def discrim(x, p, c):
    k = c["kernel"]
    h = F.leaky_relu(F.conv2d(x, p[0], stride=2, padding=(k - 1) // 2), c["slope"])
    at = 1
    for _ in range(1, c["stages"]):
        h = F.leaky_relu(batchnorm(F.conv2d(h, p[at], stride=2, padding=(k - 1) // 2), p[at + 1], p[at + 2]), c["slope"])
        at += 3
    return h.flatten(1) @ p[at]


def draw(shape, centre=0.0):
    return (torch.round((torch.randn(shape) * 0.2 + centre) * 10000) / 10000).requires_grad_()


def normalized(size):
    return [draw([size], 1.0), draw([size])]


def flat(values):
    return [float(f"{float(v):.12g}") for v in torch.as_tensor(values).detach().reshape(-1)]


class Adam:
    """lib/updates.py: Adam with the L2 term added to the gradient. Its 1 - 1e-8 decay of beta1 is kept."""

    def __init__(self, params, c):
        self.params, self.c, self.t = params, c, 1.0
        self.m = [torch.zeros_like(p) for p in params]
        self.v = [torch.zeros_like(p) for p in params]

    def step(self, loss):
        c = self.c
        b1_t = c["beta1"] * (1 - 1e-8) ** (self.t - 1)
        for i, (p, g) in enumerate(zip(self.params, torch.autograd.grad(loss, self.params))):
            with torch.no_grad():
                g = g + c["decay"] * p
                self.m[i] = b1_t * self.m[i] + (1 - b1_t) * g
                self.v[i] = c["beta2"] * self.v[i] + (1 - c["beta2"]) * g ** 2
                m_c, v_c = self.m[i] / (1 - c["beta1"] ** self.t), self.v[i] / (1 - c["beta2"] ** self.t)
                p -= c["rate"] * m_c / (torch.sqrt(v_c) + 1e-8)
        self.t += 1


def run(seed, **changes):
    torch.manual_seed(seed)
    c = dict(kernel=5, height=16, width=16, stages=2, latent=6, channels=3, ngf=2, ndf=2, slope=0.2, beta1=0.5, beta2=0.999,
             decay=1e-5, rate=0.0002, batch=3)
    c.update(changes)
    k, stages = c["kernel"], c["stages"]
    top = c["ngf"] << (stages - 1)
    size = top * (c["height"] >> stages) * (c["width"] >> stages)
    g = [draw([c["latent"], size])] + normalized(size)
    for stage in range(stages):
        last = stage == stages - 1
        g += [draw([top >> stage, c["channels"] if last else top >> (stage + 1), k, k])] + ([] if last else normalized(top >> (stage + 1)))
    d = [draw([c["ndf"], c["channels"], k, k])]
    for stage in range(1, stages):
        d += [draw([c["ndf"] << stage, c["ndf"] << (stage - 1), k, k])] + normalized(c["ndf"] << stage)
    d += [draw([(c["ndf"] << (stages - 1)) * (c["height"] >> stages) * (c["width"] >> stages), 1])]
    weights = lambda ps: [v for p in ps for v in flat(p)]
    result = {"options": c, "beforeG": weights(g), "beforeD": weights(d), "steps": []}
    adam_g, adam_d = Adam(g, c), Adam(d, c)
    for _ in range(2):
        z = torch.round((torch.rand(c["batch"], c["latent"]) * 2 - 1) * 1000) / 1000
        x = torch.round((torch.rand(c["batch"], c["channels"], c["height"], c["width"]) * 2 - 1) * 1000) / 1000
        cost = lambda scores, real: F.binary_cross_entropy_with_logits(scores, torch.full_like(scores, float(real)))
        d_cost = cost(discrim(x, d, c), 1) + cost(discrim(gen(z, g, c).detach(), d, c), 0)
        adam_d.step(d_cost)
        g_cost = cost(discrim(gen(z, g, c), d, c), 1)
        adam_g.step(g_cost)
        result["steps"].append({"z": flat(z), "x": flat(x), "lossD": float(d_cost), "lossG": float(g_cost),
                                "afterG": weights(g), "afterD": weights(d)})
    z = torch.round((torch.rand(4, c["latent"]) * 2 - 1) * 1000) / 1000
    result["z"], result["images"] = flat(z), flat(gen(z, g, c))
    return result


target = pathlib.Path(sys.argv[1]) / "dcgan_reference.json"
data = {
    "authors": run(1),
    "kernel4_wide": run(2, kernel=4, height=16, width=24, channels=1, latent=5, slope=0.1, beta1=0.3, beta2=0.99, decay=0.01, rate=0.001),
    "mnist28_kernel3": run(3, kernel=3, height=28, width=28, channels=1, ngf=1, ndf=1, decay=0.0),
}
target.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
print(target.name, target.stat().st_size, {k: [(round(s["lossD"], 4), round(s["lossG"], 4)) for s in v["steps"]] for k, v in data.items()})
