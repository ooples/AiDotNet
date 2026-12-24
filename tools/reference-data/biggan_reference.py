"""Reference values for BigGAN from the authors' PyTorch code (ajbrock/BigGAN-PyTorch, MIT licence).

Usage: python biggan_reference.py <path of BigGAN-PyTorch> <output directory>

The networks, their joint pass and the losses are the authors' own. The step follows train_fns.GAN_training_function, with
utils.ortho and utils.ema restated, because their module imports the data sets and the Inception network. Everything runs
in float64 on small sizes.
"""

import json
import pathlib
import sys

sys.path.insert(0, sys.argv[1])
import torch
import torch.nn as nn

import BigGAN
import losses

torch.set_default_dtype(torch.float64)
torch.set_num_threads(2)


def flat(values):
    return [float(f"{float(v):.10g}") for v in values.detach().reshape(-1)]


def weights(net):
    return [v for p in net.parameters() for v in flat(p)]


def singular(net):
    return [v for name, b in net.named_buffers() if name.endswith("u0") for v in flat(b)]


def ortho(net, strength, skip):
    with torch.no_grad():
        for p in net.parameters():
            if p.dim() < 2 or any(p is q for q in skip):
                continue
            w = p.view(p.shape[0], -1)
            p.grad += strength * (2 * torch.mm(torch.mm(w, w.t()) * (1.0 - torch.eye(w.shape[0])), w)).view(p.shape)


def run(seed, steps, **changes):
    torch.manual_seed(seed)
    c = dict(resolution=32, G_ch=2, D_ch=2, dim_z=8, shared_dim=5, n_classes=3, hier=True, G_attn="0", D_attn="0", D_wide=True,
             num_SV_itrs=1, SN_eps=1e-6, BN_eps=1e-5, adam_eps=1e-6, G_lr=1e-4, D_lr=4e-4, B1=0.0, B2=0.999, split_D=False,
             G_ortho=0.0, D_ortho=0.0, ema_decay=0.0, ema_start=0, G_eval_mode=True, loss="hinge", param="SN", batch=3)
    c.update(changes)
    build = dict(c, G_shared=True, num_G_SV_itrs=c["num_SV_itrs"], num_D_SV_itrs=c["num_SV_itrs"], G_param=c["param"], G_B1=c["B1"],
                 D_B1=c["B1"], G_B2=c["B2"], D_B2=c["B2"])
    G, D, average = BigGAN.Generator(**build), BigGAN.Discriminator(**build), BigGAN.Generator(**dict(build, no_optim=True))
    with torch.no_grad():
        for net in (G, D):
            for p in net.parameters():
                p.copy_(torch.round((p + 0.05 * torch.randn_like(p)) * 1e4) / 1e4)
            for name, b in net.named_buffers():
                if name.endswith("u0"):
                    b.copy_(torch.round(b * 1e4) / 1e4)
    average.load_state_dict(G.state_dict())
    GD = BigGAN.G_D(G, D)
    dis = losses.loss_hinge_dis if c["loss"] == "hinge" else losses.loss_dcgan_dis
    gen = losses.loss_hinge_gen if c["loss"] == "hinge" else losses.loss_dcgan_gen
    result = {"options": c, "beforeG": weights(G), "beforeD": weights(D), "singularG": singular(G), "singularD": singular(D), "steps": []}
    for iteration in range(1, steps + 1):
        z = torch.round(torch.randn(c["batch"], G.dim_z) * 1e3) / 1e3
        x = torch.round((torch.rand(c["batch"], 3, c["resolution"], c["resolution"]) * 2 - 1) * 1e2) / 1e2
        gy, dy = torch.randint(0, c["n_classes"], (c["batch"],)), torch.randint(0, c["n_classes"], (c["batch"],))
        for p in D.parameters():
            p.requires_grad_(True)
        D.optim.zero_grad()
        fake, real = GD(z, gy, x, dy, train_G=False, split_D=c["split_D"])
        loss_real, loss_fake = dis(fake, real)
        loss_d = loss_real + loss_fake
        loss_d.backward()
        if c["D_ortho"] > 0:
            ortho(D, c["D_ortho"], [])
        D.optim.step()
        for p in D.parameters():
            p.requires_grad_(False)
        G.optim.zero_grad()
        loss_g = gen(GD(z, gy, train_G=True, split_D=c["split_D"]))
        loss_g.backward()
        if c["G_ortho"] > 0:
            ortho(G, c["G_ortho"], list(G.shared.parameters()))
        G.optim.step()
        decay = 0.0 if iteration < c["ema_start"] else c["ema_decay"]
        with torch.no_grad():
            source, target = G.state_dict(), average.state_dict()
            for key in source:
                target[key].copy_(target[key] * decay + source[key] * (1 - decay))
        if iteration > 1:
            result["steps"][-1].update(afterG=[], afterD=[])
        result["steps"].append({"z": flat(z), "x": flat(x), "fakeClasses": gy.tolist(), "realClasses": dy.tolist(),
                                "lossD": float(loss_d.detach()), "lossG": float(loss_g.detach()),
                                "afterG": weights(G), "afterD": weights(D)})
    z, y = torch.round(torch.randn(4, G.dim_z) * 1e3) / 1e3, torch.tensor([0, 1, 2, 0])
    average.train(not c["G_eval_mode"])
    D.eval()
    with torch.no_grad():
        images = average(z, average.shared(y))
        result.update(z=flat(z), classes=y.tolist(), images=flat(images), scores=flat(D(images, y)))
    return result


target = pathlib.Path(sys.argv[2]) / "biggan_reference.json"
data = {
    "hierarchical_attention": run(1, 2, G_attn="16", D_attn="16", ema_decay=0.9, ema_start=2),
    "flat_split_orthogonal": run(2, 1, resolution=64, G_ch=1, D_ch=1, hier=False, dim_z=6, D_wide=False, num_SV_itrs=2, split_D=True,
                                 G_ortho=1e-2, D_ortho=2e-2, batch=2, B1=0.5, B2=0.9, adam_eps=1e-8, BN_eps=1e-3, G_eval_mode=False),
    "logistic": run(3, 1, loss="dcgan", G_ch=1, D_ch=1, batch=2, G_lr=2e-3, D_lr=1e-3),
}
target.write_text(json.dumps(data, separators=(",", ":")), encoding="utf-8")
print(target.name, target.stat().st_size, {k: [(round(s["lossD"], 4), round(s["lossG"], 4)) for s in v["steps"]] for k, v in data.items()})
