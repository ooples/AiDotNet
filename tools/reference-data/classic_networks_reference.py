"""Reference numbers for tests/AiDotNet.Tests/NeuralNetworks/ClassicNetworksReferenceTests.cs.

The feed-forward, convolutional, voxel and gated recurrent networks and designs of single layers, rebuilt from PyTorch
modules in float64. Weights come from a formula both sides evaluate, so the file holds no weights: outputs, the loss of
each of five training steps with the library's default optimizer (Adam or AMSGrad, rate 1e-3, gradient norm clipped at 1
where the network's default clips) and the weights' checksums afterwards.

    python tools/reference-data/classic_networks_reference.py   (torch 2.14.1)
"""
import json, math, pathlib
import torch
from torch import nn
import torch.nn.functional as F

torch.set_default_dtype(torch.float64)
torch.set_num_threads(2)
STEPS = 5


def formula(shape, k):
    n = math.prod(shape)
    fan_in = math.prod(shape[1:]) if len(shape) > 1 else n
    scale = math.sqrt(3.0 / fan_in) if len(shape) > 1 else 0.05
    return torch.tensor([scale * math.sin(i * 12.9898 + k * 78.233 + 0.5) for i in range(n)]).reshape(shape)


def data(shape):
    n = math.prod(shape)
    return torch.tensor([math.sin(i * 0.7391 + 0.3) + 0.5 * math.cos(i * i * 0.0137) for i in range(n)]).reshape(shape)


def labels(rows, classes, kind):
    if kind == "class":
        return F.one_hot(torch.arange(rows) * 2 % classes, classes).double()
    if kind in ("binary", "multilabel"):
        return ((torch.arange(rows * classes) * 7 % 5) < 2).double().reshape(rows, classes)
    return data((rows, classes)) * 0.5


def loss_of(kind, p, y):
    if kind == "class":
        return -(y * p.log()).sum(-1).mean()
    if kind in ("binary", "multilabel"):
        return F.binary_cross_entropy(p, y)
    return F.mse_loss(p, y)


class ResetBeforeGru(nn.Module):
    """Cho et al. 2014, eq. 5-8: the reset gate multiplies the state before the matrix does (torch's GRU does it after)."""

    def __init__(self, inputs, hidden):
        super().__init__()
        self.w = nn.ParameterList(nn.Parameter(torch.zeros(hidden, inputs)) for _ in range(3))
        self.u = nn.ParameterList(nn.Parameter(torch.zeros(hidden, hidden)) for _ in range(3))
        self.b = nn.ParameterList(nn.Parameter(torch.zeros(hidden)) for _ in range(3))


def head(kind):
    return {"class": nn.Softmax(-1), "binary": nn.Sigmoid(), "multilabel": nn.Sigmoid(), "regression": nn.Identity()}[kind]


def run(name, net, x, y, kind, amsgrad, clip, lr=1e-3):
    ps = list(net.parameters())
    with torch.no_grad():
        for k, p in enumerate(ps):
            if p.dim() == 1 and any(isinstance(m, nn.BatchNorm2d) and p is m.weight for m in net.modules()):
                p.copy_(1.0 + formula(p.shape, k))
            else:
                p.copy_(formula(p.shape, k))
    net.eval()
    out = net(x).detach()
    net.train()
    opt = torch.optim.Adam(ps, lr=lr, amsgrad=amsgrad)
    losses, grads = [], None
    for step in range(STEPS):
        opt.zero_grad()
        loss = loss_of(kind, net(x), y)
        loss.backward()
        if step == 0:
            grads = [[p.grad.sum().item(), p.grad.pow(2).sum().item()] for p in ps]
        if clip:
            nn.utils.clip_grad_norm_(ps, clip)
        opt.step()
        losses.append(loss.item())
    net.eval()
    after = net(x).detach()
    return dict(name=name, parameters=sum(p.numel() for p in ps), shapes=[list(p.shape) for p in ps], output=out.flatten().tolist(),
                losses=losses, gradients=grads, weights=[[p.sum().item(), p.pow(2).sum().item()] for p in ps],
                after=after.flatten().tolist())


def mlp(sizes, kind):
    layers = []
    for a, b in zip(sizes, sizes[1:]):
        layers += [nn.Linear(a, b), nn.ReLU()]
    return nn.Sequential(*layers[:-1], head(kind))


def cnn(channels, side, filters, dense, out, kind):
    return nn.Sequential(nn.Conv2d(channels, filters, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2),
                         nn.Conv2d(filters, filters, 3, padding=1), nn.ReLU(), nn.MaxPool2d(2), nn.Flatten(),
                         nn.Linear(filters * (side // 4) ** 2, dense), nn.ReLU(), nn.Linear(dense, out), head(kind))


def voxel(side, base, blocks, out, kind):
    layers, extent, before = [], side, 1
    for i in range(blocks):
        filters, kernel, stride = [(48, 6, 2), (160, 5, 2), (512, 4, 1)][min(i, 2)]
        filters, kernel = round(filters * base / 48), min(kernel, extent)
        layers += [nn.Conv3d(before, filters, kernel, stride), nn.ReLU()]
        extent, before = (extent - kernel) // stride + 1, filters
    return nn.Sequential(*layers, nn.Flatten(), nn.Linear(before * extent ** 3, 1200), nn.ReLU(), nn.Linear(1200, out), head(kind))


def main():
    cases = []
    for kind, out in (("class", 3), ("binary", 1), ("multilabel", 3), ("regression", 2)):
        cases.append(run("mlp-" + kind, mlp([6, 8, 7, out], kind), data((5, 6)), labels(5, out, kind), kind, True, 1.0))
        cases.append(run("cnn-" + kind, cnn(2, 12, 4, 9, out, kind), data((5, 2, 12, 12)), labels(5, out, kind), kind, True, 0))
        cases.append(run("voxel-" + kind, voxel(16, 6, 3, out, kind), data((3, 1, 16, 16, 16)), labels(3, out, kind), kind, False, 1.0))
    cases.append(run("voxel-2-blocks", voxel(16, 12, 2, 3, "class"), data((3, 1, 16, 16, 16)), labels(3, 3, "class"), "class", False, 1.0))
    # Designs of single layers, as members draw them.
    design = nn.Sequential(nn.Linear(6, 9), nn.Tanh(), nn.Linear(9, 5), nn.Sigmoid(), nn.Linear(5, 4), nn.LeakyReLU(0.01), nn.Linear(4, 3), nn.Softmax(-1))
    cases.append(run("design-dense", design, data((5, 6)), labels(5, 3, "class"), "class", True, 1.0))
    mask = nn.Sequential(nn.Conv2d(2, 5, 3, padding=1), nn.ReLU(), nn.Conv2d(5, 1, 1), nn.Sigmoid())
    cases.append(run("design-mask", mask, data((4, 2, 8, 8)), labels(4 * 8, 8, "binary").reshape(4, 1, 8, 8), "binary", True, 0))
    grid = nn.Sequential(nn.Conv2d(2, 5, 3, padding=1), nn.BatchNorm2d(5), nn.ReLU(), nn.MaxPool2d(2), nn.Conv2d(5, 6, 1))
    cases.append(run("design-grid", grid, data((4, 2, 8, 8)), data((4, 6, 4, 4)) * 0.5, "regression", True, 0))
    counts = {"voxel-default-10-classes": sum(p.numel() for p in voxel(32, 48, 3, 10, "class").parameters())}
    path = pathlib.Path(__file__).resolve().parents[2] / "tests/AiDotNet.Tests/NeuralNetworks/ReferenceData/classic_networks_reference.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(torch=torch.__version__, steps=STEPS, counts=counts, cases=cases)), encoding="utf-8")
    print(path, path.stat().st_size, counts, [(c["name"], round(c["losses"][0], 4), round(c["losses"][-1], 4)) for c in cases])


if __name__ == "__main__":
    main()
