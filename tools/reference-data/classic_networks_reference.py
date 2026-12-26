"""Reference numbers for tests/AiDotNet.Tests/NeuralNetworks/ClassicNetworksReferenceTests.cs.

The feed-forward, convolutional, voxel and gated recurrent networks and designs of single layers, rebuilt from PyTorch
modules in float64. Weights come from a formula both sides evaluate, so the file holds no weights: outputs, the loss of
each of five training steps with the network's default optimizer and gradient clipping, and the weights' checksums
afterwards.

    python tools/reference-data/classic_networks_reference.py   (torch 2.14.1, torchvision 0.29.1)
"""
import json, math, pathlib
import torch
import torchvision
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
    if kind in ("class", "scores"):
        return F.one_hot(torch.arange(rows) * 2 % classes, classes).double()
    if kind in ("binary", "multilabel"):
        return ((torch.arange(rows * classes) * 7 % 5) < 2).double().reshape(rows, classes)
    return data((rows, classes)) * 0.5


def loss_of(kind, p, y):
    if kind == "scores":
        return F.cross_entropy(p, y)
    if kind == "class":
        return -(y * p.log()).sum(-1).mean()
    if kind in ("binary", "multilabel"):
        return F.binary_cross_entropy(p, y)
    return F.mse_loss(p, y)


class SummedGru(nn.Module):
    """Both directions' final states of one GRU layer, added. The weights are separate tensors in AiDotNet's order: update,
    reset, candidate. torch's second bias per gate stays 0."""

    def __init__(self, inputs, hidden):
        super().__init__()
        self.cell = [nn.GRU(inputs, hidden, batch_first=True) for _ in range(2)]
        self.w = nn.ParameterList(nn.Parameter(torch.zeros(shape)) for _ in range(2)
                                  for shape in [(hidden, inputs)] * 3 + [(hidden, hidden)] * 3 + [(hidden,)] * 3)

    def forward(self, x):
        total = 0
        for d, cell in enumerate(self.cell):
            wz, wr, wh, uz, ur, uh, bz, br, bh = list(self.w)[9 * d:9 * d + 9]
            weights = dict(weight_ih_l0=torch.cat([wr, wz, wh]), weight_hh_l0=torch.cat([ur, uz, uh]),
                           bias_ih_l0=torch.cat([br, bz, bh]), bias_hh_l0=torch.zeros(3 * len(bz)))
            total = total + torch.func.functional_call(cell, weights, (x.flip(1) if d else x,))[1][0]
        return total


def densenet(side, growth, blocks, classes):
    """torchvision's DenseNet; up to 64 pixels with the paper's CIFAR stem (Sec. 3, "Implementation Details")."""
    small = side <= 64
    net = torchvision.models.DenseNet(growth, blocks, 16 if small else 64, num_classes=classes)
    if small:
        net.features.conv0 = nn.Conv2d(3, 16, 3, padding=1, bias=False)
        net.features.pool0 = nn.Identity()
    return net


def head(kind):
    return {"class": nn.Softmax(-1), "binary": nn.Sigmoid(), "multilabel": nn.Sigmoid(), "regression": nn.Identity()}[kind]


OPTIMIZERS = {
    True: lambda ps: torch.optim.Adam(ps, lr=1e-3, amsgrad=True),
    False: lambda ps: torch.optim.Adam(ps, lr=1e-3),
    # Huang et al. 2017, Sec. 4.2
    "densenet": lambda ps: torch.optim.SGD(ps, lr=0.1, momentum=0.9, nesterov=True, weight_decay=1e-4),
    # Cho et al. 2014, Sec. 4
    "gru": lambda ps: torch.optim.Adadelta(ps, lr=1.0, rho=0.95, eps=1e-6),
}


def run(name, net, x, y, kind, optimizer, clip):
    ps = list(net.parameters())
    owner = {id(m.weight): type(m) for m in net.modules() if isinstance(m, (nn.BatchNorm2d, nn.Linear))}
    scales = [k for k, p in enumerate(ps) if owner.get(id(p)) is nn.BatchNorm2d]
    linear = [k for k, p in enumerate(ps) if owner.get(id(p)) is nn.Linear]
    with torch.no_grad():
        for k, p in enumerate(ps):
            p.copy_(formula(p.shape, k) + (1.0 if k in scales else 0.0))
    net.eval()
    out = net(x).detach()
    net.train()
    opt = OPTIMIZERS[optimizer](ps)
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
    return dict(name=name, parameters=sum(p.numel() for p in ps), shapes=[list(p.shape) for p in ps],
                scales=scales, linear=linear, output=out.flatten().tolist(),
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
    cases.append(run("gru-sequence", nn.Sequential(SummedGru(4, 8), nn.Linear(8, 3), nn.Softmax(-1)), data((5, 6, 4)), labels(5, 3, "class"), "class", "gru", 0))
    cases.append(run("densenet-small", densenet(16, 4, (2, 2), 3), data((4, 3, 16, 16)), labels(4, 3, "scores"), "scores", "densenet", 0))
    cases.append(run("densenet-large", densenet(66, 4, (2, 1), 3), data((2, 3, 66, 66)), labels(2, 3, "scores"), "scores", "densenet", 0))
    counts = {"voxel-default-10-classes": sum(p.numel() for p in voxel(32, 48, 3, 10, "class").parameters()),
              "densenet121": sum(p.numel() for p in torchvision.models.densenet121().parameters())}
    path = pathlib.Path(__file__).resolve().parents[2] / "tests/AiDotNet.Tests/NeuralNetworks/ReferenceData/classic_networks_reference.json"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(dict(torch=torch.__version__, steps=STEPS, counts=counts, cases=cases)), encoding="utf-8")
    print(path, path.stat().st_size, counts, [(c["name"], round(c["losses"][0], 4), round(c["losses"][-1], 4)) for c in cases])


if __name__ == "__main__":
    main()
