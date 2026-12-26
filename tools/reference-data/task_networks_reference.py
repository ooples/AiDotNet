"""Reference numbers for tests/AiDotNet.Tests/NeuralNetworks/TaskNetworksReferenceTests.cs.

The Transformer, the audio event detector, FastText, SimCLR's loss and projector and a dense classifier with dropout,
rebuilt from PyTorch modules in float64 with the weight formula of classic_networks_reference.py.

    python tools/reference-data/task_networks_reference.py   (torch 2.14.1)
"""
import json, math, pathlib
import torch
from torch import nn
import torch.nn.functional as F
import classic_networks_reference as classic
from classic_networks_reference import data, formula, labels, run


class Block(nn.Module):
    """AiDotNet's encoder block: normalization before each sublayer (Vaswani et al. 2017 put it after), one bias after the
    output projection."""

    def __init__(self, width, heads, inner):
        super().__init__()
        self.q, self.k, self.v, self.o = (nn.Linear(width, width, bias=False) for _ in range(4))
        self.bias = nn.ParameterList([nn.Parameter(torch.zeros(width))])
        self.n1, self.up, self.down, self.n2 = nn.LayerNorm(width), nn.Linear(width, inner), nn.Linear(inner, width), nn.LayerNorm(width)
        self.heads = heads

    def forward(self, x):
        h = self.n1(x)
        q, k, v = (f(h).unflatten(-1, (self.heads, -1)).transpose(1, 2) for f in (self.q, self.k, self.v))
        x = x + self.o(F.scaled_dot_product_attention(q, k, v).transpose(1, 2).flatten(2)) + self.bias[0]
        return x + self.down(F.relu(self.up(self.n2(x))))


class Transformer(nn.Module):
    def __init__(self, words, width, heads, inner, length, out, softmax):
        super().__init__()
        self.words = nn.Embedding(words, width)
        self.blocks = nn.ModuleList(Block(width, heads, inner) for _ in range(2))
        self.out, self.softmax = nn.Linear(width, out), softmax
        t = torch.arange(length)[:, None] / 10000 ** (torch.arange(0, width, 2) / width)
        self.positions = torch.stack([t.sin(), t.cos()], -1).flatten(1)   # Sec. 3.5

    def forward(self, ids):
        x = self.words(ids.long()) * math.sqrt(self.words.embedding_dim) + self.positions   # Sec. 3.4
        for block in self.blocks:
            x = block(x)
        x = self.out(x[:, -1])
        return x.softmax(-1) if self.softmax or not self.training else x


class Bottleneck(nn.Module):
    def __init__(self, before, width, stride):
        super().__init__()
        self.main = nn.Sequential(
            nn.Conv2d(before, width, 1), nn.BatchNorm2d(width), nn.ReLU(),
            nn.Conv2d(width, width, 3, stride, 1), nn.BatchNorm2d(width), nn.ReLU(),
            nn.Conv2d(width, 4 * width, 1), nn.BatchNorm2d(4 * width))
        self.short = nn.Sequential()
        if stride > 1 or before != 4 * width:
            self.short = nn.Sequential(nn.Conv2d(before, 4 * width, 1, stride), nn.BatchNorm2d(4 * width))

    def forward(self, x):
        return F.relu(self.main(x) + self.short(x))


class Audio(nn.Module):
    """Hershey et al. 2017, Sec. 3.3.5: ResNet-50 without the first convolution's stride; Sec. 3.1: one sigmoid per label."""

    def __init__(self, base, depths, out):
        super().__init__()
        layers, before = [nn.Conv2d(1, base, 7, 1, 3), nn.BatchNorm2d(base), nn.ReLU(), nn.MaxPool2d(3, 2, 1)], base
        for stage, depth in enumerate(depths):
            for block in range(depth):
                layers.append(Bottleneck(before, base << stage, 2 if stage and not block else 1))
                before = 4 * (base << stage)
        self.net = nn.Sequential(*layers, nn.AdaptiveAvgPool2d(1), nn.Flatten(), nn.Linear(before, out))

    def forward(self, x):
        x = self.net(x[:, None])
        return x if self.training else x.sigmoid()


class FastText(nn.Module):
    """Joulin et al. 2017: the mean of the features' vectors under one linear layer. Each word adds one hashed feature."""

    def __init__(self, words, buckets, width, out, softmax):
        super().__init__()
        self.vectors, self.out, self.softmax, self.sizes = nn.Embedding(words + buckets, width), nn.Linear(width, out), softmax, (words, buckets)

    def forward(self, ids):
        ids = ids.long()
        hashed = self.sizes[0] + (ids * 16777619 + 2166136261) % 2 ** 32 % self.sizes[1]
        x = self.out(self.vectors(torch.cat([ids, hashed], 1)).mean(1))
        return x.softmax(-1) if self.softmax else x


def noam(width):
    # Sec. 5.3 of Vaswani et al. 2017
    def make(ps):
        opt = torch.optim.Adam(ps, lr=1.0, betas=(0.9, 0.98), eps=1e-9)
        schedule = torch.optim.lr_scheduler.LambdaLR(opt, lambda t: width ** -0.5 * min((t + 1) ** -0.5, (t + 1) * 4000 ** -1.5))
        opt.register_step_post_hook(lambda *_: schedule.step())
        return opt
    return make


def simclr():
    """Chen et al. 2020, Eq. 1, over a projector of two linear layers."""
    net = nn.Sequential(nn.Linear(6, 7), nn.BatchNorm1d(7), nn.ReLU(), nn.Linear(7, 5))
    ps = list(net.parameters())
    with torch.no_grad():
        for k, p in enumerate(ps):
            p.copy_(formula(p.shape, k) + (1.0 if k == 2 else 0.0))
    views = data((8, 6))
    a, b = net(views[:4]), net(views[4:])
    z = F.normalize(torch.cat([a, b]), dim=1)
    s = (z @ z.T / 0.1).fill_diagonal_(-math.inf)
    loss = F.cross_entropy(s, (torch.arange(8) + 4) % 8)
    loss.backward()
    return dict(projection=a.flatten().tolist(), loss=loss.item(), gradients=[[p.grad.sum().item(), p.grad.pow(2).sum().item()] for p in ps])


def main():
    classic.OPTIMIZERS.update(noam=noam(8), sgd=lambda ps: torch.optim.SGD(ps, lr=0.05), adam=lambda ps: torch.optim.Adam(ps, lr=1e-3))
    usual = classic.loss_of
    smooth = lambda y: 0.9 * y + 0.1 / y.shape[1]   # Vaswani et al. 2017, Sec. 5.4
    # AiDotNet's loss reads probabilities and takes one below 1e-7 as 1e-7.
    classic.loss_of = lambda kind, p, y: (F.binary_cross_entropy_with_logits(p, y) if kind == "labels"
                                          else usual("class", p.clamp(min=1e-7), smooth(y)) if kind == "smoothed" else usual(kind, p, y))
    ids = (torch.arange(24) * 7 % 11).double().reshape(4, 6)
    y3, y11 = labels(4, 3, "class"), labels(4, 11, "class")
    cases = [
        run("transformer-default", Transformer(11, 8, 2, 16, 6, 3, True), ids, y3, "smoothed", "noam", 1.0),
        run("transformer-scores", Transformer(11, 8, 2, 16, 6, 3, False), ids, y3, "scores", "noam", 1.0),
        run("audio", Audio(4, (1, 2, 1, 1), 3), data((2, 16, 16)), labels(2, 3, "multilabel"), "labels", "adam", 1.0),
        run("fasttext-default", FastText(11, 7, 5, 11, True), ids, y11, "class", "sgd", 1.0),
        run("fasttext-scores", FastText(11, 7, 5, 11, False), ids, y11, "scores", "sgd", 1.0),
    ]
    for case, net in zip(cases, (Transformer(11, 8, 2, 16, 6, 3, True),) * 2):
        owner = {id(m.weight) for m in net.modules() if isinstance(m, nn.LayerNorm)}
        assert all(k in case["scales"] for k, p in enumerate(net.parameters()) if id(p) in owner)
    path = pathlib.Path(__file__).resolve().parents[2] / "tests/AiDotNet.Tests/NeuralNetworks/ReferenceData/task_networks_reference.json"
    path.write_text(json.dumps(dict(torch=torch.__version__, cases=cases, simclr=simclr())), encoding="utf-8")
    print(path.stat().st_size, [(c["name"], c["losses"][0], c["losses"][-1]) for c in cases])


if __name__ == "__main__":
    main()
