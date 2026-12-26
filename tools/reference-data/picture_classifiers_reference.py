"""PyTorch versions of the default ResidualNeuralNetwork, SpikingNeuralNetwork and SparseNeuralNetwork for pictures.

Residual: He et al. 2016, the CIFAR form (Sec. 4.2): 3x3 stem with 16 channels, three stages of two of torchvision's
BasicBlock (with biases in the convolutions, which batch normalization absorbs), option-B shortcuts, global average
pooling and one linear layer.
Spiking: Neftci et al. 2019: two hidden layers of leaky integrate-and-fire neurons (decay 0.9, threshold 1, reset to
zero, sigmoid surrogate of slope 10) over 20 steps of a constant input, and the mean of a leaky readout.
Sparse: a fully connected network with one ReLU hidden layer, at sparsity 0 so that the mask plays no part.

Weights and pictures come from formulas both sides evaluate (see `fill`), so the fixture holds only the shapes, the
outputs, the loss and the loss after one step of plain gradient descent (rate 0.001), in float64.
Default: verify; --write: regenerate the fixture.
"""
import argparse
import json
import math

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models.resnet import BasicBlock

FIXTURE = "tests/AiDotNet.Tests/UnitTests/NeuralNetworks/ReferenceData/picture_classifiers_reference.json"
SIDE, CLASSES, BATCH = 8, 3, 2


def fill(index, shape):
    """Parameter tensor number `index`, in AiDotNet's layout."""
    n = math.prod(shape)
    wave = torch.sin(index + 1.3 * torch.arange(n, dtype=torch.float64) ** 1.2)
    return ((0.3 + 0.2 * wave) if len(shape) == 1 else wave * 8 / math.sqrt(n)).reshape(shape)


def images():
    n = BATCH * 3 * SIDE * SIDE
    return (0.5 + 0.5 * torch.sin(0.37 * torch.arange(n, dtype=torch.float64) ** 1.5)).reshape(BATCH, 3, SIDE, SIDE)


class Residual(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv, self.bn = nn.Conv2d(3, 16, 3, padding=1), nn.BatchNorm2d(16)
        blocks, inputs = [], 16
        for stage, width in enumerate((16, 32, 64)):
            for block in range(2):
                stride = 2 if stage and not block else 1
                down = None
                if stride != 1 or inputs != width:
                    down = nn.Sequential(nn.Conv2d(inputs, width, 1, stride), nn.BatchNorm2d(width))
                b = BasicBlock(inputs, width, stride, down)
                b.conv1 = nn.Conv2d(inputs, width, 3, stride, 1)
                b.conv2 = nn.Conv2d(width, width, 3, 1, 1)
                blocks.append(b)
                inputs = width
        self.blocks, self.fc = nn.Sequential(*blocks), nn.Linear(64, CLASSES)

    def tensors(self):
        """(parameter, whether AiDotNet stores it transposed)"""
        def norm(m): return [(m.weight, False), (m.bias, False)]
        out = [(self.conv.weight, False), (self.conv.bias, False)] + norm(self.bn)
        for b in self.blocks:
            out += [(b.conv1.weight, False), (b.conv1.bias, False)] + norm(b.bn1)
            out += [(b.conv2.weight, False), (b.conv2.bias, False)] + norm(b.bn2)
            if b.downsample is not None:
                out += [(b.downsample[0].weight, False), (b.downsample[0].bias, False)] + norm(b.downsample[1])
        return out + [(self.fc.weight, True), (self.fc.bias, False)]

    def forward(self, x):
        return torch.softmax(self.fc(self.blocks(F.relu(self.bn(self.conv(x)))).mean((2, 3))), 1)


class Spiking(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(3 * SIDE * SIDE, 128), nn.Linear(128, 64), nn.Linear(64, CLASSES)])

    def tensors(self):
        return [t for m in self.layers for t in ((m.weight, True), (m.bias, False))]

    def forward(self, x):
        x = x.flatten(1)
        potential = [x.new_zeros(len(x), 128), x.new_zeros(len(x), 64)]
        spikes = [torch.zeros_like(p) for p in potential]
        readout, total = x.new_zeros(len(x), CLASSES), 0
        for _ in range(20):
            current = x
            for i in range(2):
                potential[i] = 0.9 * potential[i] * (1 - spikes[i]) + self.layers[i](current)
                soft = torch.sigmoid(10 * (potential[i] - 1))
                spikes[i] = current = soft + ((potential[i] >= 1).double() - soft).detach()
            readout = 0.9 * readout + self.layers[2](current)
            total = total + readout
        return torch.softmax(total / 20, 1)


class Sparse(nn.Module):
    def __init__(self):
        super().__init__()
        inputs = 3 * SIDE * SIDE
        hidden = max(32, (inputs + CLASSES) // 2)
        self.a, self.b = nn.Linear(inputs, hidden), nn.Linear(hidden, CLASSES)

    def tensors(self):
        return [(self.a.weight, False), (self.a.bias, False), (self.b.weight, False), (self.b.bias, False)]

    def forward(self, x):
        return self.b(F.relu(self.a(x.flatten(1))))


def run(model, cross_entropy):
    model = model.double().eval()
    shapes = []
    with torch.no_grad():
        for i, (p, transposed) in enumerate(model.tensors()):
            shape = list(p.shape)[::-1] if transposed else list(p.shape)
            shapes.append(shape)
            value = fill(i, shape)
            p.copy_(value.T if transposed else value)
    x, y = images(), F.one_hot(torch.tensor([0, 2]), CLASSES).double()

    def loss_of(out): return -(y * out.log()).sum(1).mean() if cross_entropy else ((out - y) ** 2).mean()
    out = model(x)
    loss = loss_of(out)
    loss.backward()
    with torch.no_grad():
        for p in model.parameters():
            p -= 0.001 * p.grad
        after = loss_of(model(x))
    return {"shapes": shapes, "output": out.flatten().tolist(), "loss": loss.item(), "loss_after_step": after.item()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    write = parser.parse_args().write
    data = {"Residual": run(Residual(), True), "Spiking": run(Spiking(), True), "Sparse": run(Sparse(), False)}
    if write:
        with open(FIXTURE, "w", newline="\n") as f:
            json.dump(data, f)
            f.write("\n")
        print({k: {n: v[n] for n in ("output", "loss", "loss_after_step")} for k, v in data.items()})
        return
    with open(FIXTURE) as f:
        old = json.load(f)
    for name, case in data.items():
        assert old[name]["shapes"] == case["shapes"], name
        assert len(old[name]["output"]) == len(case["output"]), name
        for a, b in zip(old[name]["output"], case["output"]):
            assert abs(a - b) < 1e-9, (name, a, b)
        for field in ("loss", "loss_after_step"):
            assert abs(old[name][field] - case[field]) < 1e-9, (name, field, old[name][field], case[field])
    print("verified")


if __name__ == "__main__":
    main()
