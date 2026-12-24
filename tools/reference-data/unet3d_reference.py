"""3D U-Net reference: the network of Cicek et al. (2016), written here in PyTorch from Section 2 and Figure 2, float64 on CPU.

The authors published Caffe files only. The network below has exactly the 19,069,955 parameters that Section 2 states
(for 3 input channels and 3 labels, not counting batch normalization's), which this script checks. Both sides fill every
weight and input from the same hash of its name and index, so the fixture holds results only. Per case:
- the output in prediction: with each volume's own statistics (the paper's choice, computed one volume at a time) and with
  the running averages;
- the loss and the scores in training mode, every parameter's gradient norm, and the first and last running statistics;
- the loss after two steps of SGD with momentum 0.99 and learning rate 0.01.
Cases: weighted classes with an unlabeled class; no padding, as published; yes/no labels.
Default: verify; --write: regenerate tests/AiDotNet.Tests/ComputerVision/ReferenceData/unet3d_reference.json.
"""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from _fixture import Comparison, load, parse_args, save
from _segmentation_reference import uniform

FIXTURE = "tests/AiDotNet.Tests/ComputerVision/ReferenceData/unet3d_reference.json"

STRIDE = 5  # every fifth value of an output is stored


class Unit(nn.Module):
    def __init__(self, inputs, outputs, padding):
        super().__init__()
        self.conv = nn.Conv3d(inputs, outputs, 3, padding=padding)
        self.norm = nn.BatchNorm3d(outputs)

    def forward(self, x):
        return F.relu(self.norm(self.conv(x)))


class UNet3D(nn.Module):
    def __init__(self, inputs, classes, filters, steps, padding):
        super().__init__()
        self.encoder, self.up, self.decoder = nn.ModuleList(), nn.ModuleList(), nn.ModuleList()
        width = inputs
        for step in range(steps):
            self.encoder.append(nn.Sequential(Unit(width, filters << step, padding), Unit(filters << step, filters << (step + 1), padding)))
            width = filters << (step + 1)
        for step in reversed(range(steps - 1)):
            self.up.append(nn.ConvTranspose3d(width, width, 2, 2, bias=False))
            out = filters << (step + 1)
            self.decoder.append(nn.Sequential(Unit(width + out, out, padding), Unit(out, out, padding)))
            width = out
        self.head = nn.Conv3d(width, classes, 1)

    def forward(self, x):
        skips = []
        for step, block in enumerate(self.encoder):
            x = block(x if step == 0 else F.max_pool3d(x, 2, 2))
            skips.append(x)
        for up, block, skip in zip(self.up, self.decoder, reversed(skips[:-1])):
            x = up(x)
            x = block(torch.cat([x, center(skip, x.shape[2:])], 1))
        return self.head(x)


def center(x, size):
    for axis, side in enumerate(size, start=x.dim() - 3):
        x = x.narrow(axis, (x.shape[axis] - side) // 2, side)
    return x


def values(name, shape):
    u = uniform(name, math.prod(shape))
    if len(shape) > 1:
        u = u * math.sqrt(6.0 / math.prod(shape[1:]))
    elif name.endswith("running_var"):
        u = 1 + 0.5 * u
    elif name.endswith("weight"):
        u = 1 + 0.2 * u
    else:
        u = 0.1 * u
    return u.reshape(shape)


def fill(model):
    with torch.no_grad():
        for name, tensor in model.state_dict().items():
            if not name.endswith("num_batches_tracked"):
                tensor.copy_(values(name, tuple(tensor.shape)))
    return model


CASES = {
    "weighted": dict(inputs=2, classes=3, steps=3, padding=1, size=(8, 8, 16), weights=[1.0, 2.0, 0.3], ignored=3),
    "unpadded": dict(inputs=1, classes=2, steps=2, padding=0, size=(18, 18, 20), weights=None, ignored=None),
    "binary": dict(inputs=1, classes=1, steps=2, padding=1, size=(4, 6, 8), weights=None, ignored=None),
}


def run(case):
    size, classes = case["size"], case["classes"]
    build = lambda: fill(UNet3D(case["inputs"], classes, 2, case["steps"], case["padding"]).double())
    count = math.prod(size)
    x = uniform("volume", 2 * case["inputs"] * count).reshape((2, case["inputs"]) + size)
    kinds = classes + (case["ignored"] is not None) if classes > 1 else 2
    labels = torch.tensor([i * 7 // 5 % kinds for i in range(2 * count)]).reshape((2,) + size)
    head = (lambda y: torch.softmax(y, 1)) if classes > 1 else torch.sigmoid

    def loss_of(scores):
        wanted = center(labels, scores.shape[2:])
        if classes == 1:
            return F.binary_cross_entropy_with_logits(scores, wanted[:, None].double())
        weights = None if case["weights"] is None else torch.tensor(case["weights"], dtype=torch.float64)
        return F.cross_entropy(scores, wanted, weight=weights, ignore_index=-100 if case["ignored"] is None else case["ignored"])

    result = {}
    with torch.no_grad():
        result["prediction"] = head(torch.cat([build().train()(x[i:i + 1]) for i in range(2)])).reshape(-1)[::STRIDE].tolist()
        result["prediction_running"] = head(build().eval()(x)).reshape(-1)[::STRIDE].tolist()
    model = build().train()
    scores = model(x)
    loss = loss_of(scores)
    loss.backward()
    result["scores"], result["loss"] = scores.reshape(-1)[::STRIDE].tolist(), loss.item()
    result["gradient_norms"] = {name: p.grad.norm().item() for name, p in model.named_parameters()}
    first, last = model.encoder[0][0].norm, model.decoder[-1][1].norm
    result["running"] = [v for norm in (first, last) for v in norm.running_mean.tolist() + norm.running_var.tolist()]

    model = build().train()
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.99)
    for _ in range(2):
        optimizer.zero_grad()
        loss_of(model(x)).backward()
        optimizer.step()
    with torch.no_grad():
        result["loss_after_two_steps"] = loss_of(model(x)).item()
    return result


def main():
    args = parse_args(__doc__.splitlines()[0])
    published = UNet3D(3, 3, 32, 4, 0)
    norms = sum(p.numel() for m in published.modules() if isinstance(m, nn.BatchNorm3d) for p in m.parameters())
    total = sum(p.numel() for p in published.parameters())
    assert total - norms == 19069955, (total, norms)
    side = lambda s: UNet3D(1, 1, 1, 4, 0).eval()(torch.zeros(1, 1, *s)).shape[2:]
    with torch.no_grad():
        assert tuple(side((132, 132, 116))) == (44, 44, 28)
    data = {"cases": {name: run(case) for name, case in CASES.items()}, "published_parameters": total}
    for name, case in data["cases"].items():
        print(name, case["loss"], case["loss_after_two_steps"])
    if args.write:
        save(FIXTURE, data, __file__)
        return
    committed, comparison = load(FIXTURE), Comparison("3D U-Net")
    assert committed["published_parameters"] == total
    for name, case in data["cases"].items():
        for key, value in case.items():
            stored = committed["cases"][name][key]
            if isinstance(value, dict):
                assert list(stored) == list(value), f"{name}.{key}: names differ"
                stored, value = list(stored.values()), list(value.values())
            comparison.floats(f"{name}.{key}", np.atleast_1d(stored), np.atleast_1d(value), 1e-9, np.float64)
    if comparison.failures:
        raise SystemExit("\n".join(comparison.failures))
    print("ok")


if __name__ == "__main__":
    main()
