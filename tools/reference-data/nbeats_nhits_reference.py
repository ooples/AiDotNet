"""N-BEATS and N-HiTS reference values, from an implementation written from the papers in PyTorch: Oreshkin et al. 2020
(arXiv 1905.10437, Sec. 3 and Appendix D) and Challu et al. 2023 (arXiv 2201.12886, Sec. 3).

Each case is a small network in float64 on two windows. The fixture records its weights, the windows, a target, the
forecast, the MAE loss, the gradient of every weight that has one, and every weight after one Adam step (lr 1e-3).

Conventions shared with the C# models: the windows stay in time order, a block's backcast and forecast heads are two
linear layers, pooling windows are counted back from the newest value, and the forecast starts from the last value.
Default: verify; --write: regenerate tests/AiDotNet.Tests/UnitTests/Finance/ReferenceData/nbeats_nhits_reference.json.
"""
import json
import math
import os

import torch
from torch import nn
from torch.nn import functional as F

from _fixture import fixture_path, parse_args, write_json

FIXTURE = "tests/AiDotNet.Tests/UnitTests/Finance/ReferenceData/nbeats_nhits_reference.json"
WIDTH, LAYERS, BATCH = 6, 2, 2


class Block(nn.Module):
    """A ReLU stack with a backcast head and a forecast head."""

    def __init__(self, inputs, backcast, forecast):
        super().__init__()
        self.hidden = nn.ModuleList(nn.Linear(inputs if i == 0 else WIDTH, WIDTH) for i in range(LAYERS))
        self.backcast = nn.Linear(WIDTH, backcast)
        self.forecast = nn.Linear(WIDTH, forecast)

    def forward(self, x):
        for layer in self.hidden:
            x = torch.relu(layer(x))
        return self.backcast(x), self.forecast(x)


def trend_basis(degree, lookback, horizon):
    back = torch.arange(lookback - 1, -1, -1, dtype=torch.float64) / lookback
    ahead = torch.arange(horizon, dtype=torch.float64) / horizon
    return (torch.stack([back ** i for i in range(degree + 1)]), torch.stack([ahead ** i for i in range(degree + 1)]))


def season_basis(harmonics, lookback, horizon):
    frequencies, value = [0.0], float(harmonics)
    while value < harmonics / 2 * horizon:
        frequencies.append(value / harmonics)
        value += 1
    f = torch.tensor(frequencies, dtype=torch.float64)[:, None]
    back = -2 * math.pi * f * torch.arange(lookback - 1, -1, -1, dtype=torch.float64) / horizon
    ahead = 2 * math.pi * f * torch.arange(horizon, dtype=torch.float64) / horizon
    return torch.cat([back.cos(), back.sin()]), torch.cat([ahead.cos(), ahead.sin()])


class NBeats(nn.Module):
    def __init__(self, lookback, horizon, stacks, blocks, interpretable, share, degree, harmonics):
        super().__init__()
        self.bases, self.order, built = [], [], []
        for stack in range(stacks):
            basis = None
            if interpretable:
                trend = stack < (stacks + 1) // 2
                basis = trend_basis(degree, lookback, horizon) if trend else season_basis(harmonics, lookback, horizon)
            for block in range(blocks):
                if block == 0 or not share:
                    sizes = (lookback, horizon) if basis is None else (len(basis[0]), len(basis[1]))
                    built.append(Block(lookback, *sizes))
                self.order.append(len(built) - 1)
                self.bases.append(basis)
        self.blocks = nn.ModuleList(built)

    def forward(self, x):
        residual, forecast = x, x[:, -1:]
        for index, basis in zip(self.order, self.bases):
            back, ahead = self.blocks[index](residual)
            if basis is not None:
                back, ahead = back @ basis[0], ahead @ basis[1]
            residual, forecast = residual - back, forecast + ahead
        return forecast


class NHiTS(nn.Module):
    def __init__(self, lookback, horizon, kernels, blocks, pooling, interpolation, downsampling=None):
        super().__init__()
        self.horizon, self.kernels, self.pooling, self.interpolation, self.per_stack = horizon, kernels, pooling, interpolation, blocks
        self.blocks = nn.ModuleList(Block(-(-lookback // k), lookback, max(horizon // steps, 1))
                                    for k, steps in zip(kernels, downsampling or kernels) for _ in range(blocks))

    def forward(self, x):
        residual, forecast = x, x[:, -1:]
        for index, block in enumerate(self.blocks):
            stack = index // self.per_stack
            kernel, reduce = self.kernels[stack], self.pooling[stack]
            pool = F.max_pool1d if reduce == "MaxPool" else F.avg_pool1d
            # Reversed, a short last window holds the oldest values; reversed back, the pooled values are in time order.
            pooled = pool(residual.flip(1)[:, None], kernel, kernel, ceil_mode=True)[:, 0].flip(1)
            back, knots = block(pooled)
            if self.interpolation[stack] == "Cubic":
                ahead = F.interpolate(knots[:, None, None], size=(1, self.horizon), mode="bicubic")[:, 0, 0]
            else:
                ahead = F.interpolate(knots[:, None], size=self.horizon, mode="linear")[:, 0]
            residual, forecast = residual - back, forecast + ahead
        return forecast


CASES = {
    "nbeats_generic": dict(kind="nbeats", lookback=7, horizon=4, stacks=2, blocks=2, interpretable=False, share=False, degree=2, harmonics=1),
    "nbeats_generic_shared": dict(kind="nbeats", lookback=7, horizon=4, stacks=2, blocks=3, interpretable=False, share=True, degree=2, harmonics=1),
    "nbeats_interpretable": dict(kind="nbeats", lookback=8, horizon=5, stacks=2, blocks=2, interpretable=True, share=False, degree=3, harmonics=2),
    "nbeats_interpretable_shared": dict(kind="nbeats", lookback=8, horizon=5, stacks=2, blocks=3, interpretable=True, share=True, degree=2, harmonics=1),
    "nhits_uneven_window": dict(kind="nhits", lookback=11, horizon=7, kernels=[4, 3, 1], blocks=1,
                                pooling=["MaxPool", "AvgPool", "MaxPool"], interpolation=["Linear", "Cubic", "Linear"]),
    "nhits_long_kernel": dict(kind="nhits", lookback=6, horizon=8, kernels=[9, 2], blocks=2,
                              pooling=["AvgPool", "MaxPool"], interpolation=["Cubic", "Linear"]),
    "nhits_downsampling": dict(kind="nhits", lookback=9, horizon=7, kernels=[4, 1], blocks=1, pooling=["MaxPool", "MaxPool"],
                               interpolation=["Linear", "Linear"], downsampling=[3, 2]),
}


def build(case):
    options = {k: v for k, v in case.items() if k != "kind"}
    return (NBeats if case["kind"] == "nbeats" else NHiTS)(**options).double()


def flat(tensor):
    return [float(v) for v in tensor.detach().reshape(-1)]


def compute(name, case, seed):
    torch.manual_seed(seed)
    model = build(case)
    x = torch.randn(BATCH, case["lookback"], dtype=torch.float64).cumsum(1) + 2
    target = torch.randn(BATCH, case["horizon"], dtype=torch.float64)
    weights = {k: flat(p) for k, p in model.named_parameters()}
    forecast = model(x)
    loss = F.l1_loss(forecast, target)
    loss.backward()
    # Nothing reads the last block's backcast, so its head has no gradient and Adam leaves it alone.
    gradients = {k: flat(p.grad) for k, p in model.named_parameters() if p.grad is not None}
    torch.optim.Adam(model.parameters(), lr=1e-3).step()
    return {"options": case, "weights": weights, "x": flat(x), "target": flat(target), "forecast": flat(forecast),
            "loss": loss.item(), "gradients": gradients, "after_adam": {k: flat(p) for k, p in model.named_parameters()}}


def largest_difference(a, b):
    if isinstance(a, dict):
        return max((largest_difference(a[k], b[k]) for k in a), default=0.0) if a.keys() == b.keys() else math.inf
    if isinstance(a, list):
        return max((largest_difference(p, q) for p, q in zip(a, b)), default=0.0) if len(a) == len(b) else math.inf
    if isinstance(a, float):
        return abs(a - b)
    return 0.0 if a == b else math.inf


def main():
    args = parse_args(__doc__)
    torch.set_num_threads(2)
    data = {name: compute(name, case, 20 + i) for i, (name, case) in enumerate(CASES.items())}
    path = fixture_path(FIXTURE)
    if args.write:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        write_json(path, data)
        print(f"wrote {FIXTURE}")
        return
    with open(path, encoding="utf-8") as handle:
        difference = largest_difference(json.load(handle), data)
    print(f"largest difference {difference:.3g}")
    raise SystemExit(0 if difference < 1e-12 else 1)


if __name__ == "__main__":
    main()
