"""N-BEATS reference: models/nbeats.py, experiments/model.py and experiments/trainer.py of the authors' code
(https://github.com/ServiceNow/N-BEATS). That code is licensed for non-commercial use only, so none of it is kept here:
the script imports it from a clone whose path is in the environment variable NBEATS_REPO.

- NBeats.forward: the blocks read the reversed window; the forecast starts at the last observed value.
- interpretable(): one trend block and one seasonality block object, each repeated, so a stack shares its weights.
- trainer(): Adam at the given rate, clip_grad_norm_(1.0) before each step.

The official input is reversed and AiDotNet's is not, so the first weight of each block and the backcast weights are
written with that axis reversed. AiDotNet keeps the backcast and the forecast coefficients in two layers.
Default: verify; --write: regenerate tests/AiDotNet.Tests/UnitTests/Finance/ReferenceData/nbeats_reference.json.
"""
import os
import sys

import numpy as np
import torch
from torch import nn

from _fixture import fixture_path, parse_args, write_or_verify

FIXTURE = "tests/AiDotNet.Tests/UnitTests/Finance/ReferenceData/nbeats_reference.json"
LOOKBACK, HORIZON, WIDTH, LAYERS, BATCH, RATE, STEPS = 8, 6, 5, 3, 4, 0.01, 3


def load_original():
    """The authors' module. Its bases are built in single precision; here in double, like the weights."""
    repo = os.environ.get("NBEATS_REPO")
    if not repo:
        sys.exit("Set NBEATS_REPO to a clone of https://github.com/ServiceNow/N-BEATS.")
    sys.path.append(repo)
    np.float = float  # removed from numpy after the code was written
    from models import nbeats
    return nbeats


def build(kind):
    single = torch.float32, np.float32
    torch.float32, np.float32 = torch.float64, np.float64
    try:
        block = lambda size, basis: ORIGINAL.NBeatsBlock(LOOKBACK, size, basis, LAYERS, WIDTH)
        if kind == "generic":
            blocks = [block(LOOKBACK + HORIZON, ORIGINAL.GenericBasis(LOOKBACK, HORIZON)) for _ in range(3)]
        else:
            trend = block(2 * 3, ORIGINAL.TrendBasis(2, LOOKBACK, HORIZON))
            season = block(4 * int(np.ceil(HORIZON / 2)), ORIGINAL.SeasonalityBasis(1, LOOKBACK, HORIZON))
            blocks = [trend, trend, season, season]
        return ORIGINAL.NBeats(nn.ModuleList(blocks)).double()
    finally:
        torch.float32, np.float32 = single


def flat(model, kind, gradients=False):
    """In AiDotNet's order: per block the hidden layers, the backcast head, the forecast head; weights [in, out]."""
    get = lambda p: (p.grad if gradients else p).detach()
    out, seen = [], set()
    for block in model.blocks:
        if id(block) in seen:
            continue
        seen.add(id(block))
        for i, layer in enumerate(block.layers):
            w = get(layer.weight)
            out += [(w.flip(1) if i == 0 else w).T.reshape(-1), get(layer.bias)]
        w, b = get(block.basis_parameters.weight), get(block.basis_parameters.bias)
        if kind == "generic":
            heads = [(w[:LOOKBACK].flip(0), b[:LOOKBACK].flip(0)), (w[-HORIZON:], b[-HORIZON:])]
        else:
            half = w.shape[0] // 2
            heads = [(w[half:], b[half:]), (w[:half], b[:half])]
        for weight, bias in heads:
            out += [weight.T.reshape(-1), bias]
    return torch.cat(out).tolist()


def main():
    global ORIGINAL
    args = parse_args(__doc__)
    ORIGINAL = load_original()
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(7)
    time = torch.arange(BATCH)[:, None] * 3.0 + torch.arange(LOOKBACK + HORIZON)
    series = 1.5 + 0.1 * time + torch.sin(time * np.pi / 3) + 0.05 * torch.randn(time.shape)
    x, y = series[:, :LOOKBACK], series[:, LOOKBACK:]
    data = {"input": x.reshape(-1).tolist(), "target": y.reshape(-1).tolist()}
    for kind in ("generic", "interpretable"):
        torch.manual_seed(11)
        start = build(kind).state_dict()
        for name, loss_of in (("mse", lambda a, b: ((a - b) ** 2).mean()), ("mae", lambda a, b: (a - b).abs().mean())):
            model = build(kind)
            model.load_state_dict(start)
            entry = {"parameters": flat(model, kind), "forecast": model(x, torch.ones_like(x)).reshape(-1).tolist(), "losses": [], "norms": []}
            optimizer = torch.optim.Adam(model.parameters(), lr=RATE)
            for step in range(STEPS):
                optimizer.zero_grad()
                loss = loss_of(model(x, torch.ones_like(x)), y)
                loss.backward()
                if step == 0:
                    entry["gradients"] = flat(model, kind, gradients=True)
                entry["norms"].append(nn.utils.clip_grad_norm_(model.parameters(), 1.0).item())
                entry["losses"].append(loss.item())
                optimizer.step()
            entry["trained"] = flat(model, kind)
            data[f"{kind}_{name}"] = entry
            print(kind, name, entry["losses"], entry["norms"])
    write_or_verify(fixture_path(FIXTURE), data, args.write)


if __name__ == "__main__":
    main()
