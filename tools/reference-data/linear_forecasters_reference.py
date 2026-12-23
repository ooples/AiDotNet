"""DLinear and NLinear reference values from the official code: cure-lab/LTSF-Linear models/DLinear.py and models/NLinear.py
(Zeng et al., "Are Transformers Effective for Time Series Forecasting?", AAAI 2023).

Pass a checkout with --ltsf. Each case is a small network in float64 on two windows. The fixture records the weights, the
windows, a target, the forecast, the MSE loss, the gradient of every weight, and every weight after one Adam step
(lr 1e-4, the default).

The official DLinear fixes its moving average at 25 steps, although run_longExp.py has a --moving_avg option. The cases with
another kernel replace the decomposition by the official series_decomp class with that kernel.
Default: verify; --write: regenerate
tests/AiDotNet.Tests/UnitTests/Finance/ReferenceData/linear_forecasters_reference.json.
"""
import argparse
import importlib.util
import json
import math
import os
import types

import torch
from torch.nn import functional as F

FIXTURE = "tests/AiDotNet.Tests/UnitTests/Finance/ReferenceData/linear_forecasters_reference.json"
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BATCH = 2
BASE = dict(model="DLinear", seq_len=12, pred_len=5, enc_in=3, individual=False, kernel=25)
CASES = {
    "dlinear": {},
    "dlinear_kernel_5": dict(kernel=5, pred_len=14),
    "dlinear_individual": dict(individual=True, kernel=7),
    "dlinear_one_variable": dict(enc_in=1, kernel=1),
    "nlinear": dict(model="NLinear"),
    "nlinear_individual": dict(model="NLinear", individual=True, pred_len=9),
    "nlinear_one_variable": dict(model="NLinear", enc_in=1),
}


def load(root, name):
    spec = importlib.util.spec_from_file_location("ltsf_" + name, os.path.join(root, "models", name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def flat(tensor):
    return [float(v) for v in tensor.detach().reshape(-1)]


def compute(modules, changes, seed):
    case = {**BASE, **changes}
    torch.manual_seed(seed)
    module = modules[case["model"]]
    model = module.Model(types.SimpleNamespace(**{k: case[k] for k in ("seq_len", "pred_len", "enc_in", "individual")}))
    if case["model"] == "DLinear" and case["kernel"] != 25:
        model.decompsition = module.series_decomp(case["kernel"])
    model = model.double()
    x = torch.randn(BATCH, case["seq_len"], case["enc_in"], dtype=torch.float64).cumsum(1) + 2
    target = torch.randn(BATCH, case["pred_len"], case["enc_in"], dtype=torch.float64)
    weights = {k: flat(p) for k, p in model.named_parameters()}
    forecast = model(x.clone())
    assert forecast.shape == target.shape
    loss = F.mse_loss(forecast, target)
    loss.backward()
    gradients = {k: flat(p.grad) for k, p in model.named_parameters()}
    torch.optim.Adam(model.parameters(), lr=1e-4).step()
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
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ltsf", required=True, help="a checkout of cure-lab/LTSF-Linear")
    parser.add_argument("--write", action="store_true", help="rewrite the fixture (default: verify only)")
    args = parser.parse_args()
    torch.set_num_threads(2)
    modules = {name: load(os.path.abspath(args.ltsf), name) for name in ("DLinear", "NLinear")}
    data = {name: compute(modules, changes, 60 + i) for i, (name, changes) in enumerate(CASES.items())}
    path = os.path.join(REPO, *FIXTURE.split("/"))
    if args.write:
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(data, handle, indent=1)
            handle.write("\n")
        print(f"wrote {FIXTURE}")
        return
    with open(path, encoding="utf-8") as handle:
        difference = largest_difference(json.load(handle), data)
    print(f"largest difference {difference:.3g}")
    raise SystemExit(0 if difference < 1e-12 else 1)


if __name__ == "__main__":
    main()
