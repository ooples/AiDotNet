"""TimesNet reference values from the official code: thuml/Time-Series-Library models/TimesNet.py (Wu et al., ICLR 2023).

Pass a checkout with --tslib. Each case is a small network in float64 on two windows. The fixture records the weights,
the windows, a target, the forecast, the MSE loss, the gradient of every weight, and every weight after one Adam step
(lr 1e-4, the default).

The official class always standardizes the windows. For the case "without_window_norm" this script runs the same modules
without that step. The covariates go through the official TimeFeatureEmbedding, whose freq sets how many there are.
Default: verify; --write: regenerate tests/AiDotNet.Tests/UnitTests/Finance/ReferenceData/timesnet_reference.json.
"""
import argparse
import json
import math
import os
import sys
import types

import torch
from torch.nn import functional as F

FIXTURE = "tests/AiDotNet.Tests/UnitTests/Finance/ReferenceData/timesnet_reference.json"
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BATCH = 2
BASE = dict(seq_len=10, pred_len=6, variables=3, covariates=0, d_model=4, d_ff=5, e_layers=2, top_k=3, num_kernels=3, use_norm=True)
CASES = {
    "official": {},
    "covariates": dict(covariates=4, e_layers=1, num_kernels=2),
    "six_kernels": dict(num_kernels=6, e_layers=1, top_k=2),
    "one_variable_one_period": dict(variables=1, top_k=1, seq_len=7, pred_len=4, d_model=6),
    "without_window_norm": dict(use_norm=False, e_layers=1),
}
FREQ = {0: "h", 1: "m", 2: "w", 3: "d", 4: "h", 5: "t", 6: "s"}


def load_reference(root):
    sys.path.insert(0, root)
    from models.TimesNet import Model
    return Model


def flat(tensor):
    return [float(v) for v in tensor.detach().reshape(-1)]


def forward(model, case, x, marks):
    if case["use_norm"]:
        return model(x, marks, None, None)
    y = model.enc_embedding(x, marks)
    y = model.predict_linear(y.permute(0, 2, 1)).permute(0, 2, 1)
    for block in model.model:
        y = model.layer_norm(block(y))
    return model.projection(y)[:, -case["pred_len"]:, :]


def compute(Model, changes, seed):
    case = {**BASE, **changes}
    torch.manual_seed(seed)
    model = Model(types.SimpleNamespace(
        **{k: case[k] for k in ("seq_len", "pred_len", "d_model", "d_ff", "e_layers", "top_k", "num_kernels")},
        task_name="long_term_forecast", label_len=0, enc_in=case["variables"], c_out=case["variables"], embed="timeF",
        freq=FREQ[case["covariates"]], dropout=0.0)).double()
    # .double() rounds the positions from float32; compute them again in double precision.
    pe, width = model.enc_embedding.position_embedding.pe, case["d_model"]
    rate = (torch.arange(0, width, 2, dtype=torch.float64) * -(math.log(10000.0) / width)).exp()
    turns = torch.arange(pe.shape[1], dtype=torch.float64).unsqueeze(1) * rate
    pe[0, :, 0::2] = torch.sin(turns)
    pe[0, :, 1::2] = torch.cos(turns)[:, :width // 2]
    x = torch.randn(BATCH, case["seq_len"], case["variables"], dtype=torch.float64).cumsum(1) + 2
    marks = torch.rand(BATCH, case["seq_len"], case["covariates"], dtype=torch.float64) - 0.5 if case["covariates"] else None
    target = torch.randn(BATCH, case["pred_len"], case["variables"], dtype=torch.float64)
    weights = {k: flat(p) for k, p in model.named_parameters()}
    forecast = forward(model, case, x.clone(), marks)
    assert forecast.shape == target.shape
    loss = F.mse_loss(forecast, target)
    loss.backward()
    used = [k for k, p in model.named_parameters() if p.grad is not None]
    gradients = {k: flat(p.grad) for k, p in model.named_parameters() if p.grad is not None}
    torch.optim.Adam(model.parameters(), lr=1e-4).step()
    after = {k: flat(p) for k, p in model.named_parameters() if k in used}
    window = x if marks is None else torch.cat([x, marks], 2)
    return {"options": case, "weights": {k: weights[k] for k in used}, "x": flat(window), "target": flat(target),
            "forecast": flat(forecast), "loss": loss.item(), "gradients": gradients, "after_adam": after}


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
    parser.add_argument("--tslib", required=True, help="a checkout of thuml/Time-Series-Library")
    parser.add_argument("--write", action="store_true", help="rewrite the fixture (default: verify only)")
    args = parser.parse_args()
    torch.set_num_threads(2)
    Model = load_reference(os.path.abspath(args.tslib))
    data = {name: compute(Model, changes, 60 + i) for i, (name, changes) in enumerate(CASES.items())}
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
