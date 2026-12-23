"""iTransformer reference values from the official code: thuml/iTransformer model/iTransformer.py (Liu et al., ICLR 2024).

Pass a checkout with --itransformer. Its imports of reformer_pytorch and einops serve other models and are stubbed.
Each case is a small network in float64 on two windows. The fixture records the weights, the windows, a target, the
forecast, the MSE loss, the gradient of every weight, and every weight after one Adam step (lr 1e-4, the default).

Two cases are options the official code does not have, so this script changes the block's forward for them: "pre_norm"
normalizes before each part, and "no_attention" leaves the attention out (the paper's ablation in Sec. 4.2).
Default: verify; --write: regenerate tests/AiDotNet.Tests/UnitTests/Finance/ReferenceData/itransformer_reference.json.
"""
import argparse
import json
import math
import os
import sys
import types

import torch
from torch.nn import functional as F

FIXTURE = "tests/AiDotNet.Tests/UnitTests/Finance/ReferenceData/itransformer_reference.json"
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BATCH = 2
BASE = dict(seq_len=8, pred_len=5, variables=3, covariates=0, d_model=8, n_heads=2, d_ff=12, e_layers=2, activation="gelu",
            use_norm=True, block="official")
CASES = {
    "official": {},
    "covariates_relu": dict(covariates=2, activation="relu", e_layers=1),
    "without_window_norm": dict(use_norm=False, n_heads=4, pred_len=9),
    "one_variable": dict(variables=1, e_layers=1, n_heads=1),
    "pre_norm": dict(block="pre_norm"),
    "no_attention": dict(block="no_attention"),
}


def load_reference(root):
    sys.path.insert(0, root)
    reformer, einops = types.ModuleType("reformer_pytorch"), types.ModuleType("einops")
    reformer.LSHSelfAttention = object
    einops.rearrange = einops.repeat = None
    sys.modules.setdefault("reformer_pytorch", reformer)
    sys.modules.setdefault("einops", einops)
    from model.iTransformer import Model
    return Model


def feed_forward(block, x):
    return block.conv2(block.activation(block.conv1(x.transpose(-1, 1)))).transpose(-1, 1)


def pre_norm(block):
    def forward(x, attn_mask=None, tau=None, delta=None):
        y = block.norm1(x)
        x = x + block.attention(y, y, y, attn_mask=None)[0]
        return x + feed_forward(block, block.norm2(x)), None
    return forward


def no_attention(block):
    return lambda x, attn_mask=None, tau=None, delta=None: (block.norm2(x + feed_forward(block, x)), None)


def flat(tensor):
    return [float(v) for v in tensor.detach().reshape(-1)]


def compute(Model, changes, seed):
    case = {**BASE, **changes}
    torch.manual_seed(seed)
    model = Model(types.SimpleNamespace(
        **{k: case[k] for k in ("seq_len", "pred_len", "d_model", "n_heads", "d_ff", "e_layers", "activation", "use_norm")},
        dropout=0.0, factor=1, output_attention=False, embed="timeF", freq="h", class_strategy="projection")).double()
    if case["block"] != "official":
        for block in model.encoder.attn_layers:
            block.forward = {"pre_norm": pre_norm, "no_attention": no_attention}[case["block"]](block)
    x = torch.randn(BATCH, case["seq_len"], case["variables"], dtype=torch.float64).cumsum(1) + 2
    marks = torch.rand(BATCH, case["seq_len"], case["covariates"], dtype=torch.float64) - 0.5 if case["covariates"] else None
    target = torch.randn(BATCH, case["pred_len"], case["variables"], dtype=torch.float64)
    weights = {k: flat(p) for k, p in model.named_parameters()}
    forecast = model(x.clone(), marks, None, None)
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
    parser.add_argument("--itransformer", required=True, help="a checkout of thuml/iTransformer")
    parser.add_argument("--write", action="store_true", help="rewrite the fixture (default: verify only)")
    args = parser.parse_args()
    torch.set_num_threads(2)
    Model = load_reference(os.path.abspath(args.itransformer))
    data = {name: compute(Model, changes, 40 + i) for i, (name, changes) in enumerate(CASES.items())}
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
