"""FEDformer reference for training: the official MAZiqing/FEDformer model (MIT) with covariates, several moving averages and
the wavelet version, at tiny sizes. fedformer_reference.py covers the plain Fourier version.

Each case records the options, the weights, a batch of two windows, the forecast, the mean squared error, its gradients and the
weights after one Adam step at rate 1e-4 (run.py's optimizer). Complex weights are recorded as '<name>.real' and '<name>.imag'.

Adjustments, none of which changes the network:
- everything runs in double precision: the default type is float64 and torch.cfloat is read as torch.cdouble;
- the sizes model FEDformer.Model leaves at their default (k, c and alpha of the wavelet blocks, the activation of the
  Fourier attention) are passed by functools.partial, because the defaults make weights of 400 MB;
- modes are selected 'low', so no random draw has to be shared.

Default: verify; --write: regenerate. Needs torch, scipy, sympy and einops.
"""
import argparse
import functools
import importlib.util
import io
import json
import math
import os
import sys
import types
from contextlib import redirect_stdout

import torch
import torch.nn.functional as F

FIXTURE = "tests/AiDotNet.Tests/IntegrationTests/Finance/ReferenceData/fedformer_paper_reference.json"
REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
BATCH = 2
BASE = dict(version="Fourier", seq_len=12, label_len=6, pred_len=4, variables=2, covariates=0, d_model=8, n_heads=8, d_ff=6,
            e_layers=1, d_layers=1, modes=3, moving_avg=[5], activation="gelu", cross_activation="tanh", base="legendre", L=0,
            k=2, c=2, cross_c=2, alpha=2)
# Mark columns of the reference's 'timeF' features, by frequency.
FREQ = {0: "h", 1: "y", 3: "d", 4: "h"}
CASES = {
    # Two encoder layers and two decoder layers share their blocks; the mixture of moving averages; calendar marks.
    "fourier_covariates_mixture": dict(covariates=4, moving_avg=[3, 6], e_layers=2, d_layers=2),
    "fourier_softmax_relu": dict(cross_activation="softmax", activation="relu", n_heads=8, d_model=16, d_ff=8),
    # The decoder (14 steps) is longer than the encoder (12): the keys are padded with zeros, and neither is a power of 2.
    "wavelet_legendre": dict(version="Wavelets", pred_len=8, k=3, L=1, modes=4, e_layers=2, covariates=3),
    # The decoder (6 steps) is shorter than the encoder (8): the keys are cut.
    "wavelet_chebyshev_softmax": dict(version="Wavelets", seq_len=8, label_len=4, pred_len=2, base="chebyshev",
                                      cross_activation="softmax", k=4, alpha=9, moving_avg=[3]),
}


def load_reference(root):
    sys.path.insert(0, root)
    if importlib.util.find_spec("matplotlib") is None:
        sys.modules["matplotlib"] = types.ModuleType("matplotlib")
        sys.modules["matplotlib.pyplot"] = types.ModuleType("matplotlib.pyplot")
    for name in ("FourierCorrelation", "MultiWaveletCorrelation"):
        path = os.path.join(root, "layers", name + ".py")
        module = types.ModuleType("layers." + name)
        module.__file__ = path
        sys.modules["layers." + name] = module
        source = open(path, encoding="utf-8").read().replace("torch.cfloat", "torch.cdouble")
        exec(compile(source, path, "exec"), module.__dict__)
    from models import FEDformer
    return FEDformer


def flat(tensor):
    return [float(v) for v in tensor.detach().reshape(-1)]


def parts(name, tensor):
    if tensor.is_complex():
        return {name + ".real": flat(tensor.real), name + ".imag": flat(tensor.imag)}
    return {name: flat(tensor)}


def compute(reference, changes, seed):
    case = {**BASE, **changes}
    torch.manual_seed(seed)
    originals = reference.MultiWaveletTransform, reference.MultiWaveletCross, reference.FourierCrossAttention
    reference.MultiWaveletTransform = functools.partial(originals[0], k=case["k"], c=case["c"], alpha=case["alpha"])
    reference.MultiWaveletCross = functools.partial(originals[1], k=case["k"], c=case["cross_c"])
    reference.FourierCrossAttention = functools.partial(originals[2], activation=case["cross_activation"])
    with redirect_stdout(io.StringIO()):
        model = reference.Model(types.SimpleNamespace(
            **{k: v for k, v in case.items() if k not in ("variables", "covariates", "k", "c", "cross_c", "alpha")},
            mode_select="low", enc_in=case["variables"], dec_in=case["variables"], c_out=case["variables"], dropout=0.0,
            embed="timeF", freq=FREQ[case["covariates"]], output_attention=False))
    reference.MultiWaveletTransform, reference.MultiWaveletCross, reference.FourierCrossAttention = originals
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "weights1" in name:
                p.copy_(torch.randn_like(p) * 0.3)  # the initial 1 / size would hide them from the comparison
    history, steps = case["seq_len"], case["seq_len"] + case["pred_len"]
    x = torch.randn(BATCH, steps, case["variables"]).cumsum(1) + 2
    marks = torch.rand(BATCH, steps, case["covariates"] or 4) - 0.5
    if not case["covariates"]:
        marks = marks * 0
    target = torch.randn(BATCH, case["pred_len"], case["variables"])
    decoder = case["label_len"] + case["pred_len"]
    weights = {k: v for n, p in model.named_parameters() for k, v in parts(n, p).items()}
    forecast = model(x[:, :history], marks[:, :history], torch.zeros(BATCH, decoder, case["variables"]), marks[:, -decoder:])
    assert forecast.shape == target.shape and forecast.dtype == torch.float64
    loss = F.mse_loss(forecast, target)
    loss.backward()
    # A weight without a gradient takes no part in the forecast; the optimizer leaves it alone.
    used = [n for n, p in model.named_parameters()
            if p.grad is not None and (case["covariates"] or "temporal_embedding" not in n)
            and (len(case["moving_avg"]) > 1 or "decomp" not in n)]
    named = dict(model.named_parameters())
    gradients = {k: v for n in used for k, v in parts(n, named[n].grad).items()}
    shapes = {k: list(named[n].shape) for n in used for k in parts(n, named[n])}
    torch.optim.Adam(model.parameters(), lr=1e-4).step()
    after = {k: v for n in used for k, v in parts(n, named[n]).items()}
    window = torch.cat([x, marks], 2) if case["covariates"] else x[:, :history]
    return {"options": case, "weights": {k: weights[k] for k in gradients}, "shapes": shapes, "x": flat(window),
            "x_shape": list(window.shape), "target": flat(target), "forecast": flat(forecast), "loss": loss.item(),
            "gradients": gradients, "after_adam": after}


def filters(k, base):
    from layers.utils import get_filter
    return {name: flat(torch.as_tensor(value)) for name, value in zip(("H0", "H1", "G0", "G1", "PHI0", "PHI1"), get_filter(base, k))}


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
    parser.add_argument("--fedformer", required=True, help="a checkout of MAZiqing/FEDformer")
    parser.add_argument("--write", action="store_true", help="rewrite the fixture (default: verify only)")
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.set_default_dtype(torch.float64)
    reference = load_reference(os.path.abspath(args.fedformer))
    data = {name: compute(reference, changes, 80 + i) for i, (name, changes) in enumerate(CASES.items())}
    data["filters"] = {f"{base}_{k}": filters(k, base) for base in ("legendre", "chebyshev") for k in (3, 8)}
    path = os.path.join(REPO, *FIXTURE.split("/"))
    if args.write:
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(data, handle, separators=(",", ":"))
            handle.write("\n")
        print(f"wrote {FIXTURE}", os.path.getsize(path))
        return
    with open(path, encoding="utf-8") as handle:
        difference = largest_difference(json.load(handle), data)
    print(f"largest difference {difference:.3g}")
    raise SystemExit(0 if difference < 1e-12 else 1)


if __name__ == "__main__":
    main()
