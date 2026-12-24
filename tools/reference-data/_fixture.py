"""Shared helpers for the reference-data generators: load a fixture, compare recomputed values, rewrite it."""
import argparse
import contextlib
import json
import os
import sys

import numpy as np
try:
    import torch
except ImportError:  # references that run without torch (spaCy-only venvs)
    torch = None

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))


def fixture_path(relative):
    return os.path.join(REPO, *relative.split("/"))


def parse_args(description):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("--write", action="store_true",
                        help="rewrite the fixture's outputs from its committed weights and inputs (default: verify only)")
    return parser.parse_args()


def load(relative):
    with open(fixture_path(relative), encoding="utf-8") as handle:
        return json.load(handle)


def write_json(path, data):
    """Writes the fixture atomically: to a temporary file beside it, then os.replace, so a failed write (a full disk,
    an exception while serializing) leaves the committed fixture as it was instead of a truncated file."""
    path = os.path.abspath(path)
    temporary = f"{path}.{os.getpid()}.tmp"
    try:
        with open(temporary, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(data, handle)
        os.replace(temporary, path)
    except BaseException:
        if os.path.exists(temporary):
            os.remove(temporary)
        raise


def save(relative, data, script):
    data["generator"] = "tools/reference-data/" + os.path.basename(script)
    data["torch"] = torch.__version__ if torch is not None else None
    write_json(fixture_path(relative), data)


def save_or_verify(relative, data, script, write):
    """Attach generator metadata and compare the fixture unless explicitly regenerating it."""
    data["generator"] = "tools/reference-data/" + os.path.basename(script)
    data["torch"] = torch.__version__ if torch is not None else None
    write_or_verify(fixture_path(relative), data, write, relative_tolerance=1e-5,
                    versions=("generator", "torch", "transformers"))


def flat(tensor):
    return [float(v) for v in tensor.detach().to(torch.float32).reshape(-1).tolist()]


@contextlib.contextmanager
def float64_kept():
    """Makes Tensor.float() leave float64 tensors alone: libraries call it to raise half precision to float32, which
    here would round a softmax or a loss."""
    convert = torch.Tensor.float
    torch.Tensor.float = lambda self, *args, **kwargs: self if self.dtype == torch.float64 else convert(self, *args, **kwargs)
    try:
        yield
    finally:
        torch.Tensor.float = convert


def digest(tensor):
    """Two projections, the norm and two values of a tensor, in PyTorch's order. TrainingStepComparison.Digest in
    tests/AiDotNet.Tests/ModelDone computes the same."""
    v = tensor.detach().double().reshape(-1).numpy()
    i = np.arange(v.size, dtype=np.float64)
    return [float(np.sum(v * np.cos(i + 1))), float(np.sum(v * np.sin(2 * i + 1))), float(np.sqrt(np.sum(v * v))),
            float(v[0]), float(v[v.size // 2])]


def shifted(state, first=0):
    """Each tensor plus its own small sine, so that no two are equal even where a model starts them at 0 or 1. The sines
    are numbered from first, which keeps two networks apart."""
    out = {}
    for k, name in enumerate(sorted(state), first):
        value = state[name].double()
        steps = torch.arange(value.numel(), dtype=torch.float64).reshape(value.shape)
        out[name] = value + 0.01 * torch.sin(1 + 31 * k + steps)
    return out


class Comparison:
    """Collects exact comparisons between committed values and recomputed ones."""

    def __init__(self, name):
        self.name = name
        self.failures = []

    def floats(self, label, committed, recomputed, relative_tolerance=0.0, dtype=np.float32):
        """Exact by default. A tolerance is relative to max(1, |committed|): compiled numerical libraries (pyworld,
        pycwt's FFT) differ from one build to another in the last few ulps."""
        want = np.asarray(committed, dtype=dtype)
        got = np.asarray(recomputed, dtype=dtype)
        if want.shape != got.shape:
            self.failures.append(f"{label}: {want.shape} committed, {got.shape} recomputed")
            return
        if not want.size:
            return
        # NaN fails every comparison, so a NaN would pass the tolerance check below and could hide another wrong
        # value. Non-finite values must sit at the same positions with the same values; the rest is compared.
        finite = np.isfinite(want)
        if not np.array_equal(finite, np.isfinite(got)) or not np.array_equal(want[~finite], got[~finite], equal_nan=True):
            self.failures.append(f"{label}: non-finite values differ ({int((~finite).sum())} committed, "
                                 f"{int((~np.isfinite(got)).sum())} recomputed)")
            return
        if not finite.any():
            return
        want, got = want[finite], got[finite]
        excess = np.abs(want - got) - relative_tolerance * np.maximum(1.0, np.abs(want))
        if float(excess.max()) > 0.0:
            self.failures.append(f"{label}: max |difference| {float(np.abs(want - got).max()):.3g}"
                                 + (f" (tolerance {relative_tolerance:g} relative)" if relative_tolerance else ""))

    def exact(self, label, committed, recomputed):
        if committed != recomputed:
            self.failures.append(f"{label}: differs")

    def report(self, exact=True):
        if self.failures:
            print(f"{self.name}: MISMATCH")
            for failure in self.failures:
                print("  " + failure)
            sys.exit(1)
        print(f"{self.name}: matches the reference implementation" + (" exactly" if exact else " within tolerance"))


def _compare_tree(comparison, label, committed, recomputed, relative_tolerance):
    numbers = (int, float)
    if isinstance(committed, dict) and isinstance(recomputed, dict):
        if set(committed) != set(recomputed):
            comparison.failures.append(f"{label}: keys {sorted(committed)} committed, {sorted(recomputed)} recomputed")
            return
        for key in committed:
            _compare_tree(comparison, f"{label}.{key}" if label else key, committed[key], recomputed[key], relative_tolerance)
    elif isinstance(committed, list) and isinstance(recomputed, list):
        flat_numbers = all(isinstance(v, numbers) and not isinstance(v, bool) for v in committed + recomputed)
        if flat_numbers:
            comparison.floats(label, committed, recomputed, relative_tolerance, dtype=np.float64)
        elif len(committed) != len(recomputed):
            comparison.failures.append(f"{label}: {len(committed)} items committed, {len(recomputed)} recomputed")
        else:
            for i, (want, got) in enumerate(zip(committed, recomputed)):
                _compare_tree(comparison, f"{label}[{i}]", want, got, relative_tolerance)
    elif all(isinstance(v, numbers) and not isinstance(v, bool) for v in (committed, recomputed)):
        comparison.floats(label, [committed], [recomputed], relative_tolerance, dtype=np.float64)
    else:
        comparison.exact(label, committed, recomputed)


def write_or_verify(path, data, write, relative_tolerance=0.0, versions=("generator", "torch")):
    """With write, writes the fixture at path. Otherwise compares data with the committed fixture (numbers within the
    tolerance, everything else exactly; the recorded package versions are not compared) and exits with code 1 on a
    mismatch, leaving the fixture unchanged."""
    if write:
        write_json(path, data)
        print(f"{os.path.basename(path)}: written")
        return
    with open(path, encoding="utf-8") as handle:
        committed = json.load(handle)
    comparison = Comparison(os.path.basename(path))
    _compare_tree(comparison, "", {k: v for k, v in committed.items() if k not in versions},
                  {k: v for k, v in data.items() if k not in versions}, relative_tolerance)
    comparison.report(exact=relative_tolerance == 0.0)
