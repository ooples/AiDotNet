"""Shared helpers for the segmentation reference generators of #3064 stages 5 and 6 (pidnet_vmamba_reference.py,
open_vocab_reference.py, seem_reference.py, ovsam_reference.py).

The C# side is tests/AiDotNet.Tests/ComputerVision/SegmentationReferenceData.cs, which regenerates the same weights
and inputs from the same formulas, so a fixture only stores the outputs.
"""
import atexit
import importlib.util
import json
import math
import os
import shutil
import sys
import tempfile
import urllib.request

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _fixture  # noqa: E402  (beside this script)

REPO = _fixture.REPO
RELATIVE_TOLERANCE = 1e-9  # float64 recomputation; other builds of the libraries differ in the last few ulps


def name_hash(name):
    return sum((i + 1) * ord(ch) for i, ch in enumerate(name)) % 9973


def uniform(name, count):
    """A 32-bit integer hash of (name, flat index) mapped to [-1, 1): exact in any language."""
    mask = np.uint64(0xFFFFFFFF)
    x = (np.arange(count, dtype=np.uint64) * np.uint64(0x9E3779B1) + np.uint64(name_hash(name)) * np.uint64(0x85EBCA77)) & mask
    x ^= x >> np.uint64(16)
    x = (x * np.uint64(0x85EBCA6B)) & mask
    x ^= x >> np.uint64(13)
    x = (x * np.uint64(0xC2B2AE35)) & mask
    x ^= x >> np.uint64(16)
    return torch.from_numpy(x.astype(np.float64) / 2147483648.0 - 1.0)


def value(name, shape, gain=1.0):
    """The tests' formula: norm scales and running variances near 1, biases and running means small, every other
    tensor uniform with variance gain^2 / fan_in (fan_in = the product of all but the first dimension)."""
    u = uniform(name, math.prod(shape))
    if name.endswith("norm.weight") or name.endswith("running_var") or name.endswith(".gamma"):
        v = 1.0 + 0.2 * u
    elif name.endswith(".bias") or name.endswith("running_mean"):
        v = 0.1 * u
    else:
        fan_in = math.prod(shape[1:]) if len(shape) > 1 else 1
        v = gain * math.sqrt(3.0 / fan_in) * u
    return v.reshape(shape)


def fill(model, gain=1.0, skip=()):
    """Fills every floating-point parameter and buffer of the model from value(), by its state-dict name. A shifted
    window's attn_mask buffer keeps its values: they follow from the grid (0 or -100), no checkpoint learns them."""
    with torch.no_grad():
        for key, tensor in list(model.named_parameters()) + list(model.named_buffers()):
            if tensor.dtype.is_floating_point and not key.endswith("attn_mask") and not any(key.startswith(s) for s in skip):
                tensor.copy_(value(key, list(tensor.shape), gain))


def sample_input(shape):
    """0.5 + 0.5 sin(0.1 i + 0.3) over the flat index."""
    i = torch.arange(math.prod(shape), dtype=torch.float64)
    return (0.5 + 0.5 * torch.sin(0.1 * i + 0.3)).reshape(shape)


def record(output, stride):
    """The shape, sum, absolute sum and every stride-th value of a tensor."""
    flat = output.detach().reshape(-1).to(torch.float64)
    return {"shape": list(output.shape), "sum": float(flat.sum()), "abs_sum": float(flat.abs().sum()),
            "samples": [float(v) for v in flat[::stride]]}


_CACHE_ROOT = None


def _cache_root():
    """This process's owner-only download directory (mkdtemp creates it with mode 0700), removed at exit. Another
    account cannot pre-create or replace the sources it holds, which import_file executes."""
    global _CACHE_ROOT
    if _CACHE_ROOT is None:
        _CACHE_ROOT = tempfile.mkdtemp(prefix="aidotnet-reference-")
        atexit.register(shutil.rmtree, _CACHE_ROOT, True)
    return _CACHE_ROOT


def fetch(repository, commit, path, cache_name):
    """Downloads one upstream file at a pinned commit into this process's private cache and returns its local path."""
    cache = os.path.join(_cache_root(), f"{cache_name}-{commit[:12]}")
    target = os.path.join(cache, *path.split("/"))
    if not os.path.exists(target):
        os.makedirs(os.path.dirname(target), exist_ok=True)
        # Download beside the target and publish it only once complete, so a failed download is retried, never imported.
        handle, partial = tempfile.mkstemp(dir=os.path.dirname(target), suffix=".part")
        os.close(handle)
        try:
            urllib.request.urlretrieve(f"https://raw.githubusercontent.com/{repository}/{commit}/{path}", partial)
            os.replace(partial, target)
        except BaseException:
            if os.path.exists(partial):
                os.remove(partial)
            raise
    return target


def import_file(module_name, path):
    """Imports a downloaded source file as a module under the given name."""
    spec = importlib.util.spec_from_file_location(module_name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _compare(comparison, label, committed, recomputed):
    if isinstance(committed, dict) and isinstance(recomputed, dict):
        keys = [k for k in committed if k not in ("torch", "generator")]
        comparison.exact(f"{label} keys", sorted(keys), sorted(k for k in recomputed if k not in ("torch", "generator")))
        for key in keys:
            if key in recomputed:
                _compare(comparison, f"{label}.{key}", committed[key], recomputed[key])
    elif isinstance(committed, list) and committed and all(isinstance(v, (list, dict)) for v in committed):
        if not isinstance(recomputed, list) or len(recomputed) != len(committed):
            comparison.exact(label, committed, recomputed)
            return
        for i, (a, b) in enumerate(zip(committed, recomputed)):
            _compare(comparison, f"{label}[{i}]", a, b)
    elif isinstance(committed, (int, float, list)) and not isinstance(committed, bool) and isinstance(recomputed, (int, float, list)):
        comparison.floats(label, committed, recomputed, RELATIVE_TOLERANCE, np.float64)
    else:
        comparison.exact(label, committed, recomputed)


def finish(args, relative, data):
    """--write rewrites the fixture; by default the recomputed values are compared with it, which is left unchanged."""
    data["torch"] = torch.__version__
    if args.write:
        _fixture.write_json(_fixture.fixture_path(relative), data)
        return
    comparison = _fixture.Comparison(os.path.basename(relative))
    _compare(comparison, "fixture", _fixture.load(relative), json.loads(json.dumps(data)))
    comparison.report(exact=False)
