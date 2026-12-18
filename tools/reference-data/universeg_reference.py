"""UniverSeg reference (UniverSegReferenceTests): JJGO/UniverSeg, the official implementation of Butoi et al. 2023.

The script downloads universeg/model.py and universeg/nn/*.py at the commit pinned below and builds
universeg(version="v1"): UniverSeg(encoder_blocks=[64, 64, 64, 64]), the released 1.18M-parameter network. Every
state-dict tensor is filled from the formula below, which the C# test regenerates by name, and the model runs in
float64 on fixed inputs: a batch of two 32x32 queries with three support pairs, and one 48x48 query with two support
pairs (the C# model shares one support set across a batch, so the support is repeated per query).

The training loss is checked against the paper's soft Dice loss (Appendix B, Eq. 4) written out below on the
sigmoid of the logits; the repository has no training code.

Run with torch, numpy, einops and pydantic installed: python tools/reference-data/universeg_reference.py
"""
import importlib.util
import json
import math
import os
import sys
import tempfile
import types
import urllib.request

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Upstream sources are downloaded into a directory private to this run (mkdtemp: owner-only, unpredictable name), so
# no file another user pre-created in the shared temporary directory, and no partial download of an earlier run, is
# ever imported.
DOWNLOADS = tempfile.mkdtemp(prefix="aidotnet-universeg-")
import _fixture  # noqa: E402  (beside this script)

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(REPO, "tests", "AiDotNet.Tests", "ComputerVision", "ReferenceData", "universeg_reference.json")
COMMIT = "833a0c34c65e38d675e21bd48ddec6797cc03259"
BASE = f"https://raw.githubusercontent.com/JJGO/UniverSeg/{COMMIT}/"
SAMPLE_STRIDE = 7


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


def value(name, shape):
    """Biases small, weights uniform with variance 2 / fan_in (He scale, which keeps the LeakyReLU stack's
    activations at unit scale)."""
    u = uniform(name, math.prod(shape))
    if name.endswith(".bias"):
        v = 0.1 * u
    else:
        v = math.sqrt(6.0 / math.prod(shape[1:])) * u
    return v.reshape(shape)


def pattern(shape, a, b):
    i = torch.arange(math.prod(shape), dtype=torch.float64)
    return (0.5 + 0.5 * torch.sin(a * i + b)).reshape(shape)


def fetch(path):
    cache = DOWNLOADS
    local = os.path.join(cache, *path.split("/"))
    os.makedirs(os.path.dirname(local), exist_ok=True)
    if not os.path.exists(local):
        urllib.request.urlretrieve(BASE + path, local)
    return local


def load_universeg():
    for path in ("universeg/__init__.py", "universeg/model.py", "universeg/validation.py", "universeg/nn/__init__.py",
                 "universeg/nn/cross_conv.py", "universeg/nn/init.py", "universeg/nn/vmap.py"):
        local = fetch(path)
    root = os.path.dirname(os.path.dirname(local))
    sys.path.insert(0, os.path.dirname(root))
    from universeg import universeg
    return universeg


def record(output):
    flat = output.reshape(-1)
    return {"shape": list(output.shape), "sum": float(flat.sum()), "abs_sum": float(flat.abs().sum()),
            "samples": [float(v) for v in flat[::SAMPLE_STRIDE]]}


def soft_dice_loss(logits, labels):
    """Butoi et al. 2023, Eq. 4: 1 - 2 sum(y * yhat) / (sum(y^2) + sum(yhat^2)) per sample and channel, yhat the
    sigmoid of the logits; averaged over samples and channels."""
    p = torch.sigmoid(logits)
    dims = tuple(range(2, logits.dim()))
    dice = 2 * (p * labels).sum(dims) / ((labels * labels).sum(dims) + (p * p).sum(dims))
    return float((1 - dice).mean())


def main():
    torch.set_default_dtype(torch.float64)
    universeg = load_universeg()
    data = {"generator": "tools/reference-data/universeg_reference.py", "commit": COMMIT, "sample_stride": SAMPLE_STRIDE,
            "cases": {}}
    for name, batch, support, size in (("Batch2Support3Size32", 2, 3, 32), ("Batch1Support2Size48", 1, 2, 48)):
        model = universeg(version="v1").double().eval()
        with torch.no_grad():
            for key, tensor in model.state_dict().items():
                tensor.copy_(value(key, list(tensor.shape)))
            query = pattern([batch, 1, size, size], 0.1, 0.3)
            images = pattern([support, 1, size, size], 0.07, 1.1)
            labels = (pattern([support, 1, size, size], 0.013, 0.5) > 0.6).double()
            output = model(query, images.unsqueeze(0).repeat(batch, 1, 1, 1, 1), labels.unsqueeze(0).repeat(batch, 1, 1, 1, 1))
        data["cases"][name] = {"batch": batch, "support": support, "size": size,
                               "parameter_count": sum(p.numel() for p in model.parameters()), "output": record(output)}
        print(name, list(output.shape), float(output.abs().sum()))
    losses = {}
    for name, shape in (("Batch2", [2, 1, 4, 5]), ("Batch1Channels2", [1, 2, 6, 6])):
        logits = (2.0 * torch.sin(0.37 * torch.arange(math.prod(shape), dtype=torch.float64) + 0.1)).reshape(shape)
        labels = (pattern(shape, 0.29, 0.7) > 0.5).double()
        losses[name] = {"shape": shape, "loss": soft_dice_loss(logits, labels)}
        print(name, losses[name]["loss"])
    data["loss"] = losses
    _fixture.write_json(OUT, data)


if __name__ == "__main__":
    main()
