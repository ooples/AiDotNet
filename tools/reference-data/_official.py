"""Shared parts of the generators that run a decoder-only forecaster's released code in float64.

The weights are small and random. They go into a safetensors file under the released tensor names, in float64, which the C#
tests read with the loader of the published checkpoints; the JSON fixture holds the inputs and the outputs.
"""
import argparse
import contextlib
import importlib
import os
import sys
import types

import numpy as np
import torch

from _attention import attention
from _fixture import fixture_path, load, write_json

FOLDER = "tests/AiDotNet.Tests/UnitTests/Finance/ReferenceData/"


@contextlib.contextmanager
def double_precision():
    """Runs code that pins float32 in float64, and replaces PyTorch's float64 attention kernel (see _attention.py)."""
    names = [(torch, "float32", torch.float64), (torch, "float", torch.float64), (torch.Tensor, "float", torch.Tensor.double),
             (torch.nn.functional, "scaled_dot_product_attention", attention)]
    before = [getattr(owner, name) for owner, name, _ in names]
    default = torch.get_default_dtype()
    for owner, name, value in names:
        setattr(owner, name, value)
    torch.set_default_dtype(torch.float64)
    try:
        yield
    finally:
        torch.set_default_dtype(default)
        for (owner, name, _), value in zip(names, before):
            setattr(owner, name, value)


def package(name, directory, *modules):
    """Imports modules that use relative imports from a directory of downloaded files."""
    root = types.ModuleType(name)
    root.__path__ = [os.path.abspath(directory)]
    sys.modules[name] = root
    return [importlib.import_module(f"{name}.{module}") for module in modules]


def values(tensor):
    return [float(v) for v in tensor.detach().reshape(-1).tolist()]


def randomize(model, deviation=0.3):
    """Weights large enough for every path to matter; the scales of normalizations stay near one."""
    with torch.no_grad():
        for name, p in model.named_parameters():
            scale = p.dim() == 1 and not name.endswith("bias") and any(part in name for part in ("norm", "ln", "rms"))
            p.copy_((1.0 if scale else 0.0) + deviation * torch.randn(p.shape))


def step(model, loss, rate):
    """The loss before and after one step of plain gradient descent."""
    model.zero_grad()
    before = loss()
    before.backward()
    with torch.no_grad():
        for p in model.parameters():
            if p.grad is not None:
                p -= rate * p.grad
        after = loss()
    return float(before.detach()), float(after)


def snapshot(state):
    return {name: tensor.detach().clone().contiguous() for name, tensor in state.items()}


def leaves(value):
    if isinstance(value, dict):
        return [leaf for key in sorted(value) for leaf in leaves(value[key])]
    if isinstance(value, (list, tuple)):
        return [leaf for item in value for leaf in leaves(item)]
    return [value]


def run(description, name, compute, *arguments):
    """Verifies, or with --write regenerates, ReferenceData/{name}_reference.json and its checkpoints.

    compute gets the parsed arguments and returns (fixture, {checkpoint suffix: tensors})."""
    from safetensors.torch import load_file, save_file
    parser = argparse.ArgumentParser(description=description)
    for argument, text in arguments:
        parser.add_argument(argument, required=True, help=text)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    torch.manual_seed(7)
    with double_precision():
        data, checkpoints = compute(args)
    numbers = np.array(leaves(data), dtype=np.float64)
    if not np.isfinite(numbers).all():
        raise SystemExit("a reference value is not finite")
    path = f"{FOLDER}{name}_reference.json"
    files = {suffix: fixture_path(f"{FOLDER}{name}{suffix}_reference.safetensors") for suffix in checkpoints}
    if args.write:
        os.makedirs(fixture_path(FOLDER), exist_ok=True)
        for suffix, tensors in checkpoints.items():
            save_file(tensors, files[suffix])
        write_json(fixture_path(path), data)
        print("wrote", path, len(numbers), "values")
        return
    committed = load(path)
    if sorted(committed) != sorted(data):
        raise SystemExit(f"the fixture's entries differ: {sorted(set(committed) ^ set(data))}")
    np.testing.assert_allclose(numbers, np.array(leaves(committed), dtype=np.float64), rtol=1e-9, atol=1e-12)
    for suffix, tensors in checkpoints.items():
        stored = load_file(files[suffix])
        assert sorted(stored) == sorted(tensors), sorted(set(stored) ^ set(tensors))
        for key, tensor in tensors.items():
            np.testing.assert_array_equal(stored[key].numpy(), tensor.numpy(), err_msg=key)
    print(name, "fixture matches")
