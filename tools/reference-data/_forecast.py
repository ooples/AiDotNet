"""Shared by the generators of the forecasting networks (iTransformer, PatchTST, Crossformer, TimesNet, ...): runs an
official PyTorch model in float64 on two batches and records what an implementation has to reproduce.

The fixture holds the configuration, every tensor of the state dict, and for each batch the input, the target, the
forecast in evaluation and in training mode, the mean squared error and its gradients (both in training mode); then the
state and the evaluation forecast of the first batch after STEPS steps of Adam that alternate between the batches."""
import argparse
import importlib.util
import os
import sys
import types

import torch

from _fixture import fixture_path, write_or_verify

STEPS = 4
FOLDER = "tests/AiDotNet.Tests/UnitTests/Finance/ReferenceData/"


def arguments(description, *checkouts):
    parser = argparse.ArgumentParser(description=description, formatter_class=argparse.RawDescriptionHelpFormatter)
    for name in checkouts:
        parser.add_argument("--" + name, required=True, help="checkout of the official repository")
    parser.add_argument("--write", action="store_true", help="rewrite the fixture (default: verify only)")
    return parser.parse_args()


def reference_path(root):
    """Puts the checkout first on the path. Packages the network imports but never calls are stubbed when absent."""
    sys.path.insert(0, os.path.abspath(root))
    for name, attributes in (("reformer_pytorch", ("LSHSelfAttention",)), ("matplotlib", ()), ("matplotlib.pyplot", ("switch_backend",)),
                             ("pandas", ()), ("sktime", ())):
        if name.split(".")[0] in sys.modules or importlib.util.find_spec(name.split(".")[0]) is None:
            if name not in sys.modules:
                stub = types.ModuleType(name)
                for attribute in attributes:
                    setattr(stub, attribute, lambda *args, **kwargs: None)
                sys.modules[name] = stub


def values(tensor):
    return [float(v) for v in tensor.detach().double().reshape(-1).tolist()]


def rounded(tensor):
    """Twelve significant digits, for values only compared with; the inputs of the comparison stay exact."""
    return [float(f"{v:.12g}") for v in values(tensor)]


def series(batch, steps, features, phase):
    """Smooth, distinct channels with their own level and scale."""
    t = torch.arange(steps, dtype=torch.float64).reshape(1, steps, 1)
    b = torch.arange(batch, dtype=torch.float64).reshape(batch, 1, 1)
    c = torch.arange(features, dtype=torch.float64).reshape(1, 1, features)
    return (1 + 0.5 * c) * torch.sin(0.7 * t + 1.3 * b + 0.9 * c + phase) + 0.3 * torch.cos(2.1 * t * (1 + b) + phase) + 0.4 * c - 0.2 * b


def record(model, forward, input_shape, target_shape, learning_rate, skip=(), prepare=None):
    """Runs the model; forward(model, input) returns the forecast [batch, horizon, features]. Tensors whose name contains
    an entry of skip never reach the forecast and are left out."""
    model = model.double()
    fixed = {name for name, p in model.named_parameters() if not p.requires_grad}
    kept = lambda name: name not in fixed and not any(part in name for part in skip)
    generator = torch.Generator().manual_seed(11)
    with torch.no_grad():
        for name, p in model.named_parameters():
            # Every weight its own value, also those the reference starts at 0 or 1; a fixed scale stays as it is.
            if not p.requires_grad:
                continue
            p.add_(0.05 * torch.randn(p.shape, generator=generator, dtype=torch.float64))
    if prepare is not None:
        prepare(model)
    names = {name for name, _ in model.named_parameters()}
    state = {n: t.detach().clone() for n, t in model.state_dict().items() if kept(n) and t.is_floating_point()}
    batches = []
    for index in range(2):
        x = series(input_shape[0], input_shape[1], input_shape[2], 0.4 + index)
        y = series(target_shape[0], target_shape[1], target_shape[2], 1.1 + 2 * index)
        batches.append((x, y))
    out = []
    for x, y in batches:
        model.load_state_dict(state, strict=False)
        model.eval()
        with torch.no_grad():
            forecast = forward(model, x)
        model.train()
        model.zero_grad(set_to_none=True)
        trained = forward(model, x)
        assert trained.shape == y.shape, (trained.shape, y.shape)
        loss = torch.nn.functional.mse_loss(trained, y)
        loss.backward()
        out.append({
            "input": values(x), "target": values(y), "forecast": values(forecast), "loss": float(loss),
            "gradients": {n: rounded(p.grad) if p.grad is not None else [0.0] * p.numel()
                          for n, p in model.named_parameters() if kept(n)}})
    model.load_state_dict(state, strict=False)
    model.train()
    optimizer = torch.optim.Adam(model.parameters(), lr=learning_rate)
    losses = []
    for step in range(STEPS):
        x, y = batches[step % 2]
        optimizer.zero_grad()
        loss = torch.nn.functional.mse_loss(forward(model, x), y)
        loss.backward()
        optimizer.step()
        losses.append(float(loss))
    trained_state = {n: rounded(t) for n, t in model.state_dict().items() if n in state}
    model.eval()
    with torch.no_grad():
        trained_forecast = forward(model, batches[0][0])
    return {
        "input_shape": list(input_shape), "target_shape": list(target_shape), "learning_rate": learning_rate,
        "parameters": [n for n, _ in model.named_parameters() if kept(n)],
        "buffers": [n for n in state if n not in names],
        "state": {n: {"shape": list(t.shape), "values": values(t)} for n, t in state.items()},
        "batches": out, "losses": losses, "trained_state": trained_state, "trained_forecast": values(trained_forecast)}


def save(name, data, script, write):
    data["generator"] = "tools/reference-data/" + os.path.basename(script)
    data["torch"] = torch.__version__
    path = fixture_path(FOLDER + name)
    write_or_verify(path, data, write, relative_tolerance=1e-9)
    print(f"{os.path.getsize(path) // 1024} KB, {sum(len(data['state'][n]['values']) for n in data['parameters'])} parameters")
