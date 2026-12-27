"""TCN reference: the network and training step of the authors' code (github.com/locuslab/TCN, MIT licence: TCN/tcn.py,
adding_problem/model.py and add_test.py) for Bai et al. 2018.

Each block has two weight-normalized causal convolutions with dilation 2^i, each followed by ReLU, and a residual that a 1x1
convolution widens in the first block; a linear layer reads the last step. Mean squared error, Adam, and the gradient norm of
all weights cut to 1 (the paper: a maximum from [0.3, 1]; add_test.py --clip).
With TCN_REPO set to a clone of the authors' repository, the network is also compared with their TemporalConvNet, including
the weights it really starts from.

Parameters are flattened in AiDotNet's layout and layer order: per block, direction [out, in, kernel], length [out] and bias of
both convolutions, then the 1x1 convolution; the linear layer last, its weight as [in, out].
Default: verify; --write: regenerate the fixture.
"""
import importlib.util
import os

import torch
import torch.nn.functional as F

from _fixture import fixture_path, parse_args, write_or_verify

FIXTURE = "tests/AiDotNet.Tests/UnitTests/Finance/ReferenceData/tcn_reference.json"
FEATURES, CHANNELS, KERNEL, LEVELS, BATCH, STEPS, HORIZON = 2, 4, 3, 3, 2, 10, 3
RATE, CLIP, TRAIN_STEPS = 0.01, 1.0, 4


def shapes():
    out = []
    for level in range(LEVELS):
        inputs = CHANNELS if level else FEATURES
        out += [(CHANNELS, inputs, KERNEL), (CHANNELS,), (CHANNELS,), (CHANNELS, CHANNELS, KERNEL), (CHANNELS,), (CHANNELS,)]
        if level == 0:
            out += [(CHANNELS, FEATURES, 1), (CHANNELS,)]
    return out + [(CHANNELS, HORIZON), (HORIZON,)]


def network(p, window):
    p = iter(p)
    x = window.transpose(1, 2)
    for level in range(LEVELS):
        dilation, out = 2 ** level, x
        for _ in range(2):
            v, g, b = next(p), next(p), next(p)
            kernel = v * (g / v.flatten(1).norm(dim=1))[:, None, None]
            out = torch.relu(F.conv1d(F.pad(out, ((KERNEL - 1) * dilation, 0)), kernel, b, dilation=dilation))
        x = torch.relu(out + (F.conv1d(x, next(p), next(p)) if level == 0 else x))
    return x[:, :, -1] @ next(p) + next(p)


def check_authors_network(p, window):
    path = os.path.join(os.environ["TCN_REPO"], "TCN", "tcn.py")
    spec = importlib.util.spec_from_file_location("authors_tcn", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.TemporalConvNet(FEATURES, [CHANNELS] * LEVELS, KERNEL, dropout=0.0).double()
    values = iter(p)
    with torch.no_grad():
        model(window.transpose(1, 2))
        start = model.network[1].conv1
        assert start.weight.std() > 0.1, "init_weights' standard deviation of 0.01 does not survive weight_norm"
        for block in model.network:
            for conv in (block.conv1, block.conv2):
                conv.weight_v.copy_(next(values))
                conv.weight_g.copy_(next(values)[:, None, None])
                conv.bias.copy_(next(values))
            if block.downsample is not None:
                block.downsample.weight.copy_(next(values))
                block.downsample.bias.copy_(next(values))
        theirs = model(window.transpose(1, 2))[:, :, -1] @ next(values) + next(values)
        difference = (theirs - network(p, window)).abs().max().item()
    assert difference < 1e-12, difference
    print("the authors' TemporalConvNet gives the same forecast, largest difference", difference)


def flatten(tensors):
    return torch.cat([t.detach().reshape(-1) for t in tensors]).tolist()


def compute():
    g = torch.Generator().manual_seed(20180304)
    p = [torch.nn.Parameter(torch.randn(s, generator=g, dtype=torch.float64)) for s in shapes()]
    window = torch.randn(BATCH, STEPS, FEATURES, generator=g, dtype=torch.float64)
    target = torch.randn(BATCH, HORIZON, generator=g, dtype=torch.float64) * 3
    initial, forecast = flatten(p), network(p, window)
    if os.environ.get("TCN_REPO"):
        check_authors_network(p, window)

    optimizer = torch.optim.Adam(p, lr=RATE)
    losses, gradients, norms = [], None, []
    for _ in range(TRAIN_STEPS):
        optimizer.zero_grad()
        value = F.mse_loss(network(p, window), target)
        value.backward()
        losses.append(value.item())
        gradients = gradients or flatten([q.grad for q in p])
        norms.append(float(torch.nn.utils.clip_grad_norm_(p, CLIP)))
        optimizer.step()
    assert max(norms) > CLIP, "the clip must act for the fixture to test it"
    assert sum(v != 0 for v in gradients) > len(gradients) / 2, "most weights must learn"
    return {
        "generator": "tools/reference-data/tcn_reference.py",
        "torch": torch.__version__,
        "config": dict(features=FEATURES, channels=CHANNELS, kernel=KERNEL, levels=LEVELS, batch=BATCH, steps=STEPS,
                       horizon=HORIZON, learning_rate=RATE),
        "parameters": initial,
        "window": window.reshape(-1).tolist(),
        "target": target.reshape(-1).tolist(),
        "output": flatten([forecast]),
        "losses": losses,
        "gradients": gradients,
        "trained_parameters": flatten(p),
    }


if __name__ == "__main__":
    write_or_verify(fixture_path(FIXTURE), compute(), parse_args(__doc__).write, relative_tolerance=1e-12)
