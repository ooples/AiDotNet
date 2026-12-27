"""LSTNet reference: the network, loss and training step of the authors' code (github.com/laiguokun/LSTNet, MIT licence:
models/LSTNet.py, Optim.py and main.py), restated in current PyTorch.

- Conv2d(1, hidC, (k, m)) over the [P, m] window, ReLU; GRU over the P - k + 1 steps; the skip GRU over the last pt * p steps,
  pt = int((P - k) / p), one sequence per phase; linear([h_R, h_S of phase 0, 1, ...]); plus one linear map of each series'
  last hw values, shared by the series.
- loss: L1Loss(size_average=False), the sum over the batch; the gradient norm of all weights is cut to clip = 10; Adam.

Two deliberate differences, both AiDotNet's: a forecast has HORIZON steps where the authors predict one, and a GRU gate has
one bias where torch.nn.GRU adds two (the candidate's second bias, inside the reset product, is zero here).
With LSTNET_REPO set to a clone of the authors' repository, the one-step network is also compared with their Model class.

Tensors are flattened in AiDotNet's layout and layer order (dense weights [in, out], convolutions [out, in, kernel], the GRU's
gates in the order update, reset, candidate). Default: verify; --write: regenerate the fixture.
"""
import importlib.util
import os
import types

import torch
import torch.nn.functional as F

from _fixture import fixture_path, parse_args, write_or_verify

FIXTURE = "tests/AiDotNet.Tests/UnitTests/Finance/ReferenceData/lstnet_reference.json"
SERIES, FILTERS, KERNEL, HIDDEN, SKIP_HIDDEN, SKIP, HIGHWAY, BATCH, STEPS, HORIZON = 2, 3, 3, 4, 2, 3, 4, 2, 13, 2
RATE, CLIP, TRAIN_STEPS = 0.01, 10.0, 4


def gru_shapes(inputs, hidden):
    return [(hidden, inputs)] * 3 + [(hidden, hidden)] * 3 + [(hidden,)] * 3


def shapes(horizon):
    joined = HIDDEN + SKIP * SKIP_HIDDEN
    return ([(FILTERS, SERIES, KERNEL), (FILTERS,)] + gru_shapes(FILTERS, HIDDEN) + gru_shapes(FILTERS, SKIP_HIDDEN)
            + [(HIGHWAY, horizon), (horizon,), (joined, horizon * SERIES), (horizon * SERIES,)])


def gru(p, sequence):
    wz, wr, wh, uz, ur, uh, bz, br, bh = p
    h = sequence.new_zeros(sequence.shape[0], wz.shape[0])
    for x in sequence.unbind(1):
        z = torch.sigmoid(x @ wz.T + h @ uz.T + bz)
        r = torch.sigmoid(x @ wr.T + h @ ur.T + br)
        n = torch.tanh(x @ wh.T + bh + r * (h @ uh.T))
        h = (1 - z) * n + z * h
    return h


def network(p, x, horizon):
    batch, steps, _ = x.shape
    c = torch.relu(F.conv1d(x.transpose(1, 2), p[0], p[1]))
    r = gru(p[2:11], c.transpose(1, 2))
    pt = int((steps - KERNEL) / SKIP)
    s = c[:, :, -pt * SKIP:].reshape(batch, FILTERS, pt, SKIP).permute(0, 3, 2, 1).reshape(batch * SKIP, pt, FILTERS)
    r = torch.cat([r, gru(p[11:20], s).reshape(batch, -1)], 1)
    highway = x[:, -HIGHWAY:].transpose(1, 2) @ p[20] + p[21]
    return (r @ p[22] + p[23]).reshape(batch, horizon, SERIES) + highway.transpose(1, 2)


def check_authors_model(g):
    path = os.path.join(os.environ["LSTNET_REPO"], "models", "LSTNet.py")
    spec = importlib.util.spec_from_file_location("authors_lstnet", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    model = module.Model(types.SimpleNamespace(
        cuda=False, window=STEPS, hidRNN=HIDDEN, hidCNN=FILTERS, hidSkip=SKIP_HIDDEN, CNN_kernel=KERNEL, skip=SKIP,
        highway_window=HIGHWAY, dropout=0.0, output_fun=None), types.SimpleNamespace(m=SERIES)).double()
    model.pt = int(model.pt)  # Python 2 divided integers here.
    p = [torch.randn(s, generator=g, dtype=torch.float64) * 0.5 for s in shapes(1)]
    with torch.no_grad():
        model.conv1.weight.copy_(p[0].transpose(1, 2).unsqueeze(1))
        model.conv1.bias.copy_(p[1])
        for layer, (wz, wr, wh, uz, ur, uh, bz, br, bh) in ((model.GRU1, p[2:11]), (model.GRUskip, p[11:20])):
            layer.weight_ih_l0.copy_(torch.cat([wr, wz, wh]))
            layer.weight_hh_l0.copy_(torch.cat([ur, uz, uh]))
            layer.bias_ih_l0.copy_(torch.cat([br, bz, bh]))
            layer.bias_hh_l0.zero_()
        model.highway.weight.copy_(p[20].T)
        model.highway.bias.copy_(p[21])
        model.linear1.weight.copy_(p[22].T)
        model.linear1.bias.copy_(p[23])
        x = torch.randn(BATCH, STEPS, SERIES, generator=g, dtype=torch.float64)
        difference = (model(x) - network(p, x, 1)[:, 0]).abs().max().item()
    assert difference < 1e-12, difference
    print("the authors' Model gives the same forecast, largest difference", difference)


def flatten(tensors):
    return torch.cat([t.detach().reshape(-1) for t in tensors]).tolist()


def compute():
    g = torch.Generator().manual_seed(20180415)
    p = [torch.nn.Parameter(torch.randn(s, generator=g, dtype=torch.float64) * 0.5) for s in shapes(HORIZON)]
    window = torch.randn(BATCH, STEPS, SERIES, generator=g, dtype=torch.float64) * 2
    target = torch.randn(BATCH, HORIZON, SERIES, generator=g, dtype=torch.float64) * 2
    initial, forecast = flatten(p), network(p, window, HORIZON)

    optimizer = torch.optim.Adam(p, lr=RATE)
    losses, gradients, norms = [], None, []
    for _ in range(TRAIN_STEPS):
        optimizer.zero_grad()
        value = (network(p, window, HORIZON) - target).abs().sum()
        value.backward()
        losses.append(value.item())
        gradients = gradients or flatten([q.grad for q in p])
        norms.append(torch.sqrt(sum((q.grad ** 2).sum() for q in p)).item())
        if norms[-1] > CLIP:
            for q in p:
                q.grad.mul_(CLIP / norms[-1])
        optimizer.step()
    assert max(norms) > CLIP, "the clip must act for the fixture to test it"
    if os.environ.get("LSTNET_REPO"):
        check_authors_model(g)
    return {
        "generator": "tools/reference-data/lstnet_reference.py",
        "torch": torch.__version__,
        "config": dict(features=SERIES, filters=FILTERS, kernel=KERNEL, hidden=HIDDEN, skip_hidden=SKIP_HIDDEN, skip=SKIP,
                       highway=HIGHWAY, batch=BATCH, steps=STEPS, horizon=HORIZON, learning_rate=RATE),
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
