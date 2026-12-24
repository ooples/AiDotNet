"""DeepFactor reference: the DF-RNN network of Wang et al. 2019 as in its released code, GluonTS 0.11
(gluonts/mx/model/deep_factor: _network.py, RNNModel.py; the training step of gluonts/mx/trainer/_base.py).

GluonTS runs on MXNet, which no longer installs on current Python versions, so the network is written out here in
PyTorch from those files:
- embedding of the series, loadings = Dense(no bias)(embedding), factors = Dense(LSTM(features));
- mean = <factors, loadings> per step (the released code takes its exponential, recorded separately);
- sigma = log(exp(Dense(LSTM(embedding + features))) + 1);
- loss = log(sigma) + log(2 pi) / 2 + ((y - mean) / sigma)^2 / 2, summed over the steps and averaged over the batch,
  because the trainer backpropagates the loss tensor and rescales the gradient by 1 / batch size;
- MXNet's Adam: weight decay added to the gradient, the sum clipped by value, then the moments. PyTorch's bias
  correction is used, as in AiDotNet; the two differ only in where epsilon is added.
MXNet's LSTM has two bias vectors per gate, whose sum is what counts; here, as in AiDotNet, there is one.

A small configuration (3 series, embedding 2, 2 factors, LSTM(4) and LSTM(3), 2 features, 2 windows of 6 steps, 3 of
them to forecast) runs in float64. Tensors are flattened in AiDotNet's layout and layer order.
Default: verify; --write: regenerate tests/AiDotNet.Tests/UnitTests/Finance/ReferenceData/deepfactor_reference.json.
"""
import math

import torch

from _fixture import fixture_path, parse_args, write_or_verify

FIXTURE = "tests/AiDotNet.Tests/UnitTests/Finance/ReferenceData/deepfactor_reference.json"
SERIES, EMBED, FACTORS, GLOBAL, LOCAL, FEATURES, BATCH, STEPS, HORIZON = 3, 2, 2, 4, 3, 2, 2, 6, 3
RATE, DECAY, CLIP, TRAIN_STEPS = 0.01, 0.1, 0.4, 4


def lstm_shapes(inputs, hidden):
    """Forget, input, candidate and output gate: input weights, recurrent weights, biases."""
    return [(hidden, inputs)] * 4 + [(hidden, hidden)] * 4 + [(hidden,)] * 4


SHAPES = ([(SERIES, EMBED), (EMBED, FACTORS)]
          + lstm_shapes(FEATURES, GLOBAL) + [(GLOBAL, FACTORS), (FACTORS,)]
          + lstm_shapes(EMBED + FEATURES, LOCAL) + [(LOCAL, 1), (1,)])


def lstm(x, p):
    h = c = torch.zeros(x.shape[0], p[0].shape[0], dtype=x.dtype)
    out = []
    for t in range(x.shape[1]):
        f, i, g, o = (x[:, t] @ p[k].T + h @ p[4 + k].T + p[8 + k] for k in range(4))
        c = torch.sigmoid(f) * c + torch.sigmoid(i) * torch.tanh(g)
        h = torch.sigmoid(o) * torch.tanh(c)
        out.append(h)
    return torch.stack(out, 1)


def network(p, features, series, exponential=False):
    embedding = p[0][series]
    loadings = embedding @ p[1]
    factors = lstm(features, p[2:14]) @ p[14] + p[15]
    mean = torch.einsum("btk,bk->bt", factors, loadings)
    local = torch.cat([embedding[:, None].expand(-1, features.shape[1], -1), features], 2)
    sigma = torch.log(torch.exp(lstm(local, p[16:28]) @ p[28] + p[29]) + 1.0)[..., 0]
    return torch.exp(mean) if exponential else mean, sigma


def negative_log_likelihood(mean, sigma, y):
    return torch.log(sigma) + 0.5 * math.log(2 * math.pi) + 0.5 * ((y - mean) / sigma) ** 2


def flatten(tensors):
    return torch.cat([t.detach().reshape(-1) for t in tensors]).tolist()


def compute():
    g = torch.Generator().manual_seed(20190513)
    p = [torch.nn.Parameter(torch.randn(s, generator=g, dtype=torch.float64) * 0.5) for s in SHAPES]
    features = torch.randn(BATCH, STEPS, FEATURES, generator=g, dtype=torch.float64)
    series = torch.tensor([2, 0])
    target = torch.randn(BATCH, STEPS, generator=g, dtype=torch.float64) + 1.0
    window = torch.cat([features, series[:, None, None].expand(-1, STEPS, 1).double()], 2)
    initial = flatten(p)
    mean, sigma = network(p, features, series)
    exponential_mean, _ = network(p, features, series, exponential=True)

    def loss(steps):
        m, s = network(p, features, series)
        return negative_log_likelihood(m, s, target)[:, -steps:].sum(1).mean()

    horizon_loss = loss(HORIZON).item()
    optimizer = torch.optim.Adam(p, lr=RATE)
    losses, clipped = [], 0
    for _ in range(TRAIN_STEPS):
        optimizer.zero_grad()
        value = loss(STEPS)
        value.backward()
        losses.append(value.item())
        for q in p:
            q.grad.add_(q.detach(), alpha=DECAY)
            clipped += int((q.grad.abs() > CLIP).sum())
            q.grad.clamp_(-CLIP, CLIP)
        optimizer.step()
    assert clipped > 0, "the clip must act for the fixture to test it"
    return {
        "generator": "tools/reference-data/deepfactor_reference.py",
        "torch": torch.__version__,
        "config": dict(series=SERIES, embedding=EMBED, factors=FACTORS, factor_hidden=GLOBAL, local_hidden=LOCAL,
                       features=FEATURES, batch=BATCH, steps=STEPS, horizon=HORIZON, learning_rate=RATE,
                       weight_decay=DECAY, clip_value=CLIP),
        "parameters": initial,
        "window": window.reshape(-1).tolist(),
        "target": target.reshape(-1).tolist(),
        "mean": flatten([mean]),
        "exponential_mean": flatten([exponential_mean]),
        "sigma": flatten([sigma]),
        "horizon_loss": horizon_loss,
        "losses": losses,
        "trained_parameters": flatten(p),
    }


if __name__ == "__main__":
    write_or_verify(fixture_path(FIXTURE), compute(), parse_args(__doc__).write, relative_tolerance=1e-12)
