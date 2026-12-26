"""MQCNN reference: the network, loss and training step of MQCNNEstimator in GluonTS 0.14.4, the last release line with it
(gluonts/mx: model/seq2seq/_mq_dnn_estimator.py and _forking_network.py, block/encoder.py HierarchicalCausalConv1DEncoder,
block/cnn.py CausalConv1D, block/decoder.py ForkingMLPDecoder, block/quantile_output.py IncrementalQuantileOutput and
QuantileLoss, trainer/_base.py).

GluonTS's MXNet models no longer install on current Python versions, so the network is written out here in PyTorch:
- encoder: Conv1D padded by dilation * (kernel - 1) on both sides, the end cut off, ReLU; with use_residual the target is
  appended to the channels. num_forking = 1 decodes the last step only;
- decoder: Dense(horizon * d), ReLU between layers and softplus after the last, reshaped to one code per step;
- quantiles: cumsum of [Dense(1), relu(Dense(Q - 1))] per step;
- loss: 2 * (q * max(y - f, 0) + (1 - q) * max(f - y, 0)) * crps_weights_pwl, averaged over the quantiles. The trainer
  backpropagates the [batch, horizon] loss tensor and rescales by 1 / batch: the sum over the horizon, the batch mean;
- MXNet's Adam: weight decay 1e-8 added to the gradient, the sum clipped to +-10 by value, then the moments. PyTorch's bias
  correction is used, as in AiDotNet; the two differ only in where epsilon is added.
The network is run without covariates that are known in the future; the second input feature is a past covariate, which the
encoder reads beside the target.

Tensors are flattened in AiDotNet's layout and layer order (dense weights [in, out], convolutions [out, in, kernel]).
Default: verify; --write: regenerate tests/AiDotNet.Tests/UnitTests/Finance/ReferenceData/mqcnn_reference.json.
"""
import torch
import torch.nn.functional as F

from _fixture import fixture_path, parse_args, write_or_verify

FIXTURE = "tests/AiDotNet.Tests/UnitTests/Finance/ReferenceData/mqcnn_reference.json"
FEATURES, CHANNELS, CODE, KERNEL, ENCODER, DECODER, BATCH, STEPS, HORIZON = 2, 4, 3, 2, 3, 2, 2, 12, 3
QUANTILES = [0.1, 0.5, 0.6, 0.9]
RATE, DECAY, CLIP, TRAIN_STEPS = 0.01, 1e-8, 10.0, 4


def kernel(i):
    """kernel_size_seq [7, 3, 3] and dilation_seq [1, 3, 9] are the estimator's defaults."""
    return 2 * KERNEL + 1 if i == 0 else KERNEL


def shapes():
    out, width = [], CHANNELS + 1
    for i in range(ENCODER):
        out += [(CHANNELS, FEATURES if i == 0 else CHANNELS, kernel(i)), (CHANNELS,)]
    for _ in range(DECODER):
        out += [(width, HORIZON * CODE), (HORIZON * CODE,)]
        width = HORIZON * CODE
    return out + [(CODE, 1), (1,), (CODE, len(QUANTILES) - 1), (len(QUANTILES) - 1,)]


def network(p, window):
    p = iter(p)
    state = window.transpose(1, 2)
    for i in range(ENCODER):
        padding = 3 ** i * (kernel(i) - 1)
        state = torch.relu(F.conv1d(state, next(p), next(p), padding=padding, dilation=3 ** i)[:, :, :-padding])
    code = torch.cat([state.transpose(1, 2), window[:, :, :1]], 2)[:, -1]
    for i in range(DECODER):
        code = code @ next(p) + next(p)
        code = F.softplus(code) if i == DECODER - 1 else torch.relu(code)
    code = code.reshape(window.shape[0], HORIZON, CODE)
    lowest = code @ next(p) + next(p)
    return torch.cumsum(torch.cat([lowest, torch.relu(code @ next(p) + next(p))], 2), 2)


def quantile_loss(forecast, y):
    q, last = QUANTILES, len(QUANTILES) - 1
    weights = [0.5 * (q[1] - q[0])] + [0.5 * (q[i + 1] - q[i - 1]) for i in range(1, last)] + [0.5 * (q[-1] - q[-2])]
    each = [w * 2 * (level * torch.clamp(y - forecast[..., i], min=0) + (1 - level) * torch.clamp(forecast[..., i] - y, min=0))
            for i, (level, w) in enumerate(zip(q, weights))]
    return torch.stack(each, -1).mean(-1).sum(1).mean()


def flatten(tensors):
    return torch.cat([t.detach().reshape(-1) for t in tensors]).tolist()


def compute():
    g = torch.Generator().manual_seed(20171129)
    p = [torch.nn.Parameter(torch.randn(s, generator=g, dtype=torch.float64) * 0.6) for s in shapes()]
    window = torch.randn(BATCH, STEPS, FEATURES, generator=g, dtype=torch.float64) * 30
    target = torch.randn(BATCH, HORIZON, generator=g, dtype=torch.float64) * 60
    initial, forecast = flatten(p), network(p, window)
    assert (forecast.diff(dim=2) > 0).any() and (forecast.diff(dim=2) == 0).any(), "both sides of the increment's ReLU"

    optimizer = torch.optim.Adam(p, lr=RATE)
    losses, gradients, clipped, total = [], None, 0, 0
    for _ in range(TRAIN_STEPS):
        optimizer.zero_grad()
        value = quantile_loss(network(p, window), target)
        value.backward()
        losses.append(value.item())
        gradients = gradients or flatten([q.grad for q in p])
        for q in p:
            q.grad.add_(q.detach(), alpha=DECAY)
            clipped += int((q.grad.abs() > CLIP).sum())
            total += q.numel()
            q.grad.clamp_(-CLIP, CLIP)
        optimizer.step()
    assert 0 < clipped < total, "the clip must act on some values for the fixture to test it"
    assert sum(v != 0 for v in gradients) > len(gradients) / 2, "most weights must learn"
    return {
        "generator": "tools/reference-data/mqcnn_reference.py",
        "torch": torch.__version__,
        "config": dict(features=FEATURES, encoder_channels=CHANNELS, decoder_channels=CODE, kernel=KERNEL,
                       encoder_layers=ENCODER, decoder_layers=DECODER, batch=BATCH, steps=STEPS, horizon=HORIZON,
                       learning_rate=RATE),
        "quantiles": QUANTILES,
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
