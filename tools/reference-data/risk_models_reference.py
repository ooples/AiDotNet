"""Reference values for NeuralVaR, NeuralCVaR and NeuralStressTest: outputs, losses and weights over three Adam steps, in
float64 PyTorch.

  neural_var     Barrera et al. 2026, restated from the authors' notebook "Gaussian Toy-model - VaR and ES learning"
                 (github.com/BouazzaSE/Learning-VaR-and-ES): affine layers with Softplus and an affine output, and their
                 loss mean((L - v)+ + (1 - level) v), which differs from this library's pinball loss by (1 - level) mean(L)
                 and so has its gradient. The authors then regress the expected shortfall's target v + (L - v)+ / (1 - level)
                 on the frozen hidden layers by least squares. NeuralVaR fits the same target with a second output in the
                 same step, which is this library's own procedure and is written here from that definition.
  neural_cvar    The same two terms on a ReLU network whose shortfall output is v + softplus(raw), v held fixed. No
                 published code has this network; the case checks the arithmetic only.
  neural_stress  Linear, ReLU, BatchNorm1d twice, then two linear layers, on squared error. No paper describes it either.

Default: verify; --write: regenerate the fixture.
"""
import torch
import torch.nn.functional as F
from torch import nn

from _fixture import fixture_path, parse_args, write_or_verify

FIXTURE = "tests/AiDotNet.Tests/UnitTests/Finance/ReferenceData/risk_models_reference.json"
FEATURES, ROWS, STEPS, RATE, LEVEL = 4, 9, 3, 1e-2, 0.9


def values(tensor):
    return tensor.detach().reshape(-1).tolist()


def flatten(net):
    """AiDotNet's layout: a Linear weight is stored [in, out]."""
    return [v for p in net.parameters() for v in values(p.T if p.ndim == 2 else p)]


def stack(widths, activation):
    layers = []
    for a, b in zip(widths, widths[1:]):
        layers += [nn.Linear(a, b), activation()]
    return nn.Sequential(*layers[:-1])


def authors_var_loss(prediction, truth, alpha):
    """_var_loss of the authors' notebook."""
    return torch.mean(torch.relu(truth - prediction) + alpha * prediction)


def joint_loss(heads, y):
    v, e, tail = heads[:, :1], heads[:, 1:], 1.0 - LEVEL
    frozen = v.detach()
    quantile = authors_var_loss(v, y, tail) - tail * y.mean()
    pinball = torch.maximum(LEVEL * (y - v), (LEVEL - 1.0) * (y - v)).mean()
    assert abs(float(quantile - pinball)) < 1e-14
    return quantile + F.mse_loss(e, frozen + torch.relu(y - frozen) / tail)


def two_heads(raw):
    v = raw[:, :1]
    return torch.cat([v, v.detach() + F.softplus(raw[:, 1:])], 1)


def run(net, heads, loss_of, y, clip=0.0):
    x = torch.randn(ROWS, FEATURES)
    data = {"input": values(x), "target": values(y), "clip": clip, "parameters": flatten(net)}
    net.eval()
    data["output"] = values(heads(net(x)))
    net.train()
    optimizer, losses = torch.optim.Adam(net.parameters(), lr=RATE), []
    for _ in range(STEPS):
        optimizer.zero_grad()
        loss = loss_of(heads(net(x)), y)
        loss.backward()
        if clip > 0:
            norm = torch.sqrt(sum((p.grad ** 2).sum() for p in net.parameters()))
            assert norm > clip
            for p in net.parameters():
                p.grad.mul_(clip / norm)
        losses.append(loss.item())
        optimizer.step()
    net.eval()
    data.update(losses=losses, after=flatten(net), output_after=values(heads(net(x))))
    return data


def compute():
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(2026)
    losses = torch.randn(ROWS, 1)
    var = lambda: stack([FEATURES, 2 * FEATURES, 2 * FEATURES, 2 * FEATURES, 2], nn.Softplus)
    stress = nn.Sequential(nn.Linear(FEATURES, 6), nn.ReLU(), nn.BatchNorm1d(6), nn.Linear(6, 6), nn.ReLU(), nn.BatchNorm1d(6),
                           nn.Linear(6, 3), nn.ReLU(), nn.Linear(3, 5))
    return {
        "features": FEATURES, "rows": ROWS, "rate": RATE, "level": LEVEL,
        "neural_var": run(var(), lambda raw: raw, joint_loss, losses),
        "neural_var_clipped": run(var(), lambda raw: raw, joint_loss, losses, clip=0.05),
        "neural_cvar": run(stack([FEATURES, 6, 6, 2], nn.ReLU), two_heads, joint_loss, losses),
        "neural_stress": run(stress, lambda raw: raw, F.mse_loss, torch.randn(ROWS, 5)),
    }


def main():
    args = parse_args(__doc__)
    write_or_verify(fixture_path(FIXTURE), compute(), args.write, relative_tolerance=1e-10)


if __name__ == "__main__":
    main()
