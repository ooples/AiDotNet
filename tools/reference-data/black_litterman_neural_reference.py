"""Neural Black-Litterman reference: the view network in PyTorch, one Adam step of it, and the closed-form posterior of
He and Litterman (1999) on its outputs.

There is no released code for a neural Black-Litterman. The view network is the usual multilayer perceptron, written
here with torch.nn modules: twice Linear, ReLU, BatchNorm1d, then a Linear head of a view and a raw uncertainty per
asset. The posterior is the textbook form with explicit inverses,
  Pi = delta Sigma w_mkt,  mu = [(tau Sigma)^-1 + Omega^-1]^-1 [(tau Sigma)^-1 Pi + Omega^-1 Q],  w = (delta Sigma)^-1 mu / sum,
with Omega = diag(softplus(uncertainty)). Everything runs in float64 and without dropout.
Default: verify; --write: regenerate the fixture.
"""
import numpy as np
import torch
from torch import nn

from _fixture import fixture_path, parse_args, write_or_verify

FIXTURE = "tests/AiDotNet.Tests/UnitTests/Finance/ReferenceData/black_litterman_neural_reference.json"
FEATURES, HIDDEN, ASSETS, BATCH, RATE, DELTA, TAU = 5, 7, 3, 6, 1e-3, 2.5, 0.05


def values(tensor):
    return tensor.detach().reshape(-1).tolist()


def flatten(net, of=lambda p: p):
    """AiDotNet's layout: a Linear weight is stored [in, out]."""
    out = []
    for p in net.parameters():
        t = of(p)
        out += values(t.T if t.ndim == 2 else t)
    return out


def compute():
    torch.manual_seed(1992)
    net = nn.Sequential(nn.Linear(FEATURES, HIDDEN), nn.ReLU(), nn.BatchNorm1d(HIDDEN),
                        nn.Linear(HIDDEN, HIDDEN), nn.ReLU(), nn.BatchNorm1d(HIDDEN), nn.Linear(HIDDEN, 2 * ASSETS)).double()
    x = torch.randn(BATCH, FEATURES, dtype=torch.float64)
    y = 0.1 * torch.randn(BATCH, 2 * ASSETS, dtype=torch.float64)
    data = {"features": FEATURES, "hidden": HIDDEN, "assets": ASSETS, "batch": BATCH,
            "parameters": flatten(net), "input": values(x), "target": values(y)}

    net.eval()
    heads = net(x)
    data["heads"] = values(heads)
    a = np.random.default_rng(7).normal(size=(ASSETS, ASSETS))
    sigma = 0.02 * a @ a.T + 0.01 * np.eye(ASSETS)
    market = np.array([0.5, 0.3, 0.2])
    last = heads[-1].detach().numpy()
    omega_inverse = np.diag(1.0 / np.log1p(np.exp(last[ASSETS:])))
    prior_inverse = np.linalg.inv(TAU * sigma)
    prior = DELTA * sigma @ market
    mu = np.linalg.inv(prior_inverse + omega_inverse) @ (prior_inverse @ prior + omega_inverse @ last[:ASSETS])
    weights = np.linalg.inv(DELTA * sigma) @ mu
    data.update(covariance=sigma.reshape(-1).tolist(), market=market.tolist(), weights=(weights / weights.sum()).tolist())

    net.train()
    optimizer = torch.optim.Adam(net.parameters(), lr=RATE)
    # The model clips the gradient norm at its option's default of 1; the small targets keep the head's error moderate.
    loss = nn.functional.mse_loss(net(x), y)
    loss.backward()
    data["loss"] = loss.item()
    data["gradients"] = flatten(net, lambda p: p.grad)
    data["gradient_norm"] = float(torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0))
    optimizer.step()
    data["stepped"] = flatten(net)
    net.eval()
    data["heads_after"] = values(net(x))
    return data


def main():
    args = parse_args(__doc__)
    write_or_verify(fixture_path(FIXTURE), compute(), args.write, relative_tolerance=1e-10)


if __name__ == "__main__":
    main()
