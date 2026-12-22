"""Reference runs of the NOTEARS family and GOLEM.

Writes tests/AiDotNet.Tests/IntegrationTests/CausalDiscovery/ReferenceData/causal_notears_reference.json, read by
NotearsReferenceTests. The references are the authors' code of NOTEARS and NTS-NOTEARS and the PyTorch version of the GOLEM
authors' code in gCastle, all in float64.

The searches with networks start from random parameters and are not convex, so each run records its start and AiDotNet begins
from the same one. `value` and `gradient` are the value and the gradient of the augmented Lagrangian at the start, at
penalty 3 and multiplier 0.7. Weights are before the threshold.

On some data the authors' network search ends in different minima when its start moves by 1e-12, so rounding alone decides
the result. The script refuses such data, because no other implementation can be compared on them.

Two repairs to the references: the authors' NotearsSobolev.h_func reads a name `d` it never defines, which is set here, and
the unused imports of nts_notears.py are left empty.

pip install torch==2.16.0 scipy==1.13.1 numpy
pip install --no-deps gcastle==1.0.4
git clone https://github.com/xunzheng/notears; git clone https://github.com/xiangyu-sun-789/NTS-NOTEARS
python scripts/reference-fixtures/causal_notears.py <notears checkout>/notears <NTS-NOTEARS checkout>
"""
import importlib.util
import json
import pathlib
import sys
import types

import numpy as np
import torch
from castle.algorithms.gradient.notears.torch.golem import GOLEM

OUT = (pathlib.Path(__file__).resolve().parents[2] / "tests/AiDotNet.Tests/IntegrationTests/CausalDiscovery"
       / "ReferenceData/causal_notears_reference.json")
CPU = torch.device("cpu")


def load(name, folder, file):
    spec = importlib.util.spec_from_file_location(name, pathlib.Path(folder) / file)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def references(notears, nts):
    sys.modules["notears"] = types.ModuleType("notears")
    for file in ("locally_connected", "lbfgsb_scipy", "trace_expm"):
        load("notears." + file, notears, file + ".py")
    linear, nonlinear = load("linear", notears, "linear.py"), load("nonlinear", notears, "nonlinear.py")
    for file in ("locally_connected", "lbfgsb_scipy", "trace_expm"):
        load(file, nts, file + ".py")
    for name in ("pandas", "sklearn", "utils"):
        sys.modules[name] = types.ModuleType(name)
    sys.modules["sklearn"].preprocessing = None
    module = load("nts_notears", nts, "nts_notears.py")
    for name in ("pandas", "sklearn", "utils"):
        del sys.modules[name]
    return linear, nonlinear, module


def flat(tensors):
    return np.concatenate([t.detach().numpy().ravel() for t in tensors]).tolist()


def smooth(n, rng):
    """X0 -> X1 -> X3 <- X2."""
    x0, x2 = rng.normal(size=n), rng.normal(size=n)
    x1 = 2 * np.sin(1.5 * x0) + 0.4 * rng.normal(size=n)
    x3 = 1.5 * np.tanh(1.5 * x1) + x2 + 0.4 * rng.normal(size=n)
    return np.round(np.stack([x0, x1, x2, x3], 1), 5)


def series(n, rng):
    """X0(t-1) -> X1(t), X1(t) -> X2(t), and X0 depends on its own past."""
    x = np.zeros((n, 3))
    for t in range(1, n):
        x[t, 0] = 0.6 * x[t - 1, 0] + rng.normal()
        x[t, 1] = 1.5 * np.tanh(1.5 * x[t - 1, 0]) + 0.4 * rng.normal()
        x[t, 2] = np.sin(1.5 * x[t, 1]) + 0.3 * rng.normal()
    return np.round(x, 5)


def linear_data(n, rng, link):
    """X0 -> X1 -> X2 and X0 -> X3."""
    x = np.zeros((n, 4))
    for j, (cause, effect) in enumerate([(None, 0), (0, 1.8), (1, -1.6), (0, 1.5)]):
        mean = effect * x[:, cause] if cause is not None else np.zeros(n)
        x[:, j] = (mean + rng.normal(size=n) + 4 if link == "l2" else
                   rng.random(n) < 1 / (1 + np.exp(-2 * mean + mean.mean())) if link == "logistic" else
                   rng.poisson(np.exp(np.minimum(mean / 2, 1.5))))
    return np.round(x, 5)


def main():
    torch.set_default_dtype(torch.double)
    linear, nonlinear, nts = references(*sys.argv[1:3])
    rng = np.random.default_rng(7)
    out = dict(linear=[], networks=[], sobolev=[], golem=[])

    for loss, lambda1 in [("l2", 0.1), ("logistic", 0.02), ("poisson", 0.05)]:
        x = linear_data(200, rng, loss)
        out["linear"].append(dict(loss=loss, lambda1=lambda1, data=x.tolist(),
                                  weights=linear.notears_linear(x.copy(), lambda1, loss, w_threshold=0).tolist()))

    x = smooth(200, rng)
    for k, lambda1, lambda2 in [(10, 0.01, 0.01), (4, 0.03, 0.2)]:
        nonlinear.d = 4
        model = nonlinear.NotearsSobolev(4, k)
        weights = nonlinear.notears_nonlinear(model, x, lambda1, lambda2, w_threshold=0)
        out["sobolev"].append(dict(data=x.tolist(), basis=k, lambda1=lambda1, lambda2=lambda2, weights=weights.tolist()))

    for lags, hidden, lambda1, lambda2 in [(0, 10, 0.03, 0.05), (0, 4, 0.02, 0.1), (2, 5, 0.005, 0.01)]:
        torch.manual_seed(lags + hidden)
        if lags:
            x = series(200, rng)
            scaled = (x - x.mean(0)) / x.std(0)
            model = nts.NTS_NOTEARS([3, hidden, 1], number_of_lags=lags)
            predict = lambda t: model(nts.reshape_for_model_forward(t, model), CPU)
        else:
            x = scaled = smooth(200, rng)
            model = nonlinear.NotearsMLP([4, hidden, 1])
            predict = model
        start = flat(model.parameters())
        target = torch.from_numpy(scaled)
        h = model.h_func()
        value = (nonlinear.squared_loss(predict(target), target[lags:]) + 1.5 * h * h + 0.7 * h
                 + 0.5 * lambda2 * model.l2_reg() + lambda1 * model.fc1_l1_reg())
        value.backward()
        gradient = flat(p.grad for p in model.parameters())
        results = []
        for shift in (0, 1e-12, -1e-12):
            with torch.no_grad():
                offset = 0
                for p in model.parameters():
                    p.copy_(torch.tensor(start[offset:offset + p.numel()]).view_as(p) * (1 + shift))
                    offset += p.numel()
            results.append(nts.train_NTS_NOTEARS(model, scaled, CPU, lambda1, lambda2, 0.0)[:, -3:] if lags else
                           nonlinear.notears_nonlinear(model, scaled, lambda1, lambda2, w_threshold=0))
        weights = results[0]
        spread = max(np.abs(other - weights).max() for other in results)
        print("spread", spread)
        if spread > 0.01:
            raise SystemExit("Rounding decides this result; choose other data or penalties.")
        out["networks"].append(dict(data=x.tolist(), lags=lags, hidden=hidden, lambda1=lambda1, lambda2=lambda2, start=start,
                                    value=value.item(), gradient=gradient, weights=weights.tolist()))

    x = linear_data(200, rng, "l2")
    x = np.round(x - x.mean(0), 5)
    steps, ev, nv = 4000, 0.02, 0.002
    settings = dict(num_iter=steps, checkpoint_iter=None, graph_thres=0.3)
    first = GOLEM(lambda_1=ev, **settings)
    first_graph, first_weights = first._golem(x - x.mean(0))
    second = GOLEM(lambda_1=nv, equal_variances=False, B_init=first_weights, **settings)
    second_graph, second_weights = second._golem(x - x.mean(0))
    for equal, graph, weights in [(True, first_graph, first_weights), (False, second_graph, second_weights)]:
        out["golem"].append(dict(data=x.tolist(), steps=steps, equalVariance=equal, weights=(graph * weights).tolist()))

    for runs in out.values():
        for run in runs:
            print({k: v for k, v in run.items() if k not in ("data", "start", "gradient", "weights")},
                  np.round(np.array(run["weights"]), 3).tolist())
    OUT.write_text(json.dumps(out) + "\n", newline="\n")


if __name__ == "__main__":
    main()
