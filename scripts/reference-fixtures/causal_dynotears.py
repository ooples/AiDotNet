"""Reference runs of DYNOTEARS.

Writes tests/AiDotNet.Tests/IntegrationTests/CausalDiscovery/ReferenceData/causal_dynotears_reference.json, read by
DynotearsReferenceTests. The reference is causalnex's dynotears.py. Its graph class is not needed: the script takes the two
weight matrices just before they become a graph. `value` and `gradient` are the function that causalnex minimizes, at the
recorded point, with penalty 1 and multiplier 0.

causalnex ends its search early: its weights move by up to 0.005 when the data are multiplied by 1 + 1e-12, and by up to
0.006 with a stricter end. Several recordings are joined by causalnex's own transformer.

pip install scipy==1.13.1 numpy pandas scikit-learn
python scripts/reference-fixtures/causal_dynotears.py <causalnex checkout>/causalnex/structure
"""
import importlib.util
import json
import pathlib
import sys
import types

import numpy as np

OUT = (pathlib.Path(__file__).resolve().parents[2] / "tests/AiDotNet.Tests/IntegrationTests/CausalDiscovery"
       / "ReferenceData/causal_dynotears_reference.json")


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, path)
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def series(n, now, past, means, rng):
    """x(t) = x(t) now + sum over k of x(t - k) past[k - 1] + noise; the variables are in causal order."""
    d, burn = len(now), 50
    x = np.zeros((n + burn, d))
    for t in range(len(past), n + burn):
        for j in range(d):
            x[t, j] = x[t] @ now[:, j] + sum(x[t - k - 1] @ a[:, j] for k, a in enumerate(past)) + rng.normal()
    return np.round(x[burn:] + means, 5)


def matrix(d, links):
    m = np.zeros((d, d))
    for i, j, w in links:
        m[i, j] = w
    return m


def main():
    folder = pathlib.Path(sys.argv[1])
    package = types.ModuleType("causalnex")
    structure = types.ModuleType("causalnex.structure")
    structure.StructureModel = object
    sys.modules.update({"causalnex": package, "causalnex.structure": structure})
    load("causalnex.structure.transformers", folder / "transformers.py")
    reference = load("dynotears", folder / "dynotears.py")
    reference._matrices_to_structure_model = lambda now, past: (now, past)

    rng = np.random.default_rng(3)
    three = (matrix(3, [(0, 1, 1.4), (1, 2, -1.1)]),
             [matrix(3, [(0, 0, 0.5), (2, 1, 0.6)]), matrix(3, [(0, 2, -0.7)])])
    five = (matrix(5, [(0, 1, 1.2), (0, 2, -0.9), (2, 3, 1.0), (1, 4, 0.8)]),
            [matrix(5, [(0, 0, 0.4), (3, 0, 0.3), (4, 4, -0.5), (1, 3, 0.6)])])
    runs = []
    transformer = sys.modules["causalnex.structure.transformers"].DynamicDataTransformer
    for (now, past), means, lags, penalty, lagged_penalty, centre, lengths in [
            (three, np.array([4, -3, 10]), 2, 0.1, 0.1, True, [250]),
            (three, np.array([4, -3, 10]), 1, 0.02, 0.02, False, [250]),
            (five, np.zeros(5), 1, 0.1, 0.1, True, [250]),
            (five, np.full(5, 2.0), 3, 0.2, 0.05, True, [250]),
            (three, np.array([4, -3, 10]), 2, 0.1, 0.1, True, [40, 90, 60])]:
        d = len(now)
        parts = [series(length, now, past, means * (1 + k), rng) for k, length in enumerate(lengths)]
        data = np.concatenate(parts)
        x, inputs = transformer._convert_realisations_into_dynotears_format(
            [part - part.mean(0) if centre else part for part in parts], lags)
        found_now, found_past = reference.from_numpy_dynamic(x, inputs, penalty, lagged_penalty)

        seen, point = [], np.round(rng.uniform(0, 0.4, 2 * d * d * (lags + 1)), 5)
        minimize = reference.sopt.minimize
        reference.sopt.minimize = lambda f, start, jac, **_: (seen.append((f(point), jac(point))),
                                                              types.SimpleNamespace(x=start * 0))[1]
        reference._learn_dynamic_structure(x, inputs, [], penalty, lagged_penalty)
        reference.sopt.minimize = minimize
        value, gradient = seen[0]
        now_at, past_at = reference._reshape_wa(point, d, lags)
        # One row per source and lag; causalnex stores the two parts of a weight lag by lag.
        plus_minus = reference._reshape_wa(gradient, d, lags)
        runs.append(dict(data=data.tolist(), lags=lags, lambda1=penalty, laggedLambda1=lagged_penalty,
                         centre=centre, lengths=lengths,
                         weights=np.concatenate([found_now, found_past]).tolist(),
                         pointWeights=np.concatenate([now_at, past_at]).tolist(), pointSum=[
                             float(point[:2 * d * d].sum()), float(point[2 * d * d:].sum())],
                         value=float(value), gradientDifference=np.concatenate(plus_minus).tolist()))
        print(lags, penalty, centre, lengths, value, np.round(np.concatenate([found_now, found_past]), 3).tolist())
    OUT.write_text(json.dumps(dict(runs=runs)) + "\n", newline="\n")


if __name__ == "__main__":
    main()
