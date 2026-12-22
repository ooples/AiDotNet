"""Reference results for RCD and CAM-UV, the methods that find hidden common causes.

Writes tests/AiDotNet.Tests/IntegrationTests/CausalDiscovery/ReferenceData/causal_hidden_causes_reference.json, read by
HiddenCauseReferenceTests: data, the settings that differ from the defaults, the edges [source, target] and the pairs with
a hidden cause that the package lingam finds, and for RCD the effects [target][source]. Every case with a setting gives
another graph than the defaults, which is asserted here.

pip install lingam==1.13.0
python scripts/reference-fixtures/causal_hidden_causes.py
"""
import json
import pathlib

import lingam
import numpy as np

OUT = (pathlib.Path(__file__).resolve().parents[2] / "tests/AiDotNet.Tests/IntegrationTests/CausalDiscovery"
       / "ReferenceData/causal_hidden_causes_reference.json")


def sample(seed, n, curved):
    """Four variables in a random order: 0 -> 1 -> 2, 0 -> 3, and a hidden cause of 2 and 3."""
    r = np.random.default_rng(seed)
    effect = (lambda v: np.sin(2 * v) + 0.4 * v ** 2) if curved else (lambda v: v)
    noise, hidden = r.uniform(-1, 1, (n, 4)), r.uniform(-1, 1, n)
    x0 = noise[:, 0]
    x1 = 1.1 * effect(x0) + noise[:, 1]
    x2 = 0.9 * effect(x1) + hidden + 0.5 * noise[:, 2]
    x3 = -0.8 * effect(x0) + hidden + 0.5 * noise[:, 3]
    x = np.column_stack([x0, x1, x2, x3])[:, r.permutation(4)]
    return np.round(x * [1, 10, 1, 0.1] + [5, 0, -20, 0], 6)


def confounded_causes(seed, n, count):
    """Causes that share a hidden cause of their own, and their effect."""
    r = np.random.default_rng(seed)
    hidden = r.exponential(size=n)
    causes = r.laplace(size=(n, count)) + np.outer(hidden, r.uniform(0.3, 1, count))
    effect = causes @ r.uniform(0.5, 1, count) + r.exponential(size=n)
    return np.round(np.column_stack([causes, effect])[:, r.permutation(count + 1)], 6)


def curved_causes(seed, n):
    """Two causes that share a hidden cause, one of them through its square, and their curved effect."""
    r = np.random.default_rng(seed)
    hidden = r.uniform(-1, 1, n)
    noise = r.uniform(-1, 1, (n, 3)) * [0.35, 0.35, 0.25]
    a, b = noise[:, 0] + hidden, noise[:, 1] + 2 * hidden * hidden
    return np.round(np.column_stack([a, b, np.sin(2 * a) + 1.5 * b + noise[:, 2]])[:, r.permutation(3)], 6)


def fit(method, x, **settings):
    adjacency = getattr(lingam, method)(**settings).fit(x).adjacency_matrix_
    hidden = np.isnan(adjacency)
    edges = np.argwhere(~hidden & (adjacency != 0))[:, ::-1]
    return {"edges": sorted(edges.tolist()), "confounded": np.argwhere(np.triu(hidden)).tolist(),
            "effects": np.where(hidden, 0, adjacency).tolist() if method == "RCD" else None}


def main():
    cases = []
    for method in ("RCD", "CAMUV"):
        for seed, n in ((1, 60), (2, 150), (3, 300)):
            x = sample(seed, n, method == "CAMUV")
            cases.append({"method": method, "options": {}, "data": x.tolist(), **fit(method, x)})

    linear, curved = (lambda seed: sample(seed, 100, False)), (lambda seed: sample(seed, 100, True))
    fcorr = {"ResidualIndependence": "FCorrelation"}, {"independence": "fcorr"}
    limit = {**fcorr[0], "FCorrelationLimit": 0.2}, {**fcorr[1], "ind_corr": 0.2}
    forbidden = [[0, 1], [1, 2], [2, 3]]
    # The data, the names of our options, and the settings of lingam that they stand for.
    changes = [
        ("RCD", confounded_causes(59, 150, 2), {"MaxExplanatoryVariables": 1}, {"max_explanatory_num": 1}),
        ("RCD", confounded_causes(189, 150, 3), {"MaxExplanatoryVariables": 3}, {"max_explanatory_num": 3}),
        ("RCD", linear(10), {"CorrelationLevel": 0.2}, {"cor_alpha": 0.2}),
        ("RCD", linear(14), {"NonGaussianityLevel": 0.2}, {"shapiro_alpha": 0.2}),
        ("RCD", linear(35), {"SignificanceLevel": 0.2}, {"ind_alpha": 0.2}),
        ("RCD", linear(32), {"KernelWidth": "Scott"}, {"bw_method": "scott"}),
        ("RCD", linear(32), {"KernelWidth": "Silverman"}, {"bw_method": "silverman"}),
        ("RCD", linear(35), *fcorr),
        ("RCD", linear(38), *limit),
        ("RCD", confounded_causes(63, 150, 2), {"MaximizeResidualIndependence": True}, {"MLHSICR": True}),
        ("CAMUV", curved_causes(14, 150), {"MaxExplanatoryVariables": 3}, {"num_explanatory_vals": 3}),
        ("CAMUV", curved(10), {"SignificanceLevel": 0.2}, {"alpha": 0.2}),
        ("CAMUV", curved(10), *fcorr),
        ("CAMUV", curved(11), *limit),
        ("CAMUV", curved(10), {"ForbiddenEdges": forbidden}, {"prior_knowledge": forbidden}),
    ]
    for method, x, options, settings in changes:
        found = fit(method, x, **settings)
        assert found != fit(method, x), f"{method} {options} changes nothing."
        cases.append({"method": method, "options": options, "data": x.tolist(), **found})
        print(method, options, found["edges"], found["confounded"], flush=True)

    OUT.write_text(json.dumps({"cases": cases}, separators=(",", ":")) + "\n", newline="\n")
    print(OUT, OUT.stat().st_size)


if __name__ == "__main__":
    main()
