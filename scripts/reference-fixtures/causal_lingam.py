"""Reference results for DirectLiNGAM, ICA-LiNGAM and VAR-LiNGAM.

Writes tests/AiDotNet.Tests/IntegrationTests/CausalDiscovery/ReferenceData/causal_lingam_reference.json, read by
LingamReferenceTests: data and the effects [target][source] that the package lingam finds with its defaults. ICA-LiNGAM
starts from random numbers, so its data sets are ones on which 20 different starts give the same graph. The third data
set for DirectLiNGAM has an edge whose standardized effect is below 0.1. The series for
VAR-LiNGAM are centred before they go to lingam, which expects that.

"options" holds results with one option changed. Every one differs from the result with the defaults, which is asserted here.

pip install lingam==1.13.0
python scripts/reference-fixtures/causal_lingam.py
"""
import json
import pathlib

import lingam
import numpy as np
from lingam.utils import make_prior_knowledge

OUT = (pathlib.Path(__file__).resolve().parents[2] / "tests/AiDotNet.Tests/IntegrationTests/CausalDiscovery"
       / "ReferenceData/causal_lingam_reference.json")
SMALL_SEED, SHORT_SEED, SHIFTED_SEED = 41, 56, 62


def sample(seed, n, d, noise, scales=False):
    r = np.random.default_rng(seed)
    order, effects = r.permutation(d), np.zeros((d, d))
    for i in range(d):
        for j in range(i):
            if r.random() < 0.6:
                effects[order[i], order[j]] = r.uniform(0.1, 1.2) * r.choice([-1, 1])
    x = getattr(r, noise)(size=(n, d))
    for i in order:
        x[:, i] += x @ effects[i] - effects[i, i] * x[:, i]
    return np.round((x + r.uniform(-5, 5, d)) * (10.0 ** r.integers(-2, 3, d) if scales else 1), 6)


def series(seed, n):
    r = np.random.default_rng(seed)
    b0 = np.array([[0, 0, 0], [0.7, 0, 0], [0, -0.5, 0]])
    b1 = np.array([[0.4, 0, 0.2], [0, 0.3, 0], [0.3, 0, 0]])
    b2 = np.array([[0, 0, 0], [0, 0, 0.35], [0, 0, -0.3]])
    mix = np.linalg.inv(np.eye(3) - b0)
    x = np.zeros((n + 100, 3))
    for t in range(2, len(x)):
        x[t] = mix @ (b1 @ x[t - 1] + b2 @ x[t - 2] + r.laplace(size=3))
    return np.round(x[100:] + [20, -3, 0], 6)


def options(cases):
    """Results with one option changed, on the data of the case with index "case"."""
    found = []

    def add(case, effects, **changed):
        default = np.array(cases[case]["effects"])
        assert default.shape != effects.shape or not np.allclose(default, effects, rtol=1e-6), changed
        found.append({"case": case, "effects": effects.tolist(), **changed})

    def direct(case, **settings):
        return lingam.DirectLiNGAM(**settings).fit(np.array(cases[case]["data"])).adjacency_matrix_

    def var(case, centre=True, **settings):
        x = np.array(cases[case]["data"])
        model = lingam.VARLiNGAM(**settings).fit(x - x.mean(axis=0) if centre else x)
        return np.concatenate(list(model.adjacency_matrices_), axis=1)

    small = len(cases)
    x = sample(SMALL_SEED, 60, 4, "uniform")
    cases.append({"algorithm": "Small", "data": x.tolist(),
                  "effects": lingam.DirectLiNGAM().fit(x).adjacency_matrix_.tolist()})
    add(small, direct(small, measure="kernel"), measure="Kernel")
    effects = np.array(cases[small]["effects"])
    target, source = np.argwhere(effects != 0)[0].tolist()
    required, forbidden = [[target, source]], [[k, target] for k in range(4) if k not in (target, source)]
    knowledge = make_prior_knowledge(4, paths=required, no_paths=forbidden)
    add(small, direct(small, prior_knowledge=knowledge), required=required, forbidden=forbidden)
    # Known paths only guide the search here, and the order they would fix is not taken.
    order = lingam.DirectLiNGAM().fit(x).causal_order_
    forbidden = [[int(order[0]), int(order[1])]]
    knowledge = make_prior_knowledge(4, no_paths=forbidden)
    soft = direct(small, prior_knowledge=knowledge, apply_prior_knowledge_softly=True)
    assert not np.allclose(soft, direct(small, prior_knowledge=knowledge))
    add(small, soft, forbidden=forbidden, softly=True)

    last = next(k for k, c in enumerate(cases) if c.get("maxLag") == 4)
    noisy = len(cases)
    x = series(SHORT_SEED, 150)
    cases.append({"algorithm": "Short", "maxLag": 4, "data": x.tolist(), "effects": None})
    cases[noisy]["effects"] = var(noisy, lags=4).tolist()
    for name, criterion in (("Aic", "aic"), ("HannanQuinn", "hqic"), ("FinalPredictionError", "fpe"), ("None", "none")):
        add(noisy, var(noisy, lags=4, criterion=criterion), criterion=name)
    add(last, var(last, lags=4, prune=False), prune=False)
    # A mean of 20 changes the causal order that lingam finds here.
    x = series(SHIFTED_SEED, 150)
    cases.append({"algorithm": "Short", "maxLag": 1, "data": x.tolist(), "effects": None})
    cases[-1]["effects"] = var(len(cases) - 1).tolist()
    add(len(cases) - 1, var(len(cases) - 1, centre=False), centre=False)

    model = lingam.DirectLiNGAM().fit(np.array(cases[small]["data"]))
    found.append({"case": small, "pValues": model.get_error_independence_p_values(np.array(cases[small]["data"])).tolist()})
    return found


def main():
    cases = []
    for seed, noise, scales in ((1, "uniform", False), (2, "laplace", True), (22, "exponential", False)):
        x = sample(seed, 400, 6, noise, scales)
        model = lingam.DirectLiNGAM().fit(x)
        cases.append({"algorithm": "Direct", "data": x.tolist(), "effects": model.adjacency_matrix_.tolist()})
    for seed, noise, scales in ((11, "uniform", False), (12, "laplace", True)):
        x = sample(seed, 600, 5, noise, scales)
        found = [lingam.ICALiNGAM(random_state=k).fit(x).adjacency_matrix_ for k in range(20)]
        assert all(np.allclose(f, found[0], rtol=1e-9, atol=1e-12) for f in found), seed
        cases.append({"algorithm": "Ica", "data": x.tolist(), "effects": found[0].tolist()})
    for seed, max_lag in ((21, 1), (22, 4)):
        x = series(seed, 500)
        model = lingam.VARLiNGAM(lags=max_lag).fit(x - x.mean(axis=0))
        assert len(model.adjacency_matrices_) == 1 + min(max_lag, 2)
        cases.append({"algorithm": "Var", "maxLag": max_lag, "data": x.tolist(),
                      "effects": np.concatenate(list(model.adjacency_matrices_), axis=1).tolist()})
    OUT.write_text(json.dumps({"cases": cases, "options": options(cases)}, separators=(",", ":")) + "\n", encoding="ascii", newline="\n")
    print(OUT, OUT.stat().st_size)


if __name__ == "__main__":
    main()
