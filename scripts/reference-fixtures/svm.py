"""Writes ModelFamilyTests/Classification/ReferenceData/svm.json: scikit-learn's SVC and NuSVC."""

import json
import pathlib
import sys

import numpy as np
import sklearn
from sklearn.multiclass import OneVsRestClassifier
from sklearn.svm import SVC, NuSVC

PINNED = "1.10.0"
if sklearn.__version__ != PINNED:
    sys.exit(f"scikit-learn {sklearn.__version__} is installed, {PINNED} is pinned.")

OUT = pathlib.Path(__file__).parents[2] / "tests/AiDotNet.Tests/ModelFamilyTests/Classification/ReferenceData/svm.json"
rng = np.random.default_rng(20)


def dataset(rows, columns, classes, labels):
    x = np.round(rng.normal(size=(rows, columns)), 4)
    score = x[:, 0] + 0.6 * x[:, 1] ** 2 + 0.5 * rng.normal(size=rows)
    y = np.searchsorted(np.quantile(score, np.linspace(0, 1, classes + 1)[1:-1]), score)
    query = np.round(1.3 * rng.normal(size=(15, columns)), 4)
    weights = np.round(rng.uniform(0.2, 3.0, rows), 3)
    weights[::11] = 0.0
    return {"x": x, "y": np.asarray(labels, float)[y], "query": query, "weights": weights}


DATA = {
    "two": dataset(70, 3, 2, [-1, 4]),
    "three": dataset(90, 4, 3, [1, 2, 7]),
    "five": dataset(120, 3, 5, [0, 1, 2, 3, 4]),
}
CLASS_WEIGHTS = {"two": {-1.0: 0.5, 4.0: 2.0}, "three": {1.0: 1.0, 2.0: 3.0, 7.0: 0.4}}
SCIKIT_KERNEL = {"RBF": "rbf", "Linear": "linear", "Polynomial": "poly", "Sigmoid": "sigmoid", "Precomputed": "precomputed"}
cases = []


def pairwise(p):
    """The coupled probabilities of the pairwise sigmoids, solved exactly (Wu, Lin and Weng 2004, equation 21)."""
    k = p.shape[0]
    q = -p.T * p
    np.fill_diagonal(q, [sum(p[j, t] ** 2 for j in range(k) if j != t) for t in range(k)])
    a = np.block([[q, np.ones((k, 1))], [np.ones((1, k)), np.zeros((1, 1))]])
    return np.linalg.solve(a, np.r_[np.zeros(k), 1.0])[:k]


LIMIT = 300_000


def fitted(make, x, y, **fit):
    """The estimator at the tightest tolerance rounding lets LIBSVM reach, and that tolerance."""
    for tolerance in (1e-10, 1e-8, 1e-6, 1e-5, 1e-4, 1e-3):
        estimator = make(tolerance).fit(x, y, **fit)
        parts = getattr(estimator, "estimators_", [estimator])
        if all(np.max(part.n_iter_) < LIMIT for part in parts):
            return estimator, tolerance
    sys.exit("LIBSVM did not converge.")


def add(data, model="C", kernel="RBF", weighted=False, class_weight=None, rest=False, **options):
    d = DATA[data]
    x, q, y = d["x"], d["query"], d["y"]
    given = {"C": 1.0, "nu": 0.6, "gamma": "scale", "degree": 3, "coef0": 0.0, **options}
    arguments = {k: v for k, v in given.items() if k != ("nu" if model == "C" else "C")}
    arguments.update(kernel=SCIKIT_KERNEL[kernel], cache_size=100, max_iter=LIMIT)
    weights = d["weights"] if weighted else np.ones(len(y))
    if class_weight == "custom":
        per_class = CLASS_WEIGHTS[data]
    elif class_weight == "balanced":
        labels, counts = np.unique(y, return_counts=True)
        per_class = {c: len(y) / (len(labels) * n) for c, n in zip(labels, counts)}
    if model == "C" and class_weight is not None:
        arguments["class_weight"] = per_class if class_weight == "custom" else "balanced"
    elif class_weight is not None:
        # NuSVC ignores its class_weight, so the products are given as row weights.
        weights = weights * np.array([per_class[c] for c in y])
    fit_x, fit_q = x, q
    if kernel == "Precomputed":
        fit_x, fit_q = (x @ x.T + 1.0) ** 2, (q @ x.T + 1.0) ** 2
    kind = SVC if model == "C" else NuSVC
    if rest:
        estimator, tolerance = fitted(lambda t: OneVsRestClassifier(kind(tol=t, **arguments)), fit_x, y)
        support = -1
    else:
        estimator, tolerance = fitted(lambda t: kind(tol=t, **arguments), fit_x, y, sample_weight=weights)
        support = int(estimator.n_support_.sum())
    broken = estimator
    if not rest and len(set(y)) > 2:
        broken = kind(tol=tolerance, break_ties=True, **arguments).fit(fit_x, y, sample_weight=weights)
    print(data, model, kernel, weighted, class_weight, rest, tolerance, flush=True)
    cases.append({
        "data": data, "model": model, "kernel": kernel, "weighted": weighted, "classWeight": class_weight, "rest": rest,
        "c": given["C"], "nu": given["nu"], "gamma": None if given["gamma"] in ("scale", "auto") else given["gamma"],
        **({"gammaMode": "Auto"} if given["gamma"] == "auto" else {}),
        "degree": given["degree"], "coef0": given["coef0"], "support": support, "tolerance": tolerance,
        "decision": np.atleast_2d(estimator.decision_function(fit_q).T).T.tolist(),
        "labels": estimator.predict(fit_q).tolist(), "labelsBreakTies": broken.predict(fit_q).tolist(),
    })


for data in DATA:
    for model in ("C", "Nu"):
        for kernel in ("RBF", "Linear", "Polynomial", "Sigmoid", "Precomputed"):
            if data == "five" and (kernel == "Precomputed" or (kernel == "Polynomial" and model == "Nu")):
                continue
            add(data, model, kernel, **({"nu": 0.79} if kernel in ("Sigmoid", "Linear") else {}))
        add(data, model, weighted=True)
add("two", gamma=0.4, C=10.0)
for data in ("two", "three"):
    for model in ("C", "Nu"):
        add(data, model, gamma="auto")
add("two", kernel="Polynomial", degree=2, coef0=1.5, gamma=0.3)
add("two", kernel="Sigmoid", coef0=-0.5, gamma=0.1)
for data in CLASS_WEIGHTS:
    for model in ("C", "Nu"):
        add(data, model, class_weight="custom", weighted=True, nu=0.1)
        add(data, model, class_weight="balanced", weighted=True, nu=0.3)
for data in ("three", "five"):
    add(data, rest=True)
    add(data, rest=True, C=4.0, gamma=0.2)

# The probabilities depend on random folds, so the parts are checked: the sigmoid at given decisions and the coupling.
coupling = []
for k in (3, 5):
    for _ in range(4):
        upper = np.clip(rng.uniform(size=(k, k)), 0.02, 0.98)
        p = np.triu(upper, 1) + np.tril(1.0 - upper.T, -1)
        coupling.append({"classes": k, "pairs": [p[i, j] for i in range(k) for j in range(i + 1, k)], "expected": pairwise(p).tolist()})

# predict_proba over many seeds, for the range a correct calibration falls in.
spread = {}
for data in ("two", "three"):
    d = DATA[data]
    runs = np.array([
        SVC(probability=True, random_state=s, tol=1e-6).fit(d["x"], d["y"]).predict_proba(d["query"]) for s in range(400)])
    spread[data] = {"mean": runs.mean(0).tolist(), "deviation": runs.std(0).tolist()}

OUT.write_text(json.dumps({
    "source": f"scripts/reference-fixtures/svm.py, scikit-learn {sklearn.__version__}, numpy {np.__version__}",
    "datasets": {k: {n: v.tolist() for n, v in d.items()} for k, d in DATA.items()},
    "classWeights": {k: [[c, w] for c, w in v.items()] for k, v in CLASS_WEIGHTS.items()},
    "cases": cases, "coupling": coupling, "probabilities": spread,
}, indent=None) + "\n", newline="\n")
print(len(cases), "cases,", OUT.stat().st_size, "bytes")
