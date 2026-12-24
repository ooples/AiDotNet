"""Writes ModelFamilyTests/Classification/ReferenceData/linear-svm.json: scikit-learn's LinearSVC.

scikit-learn has no L1 penalty with the hinge loss and no mixed penalty. Those cases are solved with SciPy: a linear program,
the dual, or a smooth problem with the weights split into their positive and negative parts.

The calibrated classifiers use the folds that CalibratedClassifier makes from its seed.
"""

import json
import pathlib
import sys

import numpy as np
import scipy
import sklearn
from scipy.optimize import linprog, minimize
from sklearn.calibration import CalibratedClassifierCV
from sklearn.svm import SVC, LinearSVC

PINNED = "1.10.0"
if sklearn.__version__ != PINNED:
    sys.exit(f"scikit-learn {sklearn.__version__} is installed, {PINNED} is pinned.")

DATA_FOLDER = pathlib.Path(__file__).parents[2] / "tests/AiDotNet.Tests/ModelFamilyTests/Classification/ReferenceData"
rng = np.random.default_rng(31)
LIMIT = 3_000_000


def dataset(rows, columns, labels):
    x = np.round(rng.normal(size=(rows, columns)) + 0.3, 4)
    score = x[:, 0] - 0.7 * x[:, 1] + 0.6 * rng.normal(size=rows)
    y = np.searchsorted(np.quantile(score, np.linspace(0, 1, len(labels) + 1)[1:-1]), score)
    weights = np.round(rng.uniform(0.2, 3.0, rows), 3)
    weights[::11] = 0.0
    return {"x": x, "y": np.asarray(labels, float)[y], "query": np.round(1.3 * rng.normal(size=(12, columns)), 4), "weights": weights}


DATA = {
    "two": dataset(60, 3, [-1, 4]),
    "three": dataset(90, 4, [1, 2, 7]),
    "wide": dataset(20, 40, [0, 1]),
}
CLASS_WEIGHTS = {"two": {-1.0: 0.5, 4.0: 2.0}, "three": {1.0: 1.0, 2.0: 3.0, 7.0: 0.4}}
cases = []


def by_scipy(x, y, cost, hinge, ratio):
    """The minimum of ratio |w| + (1 - ratio) w.w / 2 + sum(cost * loss) for two classes."""
    z = x * np.where(y == y.max(), 1.0, -1.0)[:, None]
    n, p = z.shape
    split = [(0, None)] * (2 * p)
    if hinge and ratio == 1.0:
        a = np.c_[-z, z, -np.eye(n)]
        v = linprog(np.r_[np.ones(2 * p), cost], A_ub=a, b_ub=-np.ones(n), bounds=(0, None), method="highs").x
    elif hinge:
        # The dual has only bounds: 0 <= a <= cost, and the weights are the thresholded sum of the rows times a.
        def weights_of(a):
            pull = z.T @ a
            return np.sign(pull) * np.maximum(0.0, np.abs(pull) - ratio) / (1 - ratio)

        a = np.zeros(n)
        for _ in range(20):
            a = minimize(lambda a: (0.5 * (1 - ratio) * weights_of(a) @ weights_of(a) - a.sum(), z @ weights_of(a) - 1.0), a,
                         jac=True, bounds=[(0, c) for c in cost], method="L-BFGS-B",
                         options={"ftol": 0.0, "gtol": 1e-13, "maxiter": 20000, "maxfun": 200000, "maxcor": 50}).x
        return weights_of(a)
    else:

        def objective(v):
            w = v[:p] - v[p:]
            miss = np.maximum(0.0, 1.0 - z @ w)
            smooth = (1 - ratio) * w - 2.0 * z.T @ (cost * miss)
            return ratio * v.sum() + 0.5 * (1 - ratio) * w @ w + cost @ miss**2, np.r_[ratio + smooth, ratio - smooth]

        v = np.zeros(2 * p)
        for _ in range(20):
            v = minimize(objective, v, jac=True, bounds=split, method="L-BFGS-B",
                         options={"ftol": 0.0, "gtol": 1e-13, "maxiter": 20000, "maxfun": 200000, "maxcor": 50}).x
    return v[:p] - v[p:2 * p]


def add(data, c=1.0, hinge=False, ratio=0.0, together=False, weighted=False, class_weight=None, intercept=True, scaling=1.0):
    d = DATA[data]
    x, y, query = d["x"], d["y"], d["query"]
    weights = d["weights"] if weighted else np.ones(len(y))
    given_class_weight = class_weight
    if class_weight and len(set(y)) > 2 and not together:
        # LIBLINEAR gives a class weight only to the "one" side of each machine, so class_weight is not the same as these
        # weights per row, as it is in SVC. The rows carry the products instead.
        labels = np.unique(y)
        per_class = CLASS_WEIGHTS[data] if class_weight == "custom" else {
            k: weights.sum() / (len(labels) * weights[y == k].sum()) for k in labels}
        weights, class_weight = weights * np.array([per_class[k] for k in y]), None
    if ratio == 0.0 or (ratio == 1.0 and not hinge):
        choice = {"multi_class": "crammer_singer"} if together else {
            "loss": "hinge" if hinge else "squared_hinge", "penalty": "l1" if ratio else "l2", "dual": hinge}
        model = LinearSVC(C=c, tol=1e-9, max_iter=LIMIT, fit_intercept=intercept, intercept_scaling=scaling, random_state=0,
                          class_weight=CLASS_WEIGHTS[data] if class_weight == "custom" else class_weight, **choice)
        model.fit(x, y, sample_weight=weights)
        if np.max(model.n_iter_) >= LIMIT:
            sys.exit(f"LIBLINEAR did not converge: {data}, C = {c}, hinge {hinge}, ratio {ratio}.")
        coefficients, intercepts = model.coef_, np.zeros(len(model.coef_)) + model.intercept_
        decision, labels = np.atleast_2d(model.decision_function(query).T).T, model.predict(query)
    else:
        w = by_scipy(np.c_[x, np.full(len(y), scaling)], y, c * weights, hinge, ratio)
        coefficients, intercepts = w[None, :-1], np.array([w[-1] * scaling])
        decision = query @ coefficients.T + intercepts
        labels = np.where(decision[:, 0] > 0, y.max(), y.min())
    cases.append({
        "data": data, "c": c, "hinge": hinge, "l1Ratio": ratio, "together": together, "weighted": weighted,
        "classWeight": given_class_weight, "intercept": intercept, "scaling": scaling, "coefficients": coefficients.tolist(),
        "intercepts": intercepts.tolist(), "decision": decision.tolist(), "labels": labels.tolist(),
    })
    print(cases[-1]["data"], c, hinge, ratio, together, flush=True)


for data in DATA:
    for hinge, ratio in ((False, 0.0), (True, 0.0), (False, 1.0)):
        add(data, hinge=hinge, ratio=ratio, scaling=2.0)
        add(data, hinge=hinge, ratio=ratio, c=0.05)
        add(data, hinge=hinge, ratio=ratio, intercept=False)
    add(data, together=True)
for data in CLASS_WEIGHTS:
    for class_weight in ("custom", "balanced"):
        add(data, class_weight=class_weight, weighted=True)
        add(data, class_weight=class_weight, hinge=True)
    add(data, together=True, weighted=True, class_weight="custom", c=0.3)
for ratio in (0.3, 1.0):
    add("two", hinge=True, ratio=ratio, weighted=True)
    add("two", hinge=True, ratio=ratio, c=0.2)
for data in ("two", "wide"):
    add(data, ratio=0.5, weighted=True)



def shuffled(count, seed):
    """The rows in the order in which CalibratedClassifier deals them into folds: Fisher-Yates with .NET's Random(seed)."""
    big, table, value, previous = 2**31 - 1, [0] * 56, 1, 161803398 - seed
    table[55] = previous
    for i in range(1, 55):
        at = 21 * i % 55
        table[at] = value
        value = (previous - value) % big
        previous = table[at]
    for _ in range(4):
        for i in range(1, 56):
            table[i] = (table[i] - table[1 + (i + 30) % 55]) % big
    first, second, order = 0, 21, list(range(count))
    for i in range(count - 1, 0, -1):
        first, second = first % 55 + 1, second % 55 + 1
        table[first] = (table[first] - table[second]) % big
        j = int(table[first] * (1.0 / big) * (i + 1))
        order[i], order[j] = order[j], order[i]
    return np.array(order)


calibrated = []
for data in ("two", "three"):
    x, y, weights = DATA[data]["x"], DATA[data]["y"], DATA[data]["weights"]
    order = shuffled(len(y), 7)
    dealt = np.concatenate([order[y[order] == k] for k in np.unique(y)])
    fold_of = np.empty(len(y), int)
    fold_of[dealt] = np.arange(len(y)) % 5
    folds = [(np.flatnonzero(fold_of != f), np.flatnonzero(fold_of == f)) for f in range(5)]
    for base in ("linear", "rbf"):
        estimator = LinearSVC(tol=1e-10, max_iter=LIMIT) if base == "linear" else SVC(tol=1e-10)
        for method in ("sigmoid", "isotonic"):
            for ensemble in (False, True):
                for weighted in (False, True):
                    model = CalibratedClassifierCV(estimator, method=method, cv=folds, ensemble=ensemble)
                    model.fit(x, y, sample_weight=weights if weighted else None)
                    calibrated.append({
                        "data": data, "base": base, "method": method, "ensemble": ensemble, "weighted": weighted,
                        "probabilities": model.predict_proba(DATA[data]["query"]).tolist()})

(DATA_FOLDER / "linear-svm.json").write_text(json.dumps({
    "source": f"scripts/reference-fixtures/linear_svm.py, scikit-learn {sklearn.__version__}, scipy {scipy.__version__}, "
              f"numpy {np.__version__}",
    "datasets": {k: {n: v.tolist() for n, v in d.items()} for k, d in DATA.items()},
    "classWeights": {k: [[c, w] for c, w in v.items()] for k, v in CLASS_WEIGHTS.items()},
    "cases": cases,
    "calibrated": calibrated,
}, separators=(",", ":")) + "\n", encoding="utf-8")
