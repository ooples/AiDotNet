"""Writes ModelFamilyTests/Classification/ReferenceData/linear_classifiers.json: scikit-learn's SGDClassifier, Perceptron and
RidgeClassifier.

scikit-learn 1.10 has no PassiveAggressiveClassifier any more; its documentation names SGDClassifier with learning_rate "pa1" or
"pa2" instead. That leaves the intercept out of the size of a step. AiDotNet counts it as a column of ones, as the paper does, so
the cases with an intercept are fitted here without one on data that has such a column.

Every fit keeps the order of the rows, because the random orders of the two libraries differ. With three classes scikit-learn's
SGDClassifier applies a class weight only in the machine of that class; those cases pass the same weights per row instead.
"""

import json
import pathlib
import sys

import numpy as np
import sklearn
from sklearn.linear_model import Perceptron, RidgeClassifier, SGDClassifier
from sklearn.utils.class_weight import compute_sample_weight

PINNED = "1.10.0"
if sklearn.__version__ != PINNED:
    sys.exit(f"scikit-learn {sklearn.__version__} is installed, {PINNED} is pinned.")

FOLDER = pathlib.Path(__file__).parents[2] / "tests/AiDotNet.Tests/ModelFamilyTests/Classification/ReferenceData"
rng = np.random.default_rng(47)


def dataset(rows, columns, labels):
    x = np.round(rng.normal(size=(rows, columns)) + 0.3, 4)
    score = x[:, 0] - 0.7 * x[:, 1] + 0.6 * rng.normal(size=rows)
    y = np.searchsorted(np.quantile(score, np.linspace(0, 1, len(labels) + 1)[1:-1] ** 1.4), score)
    return x, np.asarray(labels, float)[y], np.round(rng.uniform(0.2, 3.0, rows), 3)


DATA = {"two": dataset(60, 4, [-1, 4]), "three": dataset(90, 4, [1, 2, 7]), "wide": dataset(20, 60, [0, 1, 5])}
CLASS_WEIGHTS = {"two": {-1.0: 0.5, 4.0: 2.0}, "three": {1.0: 1.0, 2.0: 3.0, 7.0: 0.4}, "wide": None}
cases = []


def add(model, data, options, reference, class_weight=None, weighted=False, ones=False):
    """options: the AiDotNet names and values. reference: the scikit-learn model without class weights."""
    x, y, weights = DATA[data]
    total = np.ones(len(y))
    if weighted:
        total = total * weights
    if class_weight:
        total = total * compute_sample_weight("balanced" if class_weight == "balanced" else CLASS_WEIGHTS[data], y)
    fitted = np.c_[x, np.ones(len(y))] if ones else x
    reference.fit(fitted, y, sample_weight=total if weighted or class_weight else None)
    coef, intercept = reference.coef_, np.broadcast_to(reference.intercept_, len(reference.coef_))
    if ones:
        coef, intercept = coef[:, :-1], coef[:, -1]
    steps = getattr(reference, "n_iter_", None)
    cases.append({
        "model": model, "data": data, "options": options, "classWeight": class_weight, "weighted": weighted,
        "weights": coef.tolist(), "intercepts": intercept.tolist(),
        "iterations": int(np.max(steps)) if steps is not None and model != "ridge" else None,
    })


def sgd(data="two", loss=("Hinge", "hinge"), schedule="Adaptive", penalty="L2", average=None, intercept=True, extra=None, **more):
    """One SGDClassifier with the same settings on both sides."""
    names = {"Constant": "constant", "Optimal": "optimal", "InverseScaling": "invscaling", "Adaptive": "adaptive"}
    options = {"Loss": loss[0], "LearningRateSchedule": schedule, "Penalty": penalty, "FitIntercept": intercept}
    settings = dict(loss=loss[1], learning_rate=names[schedule], penalty={"None": None}.get(penalty, penalty.lower()),
                    fit_intercept=intercept, shuffle=False, eta0=0.01, average=average or False)
    if average:
        options["AverageAfterSamples"] = average
    for name, (ours, value) in (extra or {}).items():
        options[ours] = value
        settings[name] = value
    add("sgd", data, options, SGDClassifier(**settings), **more)


LOSSES = [("Hinge", "hinge"), ("SquaredHinge", "squared_hinge"), ("Log", "log_loss"), ("ModifiedHuber", "modified_huber"),
          ("Perceptron", "perceptron")]
for loss in LOSSES:
    sgd(loss=loss)
    sgd(data="three", loss=loss, schedule="Optimal")
for schedule in ("Constant", "Optimal", "InverseScaling", "Adaptive"):
    for penalty in ("None", "L1", "L2", "ElasticNet"):
        sgd(loss=LOSSES[2], schedule=schedule, penalty=penalty, extra={"alpha": ("Alpha", 0.01)} if penalty != "None" else None)
sgd(schedule="InverseScaling", extra={"power_t": ("PowerT", 0.25), "eta0": ("LearningRate", 0.1)})
sgd(penalty="ElasticNet", extra={"l1_ratio": ("L1Ratio", 0.6), "alpha": ("Alpha", 0.02)})
sgd(extra={"tol": ("Tolerance", 1e-5), "n_iter_no_change": ("IterationsWithoutImprovement", 2)})
sgd(extra={"max_iter": ("MaxIterations", 3)})
sgd(average=1)
sgd(data="three", average=100, loss=LOSSES[2])
sgd(average=30, penalty="None", schedule="Constant")
sgd(intercept=False)
for data in ("two", "three"):
    sgd(data=data, weighted=True)
    sgd(data=data, class_weight="balanced")
    sgd(data=data, class_weight="custom", weighted=True)

for data in ("two", "three"):
    add("perceptron", data, {}, Perceptron(shuffle=False))
    for penalty in ("L1", "L2", "ElasticNet"):
        add("perceptron", data, {"Penalty": penalty, "Alpha": 0.001},
            Perceptron(shuffle=False, penalty=penalty.lower(), alpha=0.001))
add("perceptron", "two", {"LearningRate": 0.3, "Tolerance": 0.05, "FitIntercept": False},
    Perceptron(shuffle=False, eta0=0.3, tol=0.05, fit_intercept=False))
add("perceptron", "three", {}, Perceptron(shuffle=False), class_weight="custom", weighted=True)

for kind, name in (("PA_I", "pa1"), ("PA_II", "pa2")):
    for data in ("two", "three"):
        for c in (0.05, 1.0):
            for intercept in (False, True):
                add("passiveAggressive", data, {"PAType": kind, "C": c, "FitIntercept": intercept},
                    SGDClassifier(learning_rate=name, eta0=c, penalty=None, shuffle=False, fit_intercept=False), ones=intercept)
    add("passiveAggressive", "two", {"PAType": kind, "FitIntercept": False, "AverageAfterSamples": 20},
        SGDClassifier(learning_rate=name, eta0=1.0, penalty=None, shuffle=False, fit_intercept=False, average=20), weighted=True)

for data in DATA:
    for alpha in (0.01, 1.0, 50.0):
        for intercept in (True, False):
            add("ridge", data, {"Alpha": alpha, "FitIntercept": intercept}, RidgeClassifier(alpha=alpha, fit_intercept=intercept))
    add("ridge", data, {"Solver": "Svd"}, RidgeClassifier(solver="svd"))
    add("ridge", data, {"Solver": "ConjugateGradient", "Tolerance": 1e-12}, RidgeClassifier(solver="cholesky"))
    add("ridge", data, {"Positive": True, "Tolerance": 1e-12}, RidgeClassifier(positive=True, tol=1e-14))
    add("ridge", data, {}, RidgeClassifier(), weighted=True)
    add("ridge", data, {}, RidgeClassifier(), class_weight="balanced")
    if CLASS_WEIGHTS[data]:
        add("ridge", data, {}, RidgeClassifier(), class_weight="custom", weighted=True)

content = {
    "source": f"scikit-learn {sklearn.__version__}, scripts/reference-fixtures/linear_classifiers.py",
    "datasets": {name: {"x": x.tolist(), "y": y.tolist(), "weights": w.tolist()} for name, (x, y, w) in DATA.items()},
    "classWeights": {name: [[k, v] for k, v in w.items()] for name, w in CLASS_WEIGHTS.items() if w},
    "cases": cases,
}
(FOLDER / "linear_classifiers.json").write_text(json.dumps(content, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
print(len(cases), "cases")
