"""Generate the logistic regression references checked by LogisticRegressionReferenceTests.

Fits scikit-learn's LogisticRegression on small datasets that are hard in one way each: features far from zero, a
constant feature, collinear features, more features than rows, features of very different scale, and three classes with
labels that are not 0..K-1. The settings cover the penalties, no penalty, no intercept, class weights and sample weights.

Run from the repository root with scikit-learn 1.10.0 and numpy 2.5.5 (see README.md in this folder):

    python -I scripts/reference-fixtures/logistic.py
"""

import json
import os
import sys
import warnings

import numpy as np
import sklearn
from sklearn.linear_model import LogisticRegression

PINNED = {"sklearn": "1.10.0", "numpy": "2.5.5"}
OUT = os.path.join(os.path.dirname(__file__), "..", "..", "tests", "AiDotNet.Tests", "ModelFamilyTests",
                   "Regression", "ReferenceData", "logistic.json")


def datasets():
    rng = np.random.default_rng(20260301)
    a, b, c = (rng.normal(size=40).round(3) for _ in range(3))
    year = np.arange(1984, 2024, dtype=float)
    noise = rng.logistic(size=40)
    two = np.where(0.15 * (year - 2003) + 1.2 * a - 0.7 * b + noise > 0.4, 7.0, 2.0)
    score = np.column_stack([0.9 * a - 0.4 * b, 0.8 * b + 0.3, -0.6 * a + 0.9 * c]) + rng.gumbel(size=(40, 3))
    three = np.array([-1.0, 0.0, 4.0])[score.argmax(axis=1)]
    wide = rng.normal(size=(12, 20)).round(3) + 2.0
    return {
        "uncentred": (np.column_stack([year, a, b]), two),
        "constantFeature": (np.column_stack([a, np.full(40, 5.0), b]), two),
        "collinear": (np.column_stack([a, 2.0 * a, b]), two),
        "unscaled": (np.column_stack([1e4 * a, 1e-2 * b, c]), two),
        "wide": (wide, np.where(wide[:, 0] - wide[:, 3] + 0.5 * wide[:, 7] > 1.0, 1.0, 0.0)),
        "threeClass": (np.column_stack([a, b + 10.0, c]), three),
    }


def settings(name):
    yield {}
    yield {"alpha": 0.01}
    yield {"alpha": 100.0}
    yield {"intercept": False}
    yield {"l1Ratio": 1.0}
    yield {"alpha": 5.0, "l1Ratio": 0.5}
    yield {"classWeight": "balanced"}
    yield {"classWeight": "custom"}
    yield {"weighted": True}
    yield {"weighted": True, "classWeight": "balanced", "l1Ratio": 0.3}
    if name in ("uncentred", "unscaled", "threeClass"):
        yield {"alpha": 0.0}


def objective(model, x, y, w, alpha, ratio):
    log_p = model.predict_log_proba(x)[np.arange(len(y)), np.searchsorted(model.classes_, y)]
    penalty = alpha * (ratio * np.abs(model.coef_).sum() + 0.5 * (1.0 - ratio) * (model.coef_ ** 2).sum())
    return float((-(w * log_p).sum() + penalty) / w.sum())


def main():
    versions = {"sklearn": sklearn.__version__, "numpy": np.__version__}
    if versions != PINNED:
        sys.exit(f"Pinned versions required {PINNED}; found {versions}")
    warnings.simplefilter("error")
    data, cases = {}, []
    for name, (x, y) in datasets().items():
        labels = np.unique(y)
        custom = {label: 0.5 + index for index, label in enumerate(labels)}
        weights = (np.arange(len(y)) % 4) * 0.75
        data[name] = {"x": x.tolist(), "y": y.tolist(), "weights": weights.tolist(),
                      "classWeights": [custom[label] for label in labels]}
        for s in settings(name):
            alpha, ratio = s.get("alpha", 1.0), s.get("l1Ratio", 0.0)
            kind, weighted = s.get("classWeight"), s.get("weighted", False)
            sample = weights if weighted else np.ones(len(y))
            model = LogisticRegression(
                alpha=alpha, l1_ratio=ratio, fit_intercept=s.get("intercept", True),
                class_weight=custom if kind == "custom" else kind,
                solver="newton-cholesky" if ratio == 0.0 else "newton-cd-gram", tol=1e-13, max_iter=10_000)
            # The solver warns when rounding stops its line search; the optimality check below decides.
            with warnings.catch_warnings():
                warnings.simplefilter("ignore")
                model.fit(x, y, sample_weight=sample)
            row = sample * sklearn.utils.class_weight.compute_sample_weight(
                model.class_weight if kind != "balanced" else dict(zip(labels, sklearn.utils.class_weight.compute_class_weight(
                    "balanced", classes=labels, y=y, sample_weight=sample))), y)
            residual = model.predict_proba(x) - (y[:, None] == labels)
            if len(labels) == 2:
                residual = residual[:, 1:]
            gradient = (row[:, None] * residual).T @ x + alpha * (1.0 - ratio) * model.coef_
            l1 = alpha * ratio
            slack = np.where(model.coef_ != 0.0, np.abs(gradient + l1 * np.sign(model.coef_)),
                             np.maximum(np.abs(gradient) - l1, 0.0))
            violation = (slack / np.abs(x).max(axis=0) / row.sum()).max()
            assert violation < 1e-9, (name, s, violation)
            cases.append({
                "dataset": name, "alpha": alpha, "l1Ratio": ratio, "intercept": s.get("intercept", True),
                "classWeight": kind or "none", "weighted": weighted,
                # A pure L1 penalty leaves the multinomial coefficients free to shift together, and collinear or wide
                # data gives many optima; the probabilities are unique.
                "unique": not (ratio == 1.0 and name in ("collinear", "wide", "threeClass")),
                "coefficients": model.coef_.tolist(), "intercepts": np.ravel(model.intercept_).tolist(),
                "decision": model.decision_function(x[:8]).tolist(), "probabilities": model.predict_proba(x[:8]).tolist(),
                "labels": model.predict(x[:8]).tolist(), "objective": objective(model, x, y, row, alpha, ratio),
            })
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"versions": versions, "datasets": data, "cases": cases}, f)
        f.write("\n")
    print(len(cases), "cases")


if __name__ == "__main__":
    main()
