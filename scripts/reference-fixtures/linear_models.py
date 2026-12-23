"""Generate the linear-model references checked by LinearModelReferenceTests.

Fits scikit-learn's LinearRegression, Ridge, Lasso and ElasticNet, with their defaults and with other settings, on
small datasets that are hard in one way each: features far from zero, a constant feature, collinear features, more
features than rows, features of very different scale, and a target of tiny scale.

Run from the repository root with scikit-learn 1.10.0 and numpy 2.5.5 (see README.md in this folder):

    python -I scripts/reference-fixtures/linear_models.py
"""

import itertools
import json
import os
import sys

import numpy as np
import sklearn
from sklearn.linear_model import ElasticNet, Lasso, LinearRegression, Ridge

PINNED = {"sklearn": "1.10.0", "numpy": "2.5.5"}
OUT = os.path.join(os.path.dirname(__file__), "..", "..", "tests", "AiDotNet.Tests", "ModelFamilyTests",
                   "Regression", "ReferenceData", "linear_models.json")
# Coordinate descent runs to the optimum, so the C# side is compared with the solution, not with a stopping point.
TIGHT = {"tol": 1e-13, "max_iter": 100_000}


def datasets():
    rng = np.random.default_rng(20260101)
    year = np.arange(2000, 2025, dtype=float)
    noise = rng.normal(size=25).round(3)
    other = rng.normal(size=25).round(3)
    trend = (0.5 * (year - 2012) + 2.0 * other + noise).round(6)
    wide = rng.normal(size=(6, 9)).round(3) + 4.0
    return {
        "uncentred": (np.column_stack([year, other]), trend),
        "constantFeature": (np.column_stack([np.full(25, 5.0), other]), (3.0 + 2.0 * other + noise).round(6)),
        "collinear": (np.column_stack([other, 2.0 * other, noise]), trend),
        "wide": (wide, (wide[:, 0] - 2.0 * wide[:, 3]).round(6)),
        "tinyTarget": (np.column_stack([year, other]), (1e-3 * trend).round(9)),
        "unscaled": (np.column_stack([1e4 * other, 1e-2 * noise]), trend),
    }


def models():
    yield "linear", {}, LinearRegression()
    yield "linear", {"intercept": False}, LinearRegression(fit_intercept=False)
    for alpha in (1.0, 0.01, 1000.0):
        yield "ridge", {"alpha": alpha}, Ridge(alpha=alpha)
    yield "ridge", {"alpha": 2.0, "intercept": False}, Ridge(alpha=2.0, fit_intercept=False)
    for alpha in (1.0, 0.1, 1e-3):
        yield "lasso", {"alpha": alpha}, Lasso(alpha=alpha, **TIGHT)
    yield "lasso", {"alpha": 0.1, "intercept": False}, Lasso(alpha=0.1, fit_intercept=False, **TIGHT)
    for alpha, ratio in ((1.0, 0.5), (0.1, 0.2), (0.1, 1.0), (1e-3, 0.5)):
        yield "elasticNet", {"alpha": alpha, "l1Ratio": ratio}, ElasticNet(alpha=alpha, l1_ratio=ratio, **TIGHT)


def main():
    versions = {"sklearn": sklearn.__version__, "numpy": np.__version__}
    if versions != PINNED:
        sys.exit(f"Pinned versions required {PINNED}; found {versions}")
    data, cases = {}, []
    for name, (x, y) in datasets().items():
        # Uneven weights with zeros, and a sum that is not the number of rows.
        weights = (np.arange(len(y)) % 4) * 0.75
        data[name] = {"x": x.tolist(), "y": y.tolist(), "weights": weights.tolist()}
        for weighted, (kind, settings, model) in itertools.product((False, True), list(models())):
            model.fit(x, y, sample_weight=weights if weighted else None)
            pure_l1 = kind == "lasso" or settings.get("l1Ratio") == 1.0
            cases.append({
                "model": kind, "dataset": name, "weighted": weighted, "alpha": settings.get("alpha"), "l1Ratio": settings.get("l1Ratio"),
                "intercept": settings.get("intercept", True),
                # A pure L1 penalty can have many optima on collinear or wide data; only the predictions are unique.
                "unique": not (pure_l1 and name in ("collinear", "wide")),
                "coefficients": np.ravel(model.coef_).tolist(), "interceptValue": float(model.intercept_),
                "predictions": model.predict(x).tolist(),
            })
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"versions": versions, "datasets": data, "cases": cases}, f, indent=1)
        f.write("\n")
    print(len(cases), "cases")


if __name__ == "__main__":
    main()
