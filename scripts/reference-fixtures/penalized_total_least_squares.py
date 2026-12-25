"""Generate the references checked by OrthogonalRegressionPaperTests.

Total least squares with a squared L2 penalty (Beck and Ben-Tal 2006): the minimum of
1/2 ||y - Xb||^2 / (1 + ||b||^2) + strength/2 ||b||^2 on the centred data of linear_models.py, standardized or not. SciPy
minimizes the objective from many starting points and its root finder sharpens the best result on the gradient, so the
values do not depend on the reduction to one variable that the library uses.

With collinear or constant features the objective ignores some directions of b except in ||b||, so it can be lowered by a
coefficient of either sign that says nothing about the data. As usual for total least squares without a unique solution
(Van Huffel and Vandewalle 1991), b is therefore sought among the combinations of the rows of X only.

Run from the repository root with scipy 1.18.1 and numpy 2.5.5 (see README.md):

    python scripts/reference-fixtures/penalized_total_least_squares.py
"""

import json
import os
import sys

import numpy as np
import scipy
from scipy.optimize import minimize, root

PINNED = {"scipy": "1.18.1", "numpy": "2.5.5"}
DATA = os.path.join(os.path.dirname(__file__), "..", "..", "tests", "AiDotNet.Tests", "ModelFamilyTests", "Regression",
                    "ReferenceData")
STARTS = 60


def objective(b, x, y, strength):
    r = y - x @ b
    return 0.5 * (r @ r) / (1 + b @ b) + 0.5 * strength * (b @ b)


def gradient(b, x, y, strength):
    r = y - x @ b
    norm = 1 + b @ b
    return -(x.T @ r) / norm - (r @ r) * b / norm ** 2 + strength * b


def solve(x, y, strength):
    _, singular, axes = np.linalg.svd(x, full_matrices=False)
    axes = axes[singular > 1e-10 * singular.max()]
    z, slope = minimum(x @ axes.T, y, strength)
    return axes.T @ z, slope


def minimum(x, y, strength):
    rng = np.random.default_rng(7)
    ridge = np.linalg.solve(x.T @ x + strength * np.eye(x.shape[1]), x.T @ y)
    size = max(1.0, np.abs(ridge).max())
    starts = [np.zeros(x.shape[1]), ridge] + [size * rng.normal(size=x.shape[1]) * 3 for _ in range(STARTS)]
    best = min((minimize(objective, s, args=(x, y, strength), jac=gradient, method="BFGS", options={"gtol": 1e-10, "maxiter": 5000})
                for s in starts), key=lambda result: result.fun).x
    sharp = root(gradient, best, args=(x, y, strength), method="hybr", tol=1e-15).x
    if np.abs(sharp - best).max() > 1e-3 * size or objective(sharp, x, y, strength) > objective(best, x, y, strength) * (1 + 1e-12):
        sys.exit("The root finder left the minimum.")
    return sharp, float(np.abs(gradient(sharp, x, y, strength)).max())


def main():
    versions = {"scipy": scipy.__version__, "numpy": np.__version__}
    if versions != PINNED:
        sys.exit(f"Pinned versions required {PINNED}; found {versions}")
    with open(os.path.join(DATA, "linear_models.json"), encoding="utf-8") as f:
        datasets = json.load(f)["datasets"]
    cases, worst = [], 0.0
    for name, scaled, strengths in (("uncentred", True, (0.1, 1.0, 50.0)), ("collinear", True, (0.5, 10.0)),
                                    ("constantFeature", True, (1.0,)), ("wide", True, (0.5, 5.0)),
                                    ("tinyTarget", True, (1.0,)), ("unscaled", True, (1.0,)),
                                    ("uncentred", False, (1.0, 50.0)), ("wide", False, (0.5,))):
        x, y = np.array(datasets[name]["x"]), np.array(datasets[name]["y"])
        mean, target_mean = x.mean(axis=0), y.mean()
        deviation = np.where(np.ptp(x, axis=0) > 0, x.std(axis=0, ddof=1), 1.0) if scaled else np.ones(x.shape[1])
        target_deviation = y.std(ddof=1) if scaled else 1.0
        for strength in strengths:
            b, slope = solve((x - mean) / deviation, (y - target_mean) / target_deviation, strength)
            worst = max(worst, slope)
            coefficients = b * target_deviation / deviation
            cases.append({"dataset": name, "scaled": scaled, "strength": strength, "coefficients": coefficients.tolist(),
                          "intercept": float(target_mean - coefficients @ mean)})
    with open(os.path.join(DATA, "penalized_total_least_squares.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump({"versions": versions, "cases": cases}, f, indent=1)
        f.write("\n")
    print(len(cases), "cases; largest gradient", worst)


if __name__ == "__main__":
    main()
