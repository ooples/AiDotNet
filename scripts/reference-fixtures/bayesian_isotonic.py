"""Generate the references checked by BayesianRegressionPaperTests and IsotonicRegressionPaperTests.

Bayesian regression is scikit-learn's BayesianRidge on the hard inputs of linear_models.py (uncentred, unscaled, collinear,
wide, of tiny scale, with a constant feature), with and without intercept and weights, with estimated and fixed precisions.
Isotonic regression is scikit-learn's IsotonicRegression with every direction, bounds, weights and ties.

Run from the repository root with scikit-learn 1.10.0 and numpy 2.5.5 (see README.md):

    python scripts/reference-fixtures/bayesian_isotonic.py
"""

import json
import os
import sys

import numpy as np
import sklearn
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import BayesianRidge

PINNED = {"sklearn": "1.10.0", "numpy": "2.5.5"}
DATA = os.path.join(os.path.dirname(__file__), "..", "..", "tests", "AiDotNet.Tests", "ModelFamilyTests", "Regression",
                    "ReferenceData")


def fixed(value):
    """BayesianRidge settings that hold a precision at a value: a Gamma prior with all its mass there."""
    return 1e15 * value, 1e15


def bayesian():
    with open(os.path.join(DATA, "linear_models.json"), encoding="utf-8") as f:
        datasets = json.load(f)["datasets"]
    cases = []
    for name, data in datasets.items():
        x, y, weights = (np.array(data[key]) for key in ("x", "y", "weights"))
        for weighted in (False, True):
            for intercept in (True, False):
                for prior, noise in ((None, None), (2.0, None), (None, 0.5), (2.0, 0.5)):
                    settings = {}
                    if prior is not None:
                        settings["lambda_1"], settings["lambda_2"] = fixed(prior)
                        settings["lambda_init"] = prior
                    if noise is not None:
                        settings["alpha_1"], settings["alpha_2"] = fixed(noise)
                        settings["alpha_init"] = noise
                    m = BayesianRidge(fit_intercept=intercept, **settings).fit(x, y, sample_weight=weights if weighted else None)
                    at = x + 0.25
                    mean, deviation = m.predict(at, return_std=True)
                    cases.append({
                        "dataset": name, "weighted": weighted, "intercept": intercept, "prior": prior, "noise": noise,
                        "iterations": int(m.n_iter_), "priorPrecision": float(m.lambda_), "noisePrecision": float(m.alpha_),
                        "coefficients": m.coef_.tolist(), "interceptValue": float(m.intercept_),
                        "predictions": mean.tolist(), "variances": (deviation ** 2).tolist(),
                    })
    return cases


def isotonic():
    x = np.array([3.0, 1.0, 2.0, 10.0, 4.0, 4.0, 5.0, 7.0, 8.0, 0.5, 12.0])
    rising = np.array([1.5, 1.0, 2.0, 10.0, 3.0, 5.0, 2.5, 8.0, 7.0, 0.2, 9.0])
    weights = np.array([1.0, 0.5, 2.0, 1.0, 3.0, 0.25, 1.0, 0.0, 1.5, 0.0, 1.0])
    at = np.array([-3.0, 0.5, 0.8, 1.0, 1.4, 2.0, 2.5, 3.5, 4.0, 4.5, 6.0, 7.5, 9.99, 10.0, 11.0, 12.0, 50.0])
    cases = []
    for target, y in (("rising", rising), ("falling", (12.0 - rising).round(6))):
        for direction, increasing in (("Increasing", True), ("Decreasing", False), ("Auto", "auto")):
            for low, high in ((None, None), (2.0, 8.5), (None, 6.0)):
                for weighted in (False, True):
                    m = IsotonicRegression(increasing=increasing, y_min=low, y_max=high, out_of_bounds="clip")
                    m.fit(x, y, sample_weight=weights if weighted else None)
                    cases.append({
                        "target": target, "direction": direction, "low": low, "high": high, "weighted": weighted,
                        "minimum": float(m.X_min_), "maximum": float(m.X_max_), "predictions": m.predict(at).tolist(),
                    })
    return {"x": x.tolist(), "rising": rising.tolist(), "falling": (12.0 - rising).round(6).tolist(),
            "weights": weights.tolist(), "at": at.tolist(), "cases": cases}


def main():
    versions = {"sklearn": sklearn.__version__, "numpy": np.__version__}
    if versions != PINNED:
        sys.exit(f"Pinned versions required {PINNED}; found {versions}")
    out = {"versions": versions, "bayesian": bayesian(), "isotonic": isotonic()}
    with open(os.path.join(DATA, "bayesian_isotonic.json"), "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    print(len(out["bayesian"]), "Bayesian and", len(out["isotonic"]["cases"]), "isotonic cases; most iterations",
          max(c["iterations"] for c in out["bayesian"]))


if __name__ == "__main__":
    main()
