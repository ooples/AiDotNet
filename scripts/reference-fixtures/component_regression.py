"""Generate the references of PartialLeastSquaresRegressionPaperTests and PrincipalComponentRegressionPaperTests.

scikit-learn's PLSRegression and StandardScaler + PCA + LinearRegression, with their settings, and with Ridge or Lasso on
the component scores. Whole-number row weights are checked as repeated rows. scikit-learn always centres, so the fits
without an intercept follow the published equations in numpy.

Run from the repository root with scikit-learn 1.10.0 and numpy 2.5.5 (see README.md in this folder):

    python -I scripts/reference-fixtures/component_regression.py
"""

import json
import os
import sys

import numpy as np
import sklearn
from sklearn.cross_decomposition import PLSRegression
from sklearn.decomposition import PCA
from sklearn.linear_model import Lasso, LinearRegression, Ridge
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

PINNED = {"sklearn": "1.10.0", "numpy": "2.5.5"}
OUT = os.path.join(os.path.dirname(__file__), "..", "..", "tests", "AiDotNet.Tests", "ModelFamilyTests",
                   "Regression", "ReferenceData", "component_regression.json")


def datasets():
    rng = np.random.default_rng(20261224)
    hidden = rng.normal(size=(30, 2))
    mixed = np.column_stack([
        2000.0 + 5.0 * hidden[:, 0], 1e3 * (hidden[:, 0] + 0.3 * hidden[:, 1]), 1e-3 * hidden[:, 1],
        hidden[:, 0] - hidden[:, 1], np.zeros(30)]) + rng.normal(size=(30, 5)) * [1.0, 100.0, 1e-4, 0.1, 1.0]
    target = 7.0 + 3.0 * hidden[:, 0] - hidden[:, 1] + 0.2 * rng.normal(size=30)
    wide = 4.0 + rng.normal(size=(6, 9))
    constant = np.column_stack([mixed[:, 0], np.full(30, 0.1), mixed[:, 3]])
    return {
        "mixed": (mixed, target),
        "wide": (wide, wide[:, 0] - 2.0 * wide[:, 3]),
        "constantFeature": (constant, target),
        "tinyTarget": (mixed, 1e-9 * target),
    }


def last_step(l1, l2, rows):
    if l1:
        return Lasso(alpha=l1 / rows, tol=1e-14, max_iter=100_000)
    return Ridge(alpha=l2) if l2 else LinearRegression()


class PlsThen:
    def __init__(self, components, scale, last):
        self.pls = PLSRegression(n_components=components, scale=scale)
        self.last = last

    def fit(self, x, y):
        self.pls.fit(x, y)
        self.last.fit(self.pls.transform(x), y)
        return self

    def predict(self, x):
        return self.last.predict(self.pls.transform(x))


def through_origin(model, x, y, components, scale):
    """Both methods without centring: PLS as Krylov least squares, PCR from the singular vectors."""
    spread = np.sqrt((x ** 2).sum(0) / (len(x) - (model == "pls"))) if scale else np.ones(x.shape[1])
    z = x / spread
    if model == "pls":
        # PLS with one target is least squares within span{X'y, (X'X)X'y, ...}.
        basis = np.empty((x.shape[1], 0))
        vector = z.T @ y
        for _ in range(components):
            vector = vector - basis @ (basis.T @ vector)
            vector = vector - basis @ (basis.T @ vector)
            vector /= np.linalg.norm(vector)
            basis = np.column_stack([basis, vector])
            vector = z.T @ (z @ vector)
    else:
        basis = np.linalg.svd(z, full_matrices=False)[2][:components].T
    return basis @ np.linalg.lstsq(z @ basis, y, rcond=None)[0] / spread


def importances(pls):
    explained = pls.y_loadings_[0] ** 2 * (pls.x_scores_ ** 2).sum(0)
    return np.sqrt(len(pls.x_weights_) * (pls.x_weights_ ** 2 @ explained) / explained.sum())


def main():
    versions = {"sklearn": sklearn.__version__, "numpy": np.__version__}
    if versions != PINNED:
        sys.exit(f"Expected {PINNED}, found {versions}.")
    data = datasets()
    cases = []

    def add(model, name, components=0, ratio=0.95, scale=True, l1=0.0, l2=0.0, intercept=True, weighted=False):
        x, y = data[name]
        weights = np.arange(len(x)) % 3
        fit_x, fit_y = (np.repeat(x, weights, 0), np.repeat(y, weights)) if weighted else (x, y)
        case = {"model": model, "dataset": name, "components": components, "ratio": ratio, "scale": scale,
                "l1": l1, "l2": l2, "intercept": intercept, "weights": weights.tolist() if weighted else None}
        if not intercept:
            case["predictions"] = (x @ through_origin(model, x, y, components, scale)).tolist()
        elif model == "pls":
            fit = PlsThen(components, scale, last_step(l1, l2, len(fit_x))).fit(fit_x, fit_y)
            case["predictions"] = fit.predict(x).tolist()
            if not (l1 or l2):
                np.testing.assert_allclose(case["predictions"], fit.pls.predict(x).ravel(), rtol=1e-9, atol=1e-12)
                case["importances"] = importances(fit.pls).tolist()
        else:
            pca = PCA(n_components=components or (None if ratio == 1.0 else ratio), svd_solver="full")
            steps = ([StandardScaler()] if scale else []) + [pca, last_step(l1, l2, len(fit_x))]
            case["predictions"] = make_pipeline(*steps).fit(fit_x, fit_y).predict(x).tolist()
            case["fittedComponents"] = int(pca.n_components_)
        cases.append(case)

    for components in (1, 2, 3, 5):
        add("pls", "mixed", components)
        add("pcr", "mixed", components)
    for model in ("pls", "pcr"):
        for name, components in (("wide", 2), ("wide", 4), ("constantFeature", 2), ("tinyTarget", 2)):
            add(model, name, components)
        add(model, "mixed", 2, scale=False)
        add(model, "mixed", 3, l2=2.0)
        add(model, "mixed", 3, l1=1.5)
        add(model, "mixed", 2, intercept=False)
        add(model, "mixed", 2, scale=False, intercept=False)
        add(model, "mixed", 2, weighted=True)
    add("pcr", "mixed", 2, l2=2.0, weighted=True)
    for ratio in (0.95, 0.5, 0.999, 1.0):
        add("pcr", "mixed", ratio=ratio)

    result = {"versions": versions,
              "datasets": {name: {"x": x.tolist(), "y": y.tolist()} for name, (x, y) in data.items()}, "cases": cases}
    with open(OUT, "w", encoding="utf-8", newline="\n") as file:
        json.dump(result, file, indent=1)
        file.write("\n")


if __name__ == "__main__":
    main()
