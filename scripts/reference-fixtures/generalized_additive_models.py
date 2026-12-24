"""Generate the references checked by GeneralizedAdditiveModelPaperTests.

Predictions, effective degrees of freedom and the selected smoothing come from pyGAM. This script computes dispersion
and checks it against pyGAM for unweighted fits. It also computes frequentist and Bayesian intervals from the fitted
matrices (Wood 2017, Sec. 6.10). Only unweighted fits outside the Inverse family have a pyGAM interval cross-check.

Run from the repository root with pygam 0.12.0, scipy 1.16.3 and numpy 2.5.5 (see README.md):

    python scripts/reference-fixtures/generalized_additive_models.py
"""

import json
import os
import sys
import warnings

import numpy as np
import pygam
import scipy
from pygam import GAM, s
from scipy.interpolate import BSpline
from scipy.stats import norm, t

PINNED = {"pygam": "0.12.0", "scipy": "1.16.3", "numpy": "2.5.5"}
OUT = os.path.join(os.path.dirname(__file__), "..", "..", "tests", "AiDotNet.Tests", "ModelFamilyTests", "Regression",
                   "ReferenceData", "generalized_additive_models.json")

FAMILIES = {  # pyGAM's name, variance, whether the dispersion is known
    "Normal": ("normal", np.ones_like, False),
    "Poisson": ("poisson", lambda m: m, True),
    "Gamma": ("gamma", lambda m: m ** 2, False),
    "InverseGaussian": ("inv_gauss", lambda m: m ** 3, False),
    "Binomial": ("binomial", lambda m: m * (1 - m), True)}
LINKS = {  # pyGAM's name, inverse, derivative
    "Identity": ("identity", lambda e: e, np.ones_like),
    "Log": ("log", np.exp, lambda m: 1 / m),
    "Logit": ("logit", lambda e: 1 / (1 + np.exp(-e)), lambda m: 1 / (m * (1 - m))),
    "Inverse": ("inverse", lambda e: 1 / e, lambda m: -1 / m ** 2)}
AUTOMATIC = {"Normal": "Identity", "Binomial": "Logit"}


def basis(v, low, high, splines, degree):
    """B-splines on equal intervals of [low, high], continued along their tangents outside."""
    intervals = splines - degree
    position = (v - low) / (high - low) * intervals
    inside = np.clip(position, 0, intervals)
    b = BSpline(np.arange(-degree, intervals + degree + 1.0), np.eye(splines), degree)
    return b(inside) + (position - inside)[:, None] * b.derivative()(inside)


def main():
    versions = {"pygam": pygam.__version__, "scipy": scipy.__version__, "numpy": np.__version__}
    if versions != PINNED:
        sys.exit(f"Pinned versions required {PINNED}; found {versions}")
    warnings.simplefilter("ignore")
    rng = np.random.default_rng(3)
    n = 80
    x = np.column_stack([rng.uniform(0, 5, n), rng.normal(100, 10, n)]).round(6)
    curve = np.sin(x[:, 0]) + 0.003 * (x[:, 1] - 100) ** 2
    targets = {
        "Normal": (curve + rng.normal(0, 0.2, n)).round(6),
        "Poisson": rng.poisson(np.exp(0.5 * curve + 0.5)).astype(float),
        "Gamma": (np.exp(0.5 * curve) * rng.gamma(5, 0.2, n)).round(6) + 0.001,
        "InverseGaussian": (np.exp(0.5 * curve) * rng.gamma(20, 0.05, n)).round(6),
        "Binomial": (rng.uniform(size=n) < 1 / (1 + np.exp(-curve))).astype(float)}
    weights = rng.choice([0.5, 1.0, 2.0], n)
    at = np.vstack([x[:12] + [0.1, -1.0], [[-1.0, 100.0], [6.0, 100.0], [2.0, 60.0], [2.0, 150.0]]]).round(6)
    low, high = x.min(axis=0), x.max(axis=0)

    cases = []
    settings = [(d, "Automatic", 20, 3, 0.6, w) for d in FAMILIES for w in (False, True)]
    settings += [(d, "Automatic", 12, 3, None, False) for d in FAMILIES]
    settings += [("Normal", "Automatic", 8, 2, 10.0, False), ("Normal", "Automatic", 9, 1, 0.05, False),
                 ("Gamma", "Inverse", 8, 3, 500.0, False), ("Poisson", "Identity", 8, 3, 50.0, False)]
    for distribution, link, splines, degree, smoothing, weighted in settings:
        w = weights if weighted else np.ones(n)
        y = targets[distribution]
        name, variance, known = FAMILIES[distribution]
        used = AUTOMATIC.get(distribution, "Log") if link == "Automatic" else link
        link_name, inverse, derivative = LINKS[used]
        gam = GAM(s(0, n_splines=splines, spline_order=degree) + s(1, n_splines=splines, spline_order=degree),
                  distribution=name, link=link_name, max_iter=100, tol=1e-9)
        if smoothing is None:
            gam.gridsearch(x, y, weights=w, progress=False)
        else:
            gam.set_params(lam=smoothing)
            gam.fit(x, y, weights=w)
        lam = float(gam.lam[0][0])
        mean = gam.predict_mu(x)

        # The matrices at the fit.
        b = np.column_stack([basis(x[:, j], low[j], high[j], splines, degree) for j in range(2)])
        new = np.column_stack([basis(at[:, j], low[j], high[j], splines, degree) for j in range(2)])
        work = w / (variance(mean) * derivative(mean) ** 2)
        centre = np.average(b, axis=0, weights=work)
        differences = np.diff(np.eye(splines), 2, axis=0)
        null = np.kron(np.eye(2), np.ones((splines, 1)))
        penalty = lam * np.kron(np.eye(2), differences.T @ differences)
        information = (b - centre).T @ ((b - centre) * work[:, None])
        inverted = np.linalg.inv(information + penalty + null @ null.T)
        freedom = 1.0 + np.trace(inverted @ information)
        assert abs(freedom - gam.statistics_["edof"]) < 1e-4, (distribution, freedom, gam.statistics_["edof"])
        dispersion = 1.0 if known else float((w * (y - mean) ** 2 / variance(mean)).sum() / (w.sum() - freedom))
        if not weighted:
            assert abs(dispersion - gam.statistics_["scale"] ** 2) < 1e-4 * dispersion
        predictions = gam.predict_mu(at)
        eta = {"Identity": lambda m: m, "Log": np.log, "Logit": lambda m: np.log(m / (1 - m)), "Inverse": lambda m: 1 / m}[used](
            predictions)

        def interval(covariance, degrees):
            spread = np.sqrt(dispersion * (1 / work.sum() + np.einsum("ij,jk,ik->i", new - centre, covariance, new - centre)))
            quantile = norm.ppf(0.95) if known else t.ppf(0.95, degrees)
            ends = np.array([inverse(eta - quantile * spread), inverse(eta + quantile * spread)])
            return ends[::-1] if used == "Inverse" else ends

        if not weighted and used != "Inverse":
            frequentist = interval(inverted @ information @ inverted, n - freedom)
            official = gam.confidence_intervals(at, width=0.9)
            assert np.abs(frequentist - official.T).max() < 1e-4 * np.abs(official).max(), (distribution, frequentist - official.T)
        lower, upper = interval(inverted, w.sum() - freedom)

        cases.append({"distribution": distribution, "link": link, "splines": splines, "degree": degree, "smoothing": smoothing,
                      "weighted": weighted, "chosen": lam, "freedom": float(gam.statistics_["edof"]), "dispersion": dispersion,
                      "predictions": predictions.tolist(), "lower": lower.tolist(), "upper": upper.tolist()})

    out = {"versions": versions, "x": x.tolist(), "at": at.tolist(), "weights": weights.tolist(),
           "targets": {k: v.tolist() for k, v in targets.items()}, "cases": cases}
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    print(len(cases), "cases; chosen", {c["distribution"]: c["chosen"] for c in cases if c["smoothing"] is None})


if __name__ == "__main__":
    main()
