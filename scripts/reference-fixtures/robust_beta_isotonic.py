"""Generate the robust, beta and isotonic regression references checked by RobustBetaIsotonicReferenceTests.

Covers what the shared regression fixture leaves out: statsmodels' RLM with every weight function at its own default
constant, with and without an intercept; statsmodels' BetaModel with every link; and scikit-learn's isotonic
prediction between, on and outside the training points.

Run from the repository root with statsmodels 0.15.0, scikit-learn 1.10.0 and numpy 2.5.5 (see README.md):

    python -I scripts/reference-fixtures/robust_beta_isotonic.py
"""

import json
import os
import sys

import numpy as np
import sklearn
import statsmodels
import statsmodels.api as sm
from sklearn.isotonic import IsotonicRegression
from statsmodels.genmod.families import links
from statsmodels.othermod.betareg import BetaModel

PINNED = {"statsmodels": "0.15.0", "sklearn": "1.10.0", "numpy": "2.5.5"}
OUT = os.path.join(os.path.dirname(__file__), "..", "..", "tests", "AiDotNet.Tests", "ModelFamilyTests",
                   "Regression", "ReferenceData", "robust_beta_isotonic.json")


def robust(rng):
    x = rng.normal(size=(60, 2)).round(4)
    y = (1.5 + x @ np.array([2.0, -1.0]) + 0.3 * rng.normal(size=60)).round(4)
    y[::9] += 12.0  # seven gross outliers
    norms = {"Huber": sm.robust.norms.HuberT, "Bisquare": sm.robust.norms.TukeyBiweight,
             "Andrews": sm.robust.norms.AndrewWave}
    cases = []
    for name, norm in norms.items():
        for intercept in (True, False):
            design = sm.add_constant(x) if intercept else x
            fit = sm.RLM(y, design, M=norm()).fit(tol=1e-13, maxiter=1000)
            # The tolerance is below rounding, so check the solution itself: another reweighting step must not move it.
            residual = y - design @ fit.params
            root = np.sqrt(norm().weights(residual / sm.robust.scale.mad(residual, center=0)))
            again = np.linalg.lstsq(design * root[:, None], y * root, rcond=None)[0]
            assert np.abs(again - fit.params).max() < 1e-10, (name, again, fit.params)
            b = fit.params
            cases.append({"weightFunction": name, "intercept": intercept, "interceptValue": float(b[0]) if intercept else 0.0,
                          "coefficients": b[1:].tolist() if intercept else b.tolist()})
    return {"x": x.tolist(), "y": y.tolist(), "cases": cases}


def beta(rng):
    x = rng.uniform(-1.0, 1.0, size=300).round(4)
    cases = []
    for name, link, b in (("Logit", links.Logit(), (0.3, 0.8)), ("Probit", links.Probit(), (0.2, 0.5)),
                          ("CLogLog", links.CLogLog(), (-0.5, 0.4)), ("Log", links.Log(), (-1.0, 0.3))):
        mu = link.inverse(b[0] + b[1] * x)
        y = rng.beta(mu * 18.0, (1.0 - mu) * 18.0).round(6)
        fit = BetaModel(y, sm.add_constant(x), link=link).fit(method="bfgs", maxiter=5000, gtol=1e-9, disp=0)
        fit = BetaModel(y, sm.add_constant(x), link=link).fit(start_params=fit.params, method="newton", maxiter=200,
                                                               tol=1e-12, disp=0)
        gradient = np.abs(fit.model.score(fit.params)).max()
        assert gradient < 1e-5, (name, gradient)
        cases.append({"link": name, "y": y.tolist(), "interceptValue": float(fit.params[0]),
                      "slope": float(fit.params[1]), "precision": float(np.exp(fit.params[2]))})
    return {"x": x.tolist(), "cases": cases}


def isotonic():
    x = np.array([1.0, 2.0, 3.0, 10.0, 4.0, 4.0, 5.0, 7.0])
    y = np.array([1.0, 2.0, 1.5, 10.0, 3.0, 5.0, 2.5, 8.0])
    at = np.array([-3.0, 1.0, 1.4, 2.0, 2.5, 3.5, 4.0, 4.5, 6.0, 6.6, 9.99, 10.0, 50.0])
    model = IsotonicRegression(out_of_bounds="clip").fit(x, y)
    return {"x": x.tolist(), "y": y.tolist(), "at": at.tolist(), "predictions": model.predict(at).tolist()}


def main():
    versions = {"statsmodels": statsmodels.__version__, "sklearn": sklearn.__version__, "numpy": np.__version__}
    if versions != PINNED:
        sys.exit(f"Pinned versions required {PINNED}; found {versions}")
    rng = np.random.default_rng(20260102)
    out = {"versions": versions, "robust": robust(rng), "beta": beta(rng), "isotonic": isotonic()}
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    for c in out["robust"]["cases"]:
        print(c)
    for c in out["beta"]["cases"]:
        print({k: v for k, v in c.items() if k != "y"})
    print(out["isotonic"]["predictions"])


if __name__ == "__main__":
    main()
