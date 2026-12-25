"""Generate the references checked by GeneralizedLinearModelReferenceTests.

Poisson, gamma, inverse Gaussian and Tweedie regression: scikit-learn's PoissonRegressor, GammaRegressor and
TweedieRegressor with their L2 penalty, and statsmodels' GLM for every link function, the dispersion and the L1 penalty.
Negative binomial regression: statsmodels' NegativeBinomial (dispersion estimated) and GLM (dispersion fixed). All with and
without an intercept and row weights, on features that are neither centred nor scaled.

Run from the repository root with scikit-learn 1.10.0, statsmodels 0.15.0 and numpy 2.5.5 (see README.md):

    python scripts/reference-fixtures/generalized_linear_models.py
"""

import json
import os
import sys
import warnings

import numpy as np
import sklearn
import statsmodels
import statsmodels.api as sm
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import GammaRegressor, PoissonRegressor, TweedieRegressor

PINNED = {"sklearn": "1.10.0", "statsmodels": "0.15.0", "numpy": "2.5.5"}
OUT = os.path.join(os.path.dirname(__file__), "..", "..", "tests", "AiDotNet.Tests", "ModelFamilyTests", "Regression",
                   "ReferenceData", "generalized_linear_models.json")
LINKS = sm.families.links


def data():
    rng = np.random.default_rng(7)
    n = 60
    x = np.column_stack([rng.uniform(0.5, 3.0, n), 20.0 + 5.0 * rng.normal(size=n), rng.uniform(0.0, 0.02, n)]).round(6)
    mean = np.exp(0.3 + 0.4 * x[:, 0] - 0.02 * x[:, 1] + 30.0 * x[:, 2])
    counts = rng.poisson(mean).astype(float)
    spread = rng.negative_binomial(2.0, 2.0 / (2.0 + 3.0 * mean)).astype(float)
    positive = (mean * rng.gamma(4.0, 0.25, n)).round(6) + 0.01
    amounts = np.where(rng.uniform(size=n) < 0.3, 0.0, positive)
    weights = rng.choice([0.0, 0.5, 1.0, 2.0, 3.5], n)
    # Little noise around 1 / mu^2 = linear: statsmodels doesn't converge with this link on the wilder targets.
    mild = ((0.2 + 0.1 * x[:, 0] + 0.01 * x[:, 1] + 5.0 * x[:, 2]) ** -0.5 * rng.gamma(100.0, 0.01, n)).round(6)
    return x, {"counts": counts, "spread": spread, "positive": positive, "amounts": amounts, "mild": mild}, weights


def case(**values):
    return values


def fit_glm(x, y, family, intercept, weights):
    exog = np.column_stack([np.ones(len(y)), x]) if intercept else x
    model = sm.GLM(y, exog, family=family, freq_weights=weights)
    start = None
    if intercept:
        start = np.zeros(exog.shape[1])
        # For the inverse Gamma link the first working response is eta * (2 - y * eta).
        # Starting at the largest response keeps it positive, even on the weighted data.
        inverse_gamma = isinstance(family, sm.families.Gamma) and isinstance(family.link, LINKS.InversePower)
        start[0] = family.link(y.max() if inverse_gamma else np.average(y, weights=weights))
    fit = model.fit(start_params=start, maxiter=2000, tol=1e-14, tol_criterion="params", scale="X2")
    params = np.asarray(fit.params)
    means = np.asarray(fit.fittedvalues)
    if not np.all(np.isfinite(means)) or (not isinstance(family, sm.families.Gaussian) and np.any(means <= 0)):
        raise ValueError(f"Invalid fitted means for {family}, intercept={intercept}, minimum={means.min()}")
    residual = np.abs(model.score(params, scale=1.0) / np.linalg.norm(exog, axis=0)).max()
    if not residual < 1e-7 or not np.isfinite(fit.scale):
        raise ValueError(f"Invalid GLM fit for {family}, intercept={intercept}, scaled score={residual}")
    return params, float(fit.scale)


def log_link_residual(model, x, y, weights, power):
    """Scaled score of a log-link Tweedie fit including the penalty on slopes only."""
    means = model.predict(x)
    score = weights * (means - y) * means ** (1.0 - power)
    gradient = x.T @ score + model.alpha * weights.sum() * model.coef_
    residual = np.abs(gradient / np.linalg.norm(x, axis=0)).max()
    if model.fit_intercept:
        residual = max(residual, abs(score.sum()) / np.sqrt(len(y)))
    return residual


def check_poisson_kkt(exog, y, params, penalties, l1_ratio):
    """Check the subgradient of mean negative log likelihood plus the elastic-net penalty."""
    gradient = exog.T @ (np.exp(exog @ params) - y) / len(y) + (1.0 - l1_ratio) * penalties * params
    bound = l1_ratio * penalties
    residual = np.where(params == 0.0, np.maximum(np.abs(gradient) - bound, 0.0),
                        np.abs(gradient + bound * np.sign(params)))
    if not residual.max() < 1e-7:
        raise ValueError(f"Poisson penalty KKT residual {residual.max()} at L1 ratio {l1_ratio}")


def main():
    versions = {"sklearn": sklearn.__version__, "statsmodels": statsmodels.__version__, "numpy": np.__version__}
    if versions != PINNED:
        sys.exit(f"Pinned versions required {PINNED}; found {versions}")
    warnings.simplefilter("error", ConvergenceWarning)
    x, targets, weights = data()
    cases = []

    def split(params, intercept):
        params = np.asarray(params, dtype=float)
        return (params[1:].tolist(), float(params[0])) if intercept else (params.tolist(), 0.0)

    # scikit-learn: alpha times the sum of the weights is the L2 strength.
    for weighted in (False, True):
        w = weights if weighted else np.ones(len(x))
        for intercept in (True, False):
            for alpha in (0.01, 1.0):
                for model, target, power, make in (
                        ("Poisson", "counts", 1.0, PoissonRegressor),
                        ("Gamma", "positive", 2.0, GammaRegressor),
                        ("InverseGaussian", "positive", 3.0, lambda **k: TweedieRegressor(power=3, link="log", **k)),
                        ("Tweedie", "amounts", 1.5, lambda **k: TweedieRegressor(power=1.5, link="log", **k)),
                        ("Tweedie", "amounts", 0.0, lambda **k: TweedieRegressor(power=0, link="log", **k))):
                    # Gaussian and inverse Gaussian log links can have negative pointwise curvature.
                    # Start those fits with L-BFGS. It can stop on a small change in loss while the
                    # scaled score is still large, so refine such fits with Newton from that point.
                    solver = "lbfgs" if power in (0.0, 3.0) else "newton-cholesky"
                    m = make(alpha=alpha, fit_intercept=intercept, solver=solver, tol=1e-13, max_iter=10000)
                    m.fit(x, targets[target], sample_weight=w)
                    residual = log_link_residual(m, x, targets[target], w, power)
                    if solver == "lbfgs" and residual >= 1e-7:
                        m.set_params(warm_start=True, solver="newton-cholesky").fit(x, targets[target], sample_weight=w)
                        residual = log_link_residual(m, x, targets[target], w, power)
                    if not residual < 1e-7:
                        raise ValueError(f"Invalid {model} fit at power={power}, alpha={alpha}, scaled score={residual}")
                    cases.append(case(source="sklearn", model=model, target=target, power=power, link="Log", l1=0.0,
                                      l2=alpha * float(w.sum()), weighted=weighted, intercept=intercept, alpha=None,
                                      coefficients=m.coef_.tolist(), interceptValue=float(m.intercept_), dispersion=None))

            # statsmodels: every link, unpenalized, with the dispersion.
            for model, target, power, link, family, factor in (
                    ("Poisson", "counts", 1.0, "Log", sm.families.Poisson(), 1.0),
                    ("Gamma", "positive", 2.0, "Log", sm.families.Gamma(LINKS.Log()), 1.0),
                    ("Gamma", "positive", 2.0, "Inverse", sm.families.Gamma(LINKS.InversePower()), 1.0),
                    ("Gamma", "positive", 2.0, "Identity", sm.families.Gamma(LINKS.Identity()), 1.0),
                    ("InverseGaussian", "positive", 3.0, "Log", sm.families.InverseGaussian(LINKS.Log()), 1.0),
                    ("InverseGaussian", "mild", 3.0, "InverseSquared", sm.families.InverseGaussian(), -0.5),
                    ("InverseGaussian", "mild", 3.0, "Inverse", sm.families.InverseGaussian(LINKS.InversePower()), 1.0),
                    ("InverseGaussian", "positive", 3.0, "Identity", sm.families.InverseGaussian(LINKS.Identity()), 1.0),
                    ("Tweedie", "amounts", 1.5, "Log", sm.families.Tweedie(LINKS.Log(), var_power=1.5), 1.0),
                    ("Tweedie", "amounts", 1.5, "Power", sm.families.Tweedie(LINKS.Power(-0.5), var_power=1.5), 1.0),
                    # With weights, statsmodels leaves the positive mean domain for the zero-inflated
                    # amounts, both with and without an intercept. Exercise both fits on the mild target.
                    ("Tweedie", "mild" if weighted else "amounts", 1.5, "Identity", sm.families.Tweedie(LINKS.Identity(), var_power=1.5), 1.0),
                    ("Tweedie", "counts", 1.0, "Power", sm.families.Poisson(), 1.0),
                    ("Tweedie", "positive", 2.0, "Power", sm.families.Gamma(LINKS.InversePower()), 1.0),
                    ("Tweedie", "amounts", 0.0, "Identity", sm.families.Gaussian(), 1.0)):
                name = f"{model} {power} {link} intercept={intercept} weighted={weighted}"
                try:
                    params, scale = fit_glm(x, targets[target], family, intercept, w)
                except (AssertionError, ValueError, FloatingPointError, np.linalg.LinAlgError) as error:
                    raise RuntimeError(f"Missing required reference fit: {name}") from error
                coefficients, value = split(params * factor, intercept)
                cases.append(case(source="statsmodels", model=model, target=target, power=power, link=link, l1=0.0, l2=0.0,
                                  weighted=weighted, intercept=intercept, alpha=None, coefficients=coefficients,
                                  interceptValue=value, dispersion=None if model == "Poisson" else scale))

            # Negative binomial with a fixed dispersion.
            for alpha in (0.3, 1.0):
                params, _ = fit_glm(x, targets["spread"], sm.families.NegativeBinomial(alpha=alpha), intercept, w)
                coefficients, value = split(params, intercept)
                cases.append(case(source="statsmodels", model="NegativeBinomial", target="spread", power=1.0, link="Log",
                                  l1=0.0, l2=0.0, weighted=weighted, intercept=intercept, alpha=alpha,
                                  coefficients=coefficients, interceptValue=value, dispersion=alpha))

    # Negative binomial with an estimated dispersion; statsmodels has no weights here, so whole weights repeat the rows.
    whole = np.array([i % 4 for i in range(len(x))])
    for repeats in (np.ones(len(x), dtype=int), whole):
        for intercept in (True, False):
            rows = np.repeat(np.arange(len(x)), repeats)
            exog = np.column_stack([np.ones(len(rows)), x[rows]]) if intercept else x[rows]
            model = sm.NegativeBinomial(targets["spread"][rows], exog)
            fit = model.fit(maxiter=2000, disp=0, method="bfgs", gtol=1e-6)
            params = np.asarray(fit.params)
            for _ in range(50):
                params = params - np.linalg.solve(model.hessian(params), model.score(params))
            assert np.abs(model.score(params) / np.append(np.linalg.norm(exog, axis=0), 1.0)).max() < 1e-9
            coefficients, value = split(params[:-1], intercept)
            cases.append(case(source="statsmodels", model="NegativeBinomial", target="spread", power=1.0, link="Log", l1=0.0,
                              l2=0.0, weighted=bool(repeats.max() > 1), intercept=intercept, alpha=None,
                              coefficients=coefficients, interceptValue=value, dispersion=float(params[-1])))

    # The L1 penalty: statsmodels divides the log-likelihood by the number of rows.
    for l1_ratio in (1.0, 0.5):
        for strength in (0.05, 0.3):
            exog = np.column_stack([np.ones(len(x)), x])
            penalties = np.array([0.0, strength, strength, strength])
            # A zero start can discard a feature before coordinate descent revisits it. Begin
            # with all coefficients fitted and verify the inactive coordinates independently.
            poisson = sm.GLM(targets["counts"], exog, family=sm.families.Poisson())
            fit = poisson.fit_regularized(
                alpha=penalties, L1_wt=l1_ratio, maxiter=100000, cnvrg_tol=1e-13, zero_tol=1e-10,
                start_params=poisson.fit().params)
            check_poisson_kkt(exog, targets["counts"], fit.params, penalties, l1_ratio)
            coefficients, value = split(fit.params, True)
            cases.append(case(source="statsmodels", model="Poisson", target="counts", power=1.0, link="Log",
                              l1=len(x) * strength * l1_ratio, l2=len(x) * strength * (1.0 - l1_ratio), weighted=False,
                              intercept=True, alpha=None, coefficients=coefficients, interceptValue=value, dispersion=None))

    # 40 scikit-learn, 56 GLMs, 8 fixed and 4 estimated negative binomial, 4 elastic-net fits.
    if len(cases) != 112:
        raise RuntimeError(f"Expected 112 reference fits, got {len(cases)}")
    out = {"versions": versions, "x": x.tolist(), "weights": weights.tolist(), "repeats": whole.tolist(),
           "targets": {name: y.tolist() for name, y in targets.items()}, "cases": cases}
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1, allow_nan=False)
        f.write("\n")
    print(len(cases), "reference fits checked")


if __name__ == "__main__":
    main()
