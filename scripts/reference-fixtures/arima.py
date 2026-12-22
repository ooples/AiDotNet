"""Writes arima_reference.json: ARIMA and SARIMAX of statsmodels 0.15.0 at the maximum of their likelihood.

    python scripts/reference-fixtures/arima.py

fit() stops its search early (at most 50 iterations, a loose tolerance), so its likelihood is maximised further here from its
result and from other starting points; the refined parameters go back into the same model, whose results are what is stored.
"""
import json
import os
import warnings

import numpy as np
import scipy
import scipy.optimize
import statsmodels
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.statespace.sarimax import SARIMAX

from exponential_smoothing import AIRLINE, values

PINNED = {"numpy": "2.5.5", "scipy": "1.18.1", "statsmodels": "0.15.0"}
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tests", "AiDotNet.Tests", "ModelFamilyTests",
                   "TimeSeries", "ReferenceData", "arima_reference.json")
STEPS = 24


def simulate(n, ar, ma, seed, mean=0.0, integrate=0, period=0, seasonal_ar=0.0):
    rng = np.random.default_rng(seed)
    e = rng.normal(0, 1, n + 400)
    x = np.zeros(n + 400)
    for t in range(max(len(ar), len(ma), period), n + 400):
        x[t] = e[t] + sum(a * x[t - 1 - i] for i, a in enumerate(ar)) + sum(m * e[t - 1 - i] for i, m in enumerate(ma))
        if period:
            x[t] += seasonal_ar * x[t - period]
    x = x[400:]
    for _ in range(integrate):
        x = np.cumsum(x)
    return np.round(mean + x, 6)


def maximum(model, starts):
    """The parameters with the highest likelihood found, and fit()'s own likelihood."""
    fitted = model.fit() if isinstance(model, ARIMA) else model.fit(disp=False)
    n = model.nobs

    def f(u):
        v = -model.loglike(u, transformed=False, includes_fixed=False) / n
        return v if np.isfinite(v) else 1e10

    base = np.asarray(model.untransform_params(np.asarray(fitted.params)), float)
    names = model.param_names
    arma = np.array([("ar." in s or "ma." in s) for s in names])
    rng = np.random.default_rng(0)
    best = None
    for k in range(starts):
        u = base.copy()
        if k:
            u[arma] = rng.uniform(-1.2, 1.2, arma.sum())
        scale = np.maximum(np.abs(base), 0.1)
        scale[arma] = 1.0
        for _ in range(4):
            r = scipy.optimize.minimize(lambda z: f(z * scale), u / scale, method="L-BFGS-B", jac="3-point",
                                        options={"maxiter": 2000, "maxfun": 100000, "ftol": 1e-16, "gtol": 1e-10})
            done = np.allclose(r.x * scale, u, rtol=1e-9, atol=1e-10)
            u = r.x * scale
            if done:
                break
        if best is None or r.fun < best[0] - 1e-13:
            best = (r.fun, u)
    return np.asarray(model.transform_params(best[1]), float), float(fitted.llf)


def case(name, y, kind, order, seasonal=(0, 0, 0, 0), trend=None, exog=None, starts=8):
    y = np.asarray(y, float)
    now = None if exog is None else exog[:len(y)]
    later = None if exog is None else exog[len(y):len(y) + STEPS]
    if kind == "ARIMA":
        model = ARIMA(y, exog=now, order=order, seasonal_order=seasonal, trend=trend)
    else:
        model = SARIMAX(y, exog=now, order=order, seasonal_order=seasonal, trend=trend)
    params, library = maximum(model, starts)
    fit = model.filter(params)
    if fit.llf < library - 1e-6:
        raise RuntimeError(f"{name}: the refinement is worse than fit()")
    forecast = fit.get_forecast(STEPS, exog=later)
    interval = np.asarray(forecast.conf_int(alpha=0.05))
    print(f"{name}: llf {fit.llf:.8f} (fit() {library:.8f}) {dict(zip(model.param_names, np.round(params, 5)))}", flush=True)
    return {"name": name, "model": kind, "series": [None if np.isnan(v) else float(v) for v in y], "order": list(order),
            "seasonal": list(seasonal), "trend": "default" if trend is None else trend,
            "exog": None if exog is None else [values(c) for c in exog[:len(y) + STEPS].T],
            "param_names": list(model.param_names), "params": values(params), "llf": float(fit.llf), "library_llf": library,
            "aic": float(fit.aic), "aicc": float(fit.aicc), "bic": float(fit.bic), "hqic": float(fit.hqic),
            "fitted": values(fit.fittedvalues), "forecast": values(forecast.predicted_mean),
            "lower95": values(interval[:, 0]), "upper95": values(interval[:, 1])}


def gaps(y, *where):
    y = np.asarray(y, float).copy()
    y[list(where)] = np.nan
    return y


def main():
    for name, module in (("numpy", np), ("scipy", scipy), ("statsmodels", statsmodels)):
        if module.__version__ != PINNED[name]:
            raise SystemExit(f"{name} {module.__version__} is installed; these references need {PINNED[name]}")
    warnings.simplefilter("ignore")
    logs = np.round(np.log(np.asarray(AIRLINE, float)), 6)
    arma = simulate(160, [0.6, 0.2], [0.4], 1, mean=30.0)
    walk = simulate(160, [0.5], [0.3], 2, mean=100.0, integrate=1)
    t = np.arange(200)
    rng = np.random.default_rng(9)
    x = np.round(np.column_stack([np.sin(t / 5.0) * 3, rng.normal(0, 1, 200)]), 6)
    withx = np.round(simulate(150, [0.7], [], 4, mean=12.0) + 1.5 * x[:150, 0] - 0.8 * x[:150, 1], 6)
    walkx = np.round(walk + 2.0 * x[:160, 0] + 0.5 * x[:160, 1], 6)
    long = np.round(simulate(400, [0.5], [], 6, mean=50.0, period=48, seasonal_ar=0.4), 6)
    cases = [
        case("ARIMA default", AIRLINE, "ARIMA", (0, 0, 0)),
        case("ARIMA (2,0,1)", arma, "ARIMA", (2, 0, 1)),
        case("ARIMA (2,0,1) no trend", arma - 30, "ARIMA", (2, 0, 1), trend="n"),
        case("ARIMA (1,0,0) line", arma + 0.05 * t[:160], "ARIMA", (1, 0, 0), trend="ct"),
        case("ARIMA (1,1,1)", walk, "ARIMA", (1, 1, 1)),
        case("ARIMA (1,1,1) drift", walk, "ARIMA", (1, 1, 1), trend="t"),
        case("ARIMA (0,2,2)", np.cumsum(walk - 100), "ARIMA", (0, 2, 2)),
        case("ARIMA (0,1,1)(0,1,1,12)", logs, "ARIMA", (0, 1, 1), (0, 1, 1, 12)),
        case("ARIMA (1,0,0) exog", withx, "ARIMA", (1, 0, 0), exog=x),
        case("ARIMA (1,1,1) exog missing", gaps(walkx, 40, 41, 90, 159), "ARIMA", (1, 1, 1), exog=x),
        case("ARIMA (2,0,0) missing", gaps(arma, 0, 17, 60, 61, 62, 150), "ARIMA", (2, 0, 0)),
        case("SARIMAX default", AIRLINE, "SARIMAX", (1, 0, 0)),
        case("SARIMAX (1,1,1)(1,0,1,12)", logs, "SARIMAX", (1, 1, 1), (1, 0, 1, 12)),
        case("SARIMAX (2,1,0)(0,1,1,12)", logs, "SARIMAX", (2, 1, 0), (0, 1, 1, 12)),
        case("SARIMAX (1,1,0) constant", walk, "SARIMAX", (1, 1, 0), trend="c"),
        case("SARIMAX (1,0,1) line", arma + 0.05 * t[:160], "SARIMAX", (1, 0, 1), trend="ct"),
        case("SARIMAX (0,1,1)(0,1,1,12) missing", gaps(logs, 30, 31, 77, 119), "SARIMAX", (0, 1, 1), (0, 1, 1, 12)),
        case("SARIMAX (1,0,0) exog", withx - 12, "SARIMAX", (1, 0, 0), exog=x),
        case("SARIMAX (1,0,0)(1,0,0,48) constant", long, "SARIMAX", (1, 0, 0), (1, 0, 0, 48), trend="c", starts=1),
    ]
    with open(OUT, "w", encoding="utf-8", newline="\n") as handle:
        json.dump({"generator": "scripts/reference-fixtures/arima.py", "versions": PINNED, "cases": cases}, handle, allow_nan=False)


if __name__ == "__main__":
    main()
