"""Reference fixtures for the time-series model family (issue #2809).

Writes tests/AiDotNet.Tests/ModelFamilyTests/TimeSeries/ReferenceData/timeseries_reference.json: real public
series with a stored train/holdout split and, for every reference estimator a test class names, the forecast of
the holdout from one or more standard estimators of that model (exact maximum likelihood, conditional sum of
squares, Hannan-Rissanen, Yule-Walker, ...) and the parameters each estimator fitted. A model passes its
reference check when every forecast step matches one of the alternatives within the case's stated tolerance.

Nothing here runs at test time. Run it with the pinned interpreter (see README.md); it refuses to write when the
library versions differ from the pinned ones, so a regenerated fixture always records what produced it.

    python -I scripts/reference-fixtures/timeseries.py           # verify the stored fixture is reproduced
    python -I scripts/reference-fixtures/timeseries.py --write   # regenerate it
"""
import argparse
import json
import math
import os
import sys
import warnings

import numpy as np
import pandas as pd
import scipy
import scipy.optimize
import scipy.signal
import sklearn
import statsmodels
import statsmodels.api as sm
import statsmodels.tsa.statespace.mlemodel
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.holtwinters import ExponentialSmoothing, SimpleExpSmoothing
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.statespace.sarimax import SARIMAX
from statsmodels.tsa.statespace.structural import UnobservedComponents
from statsmodels.tsa.statespace.varmax import VARMAX
from statsmodels.tsa.api import VAR

PINNED = {"numpy": "2.5.5", "scipy": "1.18.1", "statsmodels": "0.15.0", "scikit-learn": "1.10.0", "pandas": "3.1.2"}
FIXTURE = os.path.join("tests", "AiDotNet.Tests", "ModelFamilyTests", "TimeSeries", "ReferenceData",
                       "timeseries_reference.json")

warnings.simplefilter("ignore")

# Box & Jenkins series G, monthly international airline passengers 1949-1960 (thousands); in the public domain.
AIRLINE = [
    112, 118, 132, 129, 121, 135, 148, 148, 136, 119, 104, 118, 115, 126, 141, 135, 125, 149, 170, 170, 158, 133,
    114, 140, 145, 150, 178, 163, 172, 178, 199, 199, 184, 162, 146, 166, 171, 180, 193, 181, 183, 218, 230, 242,
    209, 191, 172, 194, 196, 196, 236, 235, 229, 243, 264, 272, 237, 211, 180, 201, 204, 188, 235, 227, 234, 264,
    302, 293, 259, 229, 203, 229, 242, 233, 267, 269, 270, 315, 364, 347, 312, 274, 237, 278, 284, 277, 317, 313,
    318, 374, 413, 405, 355, 306, 271, 306, 315, 301, 356, 348, 355, 422, 465, 467, 404, 347, 305, 336, 340, 318,
    362, 348, 363, 435, 491, 505, 404, 359, 310, 337, 360, 342, 406, 396, 420, 472, 548, 559, 463, 407, 362, 405,
    417, 391, 419, 461, 472, 535, 622, 606, 508, 461, 390, 432,
]

# Tolerances. Each is relative to the standard deviation of the training series (the scale of the forecast's
# errors), and each says why it is not zero.
TOL_CLOSED_FORM = (
    1e-6, "the estimator is closed form (least squares, Yule-Walker, Burg, Hannan-Rissanen, a fixed filter): only "
          "floating-point rounding separates the two implementations")
TOL_MLE_OPTIMIZER = (
    1e-3, "both sides maximise the same exact likelihood with quasi-Newton optimisers that stop at a gradient or "
          "improvement tolerance near 1e-5 to 1e-8; on these series a stopping point that close to the optimum "
          "moves the forecast by well under 1e-3 standard deviations")
TOL_CSS_OPTIMIZER = (
    1e-4, "both sides minimise the same conditional sum of squares; the reference stops at a BFGS gradient norm of "
          "1e-10, a model stopping at a relative improvement of 1e-8 is within 1e-4 standard deviations of it")
TOL_SSE_OPTIMIZER = (
    2e-3, "both sides minimise the same sum of squared one-step errors over the smoothing factors and the starting "
          "state with searches that stop at an improvement tolerance; the flat valley of the starting state moves "
          "the forecast by up to about 2e-3 standard deviations at the stopping point")


def series_case(train, holdout, kind="univariate"):
    return {"kind": kind, "train": [float(v) for v in train], "holdout": [float(v) for v in holdout]}


def tol(t):
    return {"relative_to_train_sd": t[0], "reason": t[1]}


# Fitted parameters. Closed-form estimators match to rounding; an estimator that stops an optimiser is compared in
# units of each parameter's standard error, the scale on which the stopping point is set.
PARAM_CLOSED_FORM = {"kind": "relative", "value": 1e-6,
                     "reason": "closed form: only floating-point rounding separates the two implementations"}
PARAM_MLE = {"kind": "standard_errors", "value": 0.05,
             "reason": "an optimiser that stops within 1e-3 of the maximum log-likelihood leaves each coefficient "
                       "within sqrt(2e-3) = 0.045 of its standard errors of the maximiser (the log-likelihood falls "
                       "as (delta / se)^2 / 2 near it)"}
PARAM_CSS = {"kind": "relative", "value": 1e-3,
             "reason": "the conditional sum of squares is minimised by searches that stop at a relative improvement "
                       "of 1e-8 or a gradient of 1e-10; the coefficients agree to 1e-3 at those stopping points"}
PARAM_SSE = {"kind": "relative", "value": 2e-2,
             "reason": "the sum of squared one-step errors is flat in the smoothing factors near its minimum: a "
                       "search that stops at a relative improvement of 1e-8 leaves them within about 0.02 of the "
                       "minimiser on these series"}


def alt(estimator, forecast, params=None, tolerance=None, param_tolerance=None, se=None, **outputs):
    a = {"estimator": estimator, "forecast": as_list(forecast)}
    a.update({k: as_list(v) for k, v in outputs.items()})
    if params is not None:
        a["params"] = {k: float(v) for k, v in params.items()}
    if se is not None:
        a["param_se"] = {k: float(v) for k, v in se.items()}
    a["tolerance"] = tol(tolerance)
    if param_tolerance is not None:
        a["param_tolerance"] = param_tolerance
    return a


def fitted(r):
    return ({k: float(v) for k, v in zip(r.param_names, r.params)},
            {k: float(v) for k, v in zip(r.param_names, np.asarray(r.bse))})


def as_list(values):
    return [float(v) for v in np.asarray(values, dtype=float).ravel()]


def css_arma(y, p, q, constant):
    """Conditional sum of squares: pre-sample innovations and values set to their expectations (zero innovations,
    the series' first p values taken as given), minimised by BFGS from the Hannan-Rissanen start."""
    y = np.asarray(y, float)
    n = len(y)

    def residuals(params):
        c = params[0] if constant else 0.0
        phi = params[int(constant):int(constant) + p]
        theta = params[int(constant) + p:]
        e = np.zeros(n)
        for t in range(p, n):
            pred = c + sum(phi[i] * y[t - 1 - i] for i in range(p)) + sum(
                theta[j] * e[t - 1 - j] for j in range(q) if t - 1 - j >= p)
            e[t] = y[t] - pred
        return e[p:]

    start = ARIMA(y - y.mean() if constant else y, order=(p, 0, q), trend="n").fit(method="hannan_rissanen").params
    x0 = np.concatenate([[y.mean() * (1 - sum(start[:p]))] if constant else [], start[:p + q]])
    result = scipy.optimize.minimize(lambda v: float(np.sum(residuals(v) ** 2)), x0, method="BFGS",
                                     options={"gtol": 1e-10, "maxiter": 10000})
    params = result.x
    e = residuals(params)
    c = params[0] if constant else 0.0
    phi = params[int(constant):int(constant) + p]
    theta = params[int(constant) + p:]
    full_e = np.concatenate([np.zeros(p), e])
    return c, phi, theta, full_e


def css_forecast(y, c, phi, theta, e, steps):
    hist = list(y)
    errs = list(e)
    out = []
    for h in range(steps):
        t = len(hist)
        pred = c + sum(phi[i] * hist[t - 1 - i] for i in range(len(phi))) + sum(
            theta[j] * errs[t - 1 - j] for j in range(len(theta)))
        out.append(pred)
        hist.append(pred)
        errs.append(0.0)
    return out


def arima_alternatives(train, steps, p, d, q, trend, methods):
    """Forecasts of ARIMA(p, d, q) from each statsmodels estimator named in methods."""
    alts = []
    for method in methods:
        if method == "css":
            if d != 0:
                raise ValueError("css alternative is implemented for d = 0")
            c, phi, theta, e = css_arma(train, p, q, trend == "c")
            params = {"const": c, **{f"ar.L{i + 1}": v for i, v in enumerate(phi)},
                      **{f"ma.L{i + 1}": v for i, v in enumerate(theta)}}
            alts.append(alt("conditional sum of squares (scipy BFGS, gtol 1e-10)",
                            css_forecast(train, c, phi, theta, e, steps), params, TOL_CSS_OPTIMIZER,
                            PARAM_CSS))
            continue
        if method == "statespace":
            r = mle(SARIMAX(train, order=(p, d, q), trend=trend))
            params, se = fitted(r)
            alts.append(alt("exact maximum likelihood (statsmodels SARIMAX, Kalman filter)", r.forecast(steps),
                            params, TOL_MLE_OPTIMIZER, PARAM_MLE, se))
            continue
        r = ARIMA(train, order=(p, d, q), trend=trend).fit(method=method)
        name = {"hannan_rissanen": "Hannan-Rissanen (statsmodels ARIMA method='hannan_rissanen')",
                "innovations_mle": "exact maximum likelihood (statsmodels ARIMA method='innovations_mle')",
                "innovations": "innovations algorithm (statsmodels ARIMA method='innovations')",
                "yule_walker": "Yule-Walker (statsmodels ARIMA method='yule_walker')",
                "burg": "Burg (statsmodels ARIMA method='burg')"}[method]
        params = {k: float(v) for k, v in zip(r.param_names, r.params)}
        if method == "innovations_mle":
            params, se = fitted(r)
            alts.append(alt(name, r.forecast(steps), params, TOL_MLE_OPTIMIZER, PARAM_MLE, se))
        else:
            alts.append(alt(name, r.forecast(steps), params, TOL_CLOSED_FORM, PARAM_CLOSED_FORM))
    return alts


def datasets():
    nile = sm.datasets.nile.load_pandas().data["volume"].to_numpy(float)
    sunspots = sm.datasets.sunspots.load_pandas().data["SUNACTIVITY"].to_numpy(float)
    macro = sm.datasets.macrodata.load_pandas().data
    growth = 100.0 * np.diff(np.log(macro[["realgdp", "realcons", "realinv"]].to_numpy(float)), axis=0)
    return {"nile": nile, "sunspots": sunspots, "airline": np.asarray(AIRLINE, float), "growth": growth}


def mle(model, extra_starts=()):
    """The maximum of a statsmodels state-space likelihood: the default fit, the fits from further starts (every
    ARMA coefficient at 0 and at +/-0.5), each refined by Nelder-Mead and BFGS to a gradient of 1e-10, and the best
    log-likelihood kept. A default fit alone stops short of the maximum on some of these series (an MA coefficient
    stuck at the invertibility bound, a seasonal smoothing factor at 1), and a reference must be the estimate."""
    candidates = [model.fit(disp=False, maxiter=2000)]
    base = np.asarray(model.start_params, float)
    arma = [i for i, name in enumerate(model.param_names) if name.startswith(("ar.", "ma.", "L1.", "L2."))]
    for value in (0.0, 0.5, -0.5):
        start = base.copy()
        start[arma] = value
        try:
            candidates.append(model.fit(start_params=start, disp=False, maxiter=2000))
        except Exception:
            pass
    for start in extra_starts:
        candidates.append(model.fit(start_params=start, disp=False, maxiter=2000))
    best = max((c for c in candidates if np.isfinite(c.llf)), key=lambda c: c.llf)
    for _ in range(3):
        improved = False
        for method, kw in (("nm", {"maxiter": 50000, "xtol": 1e-12, "ftol": 1e-14}),
                           ("bfgs", {"maxiter": 10000, "gtol": 1e-10})):
            r = model.fit(start_params=best.params, method=method, disp=False, **kw)
            if np.isfinite(r.llf) and r.llf > best.llf + 1e-12:
                best, improved = r, True
        if not improved:
            break
    return best


def holt_winters_least_squares(y, period):
    """The least-squares Holt-Winters fit (additive trend, multiplicative season): the smoothing factors and the
    starting level, trend and seasonal factors minimising statsmodels' own sum of squared one-step errors. statsmodels'
    fit() stops at a local minimum on the airline series (SSE 10764, a seasonal factor of 0.64) where the minimum is
    7560 (a fixed season), so the minimum is searched from many starts with Nelder-Mead and Powell, and the forecast
    is statsmodels' at that minimum (initialization_method='known', optimized=False)."""
    y = np.asarray(y, float)
    base = ExponentialSmoothing(y, trend="add", seasonal="mul", seasonal_periods=period,
                                initialization_method="estimated").fit()

    def sse(x):
        a, b, g, level, trend = x[:5]
        season = list(x[5:5 + period])
        if not (0 <= a <= 1 and 0 <= b <= 1 and 0 <= g <= 1):
            return 1e300
        total = 0.0
        for t, v in enumerate(y):
            s = season[t % period]
            error = v - (level + trend) * s
            total += error * error
            new_level = a * v / s + (1 - a) * (level + trend)
            new_trend = b * (new_level - level) + (1 - b) * trend
            season[t % period] = g * v / (level + trend) + (1 - g) * s
            level, trend = new_level, new_trend
        return total

    x0 = np.r_[base.params["smoothing_level"], base.params["smoothing_trend"], base.params["smoothing_seasonal"],
               base.params["initial_level"], base.params["initial_trend"], base.params["initial_seasons"]]
    if abs(sse(x0) - base.sse) > 1e-6 * base.sse:
        raise RuntimeError("the sum of squares here is not statsmodels'")
    rng = np.random.default_rng(2809)
    best = scipy.optimize.OptimizeResult(x=x0, fun=sse(x0))
    for k in range(24):
        start = x0.copy()
        if k:
            start[:3] = rng.uniform(0.0, 1.0, 3)
        r = scipy.optimize.minimize(sse, start, method="Nelder-Mead",
                                    options={"maxiter": 40000, "maxfev": 40000, "xatol": 1e-10, "fatol": 1e-10})
        r = scipy.optimize.minimize(sse, r.x, method="Powell", options={"maxiter": 40000, "xtol": 1e-10, "ftol": 1e-14})
        if r.fun < best.fun:
            best = r
    x = best.x
    fit = ExponentialSmoothing(y, trend="add", seasonal="mul", seasonal_periods=period, initialization_method="known",
                               initial_level=x[3], initial_trend=x[4], initial_seasonal=x[5:5 + period]).fit(
        smoothing_level=x[0], smoothing_trend=x[1], smoothing_seasonal=x[2], optimized=False)
    return fit, fit.sse


def sarimax_alt(name, endog, steps, **kw):
    exog_future = kw.pop("exog_future", None)
    r = mle(SARIMAX(endog, **kw))
    params, se = fitted(r)
    f = r.forecast(steps, exog=exog_future) if exog_future is not None else r.forecast(steps)
    return alt(name, f, params, TOL_MLE_OPTIMIZER, PARAM_MLE, se)


# ---------------- GARCH ----------------
PARAM_GARCH = {"kind": "standard_errors", "value": 0.005,
               "reason": "a search that stops within 1e-5 of the maximum log-likelihood (see the forecast tolerance) "
                         "leaves each coefficient within sqrt(2e-5) = 0.0045 of its standard errors of the maximiser"}


def garch11_negloglik(x, e, presample):
    """Gaussian GARCH(1,1) negative log-likelihood of the residuals e, conditional on the first one, with the
    pre-sample variance at the residuals' sample variance: s2[0] = presample, s2[t] = omega + alpha e[t-1]^2 +
    beta s2[t-1], -log L = 1/2 sum_{t>=1} (log s2[t] + e[t]^2 / s2[t]) (the 2 pi constant left out)."""
    omega, a, b = x
    s2 = np.empty(len(e))
    s2[0] = presample
    for t in range(1, len(e)):
        s2[t] = omega + a * e[t - 1] ** 2 + b * s2[t - 1]
    if np.any(s2[1:] <= 0):
        return np.inf, s2
    return 0.5 * float(np.sum(np.log(s2[1:]) + e[1:] ** 2 / s2[1:])), s2


def garch11_mle(e):
    """The maximum of the GARCH(1,1) likelihood over omega > 0, alpha, beta >= 0, alpha + beta < 1: L-BFGS-B from a
    grid of starts, each refined by Nelder-Mead (xatol 1e-12) and BFGS (gtol 1e-10), the best kept."""
    presample = float(np.var(e, ddof=1))

    def f(x):
        if x[0] <= 0 or x[1] < 0 or x[2] < 0 or x[1] + x[2] >= 1:
            return np.inf
        return garch11_negloglik(x, e, presample)[0]

    best = None
    for a0 in (0.05, 0.1, 0.2, 0.3, 0.5):
        for b0 in (0.1, 0.3, 0.6, 0.8, 0.9):
            if a0 + b0 >= 0.99:
                continue
            x0 = np.array([presample * (1 - a0 - b0), a0, b0])
            r = scipy.optimize.minimize(f, x0, method="L-BFGS-B", bounds=[(1e-8, None), (0, 1), (0, 1)])
            r = scipy.optimize.minimize(f, r.x, method="Nelder-Mead",
                                        options={"maxiter": 50000, "xatol": 1e-12, "fatol": 1e-14})
            r2 = scipy.optimize.minimize(f, r.x, method="BFGS", options={"gtol": 1e-10, "maxiter": 10000})
            if np.isfinite(r2.fun) and r2.fun <= r.fun:
                r = r2
            if best is None or r.fun < best.fun:
                best = r
    x = best.x
    # Standard errors from the inverse of the numerical Hessian of -log L.
    k, hess = 3, np.zeros((3, 3))
    steps = 1e-4 * np.maximum(np.abs(x), 1e-2)
    for i in range(k):
        for j in range(k):
            ei, ej = np.eye(k)[i] * steps[i], np.eye(k)[j] * steps[j]
            hess[i, j] = (f(x + ei + ej) - f(x + ei - ej) - f(x - ei + ej) + f(x - ei - ej)) / (4 * steps[i] * steps[j])
    cov = np.linalg.inv(hess)
    return x, cov, presample, f


def garch11_variance_forecast(x, e, presample, steps):
    omega, a, b = x
    s2 = garch11_negloglik(x, e, presample)[1]
    out, v = [], omega + a * e[-1] ** 2 + b * s2[-1]
    for _ in range(steps):
        out.append(v)
        v = omega + (a + b) * v
    return np.array(out)


def garch_cases(cases):
    macro = sm.datasets.macrodata.load_pandas().data
    y = 100.0 * np.diff(np.log(macro["realinv"].to_numpy(float)))
    tr, ho = y[:190], y[190:]
    e = tr - tr.mean()
    x, cov, presample, f = garch11_mle(e)
    h = len(ho)
    variance = garch11_variance_forecast(x, e, presample, h)
    # How far the variance forecast moves over the parameters an optimiser may stop at: those within 1e-5 of the
    # maximum log-likelihood, the ellipsoid (dx)' H (dx) <= 2e-5, along which a forecast with gradient g moves by at
    # most sqrt(2e-5 g' H^-1 g).
    grads = np.zeros((h, 3))
    for i in range(3):
        d = np.eye(3)[i] * 1e-6 * max(abs(x[i]), 1e-2)
        grads[:, i] = (garch11_variance_forecast(x + d, e, presample, h)
                       - garch11_variance_forecast(x - d, e, presample, h)) / (2 * d[i])
    spread = max(math.sqrt(2e-5 * float(g @ cov @ g)) for g in grads)
    sd = float(np.std(tr))
    tolerance = (float(f"{spread / sd:.2g}"),
                 "both sides maximise the same Gaussian likelihood with quasi-Newton searches (the model stops when a BFGS "
                 "step gains less than its Tolerance, 1e-6, in log-likelihood; superlinear convergence leaves it within "
                 "1e-5 of the maximum); over the parameters within 1e-5 of the maximum log-likelihood the variance "
                 "forecast moves by at most this many training standard deviations (its gradient against the inverse "
                 "Hessian)")
    case = series_case(tr, ho)
    case["dataset"] = ("US quarterly real investment growth (100 x diff log, statsmodels.datasets.macrodata), "
                       "1959Q2-2006Q3 train, 2006Q4-2009Q3 holdout; constant mean (the training mean)")
    se = {"omega": math.sqrt(cov[0, 0]), "alpha.L1": math.sqrt(cov[1, 1]), "beta.L1": math.sqrt(cov[2, 2])}
    case["alternatives"] = [alt("Gaussian GARCH(1,1) maximum likelihood on the demeaned series (scipy L-BFGS-B, "
                                "Nelder-Mead and BFGS from 22 starts; pre-sample variance = residual sample variance)",
                                np.full(h, tr.mean()), {"omega": x[0], "alpha.L1": x[1], "beta.L1": x[2]}, tolerance,
                                PARAM_GARCH, se, variance=variance)]
    cases["GARCH(1,1) Gaussian maximum likelihood, constant mean (scipy.optimize)"] = case


def build():
    data = datasets()
    nile, sunspots, airline, growth = data["nile"], data["sunspots"], data["airline"], data["growth"]
    cases = {}

    # ---------------- autoregressive family ----------------
    tr, ho = sunspots[:289], sunspots[289:]
    case = series_case(tr, ho)
    case["dataset"] = "sunspots (yearly, statsmodels.datasets.sunspots), 1700-1988 train, 1989-2008 holdout"
    r = AutoReg(tr, lags=2, trend="c").fit()
    case["alternatives"] = [alt("conditional least squares (statsmodels AutoReg)", r.forecast(len(ho)),
                                dict(zip(["const", "ar.L1", "ar.L2"], r.params)), TOL_CLOSED_FORM, PARAM_CLOSED_FORM)]
    case["alternatives"] += arima_alternatives(tr, len(ho), 2, 0, 0, "c", ["statespace", "yule_walker", "burg"])
    cases["statsmodels.tsa.ar_model.AutoReg(lags=2, trend='c')"] = case

    dn = np.diff(nile)
    tr, ho = dn[:89], dn[89:]
    case = series_case(tr, ho)
    case["dataset"] = "first differences of the Nile flow (statsmodels.datasets.nile), 89 train, 10 holdout"
    case["alternatives"] = arima_alternatives(tr, len(ho), 0, 0, 1, "c",
                                              ["statespace", "css", "innovations", "hannan_rissanen"])
    cases["statsmodels.tsa.arima.model.ARIMA(order=(0,0,1), trend='c')"] = case

    tr, ho = nile[:90], nile[90:]
    case = series_case(tr, ho)
    case["dataset"] = "Nile flow (statsmodels.datasets.nile), 1871-1960 train, 1961-1970 holdout"
    case["alternatives"] = arima_alternatives(tr, len(ho), 1, 0, 1, "c",
                                              ["statespace", "css", "hannan_rissanen"])
    cases["statsmodels.tsa.arima.model.ARIMA(order=(1,0,1), trend='c')"] = case

    case = series_case(tr, ho)
    case["dataset"] = "Nile flow (statsmodels.datasets.nile), 1871-1960 train, 1961-1970 holdout"
    case["alternatives"] = arima_alternatives(tr, len(ho), 1, 1, 1, "n", ["statespace"])
    cases["statsmodels.tsa.arima.model.ARIMA(order=(1,1,1))"] = case

    # Box and Jenkins' airline model on the log passengers: its likelihood has one maximum. (With a regular AR term
    # the raw series' likelihood has two, 0.3 apart, and which one an optimiser reaches depends on where it starts.)
    tr, ho = np.log(airline[:120]), np.log(airline[120:])
    case = series_case(tr, ho)
    case["dataset"] = "log airline passengers (Box & Jenkins series G), 1949-1958 train, 1959-1960 holdout"
    case["alternatives"] = [sarimax_alt("exact maximum likelihood (statsmodels SARIMAX)", tr, len(ho),
                                        order=(0, 1, 1), seasonal_order=(0, 1, 1, 12))]
    cases["statsmodels.tsa.statespace.sarimax.SARIMAX(order=(0,1,1), seasonal_order=(0,1,1,12))"] = case

    # ---------------- regression with ARMA errors ----------------
    # Real consumption growth on real GDP growth, AR(1) errors.
    y, x = growth[:, 1], growth[:, 0]
    case = series_case(y[:190], y[190:], kind="exogenous")
    case["dataset"] = ("US quarterly growth (100 x diff log, statsmodels.datasets.macrodata): real consumption on "
                       "real GDP, 1959Q3-2006Q4 train, 2007Q1-2009Q4 holdout")
    case["exog_train"] = [[float(v)] for v in x[:190]]
    case["exog_future"] = [[float(v)] for v in x[190:]]
    case["alternatives"] = [sarimax_alt("exact maximum likelihood (statsmodels SARIMAX with exog)", y[:190], 12,
                                        exog=x[:190], exog_future=x[190:], order=(1, 0, 0), trend="c")]
    cases["statsmodels.tsa.statespace.sarimax.SARIMAX(exog, order=(1,0,0), trend='c')"] = case

    # Intervention: the Nile's level fell when the first Aswan dam opened in 1899 (Cobb 1978); a step at index 28.
    tr, ho = nile[:90], nile[90:]
    step = (np.arange(len(nile)) >= 28).astype(float)
    case = series_case(tr, ho)
    case["dataset"] = "Nile flow 1871-1960 train, 1961-1970 holdout, a step intervention from 1899 (index 28)"
    case["intervention_start"] = 28
    # AR(1) noise: with an MA term the likelihood's supremum sits on the invertibility bound (theta = -1), where
    # the step and the noise cannot be told apart.
    case["alternatives"] = [sarimax_alt("exact maximum likelihood (statsmodels SARIMAX, step dummy as exog)", tr,
                                        len(ho), exog=step[:90], exog_future=step[90:], order=(1, 0, 0), trend="c")]
    cases["statsmodels.tsa.statespace.sarimax.SARIMAX(order=(1,0,0), trend='c', exog=step(1899))"] = case

    # Transfer function with input lags 0 and 1 and AR(1) noise: SARIMAX with [x_t, x_{t-1}] as exog. The model is
    # given the input from 1959Q3 on, so the input a quarter before its first observation is unknown to it; it takes
    # it as the first input (its documented convention), and so does the reference's exog.
    xs, ys = x[1:], y[1:]
    lagged = np.concatenate([[xs[0]], xs[:-1]])
    X = np.column_stack([xs, lagged])
    case = series_case(ys[:189], ys[189:], kind="exogenous")
    case["dataset"] = ("US quarterly real consumption growth on real GDP growth now and one quarter back "
                       "(statsmodels.datasets.macrodata), 189 train, 12 holdout")
    case["exog_train"] = [[float(v)] for v in xs[:189]]
    case["exog_future"] = [[float(v)] for v in xs[189:]]
    case["alternatives"] = [sarimax_alt("exact maximum likelihood (statsmodels SARIMAX, exog = input lags 0 and 1)",
                                        ys[:189], 12, exog=X[:189], exog_future=X[189:], order=(1, 0, 0),
                                        trend="c")]
    cases["statsmodels.tsa.statespace.sarimax.SARIMAX(exog=[x(t), x(t-1)], order=(1,0,0), trend='c')"] = case

    # ---------------- exponential smoothing ----------------
    tr, ho = airline[:120], airline[120:]
    case = series_case(tr, ho)
    case["dataset"] = "airline passengers 1949-1958 train, 1959-1960 holdout"
    r, sse = holt_winters_least_squares(tr, 12)
    case["alternatives"] = [alt("least squares over the smoothing factors and the starting state (statsmodels "
                                "ExponentialSmoothing's sum of squares, minimised from many starts)", r.forecast(len(ho)),
                                {"alpha": r.params["smoothing_level"], "beta": r.params["smoothing_trend"],
                                 "gamma": r.params["smoothing_seasonal"]}, TOL_SSE_OPTIMIZER, PARAM_SSE)]
    case["sum_of_squares"] = float(sse)
    cases["statsmodels.tsa.holtwinters.ExponentialSmoothing(trend='add', seasonal='mul', seasonal_periods=12)"] = case

    # ---------------- vector autoregression ----------------
    tr, ho = growth[:190], growth[190:]
    case = {"kind": "multivariate", "train": [as_list(row) for row in tr], "holdout": [as_list(row) for row in ho]}
    case["dataset"] = ("US quarterly growth of real GDP, consumption and investment (100 x diff log, "
                       "statsmodels.datasets.macrodata), 190 train, 12 holdout")
    r = VAR(tr).fit(2, trend="c")
    params = {f"L{lag + 1}.y{j}.eq{i}": r.coefs[lag, i, j] for lag in range(2) for i in range(3) for j in range(3)}
    params.update({f"const.eq{i}": r.intercept[i] for i in range(3)})
    case["alternatives"] = [alt("equation-by-equation least squares (statsmodels VAR)", r.forecast(tr[-2:], len(ho)),
                                params, TOL_CLOSED_FORM, PARAM_CLOSED_FORM)]
    cases["statsmodels.tsa.api.VAR(maxlags=2, trend='c')"] = case

    tr2, ho2 = growth[:190, :2], growth[190:, :2]
    case = {"kind": "multivariate", "train": [as_list(row) for row in tr2], "holdout": [as_list(row) for row in ho2]}
    case["dataset"] = ("US quarterly growth of real GDP and consumption (statsmodels.datasets.macrodata), 190 train, "
                       "12 holdout")
    r = mle(VARMAX(tr2, order=(1, 1), trend="c"))
    params, se = fitted(r)
    case["alternatives"] = [alt("exact maximum likelihood (statsmodels VARMAX)", r.forecast(len(ho2)), params,
                                TOL_MLE_OPTIMIZER, PARAM_MLE, se)]
    cases["statsmodels.tsa.statespace.varmax.VARMAX(order=(1,1), trend='c')"] = case

    # ---------------- structural models ----------------
    tr, ho = airline[:120], airline[120:]
    case = series_case(tr, ho)
    case["dataset"] = "airline passengers 1949-1958 train, 1959-1960 holdout"
    r = mle(UnobservedComponents(tr, level="local linear trend", seasonal=12))
    params, se = fitted(r)
    case["alternatives"] = [alt("exact maximum likelihood (statsmodels UnobservedComponents, diffuse state)",
                                r.forecast(len(ho)), params, TOL_MLE_OPTIMIZER, PARAM_MLE, se)]
    cases["statsmodels.tsa.statespace.structural.UnobservedComponents(level='local linear trend', seasonal=12)"] = case

    # STL decomposition of the airline series.
    case = series_case(airline, [])
    case["kind"] = "decomposition"
    case["dataset"] = "airline passengers 1949-1960 (all 144 months)"
    r = STL(airline, period=12, robust=False).fit()
    case["alternatives"] = [alt("STL (statsmodels STL, Cleveland et al. 1990, period 12, default windows)", [], None,
                                TOL_CLOSED_FORM, trend=r.trend, seasonal=r.seasonal, resid=r.resid)]
    cases["statsmodels.tsa.seasonal.STL(period=12, robust=False)"] = case

    # Periodogram of the sunspot numbers.
    case = series_case(sunspots, [])
    case["kind"] = "spectrum"
    case["dataset"] = "sunspots 1700-2008 (all 309 years)"
    f, pxx = scipy.signal.periodogram(sunspots, fs=1.0, window="boxcar", detrend="constant", scaling="density")
    case["alternatives"] = [alt("periodogram (scipy.signal.periodogram, boxcar window, mean removed)", [], None,
                                TOL_CLOSED_FORM, frequencies=f, power=pxx)]
    cases["scipy.signal.periodogram(window='boxcar', detrend='constant')"] = case

    garch_cases(cases)
    state_space_cases(cases, data)
    linear_window_cases(cases, sunspots)
    isolation_forest_cases(cases, sunspots)
    return cases


# ---------------- linear Gaussian state space (EM) and Bayesian structural (posterior mode) ----------------
TOL_EM = (
    1e-3, "the model's EM stops when a pass raises the log-likelihood by no more than its tolerance times "
          "(|log-likelihood| + 1); EM converges linearly along the weakly identified scale of the state, and at a "
          "tolerance of 1e-10 its forecast is within 2e-4 standard deviations of the maximum of the same likelihood")
TOL_MAP_OPTIMIZER = (
    1e-3, "both sides maximise the same log posterior (statsmodels' Kalman-filter likelihood plus the inverse-gamma "
          "priors) over the variances; the reference refines Nelder-Mead with BFGS to a gradient of 1e-10, the model "
          "stops its search at a relative improvement of 1e-12, within 1e-3 standard deviations of the mode")


class _KnownStartStateSpace(statsmodels.tsa.statespace.mlemodel.MLEModel):
    """x_t = a x_{t-1} + w_t (var q), y_t = h x_t + v_t (var r), x_0 ~ N(0, 1): the first state is predicted as
    N(0, a^2 + q)."""

    def __init__(self, endog):
        super().__init__(endog, k_states=1, k_posdef=1)
        self.ssm["selection", 0, 0] = 1.0

    @property
    def param_names(self):
        return ["transition", "design", "state_var", "obs_var"]

    @property
    def start_params(self):
        v = float(np.var(self.endog))
        return np.array([0.5, 1.0, v / 2, v / 2])

    def transform_params(self, unconstrained):
        p = np.array(unconstrained, float)
        p[2:] = p[2:] ** 2
        return p

    def untransform_params(self, constrained):
        p = np.array(constrained, float)
        p[2:] = np.sqrt(p[2:])
        return p

    def update(self, params, **kwargs):
        params = super().update(params, **kwargs)
        a, h, q, r = params
        self.ssm["transition", 0, 0] = a
        self.ssm["design", 0, 0] = h
        self.ssm["state_cov", 0, 0] = q
        self.ssm["obs_cov", 0, 0] = r
        self.ssm.initialize_known(np.zeros(1), np.array([[a * a + q]]))


def state_space_cases(cases, data):
    growth, airline = data["growth"], data["airline"]

    # StateSpaceModel (one state, one series, Trend=Constant): the series less its mean, by maximum likelihood.
    tr, ho = growth[:190, 0], growth[190:, 0]
    case = series_case(tr, ho)
    case["dataset"] = ("US quarterly growth of real GDP (statsmodels.datasets.macrodata), 190 train, 12 holdout; the "
                       "training mean removed first")
    mean = float(tr.mean())
    model = _KnownStartStateSpace(tr - mean)
    starts = [model.start_params, np.array([0.9, 1.0, 0.1, 1.0]), np.array([0.2, 2.0, 1.0, 0.1]),
              np.array([-0.5, 1.0, 1.0, 1.0]), np.array([0.5, 0.3, 5.0, 1.0])]
    best = None
    for start in starts:
        r = model.fit(start_params=start, disp=False, maxiter=5000)
        r = model.fit(start_params=r.params, method="nm", disp=False, maxiter=50000, xtol=1e-12, ftol=1e-14)
        r = model.fit(start_params=r.params, method="bfgs", disp=False, maxiter=10000, gtol=1e-10)
        if best is None or r.llf > best.llf:
            best = r
    params, se = fitted(best)
    # The state's sign is not identified (h and x can both flip): the design is stored by its magnitude.
    params["design"] = abs(params["design"])
    case["alternatives"] = [alt("exact maximum likelihood (statsmodels MLEModel, x_0 ~ N(0, 1)); EM's fixed point",
                                best.forecast(len(ho)) + mean, params, TOL_EM, PARAM_MLE, se)]
    cases["statsmodels MLEModel(x_t = a x_{t-1} + w, y_t - mean = h x_t + v, x_0 ~ N(0, 1))"] = case

    # BayesianStructuralTimeSeriesModel: the variances at the mode of their posterior (inverse-gamma priors of a
    # hundredth of an observation around 0.01 sd for the states and 1 sd for the noise, on the log-variance scale),
    # the Kalman filter from a start of variance 1e6 x the series' variance with the first k_states observations
    # burned; statsmodels' UnobservedComponents computes the likelihood.
    tr, ho = airline[:120], airline[120:]
    case = series_case(tr, ho)
    case["dataset"] = "airline passengers 1949-1958 train, 1959-1960 holdout"
    model = UnobservedComponents(tr, level="local linear trend", seasonal=12)
    sd = float(np.std(tr))
    model.ssm.initialize_approximate_diffuse(1e6 * (sd * sd + 1e-12))
    model.ssm.loglikelihood_burn = model.k_states
    guesses = np.array([sd, 0.01 * sd, 0.01 * sd, 0.01 * sd])
    floor = 1e-12 * sd * sd

    def negative_log_posterior(u):
        if np.any(np.abs(u) >= 80.0):
            return np.inf
        v = np.exp(u) + floor
        value = -(model.loglike(v) - 0.5 * 0.01 * np.sum(np.log(v) + guesses ** 2 / v))
        return value if np.isfinite(value) else np.inf

    diffs = np.diff(tr)
    starts = [np.log(model.start_params), np.log(np.full(4, np.var(diffs) / 2)),
              np.log(np.r_[0.5 * np.mean(diffs ** 2), guesses[1:] ** 2])]
    best = None
    for start in starts:
        r = scipy.optimize.minimize(negative_log_posterior, start, method="Nelder-Mead",
                                    options={"maxiter": 50000, "xatol": 1e-12, "fatol": 1e-14})
        r = scipy.optimize.minimize(negative_log_posterior, r.x, method="BFGS", options={"gtol": 1e-10})
        if best is None or r.fun < best.fun:
            best = r
    variances = np.exp(best.x) + floor
    forecast = model.smooth(variances).forecast(len(ho))
    names = ["sigma2.irregular", "sigma2.level", "sigma2.trend", "sigma2.seasonal"]
    case["alternatives"] = [alt("posterior mode (statsmodels UnobservedComponents likelihood + inverse-gamma priors)",
                                forecast, dict(zip(names, variances)), TOL_MAP_OPTIMIZER)]
    cases["statsmodels UnobservedComponents(level='local linear trend', seasonal=12) + bsts inverse-gamma priors "
          "(posterior mode)"] = case



# ---------------- linear lookback-window forecasters (DLinear, NLinear) ----------------
# A DLinear or NLinear model trained to convergence with no regularisation is the least-squares fit of its linear
# map over the training windows; the test classes configure full-batch gradient descent run long enough to reach it.
TOL_CONVERGED_GD = (
    1e-6, "full-batch gradient descent on a convex quadratic: with step 0.5 (below 2 / the largest Hessian "
          "eigenvalue, about 3.1 on these windows) and condition numbers below 100, 2000 epochs contract the gap to "
          "the least-squares solution by (1 - 1/100)^2000 < 1e-8, leaving only rounding (about 1e-14 sd when "
          "simulated); 1e-6 is the closed-form rounding tolerance")
LINEAR_LOOKBACK = 4
DLINEAR_KERNEL = 3


def lookback_windows(y, lookback):
    """The windows AiDotNet cuts from a series: row t-1 holds the lookback values before observation t (t >= 1),
    extended to the left by repeating the first value."""
    rows = [[y[max(0, t - lookback + j)] for j in range(lookback)] for t in range(1, len(y))]
    return np.asarray(rows, float), np.asarray(y[1:], float)


def moving_average_decomposition(windows, kernel):
    """DLinear's series_decomp: a centred moving average over the window padded by repeating its end values."""
    half = kernel // 2
    padded = np.concatenate([np.repeat(windows[:, :1], half, 1), windows, np.repeat(windows[:, -1:], half, 1)], 1)
    trend = np.stack([padded[:, i:i + kernel].mean(1) for i in range(windows.shape[1])], 1)
    return windows - trend, trend


def recursive_forecast(y, steps, lookback, predict):
    history = [float(v) for v in y]
    for _ in range(steps):
        window = np.asarray([[history[max(0, len(history) - lookback + j)] for j in range(lookback)]])
        history.append(float(predict(window)[0]))
    return history[len(y):]



# ---------------- isolation forest (randomized reference) ----------------
# sklearn's IsolationForest draws its subsamples, features and split points at random, as AiDotNet's does, and the two
# random streams cannot be made equal. The reference is therefore a distribution: the 100-tree forests of reference
# seeds 1..50 are each measured by the mean absolute difference of their anomaly scores from a fixed anchor, the
# expected score (a 20000-tree forest of seed 12345, so large that its own seed no longer matters, and not one of
# the sampled seeds). AiDotNet's forests of seeds 0..9 are measured the same way, and their median must lie within
# the reference's 5th..95th percentile (linear interpolation). The anchor is the expected score rather than labels
# of injected anomalies because every forest ranks a gross outlier first, so an AUC against such labels is 1 for
# nearly every seed of any isolation forest and would not tell a mis-normalised or mis-split forest apart.
ISOLATION_LAGS = 10
ISOLATION_WINDOW = 20
ISOLATION_TREES = 100
ISOLATION_SAMPLES = 256
TOL_SEED_RANGE = (
    0.0, "no forecast is compared: the check is that the median of AiDotNet's ten per-seed values lies within the "
         "5th..95th percentile of the reference's fifty (a seed-to-seed spread, not a tolerance)")


def isolation_features(x, lags, window):
    """TimeSeriesIsolationForest's features for every time t >= max(lags, window): the value, lags 1..lags, the
    mean, population standard deviation, minimum and maximum of the window ending at t, the first difference and
    the second difference."""
    start = max(lags, window)
    rows = []
    for t in range(start, len(x)):
        w = x[t - window + 1:t + 1]
        d1 = x[t] - x[t - 1]
        d2 = d1 - (x[t - 1] - x[t - 2])
        rows.append([x[t]] + [x[t - lag] for lag in range(1, lags + 1)] + [w.mean(), w.std(), w.min(), w.max(), d1, d2])
    return np.asarray(rows, float)


def isolation_forest_cases(cases, sunspots):
    from sklearn.ensemble import IsolationForest
    features = isolation_features(sunspots, ISOLATION_LAGS, ISOLATION_WINDOW)
    expected = -IsolationForest(n_estimators=20000, max_samples=ISOLATION_SAMPLES, random_state=12345) \
        .fit(features).score_samples(features)
    per_seed = [float(np.abs(-IsolationForest(n_estimators=ISOLATION_TREES, max_samples=ISOLATION_SAMPLES,
                                              random_state=seed).fit(features).score_samples(features)
                             - expected).mean()) for seed in range(1, 51)]
    case = series_case(sunspots, [], kind="randomized_scores")
    case["dataset"] = "sunspots 1700-2008 (all 309 years), features from 1720 on"
    case.update(lags=ISOLATION_LAGS, window=ISOLATION_WINDOW, trees=ISOLATION_TREES, samples=ISOLATION_SAMPLES)
    case["alternatives"] = [alt("sklearn IsolationForest(n_estimators=100, max_samples=256), random_state 1..50: mean "
                                "|score - expected score|, the expected score from 20000 trees", [], None,
                                TOL_SEED_RANGE, expected_scores=expected, per_seed=per_seed)]
    cases["sklearn.ensemble.IsolationForest(n_estimators=100, max_samples=256) on TimeSeriesIsolationForest features"] = case


def linear_window_cases(cases, sunspots):
    from sklearn.linear_model import LinearRegression
    tr, ho = sunspots[:289], sunspots[289:]
    x, y = lookback_windows(tr, LINEAR_LOOKBACK)

    case = series_case(tr, ho)
    case["dataset"] = "sunspots (yearly, statsmodels.datasets.sunspots), 1700-1988 train, 1989-2008 holdout"
    case["lookback"] = LINEAR_LOOKBACK
    case["moving_average_kernel"] = DLINEAR_KERNEL
    dlinear = LinearRegression().fit(np.hstack(moving_average_decomposition(x, DLINEAR_KERNEL)), y)
    forecast = recursive_forecast(tr, len(ho), LINEAR_LOOKBACK, lambda w: dlinear.predict(
        np.hstack(moving_average_decomposition(w, DLINEAR_KERNEL))))
    case["alternatives"] = [alt("least squares of the next value on the windows' seasonal and trend parts "
                                "(sklearn LinearRegression), recursive forecast", forecast, None, TOL_CONVERGED_GD)]
    cases["sklearn.linear_model.LinearRegression on DLinear(lookback=4, kernel=3) decomposed windows"] = case

    case = series_case(tr, ho)
    case["dataset"] = "sunspots (yearly, statsmodels.datasets.sunspots), 1700-1988 train, 1989-2008 holdout"
    case["lookback"] = LINEAR_LOOKBACK
    nlinear = LinearRegression().fit(x[:, :-1] - x[:, -1:], y - x[:, -1])
    forecast = recursive_forecast(tr, len(ho), LINEAR_LOOKBACK,
                                  lambda w: w[:, -1] + nlinear.predict(w[:, :-1] - w[:, -1:]))
    case["alternatives"] = [alt("least squares of the next value less the window's last on the window less its last "
                                "(sklearn LinearRegression), recursive forecast", forecast, None, TOL_CONVERGED_GD)]
    cases["sklearn.linear_model.LinearRegression on NLinear(lookback=4) last-value-centred windows"] = case


def versions():
    return {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
            "statsmodels": statsmodels.__version__, "scikit-learn": sklearn.__version__, "pandas": pd.__version__}


def round_floats(obj):
    if isinstance(obj, float):
        return float(f"{obj:.12g}") if math.isfinite(obj) else obj
    if isinstance(obj, list):
        return [round_floats(v) for v in obj]
    if isinstance(obj, dict):
        return {k: round_floats(v) for k, v in obj.items()}
    return obj


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    v = versions()
    mismatched = {k: (v[k], want) for k, want in PINNED.items() if v[k] != want}
    if mismatched:
        sys.exit(f"library versions differ from the pinned ones: {mismatched}")
    fixture = round_floats({"generator": "scripts/reference-fixtures/timeseries.py", "versions": v, "cases": build()})
    text = json.dumps(fixture, indent=1) + "\n"
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    path = os.path.join(root, FIXTURE)
    if args.write:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", newline="\n") as handle:
            handle.write(text)
        print(f"wrote {path} ({len(fixture['cases'])} cases)")
        return
    with open(path) as handle:
        stored = json.load(handle)
    fresh = json.loads(text)
    # The interpreter version is provenance only: PINNED does not pin it, so a different patch release of Python
    # must not count as a stale fixture. Every pinned library version and every numerical result is still compared.
    for document in (stored, fresh):
        document.get("versions", {}).pop("python", None)
    if stored != fresh:
        sys.exit("the stored fixture differs from a fresh run; regenerate with --write")
    print("the stored fixture is reproduced")


if __name__ == "__main__":
    main()
