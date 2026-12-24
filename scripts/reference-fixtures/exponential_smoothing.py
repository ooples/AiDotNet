"""Writes the statsmodels ExponentialSmoothing answers the smoothing tests compare against.

Every combination of trend (none, additive, multiplicative), damping and season (none, additive, multiplicative) is
fitted on the airline series, plus a weekly and a long (period 52) seasonal series. The objective is statsmodels' own:
the sum of squared one-step errors, over the smoothing factors within statsmodels' region (beta <= alpha,
gamma <= 1 - alpha, 0.8 <= phi <= 0.995) and the starting state. statsmodels' fit() stops short of the minimum on
several of these cases, so its solution is refined here by L-BFGS-B from many starts, with exact complex-step
derivatives, and the refined point is handed back to statsmodels, whose sum of squares, forecasts, fitted values and
information criteria are the ones written.

Interval cases take the analytic forecast variance of statsmodels' ETSModel at the same smoothing factors.

Forecasts of ExponentialSmoothing 0.15.0 are not usable everywhere, so seasonal ones come from ETSModel, which runs the same
recursion from the same state. The two are asserted equal except where ExponentialSmoothing departs from its own recursion:
  * additive season: _predict overwrites the factor the last observation updated (s[nobs + m - 1:] = ...), so every forecast
    at a multiple of the period uses the factor of one season earlier;
  * damped multiplicative trend: the fit reports b0 ** phi / phi as its initial trend and forecast() restarts from it.
    Handing the model its real initial trend gives the forecast of the fit.
"""
import json
import os
import warnings

import numpy as np
import pandas as pd
import scipy
import scipy.optimize
import scipy.special
import scipy.stats
import statsmodels
from statsmodels.tsa.exponential_smoothing.ets import ETSModel
from statsmodels.tsa.holtwinters import ExponentialSmoothing

PINNED = {"numpy": "2.5.5", "scipy": "1.18.1", "statsmodels": "0.15.0"}
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tests", "AiDotNet.Tests", "ModelFamilyTests",
                   "TimeSeries", "ReferenceData", "exponential_smoothing_reference.json")

AIRLINE = [112, 118, 132, 129, 121, 135, 148, 148, 136, 119, 104, 118, 115, 126, 141, 135, 125, 149, 170, 170, 158, 133,
           114, 140, 145, 150, 178, 163, 172, 178, 199, 199, 184, 162, 146, 166, 171, 180, 193, 181, 183, 218, 230, 242,
           209, 191, 172, 194, 196, 196, 236, 235, 229, 243, 264, 272, 237, 211, 180, 201, 204, 188, 235, 227, 234, 264,
           302, 293, 259, 229, 203, 229, 242, 233, 267, 269, 270, 315, 364, 347, 312, 274, 237, 278, 284, 277, 317, 313,
           318, 374, 413, 405, 355, 306, 271, 306, 315, 301, 356, 348, 355, 422, 465, 467, 404, 347, 305, 336, 340, 318,
           362, 348, 363, 435, 491, 505, 404, 359, 310, 337]
STEPS = 24


def seasonal_series(n, period, seed):
    """A trending series with a season of the given length and random-walk level noise."""
    rng = np.random.default_rng(seed)
    t = np.arange(n)
    level = 100 + 0.2 * t + np.cumsum(rng.normal(0, 0.6, n))
    return np.round(level + 9 * np.sin(2 * np.pi * t / period) + 4 * np.cos(4 * np.pi * t / period) + rng.normal(0, 1, n), 4)


def sse(P, y, trend, damped, seasonal, m):
    """The sums of squared one-step errors at the rows of P (complex allowed); beta and gamma are the shares of alpha
    and of 1 - alpha, as statsmodels' own transform has them."""
    i = 0
    a = P[:, 0]
    i = 1
    b = 0
    g = 0
    phi = 1
    if trend:
        b = a * P[:, i]; i += 1
    if seasonal:
        g = (1 - a) * P[:, i]; i += 1
    if damped:
        phi = P[:, i]; i += 1
    level = P[:, i]; i += 1
    slope = 0
    if trend:
        slope = P[:, i]; i += 1
    season = [P[:, i + k] for k in range(m if seasonal else 0)]
    total = 0
    for t, v in enumerate(y):
        d = slope ** phi if trend == "mul" else phi * slope
        base = level * d if trend == "mul" else level + d
        s = season[t % m] if seasonal else None
        pred = base if s is None else base + s if seasonal == "add" else base * s
        total = total + (v - pred) ** 2
        plain = v if s is None else v - s if seasonal == "add" else v / s
        new = a * plain + (1 - a) * base
        if trend:
            slope = b * (new / level if trend == "mul" else new - level) + (1 - b) * d
        if seasonal:
            season[t % m] = g * (v - base if seasonal == "add" else v / base) + (1 - g) * s
        level = new
    return total


def refine(y, trend, damped, seasonal, m, starts=18):
    y = np.asarray(y, float)
    np.seterr(all="ignore")
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        base = ExponentialSmoothing(y, trend=trend, damped_trend=damped, seasonal=seasonal,
                                    seasonal_periods=m if seasonal else None, initialization_method="estimated").fit()
    p = base.params
    a = float(np.clip(p["smoothing_level"], 1e-6, 1 - 1e-6))
    x0, bounds = [a], [(0, 1)]
    if trend:
        x0.append(np.clip(p["smoothing_trend"] / a, 0, 1)); bounds.append((0, 1))
    if seasonal:
        x0.append(np.clip(p["smoothing_seasonal"] / (1 - a), 0, 1)); bounds.append((0, 1))
    factors = len(x0)
    if damped:
        x0.append(np.clip(p["damping_trend"], 0.8, 0.995)); bounds.append((0.8, 0.995))
    x0.append(p["initial_level"])
    multiplicative = trend == "mul" or seasonal == "mul"
    bounds.append((1e-6, None) if multiplicative else (None, None))
    if trend:
        x0.append(p["initial_trend"]); bounds.append((1e-6, None) if trend == "mul" else (None, None))
    if seasonal:
        x0 += list(p["initial_seasons"]); bounds += [(1e-6, None) if seasonal == "mul" else (None, None)] * m
    x0 = np.array(x0, float)
    k = len(x0)
    scale = np.where(np.arange(k) < factors + damped, 1.0, np.maximum(np.abs(x0), 1e-2))
    if not multiplicative:
        scale[factors + damped:] = np.std(y)
    unit = float(np.sum((y - y.mean()) ** 2))

    def f(z):
        x = z * scale
        # The real walk first: a negative growth rate has a damped power only among the complex numbers.
        if not np.isfinite(sse(x[None, :], y, trend, damped, seasonal, m)[0]):
            return 1e10, np.zeros(k)
        P = np.tile(x.astype(complex), (k, 1)) + 1j * 1e-30 * np.eye(k)
        r = sse(P, y, trend, damped, seasonal, m)
        value = r[0].real / unit
        if not np.isfinite(value) or not np.all(np.isfinite(r.imag)):
            return 1e10, np.zeros(k)
        return value, r.imag / 1e-30 * scale / unit

    box = [(None if lo is None else lo / s, None if hi is None else hi / s) for (lo, hi), s in zip(bounds, scale)]
    rng = np.random.default_rng(16)
    best = None
    for j in range(starts):
        start = x0.copy()
        if j:
            start[:factors] = rng.uniform(0.02, 0.98, factors)
            if damped:
                start[factors] = rng.uniform(0.82, 0.99)
        z = start / scale
        for _ in range(4):
            r = scipy.optimize.minimize(f, z, jac=True, method="L-BFGS-B", bounds=box,
                                        options={"maxiter": 5000, "maxfun": 20000, "ftol": 1e-16, "gtol": 1e-11, "maxcor": 40})
            if np.allclose(r.x, z, rtol=1e-12, atol=1e-14):
                break
            z = r.x
        if best is None or r.fun < best.fun:
            best = r
    x = best.x * scale
    a = x[0]
    i = 1
    kw = {"smoothing_level": a}
    if trend:
        kw["smoothing_trend"] = a * x[i]; i += 1
    if seasonal:
        kw["smoothing_seasonal"] = (1 - a) * x[i]; i += 1
    if damped:
        kw["damping_trend"] = x[i]; i += 1
    state = {"initial_level": x[i]}; i += 1
    if trend:
        state["initial_trend"] = x[i]; i += 1
    if seasonal:
        state["initial_seasonal"] = x[i:i + m]
    fit = ExponentialSmoothing(y, trend=trend, damped_trend=damped, seasonal=seasonal, seasonal_periods=m if seasonal else None,
                               initialization_method="known", **state).fit(optimized=False, **kw)
    if abs(fit.sse - best.fun * unit) > 1e-7 * fit.sse:
        raise RuntimeError("the sum of squares here is not statsmodels'")
    if fit.sse > base.sse * (1 + 1e-9):
        raise RuntimeError("the refinement is worse than statsmodels' fit")
    return fit, kw, state, base.sse


def values(x):
    return [float(v) for v in np.asarray(x, float)]


def case(name, y, trend, damped, seasonal, m, boxcox=None):
    y = np.asarray(y, float)
    lam = None
    z = y
    if boxcox is not None:
        z, lam = scipy.stats.boxcox(y) if boxcox is True else (scipy.special.boxcox(y, boxcox), float(boxcox))
    back = (lambda v: v) if lam is None else (lambda v: scipy.special.inv_boxcox(np.asarray(v, float), lam))
    fit, kw, state, library_sse = refine(z, trend, damped, seasonal, m)

    # The forecast of the fit, on the scale it was fitted on: with the initial trend the fit really used.
    n = len(z)
    params = dict(fit.params)
    if trend:
        params["initial_trend"] = state["initial_trend"]
    forecast = np.asarray(fit.model.predict(params, n, n + STEPS - 1), float)
    variance = None
    if seasonal or trend != "mul":
        ets = ETSModel(pd.Series(z), error="add", trend=trend, damped_trend=damped, seasonal=seasonal,
                       seasonal_periods=m if seasonal else None, initialization_method="known", initial_level=state["initial_level"],
                       initial_trend=state.get("initial_trend"),
                       initial_seasonal=None if not seasonal else state["initial_seasonal"])
        p = [kw["smoothing_level"]]
        if trend:
            p.append(kw["smoothing_level"] * kw["smoothing_trend"])
        if seasonal:
            p.append(kw["smoothing_seasonal"])
        if damped:
            p.append(kw["damping_trend"])
        r = ets.smooth(np.array(p))
        if seasonal:
            other = np.asarray(r.forecast(STEPS), float)
            stale = np.arange(1, STEPS + 1) % m == 0 if seasonal == "add" else np.zeros(STEPS, bool)
            if np.abs(other - forecast)[~stale].max() > 1e-8 * np.abs(z).max():
                raise RuntimeError("ETSModel's forecast is not ExponentialSmoothing's")
            forecast = other
        if trend != "mul" and seasonal != "mul":
            variance = r._relative_forecast_variance(np.arange(1, STEPS + 1))

    # statsmodels reports the statistics of a Box-Cox fit on the scale of the series.
    report = fit if lam is None else ExponentialSmoothing(
        y, trend=trend, damped_trend=damped, seasonal=seasonal, seasonal_periods=m if seasonal else None, use_boxcox=lam,
        initialization_method="known", **state).fit(optimized=False, **kw)
    if np.abs(report.fittedvalues - back(fit.fittedvalues)).max() > 1e-8 * np.abs(y).max():
        raise RuntimeError("the Box-Cox fit is not statsmodels'")
    entry = {"name": name, "series": values(y), "trend": trend or "none", "damped": damped, "seasonal": seasonal or "none",
             "period": m if seasonal else 0, "boxcox": boxcox is not None,
             "boxcox_given": None if boxcox is None or boxcox is True else lam, "boxcox_lambda": lam,
             "sse": float(report.sse), "library_sse": float(library_sse) if lam is None else None,
             "forecast": values(back(forecast)), "fitted": values(report.fittedvalues),
             "params": {k: float(v) for k, v in kw.items()},
             "aic": float(report.aic), "aicc": float(report.aicc), "bic": float(report.bic)}
    if variance is not None:
        half = scipy.stats.norm.ppf(0.975) * np.sqrt(fit.sse / n * variance)
        entry["lower95"] = values(back(forecast - half))
        entry["upper95"] = values(back(forecast + half))
    if not all(np.isfinite(entry[k]).all() for k in ("forecast", "fitted", "sse")):
        raise RuntimeError(f"{name}: not finite")
    print(f"{name}: sse {report.sse:.6f} (statsmodels fit {library_sse:.6f})", flush=True)
    return entry


def main():
    for name, module in (("numpy", np), ("scipy", scipy), ("statsmodels", statsmodels)):
        if module.__version__ != PINNED[name]:
            raise SystemExit(f"{name} {module.__version__} is installed; these references need {PINNED[name]}")
    cases = []
    for trend in (None, "add", "mul"):
        for damped in ((False,) if trend is None else (False, True)):
            for seasonal in (None, "add", "mul"):
                name = f"airline trend={trend or 'none'} damped={damped} season={seasonal or 'none'}"
                cases.append(case(name, AIRLINE, trend, damped, seasonal, 12))
    cases.append(case("weekly trend=add season=add", seasonal_series(210, 7, 3), "add", False, "add", 7))
    cases.append(case("long season (52) trend=add season=add", seasonal_series(312, 52, 5), "add", False, "add", 52))
    cases.append(case("Box-Cox, estimated trend=add season=add", AIRLINE, "add", False, "add", 12, boxcox=True))
    cases.append(case("Box-Cox, given 0.3 trend=add damped season=mul", AIRLINE, "add", True, "mul", 12, boxcox=0.3))
    with open(OUT, "w", encoding="utf-8", newline="\n") as handle:
        json.dump({"generator": "scripts/reference-fixtures/exponential_smoothing.py", "versions": PINNED, "cases": cases}, handle)


if __name__ == "__main__":
    main()
