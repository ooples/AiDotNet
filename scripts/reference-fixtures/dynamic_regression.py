"""Reference values for DynamicRegressionWithARIMAErrors, from statsmodels' SARIMAX(y, exog) at the maximum of its likelihood.

With a penalty no library fits this model, so two libraries take turns until the mean and slopes settle, as the C# fit does. Scikit-learn
fits the slopes on the data whitened by the current error model, and SARIMAX fits the error model on what is left.
"""

import json
import os
import warnings

import numpy as np
import scipy
import sklearn
import statsmodels
from sklearn.linear_model import ElasticNet
from statsmodels.tsa.statespace.sarimax import SARIMAX

from arima import gaps, maximum, simulate
from exponential_smoothing import values

PINNED = {"numpy": "2.5.5", "scipy": "1.18.1", "statsmodels": "0.15.0"}
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tests", "AiDotNet.Tests", "ModelFamilyTests",
                   "TimeSeries", "ReferenceData", "dynamic_regression_reference.json")
STEPS = 12


def whitened(column, order, arma):
    """One-step errors of a column under the error model, over their standard deviation at unit innovation variance."""
    if order[0] + order[2] == 0:
        return column[~np.isnan(column)]
    fit = SARIMAX(column, order=(order[0], 0, order[2])).filter(np.r_[arma, 1.0])
    errors = fit.filter_results.forecasts_error[0] / np.sqrt(fit.filter_results.forecasts_error_cov[0, 0])
    return errors[~np.isnan(column)]


def penalised(y, x, order, strength, ratio, starts):
    d = order[1]
    dy = np.diff(y, d) if d else y
    dx = np.diff(x, d, axis=0) if d else x
    seen = np.where(np.isnan(dy), np.nan, 1.0)
    arma = np.zeros(order[0] + order[2])
    slopes = np.zeros(x.shape[1])
    mean = 0.0
    for iteration in range(200):
        previous_mean = mean
        wy = whitened(dy, order, arma)
        wx = np.column_stack([whitened(c * seen, order, arma) for c in dx.T])
        if d == 0:
            ones = whitened(seen, order, arma)
            # The mean is free of the penalty: taken out by projection, and recovered from the slopes afterwards.
            out = lambda v: v - ones * (ones @ v) / (ones @ ones)
            net = ElasticNet(alpha=strength, l1_ratio=ratio, fit_intercept=False, tol=1e-15, max_iter=1000000)
            new = net.fit(np.column_stack([out(c) for c in wx.T]), out(wy)).coef_
            mean = ones @ (wy - wx @ new) / (ones @ ones)
        else:
            net = ElasticNet(alpha=strength, l1_ratio=ratio, fit_intercept=False, tol=1e-15, max_iter=1000000)
            new = net.fit(wx, wy).coef_
        moved = max(abs(mean - previous_mean), np.abs(new - slopes).max())
        slopes = new
        model = SARIMAX(y - mean - x @ slopes, order=order)
        params, _ = maximum(model, starts)
        arma = params[:-1]
        if arma.size == 0 or (iteration > 0 and moved < 1e-11):
            return mean, slopes, arma, params[-1]
    raise RuntimeError("the mean and slopes do not settle")


def case(name, y, x, order, penalty=None, strength=0.0, ratio=0.0, starts=6):
    n = len(y)
    if penalty is None:
        model = SARIMAX(y, exog=x[:n], order=order, trend=None)
        if order[1] == 0:
            # The mean as a regressor, so that it is a level and not SARIMAX's intercept of the recursion.
            model = SARIMAX(y, exog=np.column_stack([np.ones(n), x[:n]]), order=order)
        params, _ = maximum(model, starts)
        k = x.shape[1] + (order[1] == 0)
        mean, slopes = (params[0], params[1:k]) if order[1] == 0 else (0.0, params[:k])
        arma, variance = params[k:-1], params[-1]
    else:
        mean, slopes, arma, variance = penalised(y, x[:n], order, strength, ratio, starts)
    rest = SARIMAX(y - mean - x[:n] @ slopes, order=order).filter(np.r_[arma, variance])
    line = mean + x @ slopes
    print(f"{name}: mean {mean:.6f} slopes {np.round(slopes, 6)} arma {np.round(arma, 6)} variance {variance:.6f}", flush=True)
    return {"name": name, "order": list(order), "penalty": penalty or "None", "strength": strength, "ratio": ratio,
            "series": [None if np.isnan(v) else float(v) for v in y], "exog": [values(c) for c in x[:n + STEPS].T],
            "mean": float(mean), "slopes": values(slopes), "ar": values(arma[:order[0]]), "ma": values(arma[order[0]:]),
            "variance": float(variance), "fitted": values(rest.fittedvalues + line[:n]),
            "forecast": values(rest.forecast(STEPS) + line[n:n + STEPS])}


def main():
    for name, module in (("numpy", np), ("scipy", scipy), ("statsmodels", statsmodels)):
        if module.__version__ != PINNED[name]:
            raise SystemExit(f"{name} {module.__version__} is installed; these references need {PINNED[name]}")
    warnings.simplefilter("ignore")
    t = np.arange(200)
    rng = np.random.default_rng(21)
    x = np.round(np.column_stack([np.sin(t / 5.0) * 3 + 0.02 * t, rng.normal(0, 1, 200), rng.normal(0, 1, 200)]), 6)
    line = x @ [1.5, -0.8, 0.05]
    level = np.round(simulate(150, [0.6], [0.3], 22, mean=12.0) + line[:150], 6)
    walk = np.round(simulate(150, [0.5], [0.3], 23, mean=40.0, integrate=1) + line[:150], 6)
    twice = np.round(simulate(150, [], [0.4], 24, integrate=2) + line[:150], 6)
    cases = [
        case("default (1,0,1)", level, x, (1, 0, 1)),
        case("(1,0,0) one column", level, x[:, :1], (1, 0, 0)),
        case("(0,0,0)", level, x, (0, 0, 0)),
        case("(2,0,1) missing", gaps(level, 0, 30, 31, 149), x, (2, 0, 1)),
        case("(1,1,1)", walk, x, (1, 1, 1)),
        case("(0,2,1)", twice, x, (0, 2, 1)),
        case("L2 (1,0,1)", level, x, (1, 0, 1), "L2", 0.5, 0.0),
        case("L1 (1,0,1)", level, x, (1, 0, 1), "L1", 0.2, 1.0),
        case("L1 (1,1,1)", walk, x, (1, 1, 1), "L1", 0.15, 1.0),
        case("elastic net (1,0,0) missing", gaps(level, 40, 41, 90), x, (1, 0, 0), "ElasticNet", 0.3, 0.4),
    ]
    with open(OUT, "w", newline="\n") as f:
        json.dump({"versions": {**PINNED, "scikit-learn": sklearn.__version__}, "cases": cases}, f, allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
