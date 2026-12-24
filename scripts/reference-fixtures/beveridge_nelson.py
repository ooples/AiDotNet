"""Generate the reference fixture of the Beveridge-Nelson decomposition (statsmodels).

    python -I scripts/reference-fixtures/beveridge_nelson.py

Writes tests/AiDotNet.Tests/IntegrationTests/DecompositionMethods/ReferenceData/beveridge_nelson.json. statsmodels has no
such decomposition, but it has the models and their forecasts. The permanent part at a time is by definition the forecast for
the far future, made at that time, less the average growth until then, so it is computed that way. The script refuses to run
against other versions.
"""

import json
import os
import sys
import warnings

import numpy as np
import scipy
import statsmodels
from scipy.optimize import minimize
from statsmodels.tsa.api import VAR
from statsmodels.tsa.ar_model import AutoReg, ar_select_order
from statsmodels.tsa.arima.model import ARIMA

PINNED = {"numpy": "2.5.5", "scipy": "1.18.1", "statsmodels": "0.15.0"}
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "tests", "AiDotNet.Tests", "IntegrationTests", "DecompositionMethods", "ReferenceData", "beveridge_nelson.json")
FAR = 400


def autoregression(y):
    """An autoregression of the changes by least squares, its order by BIC; changes before the start count as the average."""
    w = np.diff(y, axis=0)
    k = w.shape[1]
    if k == 1:
        most = int(round(12 * (len(w) / 100) ** 0.25))
        order = max(ar_select_order(w[:, 0], most, ic="bic", trend="c").ar_lags or [0])
        params = AutoReg(w[:, 0], order, trend="c").fit().params
        constant, lags = params[:1], params[1:].reshape(order, 1, 1)
    else:
        model = VAR(w)
        order = int(model.select_order(trend="c").selected_orders["bic"])
        fit = model.fit(order, trend="c")
        constant, lags = fit.intercept, fit.coefs
    mean = np.linalg.solve(np.eye(k) - lags.sum(0), constant)
    trend = [y[0]]
    for t in range(1, len(y)):
        known = list(np.vstack([np.zeros((order, k)), w[:t] - mean]))
        for _ in range(FAR if order else 0):
            known.append(sum(lags[i] @ known[-1 - i] for i in range(order)))
        trend.append(y[t] + sum(known[order + t:], np.zeros(k)))
    return {"order": order, "trend": np.array(trend).T.tolist()}


def arima(y, p, q):
    w = np.diff(y)
    model = ARIMA(w, order=(p, 0, q), trend="c")
    params = model.fit().params
    # The search of fit() stops where its approximate gradient gets inexact. This one goes on to the maximum.
    for _ in range(4):
        params = minimize(lambda x: -model.loglike(x) if x[-1] > 0 else 1e9, params, method="Nelder-Mead",
                          options={"xatol": 1e-11, "fatol": 1e-13, "maxiter": 20000, "maxfev": 20000}).x
    trend = [y[0]]
    for t in range(1, len(y)):
        # A missing next value, because the filter needs two values.
        filtered = ARIMA(np.append(w[:t], np.nan), order=(p, 0, q), trend="c").filter(params)
        ahead = np.append(filtered.predict(t, t), filtered.forecast(FAR)) - params[0]
        trend.append(y[t] + ahead.sum())
    return {"p": p, "q": q, "params": params.tolist(), "trend": trend}


def main():
    found = {"numpy": np.__version__, "scipy": scipy.__version__, "statsmodels": statsmodels.__version__}
    if found != PINNED:
        sys.exit(f"needs {PINNED}, found {found}")
    warnings.simplefilter("ignore")
    r = np.random.default_rng(20261228)
    n = 120
    e = r.normal(size=(n, 3))
    x = np.zeros((n, 3))
    for t in range(2, n):
        x[t, 0] = 0.5 * x[t - 1, 0] - 0.3 * x[t - 2, 0] + e[t, 0]
        x[t, 1] = 0.4 * x[t - 1, 1] + 0.5 * x[t - 1, 0] + e[t, 1]
        x[t, 2] = e[t, 2] + 0.6 * e[t - 1, 2]
    level = 50 + np.cumsum(0.3 + x, axis=0)
    cases = []
    for name, y in (("wave", level[:, 0]), ("average", level[:, 2]), ("walk", 20 + np.cumsum(0.1 + e[:, 1]))):
        case = {"name": name, "series": y.tolist(), "standard": autoregression(y[:, None])}
        case["arima"] = [arima(y, p, q) for p, q in ((2, 0), (0, 1), (1, 1))] if name != "walk" else []
        cases.append(case)
    both = level[:, :2] * [1.0, 40.0]
    several = {"series": both.T.tolist(), **autoregression(both)}
    print([(c["name"], c["standard"]["order"], [a["params"] for a in c["arima"]]) for c in cases], several["order"])
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"libraries": found, "cases": cases, "several": several}, f, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    main()
