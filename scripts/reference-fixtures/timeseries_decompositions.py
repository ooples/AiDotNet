"""Generate the time-series decomposition reference fixture (statsmodels).

    python -I scripts/reference-fixtures/timeseries_decompositions.py

Writes tests/AiDotNet.Tests/IntegrationTests/DecompositionMethods/ReferenceData/timeseries_decompositions.json: the
series, and for each series the components of seasonal_decompose and STL under several settings. A missing value is
null. The script refuses to run against another version of NumPy or statsmodels.
"""

import json
import os
import sys

import numpy as np
import statsmodels
from statsmodels.tsa.seasonal import STL, seasonal_decompose

PINNED = {"numpy": "2.5.5", "statsmodels": "0.15.0"}
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "tests", "AiDotNet.Tests", "IntegrationTests", "DecompositionMethods", "ReferenceData",
                   "timeseries_decompositions.json")


def series():
    r = np.random.default_rng(20261223)

    def make(n, period, level, slope, height):
        t = np.arange(n)
        shape = np.sin(2 * np.pi * t / period) + 0.4 * np.cos(4 * np.pi * t / period)
        return (level + slope * t) * (1 + height * shape) * np.exp(r.normal(scale=0.02, size=n))

    odd_value = make(60, 12, 300, 2.0, 0.1)
    odd_value[31] *= 3
    return {
        "monthly": (12, make(75, 12, 120, 1.5, 0.15)),
        "quarterly": (4, make(26, 4, 50, -0.4, 0.1)),
        "weekly": (7, make(40, 7, 1000, 3.0, 0.2)),
        "two_cycles": (6, make(12, 6, 10, 0.1, 0.2)),
        "with_outlier": (12, odd_value),
    }


def numbers(values):
    return [None if np.isnan(v) else float(v) for v in np.asarray(values, dtype=float)]


def parts(result):
    return {"trend": numbers(result.trend), "seasonal": numbers(result.seasonal), "residual": numbers(result.resid)}


def moving_average(y, period, model):
    uneven = np.arange(1.0, 6.0) / 15.0
    return {
        "default": parts(seasonal_decompose(y, model, period=period)),
        "one_sided": parts(seasonal_decompose(y, model, period=period, two_sided=False)),
        "filter": parts(seasonal_decompose(y, model, period=period, filt=uneven)),
        "extrapolate_3": parts(seasonal_decompose(y, model, period=period, extrapolate_trend=3)),
        "extrapolate_period": parts(seasonal_decompose(y, model, period=period, extrapolate_trend="period")),
        "one_sided_extrapolate_2": parts(
            seasonal_decompose(y, model, period=period, two_sided=False, extrapolate_trend=2)),
    }


def stl(y, period):
    return {
        "default": parts(STL(y, period=period).fit()),
        "robust": parts(STL(y, period=period, robust=True).fit()),
        "all_settings": parts(STL(y, period=period, seasonal=9, trend=2 * period + 1, low_pass=period + 3 + period % 2,
                                  seasonal_deg=0, trend_deg=1, low_pass_deg=0, seasonal_jump=2, trend_jump=3,
                                  low_pass_jump=4).fit(inner_iter=3, outer_iter=2)),
    }


def main():
    found = {"numpy": np.__version__, "statsmodels": statsmodels.__version__}
    if found != PINNED:
        sys.exit(f"needs {PINNED}, found {found}")
    cases = {}
    for name, (period, y) in series().items():
        cases[name] = {
            "period": period,
            "series": numbers(y),
            "additive": moving_average(y, period, "additive"),
            "multiplicative": moving_average(y, period, "multiplicative"),
            "stl": stl(y, period),
            "log_stl": stl(np.log(y), period),
        }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"versions": PINNED, "cases": cases}, f, indent=None, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    main()
