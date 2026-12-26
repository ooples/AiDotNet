"""Reference forecasts for series that keep growing or hardly return to their level.

Writes tests/AiDotNet.Tests/ModelFamilyTests/TimeSeries/ReferenceData/growing_series_reference.json. On such a series the
autoregressive coefficient is close to 1 or above it. The answers are those of statsmodels:

* AutoReg, conditional least squares, whose coefficient is kept as fitted;
* STLForecast(y, ARIMA, order=(1, 0, 0), trend="ct"): the last season put back on the forecast of the adjusted series;
* ARIMA(1, 0, 1) with a constant and a time trend, and ARIMA(1, 1, 1) with a drift, the linear part of Zhang's hybrid.

    python -I scripts/reference-fixtures/timeseries_growing_series.py           # verify the stored fixture is reproduced
    python -I scripts/reference-fixtures/timeseries_growing_series.py --write   # regenerate it
"""
import argparse
import json
import os
import sys
import warnings

import numpy as np
import statsmodels
import statsmodels.api as sm
from statsmodels.tsa.ar_model import AutoReg
from statsmodels.tsa.seasonal import STL
from statsmodels.tsa.statespace.sarimax import SARIMAX

FIXTURE = os.path.join("tests", "AiDotNet.Tests", "ModelFamilyTests", "TimeSeries", "ReferenceData",
                       "growing_series_reference.json")
HORIZON = 12
SEARCH = {"disp": 0, "maxiter": 2000, "pgtol": 1e-10, "factr": 10.0}

warnings.simplefilter("ignore")


def series():
    macro = sm.datasets.macrodata.load_pandas().data
    co2 = sm.datasets.co2.load_pandas().data["co2"].resample("MS").mean().interpolate()
    return {
        "US real GDP, quarterly 1959-2006 (statsmodels.datasets.macrodata)": (macro["realgdp"].to_numpy(float)[:191], 4),
        "CO2 at Mauna Loa, monthly, 228 values (statsmodels.datasets.co2)": (co2.to_numpy(float)[-240:-12], 12),
    }


def around_a_line(y, order, linear):
    """ARIMA(order, trend="ct" or "c"), which is a regression on time with ARMA errors, fitted to the last digit."""
    time = np.arange(1.0, len(y) + HORIZON + 1)
    terms = np.column_stack([np.ones_like(time), time])[:, : 2 if linear else 1]
    fit = SARIMAX(y, exog=terms[: len(y)], order=order).fit(**SEARCH)
    fit = SARIMAX(y, exog=terms[: len(y)], order=order).fit(fit.params, method="nm", disp=0, maxiter=20000, xtol=1e-10, ftol=1e-12)
    return fit, np.asarray(fit.forecast(HORIZON, exog=terms[len(y):]))


def build():
    cases = []
    for name, (y, period) in series().items():
        n = len(y)
        for trend in ("c", "ct"):
            fit = AutoReg(y, 1, trend=trend).fit()
            cases.append({"model": "AutoReg", "series": name, "trend": trend, "coefficient": float(fit.params[-1]),
                          "forecast": fit.forecast(HORIZON).tolist()})
        seasonal = STL(y, period=period).fit().seasonal
        fit, forecast = around_a_line(y - seasonal, (1, 0, 0), True)
        cases.append({"model": "STLForecast", "series": name, "trend": "ct", "period": period,
                      "coefficient": float(fit.arparams[0]),
                      "forecast": (forecast + np.resize(seasonal[-period:], HORIZON)).tolist()})
        fit, forecast = around_a_line(y, (1, 0, 1), True)
        cases.append({"model": "ARIMA", "series": name, "d": 0, "trend": "ct", "coefficient": float(fit.arparams[0]),
                      "forecast": forecast.tolist()})
        # The drift is fitted on the differences alone, as the hybrid does.
        fit, forecast = around_a_line(np.diff(y), (1, 0, 1), False)
        cases.append({"model": "ARIMA", "series": name, "d": 1, "trend": "t", "coefficient": float(fit.arparams[0]),
                      "forecast": (y[-1] + np.cumsum(forecast)).tolist()})
    return {
        "generator": "scripts/reference-fixtures/timeseries_growing_series.py",
        "versions": {"numpy": np.__version__, "statsmodels": statsmodels.__version__},
        "series": {name: y.tolist() for name, (y, _) in series().items()},
        "cases": cases,
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    built = build()
    if parser.parse_args().write:
        os.makedirs(os.path.dirname(FIXTURE), exist_ok=True)
        with open(FIXTURE, "w", encoding="utf-8", newline="\n") as file:
            json.dump(built, file, indent=1)
            file.write("\n")
        return 0
    with open(FIXTURE, encoding="utf-8") as file:
        stored = json.load(file)
    for old, new in zip(stored["cases"], built["cases"], strict=True):
        spread = np.std(stored["series"][old["series"]])
        if np.max(np.abs(np.subtract(old["forecast"], new["forecast"]))) > 1e-6 * spread:
            print(f"differs: {old['model']} {old['series']} {old['trend']}")
            return 1
    print("reproduced")
    return 0


if __name__ == "__main__":
    sys.exit(main())
