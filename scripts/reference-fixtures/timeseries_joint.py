"""Reference fits of models whose parts are estimated together.

Writes tests/AiDotNet.Tests/ModelFamilyTests/TimeSeries/ReferenceData/joint_estimation_reference.json.

* TBATS with a level, a trend without damping, no Box-Cox transformation and ARMA(1, 1) errors, by the Python package
  tbats 1.2.1 (De Livera, Hyndman and Snyder 2011, section 3). The package searches from one start; here it is started
  from several and its lowest AIC is kept, so that the numbers are those of the likelihood's maximum and not of where one
  search stopped.
* GARCH(1, 1) with a constant mean in the likelihood (Bollerslev 1986, section 5), by scipy: conditional on the first
  observation, with the pre-sample variance at the sample variance, as scripts/reference-fixtures/timeseries.py has it.

    python -I scripts/reference-fixtures/timeseries_joint.py           # verify the stored fixture is reproduced
    python -I scripts/reference-fixtures/timeseries_joint.py --write   # regenerate it
"""
import argparse
import json
import os
import sys
import warnings
from importlib.metadata import version

import numpy as np
import scipy.optimize
import statsmodels.api as sm
from tbats.tbats import Components, Context

FIXTURE = os.path.join("tests", "AiDotNet.Tests", "ModelFamilyTests", "TimeSeries", "ReferenceData", "joint_estimation_reference.json")
HORIZON = 12

warnings.simplefilter("ignore")


def fit(y):
    context = Context(show_warnings=False, n_jobs=1)
    components = Components(use_trend=True, use_arma_errors=True, p=1, q=1)
    first = context.create_default_starting_params(y, components)
    # The state before the first observation is the package's own: the one its default start gives.
    x0 = context.create_params_optimizer()._calculate_seed_x0(y, first)
    best = None
    for alpha in (0.09, 0.4, 0.8):
        for ar, ma in ((0.0, 0.0), (0.5, 0.0), (0.0, 0.5), (0.7, -0.4), (-0.4, 0.7)):
            start = first.with_x0(x0).with_vector_values(np.array([alpha, 0.05, ar, ma]))
            model = context.create_params_optimizer().optimize(y, start, calculate_seed=False).optimal_model()
            if best is None or model.aic < best.aic:
                best = model
    return best


def series():
    return {
        "Nile flow, 1871-1958 (statsmodels.datasets.nile)": sm.datasets.nile.load_pandas().data["volume"].to_numpy(float)[:88],
        "Sunspots, 1709-2008 (statsmodels.datasets.sunspots)":
            sm.datasets.sunspots.load_pandas().data["SUNACTIVITY"].to_numpy(float)[-300:],
    }


def garch():
    macro = sm.datasets.macrodata.load_pandas().data
    y = 100.0 * np.diff(np.log(macro["realinv"].to_numpy(float)))[:190]
    presample = float(np.var(y, ddof=1))

    def variances(x):
        e, s2 = y - x[3], np.empty(len(y))
        s2[0] = presample
        for t in range(1, len(y)):
            s2[t] = x[0] + x[1] * e[t - 1] ** 2 + x[2] * s2[t - 1]
        return e, s2

    def objective(x):
        if x[0] <= 0 or x[1] < 0 or x[2] < 0 or x[1] + x[2] >= 1:
            return np.inf
        e, s2 = variances(x)
        return 0.5 * float(np.sum(np.log(s2[1:]) + e[1:] ** 2 / s2[1:]))

    best = None
    for a, b in ((0.05, 0.9), (0.1, 0.8), (0.2, 0.6), (0.3, 0.3)):
        x = np.array([presample * (1 - a - b), a, b, y.mean()])
        for _ in range(4):
            found = scipy.optimize.minimize(objective, x, method="Nelder-Mead",
                                            options={"maxiter": 20000, "xatol": 1e-11, "fatol": 1e-13})
            x = found.x
        if best is None or found.fun < best.fun:
            best = found
    omega, alpha, beta, mean = best.x
    e, s2 = variances(best.x)
    variance = [omega + alpha * e[-1] ** 2 + beta * s2[-1]]
    while len(variance) < HORIZON:
        variance.append(omega + (alpha + beta) * variance[-1])
    return {"series": "US real investment, quarterly growth in percent, 1959-2006 (statsmodels.datasets.macrodata)",
            "omega": omega, "alpha": alpha, "beta": beta, "mean": mean, "variance": variance, "train": y.tolist()}


def build():
    cases = []
    for name, y in series().items():
        model = fit(y)
        alpha, beta, ar, ma = model.params.to_vector()
        cases.append({"series": name, "alpha": alpha, "beta": beta, "ar": ar, "ma": ma,
                      "sse": float(np.sum(model.resid_boxcox ** 2)), "fitted": model.y_hat[:5].tolist(),
                      "forecast": model.forecast(steps=HORIZON).tolist(), "train": y.tolist()})
    return {"generator": "scripts/reference-fixtures/timeseries_joint.py",
            "versions": {"numpy": np.__version__, "tbats": version("tbats"), "statsmodels": version("statsmodels")},
            "cases": cases, "garch": garch()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    built = build()
    if parser.parse_args().write:
        with open(FIXTURE, "w", encoding="utf-8", newline="\n") as file:
            json.dump(built, file, indent=1)
            file.write("\n")
        return 0
    with open(FIXTURE, encoding="utf-8") as file:
        stored = json.load(file)
    for old, new in zip(stored["cases"], built["cases"], strict=True):
        if abs(old["sse"] - new["sse"]) > 1e-6 * old["sse"]:
            print(f"differs: {old['series']}")
            return 1
    if abs(stored["garch"]["mean"] - built["garch"]["mean"]) > 1e-6:
        print("differs: GARCH")
        return 1
    print("reproduced")
    return 0


if __name__ == "__main__":
    sys.exit(main())
