"""HAR-RV reference: Corsi (2009), "A Simple Approximate Long-Memory Model of Realized Volatility", equation 8,
RV(t+1) = c + b_d RV(t) + b_w mean(RV(t-4..t)) + b_m mean(RV(t-21..t)) + e, estimated by ordinary least squares.

No code was released with the paper, so the regression is written out here in numpy: the regressors are plain trailing
means over 1, 5 and 22 days and the fit is numpy.linalg.lstsq, with and without the constant. The series is simulated
from the model itself with positive noise, so the three regressors are identified.
Default: verify; --write: regenerate tests/AiDotNet.Tests/UnitTests/Finance/ReferenceData/har_rv_reference.json.
"""
import numpy as np

from _fixture import fixture_path, parse_args, write_or_verify

FIXTURE = "tests/AiDotNet.Tests/UnitTests/Finance/ReferenceData/har_rv_reference.json"
DAYS, WEEK, MONTH = 260, 5, 22


def simulate():
    rng = np.random.default_rng(20090101)
    rv = list(0.5 + 0.5 * rng.random(MONTH))
    while len(rv) < DAYS:
        mean = 0.1 + 0.35 * rv[-1] + 0.3 * np.mean(rv[-WEEK:]) + 0.2 * np.mean(rv[-MONTH:])
        rv.append(mean * np.exp(0.4 * rng.standard_normal()))
    return np.array(rv)


def regressors(rv, t):
    return [rv[t], np.mean(rv[t - WEEK + 1:t + 1]), np.mean(rv[t - MONTH + 1:t + 1])]


def compute():
    rv = simulate()
    days = range(MONTH - 1, len(rv) - 1)
    x = np.array([regressors(rv, t) for t in days])
    y = np.array([rv[t + 1] for t in days])
    last = np.array(regressors(rv, len(rv) - 1))
    data = {"series": rv.tolist(), "design": x.reshape(-1).tolist(), "target": y.tolist()}
    for name, design, now in (("intercept", np.column_stack([np.ones(len(x)), x]), np.r_[1.0, last]), ("no_intercept", x, last)):
        beta = np.linalg.lstsq(design, y, rcond=None)[0]
        data[name] = {"coefficients": beta.tolist(), "fitted": (design @ beta).tolist(),
                      "forecast": float(now @ beta), "annualized": float(np.sqrt(252 * (now @ beta)))}
    return data


def main():
    args = parse_args(__doc__)
    write_or_verify(fixture_path(FIXTURE), compute(), args.write, relative_tolerance=1e-10)


if __name__ == "__main__":
    main()
