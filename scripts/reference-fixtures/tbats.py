"""Reference optimum for TBATSModelExactAnswerTests.The_fit_reaches_the_least_squared_innovations.

De Livera, Hyndman and Snyder (2011): the sum of squared innovations of TBATS(1, 1, {p, q}, {<12, 1>}), as a function of the
smoothing weights and the ARMA coefficients, the starting state being the regression that makes it smallest. It is written
here from the paper's matrices, not from the C# code, and minimised by scipy's Nelder-Mead from eight starts, within the
paper's forecastibility condition (no eigenvalue of F - g w' outside the unit circle, with 1e-4 for rounding).

    python -I scripts/reference-fixtures/tbats.py        numpy 2.5.5, scipy 1.18.1

The figures the test quotes for the Python package come from tbats 1.2.1, TBATS(use_box_cox=False, use_trend=True,
use_damped_trend=False, seasonal_periods=[12]), with its errors set to ARMA(0, 0) and ARMA(1, 1).
"""
import math

import numpy as np
import scipy.optimize

PERIOD, STATES = 12, 4


def series(n=120):
    state = 77

    def uniform():
        nonlocal state
        state = state * 16807 % 2147483647
        return state / 2147483647.0

    out, level, trend, s, s_star, e = [], 50.0, 0.2, 6.0, -3.0, 0.0
    w = 2 * math.pi / PERIOD
    for _ in range(n):
        z = math.sqrt(-2 * math.log(uniform())) * math.cos(2 * math.pi * uniform())
        e = 0.5 * e + z
        out.append(level + trend + s + e)
        level += trend + 0.3 * e
        trend += 0.01 * e
        s, s_star = s * math.cos(w) + s_star * math.sin(w) + 0.05 * e, -s * math.sin(w) + s_star * math.cos(w)
    return np.array(out)


def evaluate(x, y, forecast=False):
    """x = (alpha, beta, gamma1, gamma2[, phi, theta]); the squared innovations, or the 12 forecasts."""
    g, (phi, theta) = x[:4], (x[4:] if len(x) > 4 else (0.0, 0.0))
    if not (0 <= g[0] <= 1 and 0 <= g[1] <= 1) or max(abs(g[2:])) > 1 or abs(phi) >= 1 or abs(theta) >= 1:
        return 1e12
    a = 2 * math.pi / PERIOD
    f = np.array([[1, 1, 0, 0], [0, 1, 0, 0], [0, 0, math.cos(a), math.sin(a)], [0, 0, -math.sin(a), math.cos(a)]])
    w = np.array([1.0, 1.0, 1.0, 0.0])
    if np.abs(np.linalg.eigvals(f - np.outer(g, w))).max() >= 1.0001:
        return 1e12
    # Column 0 starts from the zero state, column k + 1 from the k-th unit state with a zero series.
    states = np.hstack([np.zeros((STATES, 1)), np.eye(STATES)])
    errors = np.zeros((len(y), STATES + 1))
    for t in range(len(y)):
        errors[t] = -(w @ states)
        errors[t, 0] += y[t]
        states = f @ states + np.outer(g, errors[t])
    innovations = np.zeros_like(errors)
    for t in range(len(y)):
        innovations[t] = errors[t] - (phi * errors[t - 1] + theta * innovations[t - 1] if t else 0.0)
    start = np.linalg.lstsq(-innovations[:, 1:], innovations[:, 0], rcond=None)[0]
    left = innovations[:, 0] + innovations[:, 1:] @ start
    if not forecast:
        return float(left @ left)
    state = states[:, 0] + states[:, 1:] @ start
    expected = phi * (errors[-1, 0] + errors[-1, 1:] @ start) + theta * left[-1]
    out = []
    for _ in range(PERIOD):
        out.append(float(w @ state + expected))
        state = f @ state + g * expected
        expected *= phi
    return out


def main():
    y = series()
    for arma in (False, True):
        rng, best = np.random.default_rng(0), None
        for _ in range(8):
            x = np.r_[rng.uniform(0.05, 0.9), rng.uniform(0, 0.1), rng.uniform(-0.1, 0.1, 2)]
            if arma:
                x = np.r_[x, rng.uniform(-0.6, 0.6, 2)]
            if evaluate(x, y) >= 1e12:
                continue
            found = scipy.optimize.minimize(evaluate, x, args=(y,), method="Nelder-Mead", options={
                "maxiter": 4000, "maxfev": 6000, "xatol": 1e-9, "fatol": 1e-10, "adaptive": True})
            if best is None or found.fun < best.fun:
                best = found
        print("ARMA(1, 1)" if arma else "ARMA(0, 0)", round(best.fun, 8), best.x.round(6).tolist())
        print("  forecast", [round(v, 6) for v in evaluate(best.x, y, forecast=True)])


if __name__ == "__main__":
    main()
