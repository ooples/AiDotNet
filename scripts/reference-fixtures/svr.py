"""Writes ModelFamilyTests/Regression/ReferenceData/svr.json: scikit-learn's SVR.

LIBSVM keeps kernel values in single precision, which leaves its predictions correct to about six digits. So this script
takes from it which rows lie inside, on and outside the tube, solves the remaining linear equations in double precision and
moves rows between the three groups until the optimality conditions hold.

scikit-learn 1.10.0 picks the wrong support rows for a precomputed kernel when rows weigh zero: the same kernel computed by
SVR itself gives other predictions. The rows of weight zero are therefore removed before the fit.
"""

import json
import pathlib
import sys

import numpy as np
import sklearn
from sklearn.svm import SVR

PINNED = "1.10.0"
if sklearn.__version__ != PINNED:
    sys.exit(f"scikit-learn {sklearn.__version__} is installed, {PINNED} is pinned.")

OUT = pathlib.Path(__file__).parents[2] / "tests/AiDotNet.Tests/ModelFamilyTests/Regression/ReferenceData/svr.json"
SCIKIT_KERNEL = {"RBF": "rbf", "Linear": "linear", "Polynomial": "poly", "Sigmoid": "sigmoid", "Precomputed": "precomputed"}
LIMIT = 2_000_000
rng = np.random.default_rng(31)


def dataset(rows, columns, scale=1.0):
    x = np.round(rng.normal(size=(rows, columns)), 4)
    y = np.round(scale * (x[:, 0] + 0.7 * x[:, 1] ** 2 + 0.3 * rng.normal(size=rows)), 4)
    weights = np.round(rng.uniform(0.2, 3.0, rows), 3)
    weights[::9] = 0.0
    return {"x": x, "y": y, "query": np.round(1.3 * rng.normal(size=(12, columns)), 4), "weights": weights}


DATA = {"small": dataset(60, 3), "large": dataset(140, 5, 20.0)}
cases = []


def gram(a, b, kernel, gamma, degree, coef0):
    dot = a @ b.T
    if kernel == "Linear":
        return dot
    if kernel == "Precomputed":
        return (dot + 1.0) ** 2
    if kernel == "Polynomial":
        return (gamma * dot + coef0) ** degree
    if kernel == "Sigmoid":
        return np.tanh(gamma * dot + coef0)
    return np.exp(-gamma * ((a[:, None] - b[None]) ** 2).sum(-1))


def refined(k, y, upper, epsilon, model):
    """The coefficients and the intercept in double precision."""
    coef = np.zeros(len(y))
    coef[model.support_] = model.dual_coef_[0]
    signs = np.sign(coef)
    bound = np.abs(coef) >= upper * (1 - 1e-9)
    free = (np.abs(coef) > 1e-9) & ~bound
    signs[~free & ~bound] = 0.0
    if not free.any():
        # A range of intercepts is optimal; LIBSVM takes its middle.
        coef = signs * upper * bound
        rest = y - k @ coef
        high = np.r_[(rest - epsilon)[signs > 0], (rest + epsilon)[signs == 0]].min()
        low = np.r_[(rest + epsilon)[signs < 0], (rest - epsilon)[signs == 0]].max()
        if low > high or abs((low + high) / 2 - model.intercept_[0]) > 1e-5:
            sys.exit("The support vectors at their bound do not satisfy the optimality conditions.")
        return coef, float((low + high) / 2)
    slack = 1e-10 * max(1.0, np.abs(y).max())
    for _ in range(100):
        n = free.sum()
        coef = signs * upper * bound
        a = np.block([[k[np.ix_(free, free)], np.ones((n, 1))], [np.ones((1, n)), np.zeros((1, 1))]])
        solution = np.linalg.solve(a, np.r_[y[free] - epsilon * signs[free] - k[free] @ coef, -coef.sum()])
        coef[free] = solution[:n]
        residual = y - k @ coef - solution[n]
        over = free & (coef * signs > upper)
        turned = free & (coef * signs < 0.0)
        inside = bound & (residual * signs < epsilon - slack)
        outside = (signs == 0.0) & (np.abs(residual) > epsilon + slack)
        if not (over | turned | inside | outside).any():
            return coef, float(solution[n])
        # One row at a time changes its place, which keeps the search from going round in circles.
        row = np.flatnonzero(over | turned | inside | outside)[0]
        free[row] = inside[row] or outside[row]
        bound[row] = over[row]
        signs[row] = np.sign(residual[row]) if outside[row] else 0.0 if turned[row] else signs[row]
    sys.exit("No set of support vectors satisfies the optimality conditions.")


def add(data, kernel="RBF", weighted=False, C=1.0, epsilon=0.1, gamma="scale", degree=3, coef0=0.0):
    x, y, query, weights = (DATA[data][k] for k in ("x", "y", "query", "weights"))
    value = {"scale": 1.0 / (x.shape[1] * x.var()), "auto": 1.0 / x.shape[1]}.get(gamma, gamma)
    if weighted:
        x, y, weights = (v[weights > 0] for v in (x, y, weights))
    else:
        weights = np.ones(len(y))
    k = gram(x, x, kernel, value, degree, coef0)
    for tolerance in (1e-10, 1e-8, 1e-6):
        model = SVR(kernel=SCIKIT_KERNEL[kernel], C=C, epsilon=epsilon, gamma=value, degree=degree, coef0=coef0,
                    tol=tolerance, max_iter=LIMIT)
        model.fit(k if kernel == "Precomputed" else x, y, sample_weight=weights)
        if model.n_iter_ < LIMIT:
            break
    else:
        sys.exit("LIBSVM did not converge.")
    coef, intercept = refined(k, y, C * weights, epsilon, model)
    predictions = gram(query, x, kernel, value, degree, coef0) @ coef + intercept
    own = model.predict(gram(query, x, kernel, value, degree, coef0) if kernel == "Precomputed" else query)
    if np.abs(own - predictions).max() > 1e-5 * max(1.0, np.abs(y).max()):
        sys.exit("The refined solution is not scikit-learn's.")
    print(data, kernel, weighted, C, epsilon, gamma, tolerance, model.support_.size, flush=True)
    cases.append({
        "data": data, "kernel": kernel, "weighted": weighted, "c": C, "epsilon": epsilon,
        "gamma": 0.0 if gamma in ("scale", "auto") else gamma,
        **({"gammaMode": "Auto"} if gamma == "auto" else {}), "degree": degree, "coef0": coef0,
        "support": int(np.count_nonzero(coef)), "intercept": intercept, "predictions": predictions.tolist()})


for data in DATA:
    for kernel in SCIKIT_KERNEL:
        add(data, kernel)
        add(data, kernel, weighted=True, C=0.3, epsilon=0.25)
add("small", gamma=0.4, C=10.0, epsilon=0.0)
add("small", "Polynomial", degree=2, coef0=1.5, gamma=0.3)
add("small", "Sigmoid", coef0=-0.5, gamma=0.1)
add("small", epsilon=50.0)
for data in DATA:
    add(data, gamma="auto")
add("small", "Polynomial", gamma="auto")

OUT.write_text(json.dumps({
    "source": f"scripts/reference-fixtures/svr.py, scikit-learn {sklearn.__version__}, numpy {np.__version__}",
    "datasets": {k: {n: v.tolist() for n, v in d.items()} for k, d in DATA.items()}, "cases": cases}) + "\n", newline="\n")
print(len(cases), "cases,", OUT.stat().st_size, "bytes")
