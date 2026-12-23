"""Generate the L1 and L2 reference answers for BetaRegression and ZeroInflatedRegression.

Prints the case tables used by StatisticalRegressionPenaltyTests. Run from the repository root with the environment of
README.md:

    python -I scripts/reference-fixtures/statistical_regression_penalties.py

Each answer minimizes the penalized negative log-likelihood itself, in three steps: L-BFGS-B with every coefficient
split into a positive and a negative part finds which coefficients are zero, a root finder then drives the gradient of
the others below 1e-9, and the optimality condition of the zero ones is checked. The zero-inflated L1 cases are also
solved by statsmodels' fit_regularized.
"""

import sys

import numpy as np
import scipy
import statsmodels
import statsmodels.api as sm
from scipy.optimize import minimize, root
from scipy.special import digamma, expit, gammaln, polygamma

PINNED = {"scipy": "1.18.1", "statsmodels": "0.15.0"}
# L1 and L2 of the first part (mean or count), then of the second (precision or zero inflation).
CASES = [(0, 0.01, 0, 0.01), (0, 0, 0, 0), (2, 0, 0, 0), (0, 5, 0, 0), (0, 0, 2, 0), (0, 0, 0, 5), (1, 2, 0.5, 3),
         (1000, 0, 1000, 0)]

i = np.arange(80)
X = np.column_stack([np.ones(80), (i * 7 % 11) / 5 - 1, (i * 5 % 13) / 6 - 1, (i * 3 % 7) / 3 - 1])
RATE = expit(0.3 + 0.8 * X[:, 1] - 0.5 * X[:, 2] + 1.5 * ((i * 17 % 19) / 18 - 0.5) * (1 + 0.5 * X[:, 3]))
COUNT = np.where(i * 11 % 5 < 2, 0, np.floor(np.exp(0.6 + 0.5 * X[:, 1] - 0.4 * X[:, 2]) + (i * 13 % 7) / 3))


def beta_parts(t):
    mu, phi = expit(X @ t[:4]), np.exp(X @ t[4:])
    return mu, phi, digamma(mu * phi), digamma((1 - mu) * phi)


def beta_loss(t):
    mu, phi, _, _ = beta_parts(t)
    return -np.sum(gammaln(phi) - gammaln(mu * phi) - gammaln((1 - mu) * phi)
                   + (mu * phi - 1) * np.log(RATE) + ((1 - mu) * phi - 1) * np.log1p(-RATE))


def beta_gradient(t):
    mu, phi, da, db = beta_parts(t)
    star = np.log(RATE / (1 - RATE)) - (da - db)
    return -np.r_[X.T @ (phi * star * mu * (1 - mu)),
                  X.T @ (phi * (mu * star + np.log1p(-RATE) - db + digamma(phi)))]


def beta_scale(t):
    """The mean Fisher weight of each part, which multiplies BetaRegression's penalties."""
    mu, phi, _, _ = beta_parts(t)
    ta, tb = polygamma(1, mu * phi), polygamma(1, (1 - mu) * phi)
    mean = phi ** 2 * (ta + tb) * (mu * (1 - mu)) ** 2
    precision = phi ** 2 * (mu ** 2 * ta + (1 - mu) ** 2 * tb - polygamma(1, phi))
    return mean.mean(), precision.mean()


def zip_loss(t):
    eta, pi = X @ t[:4], expit(X @ t[4:])
    rate = np.exp(eta)
    return -np.sum(np.where(COUNT == 0, np.log(pi + (1 - pi) * np.exp(-rate)),
                            np.log1p(-pi) + COUNT * eta - rate - gammaln(COUNT + 1)))


def zip_gradient(t):
    rate, pi = np.exp(X @ t[:4]), expit(X @ t[4:])
    structural = np.where(COUNT == 0, pi / (pi + (1 - pi) * np.exp(-rate)), 0)
    return -np.r_[X.T @ ((1 - structural) * (COUNT - rate)), X.T @ (structural - pi)]


def solve(loss, gradient, case, start):
    l1 = np.r_[0, np.full(3, case[0]), 0, np.full(3, case[2])]
    l2 = np.r_[0, np.full(3, case[1]), 0, np.full(3, case[3])]

    def split(v):
        t = v[:8] - v[8:]
        g = gradient(t) + l2 * t
        return loss(t) + l1 @ (v[:8] + v[8:]) + l2 @ (t * t) / 2, np.r_[g + l1, l1 - g]

    v = minimize(split, np.r_[np.maximum(start, 0), np.maximum(-start, 0)], jac=True, method="L-BFGS-B",
                 bounds=[(0, None)] * 16, options=dict(maxiter=50000, maxfun=100000, ftol=1e-15, gtol=1e-8)).x
    t = v[:8] - v[8:]
    active = (l1 == 0) | (np.abs(t) > 1e-4)
    signs = np.sign(t)

    def stationary(a):
        full = np.zeros(8)
        full[active] = a
        return (gradient(full) + l1 * signs + l2 * full)[active]

    t = np.zeros(8)
    t[active] = root(stationary, (v[:8] - v[8:])[active], tol=1e-13).x
    g = gradient(t)
    if np.abs(stationary(t[active])).max() > 1e-9 or np.any(np.abs(g[~active]) > l1[~active]) \
            or np.any(np.sign(t[active & (l1 > 0)]) != signs[active & (l1 > 0)]):
        sys.exit(f"case {case} did not reach its optimum")
    return t


def solve_beta(case):
    t = np.r_[np.zeros(4), np.log(5.0), np.zeros(3)]
    for _ in range(500):  # the scale depends on the solution, so repeat until both agree
        mean, precision = beta_scale(t)
        new = solve(beta_loss, beta_gradient, (case[0] * mean, case[1] * mean, case[2] * precision, case[3] * precision), t)
        if np.abs(new - t).max() < 1e-12:
            return new
        t = new
    sys.exit(f"beta case {case}: the penalty scale did not settle")


def solve_zip(case):
    t = solve(zip_loss, zip_gradient, case, np.r_[0.5, np.zeros(3), -0.5, np.zeros(3)])
    if case[1] == case[3] == 0 and case[0] + case[2] > 0:
        # statsmodels puts the inflation coefficients first.
        alpha = np.r_[0, np.full(3, case[2]), 0, np.full(3, case[0])].astype(float)
        model = sm.ZeroInflatedPoisson(COUNT, X, exog_infl=X, inflation="logit")
        other = model.fit_regularized(start_params=np.r_[t[4:], t[:4]] + 0.01, alpha=alpha, acc=1e-13, maxiter=5000,
                                      trim_mode="size", size_trim_tol=1e-5, disp=0).params
        if np.abs(np.r_[other[4:], other[:4]] - t).max() > 1e-4:
            sys.exit(f"statsmodels disagrees on case {case}: {other}")
    return t


def main():
    for name, module in (("scipy", scipy), ("statsmodels", statsmodels)):
        if module.__version__ != PINNED[name]:
            sys.exit(f"{name} {module.__version__} is installed; the stored answers come from {PINNED[name]}")
    for name, solver in (("beta", solve_beta), ("zero-inflated Poisson", solve_zip)):
        print(name)
        for case in CASES:
            row = ", ".join("0.0" if v == 0 else repr(float(v)) for v in solver(case))
            print("        { " + ", ".join(repr(float(c)) for c in case) + ", new[] { " + row + " } },")


if __name__ == "__main__":
    main()
