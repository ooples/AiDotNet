"""Reference values for the penalized fixed effects of the mixed models (MixedEffectsPenaltyTests).

statsmodels 0.15.0, MixedLM.fit_regularized: the variance components are those of the unpenalized fit, then the fixed
effects minimize r' V^-1 r + sum_j alpha_j |b_j|. AiDotNet minimizes sigma^2 / 2 r' V^-1 r + l1 sum_j |b_j| +
l2 / 2 sum_j b_j^2, so alpha_j = 2 l1 / sigma^2, and the intercept has no penalty. statsmodels has no squared penalty for
mixed models; that solution is the linear system written out here.

Run: python mixed_effects_penalties.py
"""
import numpy as np
import statsmodels.api as sm

n, groups = 60, 12
i = np.arange(n)
g = (i * i + i // 7) % groups
x = np.column_stack([np.sin(1.7 * i) * 2.0, np.cos(0.9 * i + 0.4)])
noise = np.sin(12.9898 * i + 0.3) * (0.3 + 0.4 * np.abs(x[:, 0]))
y = 1.5 + 0.8 * x[:, 0] - 0.5 * x[:, 1] + 1.1 * np.cos(2.3 * g * g + 0.2) + noise
X = sm.add_constant(x)
fit = sm.MixedLM(y, X, groups=g).fit(reml=True, method="bfgs", gtol=1e-12, maxiter=1000)
s2, d = fit.scale, float(np.asarray(fit.cov_re)[0, 0])

V = np.eye(n) * s2 + d * (g[:, None] == g[None, :])
W = np.linalg.inv(V)


def blups(beta):
    r = W @ (y - X @ beta)
    return np.array([d * r[g == k].sum() for k in range(3)])


def show(name, beta, covariance=None):
    print(name, "fixed", [float(v) for v in beta], "first BLUPs", [float(v) for v in blups(beta)])
    if covariance is not None:
        print("   standard errors", [float(v) for v in np.sqrt(np.diag(covariance))])


show("none", np.asarray(fit.fe_params))
for l1 in (6.0, 30.0):
    alpha = np.array([0.0, 1.0, 1.0]) * 2.0 * l1 / s2
    model = sm.MixedLM(y, X, groups=g)
    # The further arguments go to the unpenalized fit.
    penalized = model.fit_regularized(alpha=alpha, ptol=1e-13, maxit=100000, ceps=1e-12, reml=True, gtol=1e-12)
    show(f"l1={l1}", np.asarray(penalized.fe_params))
l2 = 25.0
P = np.diag([0.0, l2, l2])
M = s2 * X.T @ W @ X
K = np.linalg.inv(M + P)
show(f"l2={l2}", K @ (s2 * X.T @ W @ y), s2 * K @ M @ K)

# The Poisson model with a log link, fitted by the Laplace approximation written out here: first beta and the random
# intercept's standard deviation, then beta alone with the L2 penalty.
from scipy.optimize import minimize

counts = np.round(np.exp(0.6 * y))


def laplace(beta, sd):
    total = 0.0
    for k in range(groups):
        rows = g == k
        if not rows.any():
            continue
        eta0, c, v = X[rows] @ beta, counts[rows], 0.0
        for _ in range(100):
            mu = np.exp(eta0 + sd * v)
            step = (sd * (c - mu).sum() - v) / (1.0 + sd * sd * mu.sum())
            v += step
            if abs(step) < 1e-14:
                break
        mu = np.exp(eta0 + sd * v)
        total += (c * np.log(mu) - mu).sum() - 0.5 * v * v - 0.5 * np.log(1.0 + sd * sd * mu.sum())
    return total


options = {"xatol": 1e-10, "fatol": 1e-13, "maxiter": 100000, "maxfev": 100000}
start = np.array([0.8, 0.4, -0.3, 0.5])
for _ in range(3):
    start = minimize(lambda t: -laplace(t[:3], t[3]), start, method="Nelder-Mead", options=options).x
print("poisson unpenalized", start.tolist())
best = start[:3]
for _ in range(3):
    best = minimize(lambda b: -laplace(b, start[3]) + 0.5 * 5.0 * (b[1:] ** 2).sum(), best, method="Nelder-Mead",
                    options=options).x
print("poisson l2=5.0", best.tolist())

# Standard errors for LinearMixedModelPaperTests and GeneralizedLinearMixedModelPaperTests. The fixed effects of the unpenalized Poisson model: the inverse of
# X' V^-1 X in the working linear model at the fit.
beta, sd = start[:3], start[3]
eta = X @ beta
for k in range(groups):
    rows = g == k
    if rows.any():
        v = minimize(lambda v: -(counts[rows] * (eta[rows] + sd * v[0]) - np.exp(eta[rows] + sd * v[0])).sum()
                     + 0.5 * v[0] ** 2, [0.0], options={"gtol": 1e-12}).x[0]
        eta[rows] = eta[rows] + sd * v
W = np.linalg.inv(np.diag(np.exp(-eta)) + sd * sd * (g[:, None] == g[None, :]))
print("poisson standard errors", np.sqrt(np.diag(np.linalg.inv(X.T @ W @ X))).tolist())


# The variance components of the linear model: numerical second derivatives of the restricted log-likelihood.
def restricted(t):
    V = np.eye(n) * t[0] + t[1] * (g[:, None] == g[None, :])
    W = np.linalg.inv(V)
    A = X.T @ W @ X
    r = y - X @ np.linalg.solve(A, X.T @ W @ y)
    return -0.5 * (np.linalg.slogdet(V)[1] + np.linalg.slogdet(A)[1] + r @ W @ r)


t = minimize(lambda t: -restricted(t), [s2, d], method="Nelder-Mead", options=options).x
step = np.eye(2) * 1e-4
H = np.array([[-(restricted(t + a + b) - restricted(t + a - b) - restricted(t - a + b) + restricted(t - a - b)) / 4e-8
               for a in step] for b in step])
error = np.sqrt(np.diag(np.linalg.inv(H)))
print("variance components", t.tolist(), "standard errors", error.tolist(),
      "intervals", (t * np.exp(-1.959963984540054 * error / t)).tolist(), (t * np.exp(1.959963984540054 * error / t)).tolist())
V = np.eye(n) * t[0] + t[1] * (g[:, None] == g[None, :])
print("fixed effect standard errors", np.sqrt(np.diag(np.linalg.inv(X.T @ np.linalg.inv(V) @ X))).tolist())


# The Poisson model with the integral over the random intercept computed by 60-point adaptive Gauss-Hermite quadrature.
nodes, weights = np.polynomial.hermite.hermgauss(60)


def quadrature(beta, sd):
    total = 0.0
    for k in range(groups):
        rows = g == k
        if not rows.any():
            continue
        eta0, c, v = X[rows] @ beta, counts[rows], 0.0
        for _ in range(100):
            mu = np.exp(eta0 + sd * v)
            change = (sd * (c - mu).sum() - v) / (1.0 + sd * sd * mu.sum())
            v += change
            if abs(change) < 1e-14:
                break
        spread = 1.0 / np.sqrt(1.0 + sd * sd * np.exp(eta0 + sd * v).sum())
        points = v + np.sqrt(2.0) * spread * nodes
        logs = [(c * (eta0 + sd * u) - np.exp(eta0 + sd * u)).sum() - 0.5 * u * u + x * x for u, x in zip(points, nodes)]
        total += max(logs) + np.log((weights * np.exp(np.array(logs) - max(logs))).sum() * spread / np.sqrt(np.pi))
    return total


best = start
for _ in range(3):
    best = minimize(lambda t: -quadrature(t[:3], t[3]), best, method="Nelder-Mead", options=options).x
print("poisson quadrature", best.tolist())
