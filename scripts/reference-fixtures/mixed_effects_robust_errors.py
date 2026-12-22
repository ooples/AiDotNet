"""Robust standard errors of fixed effects for MixedEffectsRobustErrorTests.

Without groups: statsmodels OLS with cov_type="HC0".
With groups: statsmodels MixedLM (REML, random intercept), then the sandwich A (sum s_g s_g') A with s_g = X_g' V_g^-1 r_g
at the fitted variance components, as in SAS PROC MIXED's EMPIRICAL option and clubSandwich's CR0.

Run: python mixed_effects_robust_errors.py   (numpy, statsmodels)
"""
import numpy as np
import statsmodels.api as sm

n, groups = 60, 12
i = np.arange(n)
g = (i * i + i // 7) % groups
x1 = np.sin(1.7 * i) * 2.0
x2 = np.cos(0.9 * i + 0.4)
noise = np.sin(12.9898 * i + 0.3) * (0.3 + 0.4 * np.abs(x1))
y = 1.5 + 0.8 * x1 - 0.5 * x2 + 1.1 * np.cos(2.3 * g * g + 0.2) + noise
X = np.column_stack([np.ones(n), x1, x2])

ols = sm.OLS(y, X).fit(cov_type="HC0")
print("HC0", [float(f"{v:.15g}") for v in ols.bse])

fit = sm.MixedLM(y, X, groups=g).fit(reml=True, method="bfgs", gtol=1e-9)
beta, s2, tau = fit.fe_params, fit.scale, float(np.asarray(fit.cov_re)[0, 0])
bread, meat = np.zeros((3, 3)), np.zeros((3, 3))
for k in range(groups):
    Xg, r = X[g == k], y[g == k] - X[g == k] @ beta
    Vi = np.linalg.inv(s2 * np.eye(len(r)) + tau)
    bread += Xg.T @ Vi @ Xg
    s = Xg.T @ Vi @ r
    meat += np.outer(s, s)
A = np.linalg.inv(bread)
print("variances", s2, tau)
print("model", [float(f"{v:.15g}") for v in np.sqrt(np.diag(A))])
print("robust", [float(f"{v:.15g}") for v in np.sqrt(np.diag(A @ meat @ A))])
