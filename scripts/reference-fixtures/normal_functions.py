"""SciPy values for tests/AiDotNet.Tests/UnitTests/Evaluation/NormalFunctionReferenceTests.cs.

Usage: python normal_functions.py (needs scipy; written with 1.16)
"""
import numpy as np
from scipy import stats

print("probit", [(p, stats.norm.ppf(p)) for p in (1e-9, 0.01, 0.3, 0.975)])
print("normal", [(z, stats.norm.cdf(z)) for z in (-8.0, -1.3, 0.4, 2.5)])
for n in (12, 150):
    i = np.arange(n)
    a, b = np.sin(i), np.sin(i) + 0.2 * np.cos(3.0 * i) + 0.03
    print("paired t", n, stats.ttest_rel(a, b))
i = np.arange(20)
chi = stats.friedmanchisquare(np.sin(i), np.sin(i) + 0.4 * np.cos(3.0 * i), 0.3 + np.sin(2.0 * i)).statistic
f = 19 * chi / (40 - chi)  # Iman and Davenport
print("friedman", f, stats.f.sf(f, 2, 38))
print("crps", [(y, y * (2 * stats.norm.cdf(y) - 1) + 2 * stats.norm.pdf(y) - 1 / np.sqrt(np.pi)) for y in (-3.0, 0.7)])
