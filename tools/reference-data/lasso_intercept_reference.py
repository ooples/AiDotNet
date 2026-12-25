"""Lasso with an unpenalized intercept from scikit-learn, the reference for AdmmInterceptReferenceTests.

scikit-learn minimizes 1/(2n) * ||y - Xw - b||^2 + alpha * ||w||_1, so the penalty of a solver that minimizes
1/2 * ||y - Xw - b||^2 + strength * ||w||_1 is strength = n * alpha.
"""
import math

import numpy as np
import sklearn
from sklearn.linear_model import Lasso

ROWS, STRENGTH = 24, 1.5
x = np.array([[math.sin((row + 1.0) * (column + 1.3)) + 0.5 * column for column in range(4)] for row in range(ROWS)])
y = np.array([5.0 + 0.7 * r[0] - 0.6 * r[1] + 0.02 * r[2] + 0.3 * r[3] + 0.05 * math.sin(5.0 * i) for i, r in enumerate(x)])

if __name__ == "__main__":
    fit = Lasso(alpha=STRENGTH / ROWS, tol=1e-14, max_iter=1_000_000).fit(x, y)
    print("scikit-learn", sklearn.__version__)
    print("coefficients", [float(w) for w in fit.coef_])
    print("intercept", float(fit.intercept_))
