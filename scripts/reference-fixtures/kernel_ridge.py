"""Reference predictions of scikit-learn's KernelRidge for KernelGammaTests. See README.md in this folder."""
import json
from pathlib import Path

import numpy as np
import sklearn
from sklearn.kernel_ridge import KernelRidge

OUT = Path(__file__).resolve().parents[2] / "tests/AiDotNet.Tests/ModelFamilyTests/Regression/ReferenceData/kernel-ridge.json"
SCIKIT_KERNEL = {"RBF": "rbf", "Laplacian": "laplacian", "Polynomial": "poly", "Sigmoid": "sigmoid"}

rng = np.random.default_rng(7)
x = np.round(rng.normal(size=(40, 3)) * [1.0, 2.0, 0.5] + [0.0, 1.0, -0.5], 6)
query = np.round(rng.normal(size=(12, 3)) * [1.0, 2.0, 0.5] + [0.0, 1.0, -0.5], 6)
y = np.round(5.0 + np.sin(x[:, 0]) + 0.3 * x[:, 1] * x[:, 2] + 0.1 * rng.normal(size=40), 6)
cases = []
for kernel in SCIKIT_KERNEL:
    for gamma, degree, coef0, alpha in ((0.17, 2, 0.7, 0.3), (None, 3, 1.0, 1.0)):
        # AiDotNet subtracts the mean of the targets before the fit and adds it to the predictions; scikit-learn does not.
        model = KernelRidge(kernel=SCIKIT_KERNEL[kernel], gamma=gamma, degree=degree, coef0=coef0, alpha=alpha).fit(x, y - y.mean())
        system = model._get_kernel(x) + alpha * np.eye(len(x))
        assert np.abs(system @ model.dual_coef_ - (y - y.mean())).max() < 1e-10, kernel
        print(kernel, gamma, "condition", np.linalg.cond(system), "smallest eigenvalue", np.linalg.eigvalsh(system)[0])
        cases.append({"kernel": kernel, "gamma": gamma, "degree": degree, "coef0": coef0, "alpha": alpha,
                      "predictions": (model.predict(query) + y.mean()).tolist()})

OUT.write_text(json.dumps({
    "source": f"scripts/reference-fixtures/kernel_ridge.py, scikit-learn {sklearn.__version__}, numpy {np.__version__}",
    "x": x.tolist(), "y": y.tolist(), "query": query.tolist(), "cases": cases}) + "\n", newline="\n")
