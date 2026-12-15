"""Reference answers for issue #2886 part 2: OrdinalLogisticRegression must reach the cumulative-logit maximum-likelihood
estimate that statsmodels OrderedModel(distr="logit") reports, also when the features sit far from zero.

The data follow the issue's reproduction: 600 rows, x1 ~ N(50, 10), x2 ~ N(0, 1), latent 0.08 x1 + x2 + Logistic(0, 1)
cut at 3.5 and 4.5 into the ordered classes 0, 1, 2; the first 450 rows train and the last 150 test.

Writes tests/AiDotNet.Tests/ModelFamilyTests/Classification/ReferenceData/ordinal_logit_reference.json, read by
OrdinalLogisticRegressionReferenceTests. Run with the pinned interpreter (see README.md next to this file):
    python -I scripts/reference-fixtures/ordinal_logit.py
"""

import importlib.metadata as metadata
import json
import os
import platform
import sys

import numpy as np
from scipy.optimize import minimize
from statsmodels.miscmodels.ordinal_model import OrderedModel

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUTPUT = os.path.join(ROOT, "tests", "AiDotNet.Tests", "ModelFamilyTests", "Classification", "ReferenceData",
                      "ordinal_logit_reference.json")
PINNED = {"numpy": "2.5.5", "scipy": "1.18.1", "statsmodels": "0.15.0"}
SEED = 2886
SHIFT = 1000.0
# L2 penalty 0.5 * lambda * ||beta||^2 on the summed negative log-likelihood (cut points unpenalized), as
# OrdinalLogisticRegression's regularization argument applies it
PENALTY = 25.0


def fit(model):
    """Newton from statsmodels' start to the maximum-likelihood optimum (on the training split it converges at tol
    1e-14 in 18 iterations; on the shifted features it stops at maxiter a few 1e-6 away in probability)."""
    return model.fit(method="newton", maxiter=200, tol=1e-14, disp=False)


def cut_points(model, params):
    return model.transform_threshold_params(params)[1:-1]


def main():
    found = {name: metadata.version(name) for name in PINNED}
    if found != PINNED:
        sys.exit(f"unpinned versions (found, pinned): {found}, {PINNED}")

    rng = np.random.default_rng(SEED)
    n = 600
    x1 = rng.normal(50.0, 10.0, n)
    x2 = rng.normal(0.0, 1.0, n)
    latent = 0.08 * x1 + x2 + rng.logistic(0.0, 1.0, n)
    y = np.where(latent < 3.5, 0, np.where(latent < 4.5, 1, 2))
    X = np.column_stack([x1, x2])
    Xtr, Xte, ytr, yte = X[:450], X[450:], y[:450], y[450:]

    model = OrderedModel(ytr, Xtr, distr="logit")
    result = fit(model)
    params = result.params
    if not result.mle_retvals["converged"]:
        sys.exit("statsmodels' Newton fit did not converge")
    gradient = model.score(params)
    proba = result.model.predict(params, exog=Xte)

    # The shifted features have the same optimum: the cut points absorb beta . shift
    shifted = OrderedModel(ytr, Xtr + SHIFT, distr="logit")
    shifted_result = fit(shifted)
    shifted_proba = shifted.predict(shifted_result.params, exog=Xte + SHIFT)

    # Penalized fit: minimize -loglike + 0.5 * PENALTY * ||beta||^2 in statsmodels' own parametrization
    k = Xtr.shape[1]

    def objective(p):
        return -model.loglike(p) + 0.5 * PENALTY * np.dot(p[:k], p[:k])

    def gradient_of(p):
        g = -model.score(p)
        g[:k] += PENALTY * p[:k]
        return g

    penalized = minimize(objective, params, jac=gradient_of, method="BFGS", options=dict(gtol=1e-10, maxiter=10000))
    penalized_proba = model.predict(penalized.x, exog=Xte)

    result_json = {
        "reference": "statsmodels.miscmodels.ordinal_model.OrderedModel(y, X, distr='logit')",
        "seed": SEED,
        "shift": SHIFT,
        "versions": dict(found, python=platform.python_version()),
        "trainX": Xtr.tolist(),
        "trainY": ytr.astype(int).tolist(),
        "testX": Xte.tolist(),
        "testY": yte.astype(int).tolist(),
        "coefficients": params[:k].tolist(),
        "cutPoints": cut_points(model, params).tolist(),
        "logLikelihood": float(model.loglike(params)),
        "maxAbsScore": float(np.max(np.abs(gradient))),
        "probabilities": proba.tolist(),
        "predicted": proba.argmax(axis=1).astype(int).tolist(),
        "shiftedMaxProbabilityDifference": float(np.max(np.abs(shifted_proba - proba))),
        "penalty": PENALTY,
        "penalizedCoefficients": penalized.x[:k].tolist(),
        "penalizedCutPoints": cut_points(model, penalized.x).tolist(),
        "penalizedMaxAbsGradient": float(np.max(np.abs(gradient_of(penalized.x)))),
        "penalizedProbabilities": penalized_proba.tolist(),
    }

    with open(OUTPUT, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(result_json, handle, indent=1)
        handle.write("\n")
    print(f"wrote {OUTPUT}: coefficients {params[:k]}, cut points {cut_points(model, params)}, "
          f"max |score| {np.max(np.abs(gradient)):.2e}, shifted max |dp| {result_json['shiftedMaxProbabilityDifference']:.2e}, "
          f"penalized max |grad| {result_json['penalizedMaxAbsGradient']:.2e}")


if __name__ == "__main__":
    main()
