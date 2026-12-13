"""Reference answers for the classification issues #2821, #2830 and #2831 on the exact split the issues report: Iris,
train_test_split(test_size=0.2, random_state=42, stratify=y), 120 training and 30 test rows, no scaling.

Writes tests/AiDotNet.Tests/ModelFamilyTests/Classification/ReferenceData/classification_iris_reference.json, read by
ClassificationIrisReferenceTests. Run with the pinned interpreter (see README.md next to this file):
    python -I scripts/reference-fixtures/classification_iris.py
"""

import importlib.metadata as metadata
import json
import os
import sys

import numpy as np
from sklearn.datasets import load_iris
from sklearn.linear_model import RidgeClassifier
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.semi_supervised import LabelPropagation, LabelSpreading

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUTPUT = os.path.join(ROOT, "tests", "AiDotNet.Tests", "ModelFamilyTests", "Classification", "ReferenceData",
                      "classification_iris_reference.json")
PINNED = {"scikit-learn": "1.10.0", "numpy": "2.5.5", "statsmodels": "0.15.0"}
DATASETS = os.path.join(ROOT, "tests", "AiDotNet.Tests", "ModelFamilyTests", "Classification", "ReferenceData",
                        "datasets.json")


def main():
    found = {name: metadata.version(name) for name in PINNED}
    if found != PINNED:
        sys.exit(f"unpinned versions (found, pinned): {found}, {PINNED}")

    X, y = load_iris(return_X_y=True)
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    # #2821: scikit-learn's RidgeClassifier default (alpha = 1.0), and the near-unregularized alpha = 1e-4 that
    # AiDotNet's default reproduced, which differs from it on this split
    ridge = RidgeClassifier().fit(Xtr, ytr)
    ridge_small = RidgeClassifier(alpha=1e-4).fit(Xtr, ytr)

    # #2830: OneVsRestClassifier(GaussianNB) probabilities are the per-class positive probabilities over their row
    # sum. var_smoothing = 0: AiDotNet's GaussianNaiveBayes floors each variance at MinVariance (1e-9) instead of
    # adding 1e-9 times the largest variance, which no Iris variance comes near.
    ovr = OneVsRestClassifier(GaussianNB(var_smoothing=0.0)).fit(Xtr, ytr)
    proba = ovr.predict_proba(Xte)

    # #2831: LabelPropagation and LabelSpreading with AiDotNet's defaults (Gaussian kernel sigma 1, i.e. rbf gamma 0.5;
    # 1000 and 30 iterations; tolerance 1e-3; spreading alpha 0.2), alone and as the binary estimator of
    # OneVsRestClassifier, which uses their probabilities once they are IProbabilisticClassifier
    propagation = dict(kernel="rbf", gamma=0.5, max_iter=1000, tol=1e-3)
    spreading = dict(kernel="rbf", gamma=0.5, alpha=0.2, max_iter=30, tol=1e-3)
    lp = LabelPropagation(**propagation).fit(Xtr, ytr)
    ls = LabelSpreading(**spreading).fit(Xtr, ytr)
    ovr_lp = OneVsRestClassifier(LabelPropagation(**propagation)).fit(Xtr, ytr)
    ovr_ls = OneVsRestClassifier(LabelSpreading(**spreading)).fit(Xtr, ytr)

    # #2831: OrdinalRegression as OneVsRestClassifier's binary estimator on the ordinal diabetes split. A two-class
    # ordered logit is the logistic regression P(y = 1) = sigmoid(x b - a), so each binary fit is the unpenalized
    # statsmodels Logit MLE, and predict_proba divides the per-class probabilities by their row sum.
    import statsmodels.api as sm
    with open(DATASETS, encoding="utf-8") as handle:
        ordinal = json.load(handle)["diabetes_ordinal"]
    otr, oty, ote = np.array(ordinal["train_x"]), np.array(ordinal["train_y"]), np.array(ordinal["test_x"])
    per_class = np.column_stack([
        sm.Logit((oty == c).astype(float), sm.add_constant(otr)).fit(method="newton", tol=1e-14, maxiter=200,
                                                                     disp=False).predict(sm.add_constant(ote))
        for c in range(ordinal["classes"])])
    ordinal_ovr = per_class / per_class.sum(axis=1, keepdims=True)

    result = {
        "generator": "scripts/reference-fixtures/classification_iris.py",
        "versions": found,
        "split": "sklearn.datasets.load_iris; train_test_split(test_size=0.2, random_state=42, stratify=y)",
        "trainX": Xtr.tolist(), "trainY": ytr.tolist(), "testX": Xte.tolist(), "testY": yte.tolist(),
        "RidgeClassifier": {
            "reference": "sklearn.linear_model.RidgeClassifier()  # alpha=1.0",
            "predicted": ridge.predict(Xte).tolist(),
            "decision": ridge.decision_function(Xte).tolist(),
            "predictedAlpha1e-4": ridge_small.predict(Xte).tolist(),
        },
        "OneVsRestClassifier": {
            "reference": "sklearn.multiclass.OneVsRestClassifier(sklearn.naive_bayes.GaussianNB(var_smoothing=0.0))",
            "predicted": ovr.predict(Xte).tolist(),
            "probabilities": proba.tolist(),
        },
        "LabelPropagation": {
            "reference": "sklearn.semi_supervised.LabelPropagation(kernel='rbf', gamma=0.5, max_iter=1000, tol=1e-3)",
            "probabilities": lp.predict_proba(Xte).tolist(),
            "oneVsRestProbabilities": ovr_lp.predict_proba(Xte).tolist(),
        },
        "LabelSpreading": {
            "reference": "sklearn.semi_supervised.LabelSpreading(kernel='rbf', gamma=0.5, alpha=0.2, max_iter=30, "
                         "tol=1e-3)",
            "probabilities": ls.predict_proba(Xte).tolist(),
            "oneVsRestProbabilities": ovr_ls.predict_proba(Xte).tolist(),
        },
        "OrdinalRegression": {
            "reference": "OneVsRest over statsmodels Logit(y == c, add_constant(X)) MLE on datasets.json "
                         "diabetes_ordinal, rows divided by their sum",
            "oneVsRestProbabilities": ordinal_ovr.tolist(),
        },
    }
    with open(OUTPUT, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(result, handle, indent=1)
        handle.write("\n")
    print("ridge rows differing between alpha 1 and 1e-4:", int((ridge.predict(Xte) != ridge_small.predict(Xte)).sum()),
          "accuracy", (ridge.predict(Xte) == yte).mean(), (ridge_small.predict(Xte) == yte).mean())
    print("ovr largest probability", proba.max())


if __name__ == "__main__":
    main()
