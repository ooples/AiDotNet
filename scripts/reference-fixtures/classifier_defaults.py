"""scikit-learn's answers with every setting left at its default, and those of its discriminant analyses with a value added to
the diagonal of the covariance, for ClassifierDefaultsReferenceTests.

Run with the versions pinned below: python scripts/reference-fixtures/classifier_defaults.py
"""
import json
import os
import sys
from importlib import metadata

import numpy as np
from sklearn.covariance import EmpiricalCovariance
from sklearn.datasets import load_iris, load_wine
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis, QuadraticDiscriminantAnalysis
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import BernoulliNB, CategoricalNB, ComplementNB, GaussianNB, MultinomialNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.semi_supervised import LabelPropagation, LabelSpreading

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUTPUT = os.path.join(ROOT, "tests", "AiDotNet.Tests", "ModelFamilyTests", "Classification", "ReferenceData",
                      "classifier_defaults.json")
PINNED = {"scikit-learn": "1.10.0", "numpy": "2.5.5"}


def split(load):
    X, y = load(return_X_y=True)
    return train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)


class Ridge(EmpiricalCovariance):
    """The covariance scikit-learn estimates, plus a value on its diagonal: AiDotNet's RegularizationParam."""

    def __init__(self, value=0.0):
        super().__init__()
        self.value = value

    def fit(self, X, y=None):
        super().fit(X)
        self.covariance_ = self.covariance_ + self.value * np.eye(X.shape[1])
        return self


def main():
    found = {name: metadata.version(name) for name in PINNED}
    if found != PINNED:
        sys.exit(f"unpinned versions (found, pinned): {found}, {PINNED}")

    iris, wine = split(load_iris), split(load_wine)
    counts = [np.round(part) if i < 2 else part for i, part in enumerate(wine)]
    bins = [np.round(part) if i < 2 else part for i, part in enumerate(iris)]
    # A constant column, and one that is the sum of two others.
    flat = [np.column_stack([part, np.full(len(part), 0.1), part[:, 0] + part[:, 1]]) if i < 2 else part
            for i, part in enumerate(iris)]
    sets = {"iris": iris, "wine": wine, "wine_counts": counts, "iris_bins": bins, "iris_collinear": flat}
    models = [
        ("GaussianNaiveBayes", GaussianNB, ["iris", "wine", "iris_collinear"]),
        ("MultinomialNaiveBayes", MultinomialNB, ["wine_counts"]),
        ("ComplementNaiveBayes", ComplementNB, ["wine_counts"]),
        ("BernoulliNaiveBayes", BernoulliNB, ["iris_bins"]),
        ("CategoricalNaiveBayes", CategoricalNB, ["iris_bins"]),
        ("LinearDiscriminantAnalysis", LinearDiscriminantAnalysis, ["iris", "wine", "iris_collinear"]),
        ("QuadraticDiscriminantAnalysis", QuadraticDiscriminantAnalysis, ["iris", "wine"]),
        ("KNeighborsClassifier", KNeighborsClassifier, ["iris", "wine"]),
        ("LabelPropagation", LabelPropagation, ["iris"]),
        ("LabelSpreading", LabelSpreading, ["iris"]),
    ]
    cases = []
    for name, create, names in models:
        for data in names:
            X, Xt, y, _ = sets[data]
            fitted = create().fit(X, y)
            cases.append({"model": name, "data": data, "labels": fitted.predict(Xt).tolist(),
                          "probabilities": fitted.predict_proba(Xt).tolist()})
            print(name, data, fitted.score(Xt, sets[data][3]))

    ridges = []
    for name, create, solver in [("LinearDiscriminantAnalysis", LinearDiscriminantAnalysis, "lsqr"),
                                 ("QuadraticDiscriminantAnalysis", QuadraticDiscriminantAnalysis, "eigen")]:
        for data in ["iris", "wine"]:
            X, Xt, y, _ = sets[data]
            for value in [1e-4, 0.1]:
                fitted = create(solver=solver, covariance_estimator=Ridge(value)).fit(X, y)
                ridges.append({"model": name, "data": data, "regularization": value, "labels": fitted.predict(Xt).tolist(),
                               "probabilities": fitted.predict_proba(Xt).tolist()})

    try:
        QuadraticDiscriminantAnalysis().fit(flat[0], flat[2])
        sys.exit("QuadraticDiscriminantAnalysis accepted the collinear columns.")
    except np.linalg.LinAlgError as error:
        print("refused:", error)

    with open(OUTPUT, "w", encoding="utf-8", newline="\n") as handle:
        json.dump({"generator": "scripts/reference-fixtures/classifier_defaults.py", "versions": found,
                   "sets": {name: {"trainX": s[0].tolist(), "testX": s[1].tolist(), "trainY": s[2].tolist()}
                            for name, s in sets.items()},
                   "cases": cases, "ridges": ridges}, handle)
        handle.write("\n")


if __name__ == "__main__":
    main()
