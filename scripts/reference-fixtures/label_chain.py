"""Writes ModelFamilyTests/Classification/ReferenceData/label_chain.json: scikit-learn's ClassifierChain, one logistic
regression per label, and logistic regression over label combinations, which is what RAkEL trains when one set holds all labels.
"""

import json
import pathlib
import sys

import numpy as np
import sklearn
from sklearn.datasets import load_iris, load_wine, make_multilabel_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.multioutput import ClassifierChain, MultiOutputClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC

PINNED = "1.10.0"
if sklearn.__version__ != PINNED:
    sys.exit(f"scikit-learn {sklearn.__version__} is installed, {PINNED} is pinned.")

OUT = pathlib.Path(__file__).parents[2] / "tests/AiDotNet.Tests/ModelFamilyTests/Classification/ReferenceData/label_chain.json"


def logistic():
    return LogisticRegression(solver="newton-cholesky", max_iter=1000, tol=1e-12)


def positive(probabilities):
    return np.stack([p[:, 1] for p in probabilities], axis=1)


def fold_of_rows(label):
    fold = np.empty(len(label), dtype=int)
    for number, (_, held) in enumerate(StratifiedKFold(4).split(label, label)):
        fold[held] = number
    return fold


def one_hot_case(name, load, order):
    x, y = load(return_X_y=True)
    train, test = train_test_split(np.arange(len(y)), test_size=0.3, random_state=0, stratify=y)
    return case(name, x[train], np.eye(3, dtype=int)[y[train]], x[test], order)


def case(name, x, y, q, order):
    chain = ClassifierChain(logistic(), order=order).fit(x, y)
    neighbors = ClassifierChain(KNeighborsClassifier(), order=order).fit(x, y)
    machine = ClassifierChain(SVC(kernel="linear", tol=1e-8), order=order).fit(x, y)
    folds = {}
    for method in ("predict", "predict_proba", "predict_log_proba", "decision_function"):
        # Row order matters: the folds are not shuffled.
        fitted = ClassifierChain(logistic() if method != "decision_function" else SVC(kernel="linear", tol=1e-8),
                                 order=order, cv=4, chain_method=method).fit(x, y)
        output = fitted.decision_function if method == "decision_function" else fitted.predict_proba
        folds[method] = {"labels": fitted.predict(q).tolist(), "output": output(q).tolist()}
    combinations, combination_of_row = np.unique(y, axis=0, return_inverse=True)
    powerset = logistic().fit(x, combination_of_row.ravel())
    return {
        "name": name, "order": order, "x": x.tolist(), "y": y.tolist(), "q": q.tolist(),
        "chainLabels": chain.predict(q).tolist(), "chainProbabilities": chain.predict_proba(q).tolist(),
        "neighborLabels": neighbors.predict(q).tolist(), "neighborProbabilities": neighbors.predict_proba(q).tolist(),
        "machineLabels": machine.predict(q).tolist(), "machineDecisions": machine.decision_function(q).tolist(),
        "folds": folds,
        "foldOfFirstLabel": fold_of_rows(y[:, order[0]]).tolist(),
        "separateProbabilities": positive(MultiOutputClassifier(logistic()).fit(x, y).predict_proba(q)).tolist(),
        "powersetProbabilities": (powerset.predict_proba(q) @ combinations).tolist(),
    }


rows, labels = make_multilabel_classification(150, 6, n_classes=3, n_labels=2, random_state=4)
cases = [
    one_hot_case("iris", load_iris, [0, 1, 2]),
    one_hot_case("wine", load_wine, [2, 0, 1]),
    case("several labels", rows[:110], labels[:110], rows[110:], [1, 2, 0]),
]
OUT.write_text(json.dumps({
    "source": f"scikit-learn {PINNED}, numpy {np.__version__}; written by scripts/reference-fixtures/label_chain.py",
    "cases": cases,
}) + "\n", newline="\n")
