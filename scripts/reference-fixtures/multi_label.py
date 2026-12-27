"""Reference answers for the multi-label classifiers on 120 training and 40 test rows with
four features and three noisy, correlated labels.

Writes tests/AiDotNet.Tests/ModelFamilyTests/Classification/ReferenceData/multi_label_reference.json, read by
MultiLabelReferenceTests. Run with the pinned versions (see README.md next to this file):
    python -I scripts/reference-fixtures/multi_label.py

RAkELClassifier has no case: scikit-learn has no counterpart, and its labelsets and softmax fit are AiDotNet's own.
"""

import importlib.metadata as metadata
import json
import os
import sys

import numpy as np
from sklearn.multioutput import ClassifierChain, MultiOutputClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import NearestNeighbors

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUTPUT = os.path.join(ROOT, "tests", "AiDotNet.Tests", "ModelFamilyTests", "Classification", "ReferenceData",
                      "multi_label_reference.json")
PINNED = {"scikit-learn": "1.9.1", "numpy": "2.5.3"}
NEIGHBORS, SMOOTHING = 5, 1.0


def label_powerset(Xtr, Ytr, Xte):
    """GaussianNB over the label combinations; a label's probability is the sum over the combinations that hold it."""
    combinations, classes = np.unique(Ytr, axis=0, return_inverse=True)
    return GaussianNB().fit(Xtr, classes.ravel()).predict_proba(Xte) @ combinations


def mlknn(Xtr, Ytr, Xte):
    """Zhang and Zhou (2007), equations 1 to 3, on scikit-learn's neighbours; a training row is not its own neighbour."""
    n, k, s = len(Xtr), NEIGHBORS, SMOOTHING
    index = NearestNeighbors(n_neighbors=k, algorithm="brute").fit(Xtr)
    train_counts = Ytr[index.kneighbors(return_distance=False)].sum(axis=1)
    test_counts = Ytr[index.kneighbors(Xte, return_distance=False)].sum(axis=1)
    result = np.empty(test_counts.shape)
    for label in range(Ytr.shape[1]):
        has = Ytr[:, label] == 1
        prior = (s + has.sum()) / (2 * s + n)
        with_label = np.bincount(train_counts[has, label], minlength=k + 1)
        without = np.bincount(train_counts[~has, label], minlength=k + 1)
        given_with = (s + with_label) / (s * (k + 1) + with_label.sum())
        given_without = (s + without) / (s * (k + 1) + without.sum())
        yes = prior * given_with[test_counts[:, label]]
        no = (1 - prior) * given_without[test_counts[:, label]]
        result[:, label] = yes / (yes + no)
    return result


def main():
    found = {name: metadata.version(name) for name in PINNED}
    if found != PINNED:
        sys.exit(f"unpinned versions (found, pinned): {found}, {PINNED}")

    rng = np.random.default_rng(540)
    X = np.round(rng.uniform(-2, 2, size=(160, 4)), 6)
    noise = rng.normal(scale=0.7, size=(160, 3))
    Y = np.column_stack([X[:, 0], X[:, 1], X[:, 0] + X[:, 2]]) + noise > 0
    Y = Y.astype(int)
    Xtr, Xte, Ytr, Yte = X[:120], X[120:], Y[:120], Y[120:]

    relevance = MultiOutputClassifier(GaussianNB()).fit(Xtr, Ytr)
    # AiDotNet hands the probability of the earlier labels down the chain, not the 0/1 answer
    chains = {name: ClassifierChain(GaussianNB(), order=order, chain_method="predict_proba").fit(Xtr, Ytr)
              for name, order in (("natural", [0, 1, 2]), ("explicit", [2, 0, 1]))}

    answers = {
        "BinaryRelevance": ("sklearn.multioutput.MultiOutputClassifier(GaussianNB())",
                            np.column_stack([p[:, 1] for p in relevance.predict_proba(Xte)])),
        "ClassifierChainNatural": ("sklearn.multioutput.ClassifierChain(GaussianNB(), order=[0, 1, 2], "
                                   "chain_method='predict_proba')", chains["natural"].predict_proba(Xte)),
        "ClassifierChainExplicit": ("sklearn.multioutput.ClassifierChain(GaussianNB(), order=[2, 0, 1], "
                                    "chain_method='predict_proba')", chains["explicit"].predict_proba(Xte)),
        "LabelPowerset": ("sklearn.naive_bayes.GaussianNB() on the label combinations, summed per label",
                          label_powerset(Xtr, Ytr, Xte)),
        "MLkNNClassifier": ("Zhang and Zhou (2007) on sklearn.neighbors.NearestNeighbors(n_neighbors=5), smoothing 1",
                            mlknn(Xtr, Ytr, Xte)),
    }
    result = {
        "generator": "scripts/reference-fixtures/multi_label.py",
        "versions": found,
        "trainX": Xtr.tolist(), "trainY": Ytr.tolist(), "testX": Xte.tolist(),
    }
    for name, (reference, probabilities) in answers.items():
        margin = np.abs(probabilities - 0.5).min()
        print(f"{name}: accuracy {((probabilities > 0.5) == Yte).mean():.4f}, closest to 0.5 by {margin:.2g}")
        if margin < 1e-6:
            sys.exit(f"{name}: a probability is too close to 0.5 to compare the labels")
        result[name] = {"reference": reference, "probabilities": probabilities.tolist()}

    with open(OUTPUT, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(result, handle, indent=1)
        handle.write("\n")


if __name__ == "__main__":
    main()
