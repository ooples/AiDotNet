"""scikit-learn's comparisons of labels with true classes, and the gap statistic from its definition.

Writes tests/AiDotNet.Tests/IntegrationTests/Clustering/ReferenceData/clustering_evaluation_reference.json, with the data.

Run with the pinned interpreter (see README.md next to this file):
    python -I scripts/reference-fixtures/clustering_evaluation.py
"""

import importlib.metadata as metadata
import json
import os
import sys

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np
from sklearn import metrics
from sklearn.cluster import KMeans
from threadpoolctl import threadpool_limits

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUTPUT = os.path.join(ROOT, "tests", "AiDotNet.Tests", "IntegrationTests", "Clustering", "ReferenceData",
                      "clustering_evaluation_reference.json")
PINNED = {"scikit-learn": "1.10.0", "scipy": "1.18.1", "numpy": "2.3.5"}


def check_versions():
    found = {name: metadata.version(name) for name in PINNED}
    if found != PINNED:
        sys.exit(f"unpinned versions: found {found}, pinned {PINNED}")
    return found


def plain(value):
    return np.asarray(value).tolist()


def blobs(rng, centers, per, spread):
    return np.round(np.vstack([rng.normal(c, spread, size=(per, len(c))) for c in centers]), 4)


def agreement_cases(rng):
    """scikit-learn's comparisons of labels with true classes."""
    truth = rng.integers(0, 4, size=120)
    noisy = np.where(rng.uniform(size=120) < 0.7, truth, rng.integers(-1, 6, size=120))
    pairs = {"noisy": (truth, noisy), "independent": (truth, rng.integers(0, 3, size=120)),
             "renamed": (truth, (truth + 1) % 4 * 7), "split": (truth, truth * 2 + rng.integers(0, 2, size=120)),
             "one-cluster": (truth, np.zeros(120, dtype=int)), "one-class": (np.zeros(120, dtype=int), truth),
             "both-one": (np.zeros(9, dtype=int), np.full(9, 5)), "singletons": (np.arange(9), np.arange(9)[::-1]),
             "one-row": (np.array([3]), np.array([1]))}
    cases = []
    for name, (true, predicted) in pairs.items():
        joint = np.unique(np.stack([true, predicted]), axis=1, return_counts=True)[1] / len(true)
        cases.append({
            "name": name, "true": plain(true), "predicted": plain(predicted),
            "adjustedRand": metrics.adjusted_rand_score(true, predicted), "rand": metrics.rand_score(true, predicted),
            "pairs": plain(metrics.pair_confusion_matrix(true, predicted) // 2),
            "fowlkesMallows": metrics.fowlkes_mallows_score(true, predicted),
            "homogeneity": metrics.homogeneity_score(true, predicted), "completeness": metrics.completeness_score(true, predicted),
            "vMeasure": metrics.v_measure_score(true, predicted), "vMeasureBeta": metrics.v_measure_score(true, predicted, beta=0.3),
            "normalized": [metrics.normalized_mutual_info_score(true, predicted, average_method=method)
                           for method in ("arithmetic", "geometric", "min", "max")],
            "adjusted": metrics.adjusted_mutual_info_score(true, predicted),
            "information": metrics.mutual_info_score(true, predicted), "jointEntropy": float(-(joint * np.log(joint)).sum())})
    return cases


def gap_case(rng):
    """The gap statistic by its definition (Tibshirani, Walther and Hastie 2001), for unclustered rows and three groups."""
    cases = []
    for name, x, k_max in [("unclustered", rng.uniform(0, 1, size=(120, 2)), 5),
                           ("three-groups", blobs(rng, [(0, 0), (8, 0), (4, 7)], 40, 0.8), 6)]:
        x = np.round(x, 4)

        def dispersion(rows, k):
            return np.log(KMeans(k, n_init=10, random_state=0).fit(rows).inertia_)

        real, mean, error = [], [], []
        for k in range(1, k_max + 1):
            logs = [dispersion(rng.uniform(x.min(axis=0), x.max(axis=0), size=x.shape), k) for _ in range(200)]
            real.append(dispersion(x, k))
            mean.append(float(np.mean(logs)))
            error.append(float(np.std(logs) * np.sqrt(1 + 1 / 200)))
        gap = np.array(mean) - np.array(real)
        chosen = next((k for k in range(1, k_max) if gap[k - 1] >= gap[k] - error[k]), k_max)
        cases.append({"name": name, "data": plain(x), "gaps": plain(gap), "errors": error, "chosen": chosen})
    return cases


def main():
    document = {"versions": check_versions(), "agreement": agreement_cases(np.random.default_rng(37)),
                "gap": gap_case(np.random.default_rng(38))}
    with open(OUTPUT, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(document, handle, separators=(",", ":"))
        handle.write("\n")
    for case in document["gap"]:
        print(case["name"], case["chosen"], np.round(case["gaps"], 3), np.round(case["errors"], 3))


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
