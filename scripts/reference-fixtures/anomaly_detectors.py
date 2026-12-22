"""Reference fixtures for the tabular anomaly detectors (AiDotNet.AnomalyDetection).

Writes tests/AiDotNet.Tests/UnitTests/AnomalyDetection/ReferenceData/anomaly_detector_reference.json, which
AnomalyDetectorLibraryReferenceTests compares the detectors with:

    LocalOutlierFactor   scikit-learn LocalOutlierFactor (training factors, offset_, labels, novelty scores)
    KNNDetector          PyOD KNN(method='mean')
    COPODDetector        PyOD COPOD
    ECODDetector         PyOD ECOD
    IsolationForest      scikit-learn IsolationForest: per row, the mean and standard deviation over 50 seeds

Datasets: "plain" (normal cluster plus scattered rows), "constant" (the same with constant columns), "duplicates"
(40 copies of one row), "wide" (more features than rows) and, for IsolationForest, "missing" (NaN entries).

Nothing here runs at test time. Run it with the pinned interpreter, isolated (-I):

    python -I scripts/reference-fixtures/anomaly_detectors.py           # verify the stored fixture is reproduced
    python -I scripts/reference-fixtures/anomaly_detectors.py --write   # regenerate it
"""
import argparse
import importlib.metadata
import json
import os
import sys
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np  # noqa: E402
from pyod.models.copod import COPOD  # noqa: E402
from pyod.models.ecod import ECOD  # noqa: E402
from pyod.models.knn import KNN  # noqa: E402
from sklearn.ensemble import IsolationForest  # noqa: E402
from sklearn.neighbors import LocalOutlierFactor  # noqa: E402

PINNED = {"numpy": "2.5.5", "scipy": "1.18.1", "scikit-learn": "1.10.0", "pyod": "3.6.10"}
FIXTURE = os.path.join("tests", "AiDotNet.Tests", "UnitTests", "AnomalyDetection", "ReferenceData",
                       "anomaly_detector_reference.json")
CONTAMINATION = 0.1
FOREST_SEEDS = 50

warnings.simplefilter("ignore")


def datasets():
    # Rounded to 6 decimals so that the JSON holds exactly the numbers the libraries saw.
    rng = np.random.default_rng(20261222)
    plain = np.round(np.r_[rng.normal(size=(110, 3)), rng.uniform(-6, 6, size=(10, 3))], 6)
    query = np.round(np.r_[rng.normal(size=(12, 3)), rng.uniform(-9, 9, size=(8, 3))], 6)
    constant = np.c_[plain, np.full((120, 6), 0.1)]
    constant_query = np.c_[query, np.full((20, 6), 0.1)]
    duplicates = np.round(np.r_[np.zeros((40, 2)), rng.normal(5, 1, size=(8, 2)), rng.normal(3, 3, size=(4, 2))], 6)
    duplicates_query = np.round(np.r_[np.zeros((1, 2)), rng.normal(3, 3, size=(9, 2))], 6)
    wide = np.round(rng.normal(size=(30, 40)), 6)
    wide[29] += 3
    wide = np.round(wide, 6)
    wide_query = np.round(rng.normal(size=(6, 40)), 6)
    missing = plain.copy()
    missing[rng.random(missing.shape) < 0.08] = np.nan
    missing_query = query.copy()
    missing_query[::3, 1] = np.nan
    return {"plain": (plain, query), "constant": (constant, constant_query),
            "duplicates": (duplicates, duplicates_query), "wide": (wide, wide_query),
            "missing": (missing, missing_query)}


def numbers(values):
    return [None if np.isnan(v) else float(v) for v in np.asarray(values, dtype=float).ravel()]


def labels(outlier):
    return [-1 if o else 1 for o in outlier]


def build():
    data = datasets()
    cases = []
    for name in ("plain", "constant", "duplicates", "wide"):
        x, q = data[name]
        # 200 exceeds every training set: scikit-learn then uses n - 1 neighbours
        for k in (5, 20, 200):
            fitted = LocalOutlierFactor(k, contamination=CONTAMINATION)
            y = fitted.fit_predict(x)
            novelty = LocalOutlierFactor(k, contamination=CONTAMINATION, novelty=True).fit(x)
            cases.append({"detector": "LocalOutlierFactor", "data": name, "k": k, "threshold": float(-fitted.offset_),
                          "trainFlagged": int((y == -1).sum()), "queryScores": numbers(-novelty.score_samples(q)),
                          "queryLabels": [int(v) for v in novelty.predict(q)]})
        for k in (1, 5):
            m = KNN(n_neighbors=k, method="mean", contamination=CONTAMINATION).fit(x)
            s = m.decision_function(q)
            cases.append({"detector": "KNNDetector", "data": name, "k": k, "threshold": float(m.threshold_),
                          "trainFlagged": int(m.labels_.sum()), "queryScores": numbers(s),
                          "queryLabels": labels(s > m.threshold_)})
        for detector, m in (("COPODDetector", COPOD(contamination=CONTAMINATION)),
                            ("ECODDetector", ECOD(contamination=CONTAMINATION))):
            m.fit(x)
            threshold, flagged = float(m.threshold_), int(m.labels_.sum())
            s = m.decision_function(q)
            cases.append({"detector": detector, "data": name, "k": 0, "threshold": threshold, "trainFlagged": flagged,
                          "queryScores": numbers(s), "queryLabels": labels(s > threshold)})

    forests = []
    for name in ("plain", "constant", "duplicates", "wide", "missing"):
        x, q = data[name]
        for max_samples in (64, 256):
            both = np.r_[x, q]
            scores = np.array([-IsolationForest(n_estimators=100, max_samples=min(max_samples, len(x)),
                                                random_state=s).fit(x).score_samples(both)
                               for s in range(FOREST_SEEDS)])
            forests.append({"data": name, "maxSamples": max_samples, "seeds": FOREST_SEEDS,
                            "mean": numbers(scores.mean(0)), "sd": numbers(scores.std(0, ddof=1))})
    return {"versions": PINNED, "contamination": CONTAMINATION,
            "datasets": {n: {"columns": x.shape[1], "train": numbers(x), "query": numbers(q)}
                         for n, (x, q) in data.items()},
            "cases": cases, "forests": forests}


def same(a, b):
    if isinstance(a, dict):
        return isinstance(b, dict) and a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return isinstance(b, list) and len(a) == len(b) and all(map(same, a, b))
    if isinstance(a, float) and isinstance(b, (int, float)):
        return abs(a - b) <= 1e-11 * max(1.0, abs(a))
    return a == b


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    write = parser.parse_args().write
    installed = {p: importlib.metadata.version(p) for p in PINNED}
    if installed != PINNED:
        sys.exit(f"Pinned versions {PINNED}, installed {installed}")
    result = build()
    if write:
        with open(FIXTURE, "w", encoding="utf-8", newline="\n") as f:
            json.dump(result, f, separators=(",", ":"))
            f.write("\n")
        print("wrote", FIXTURE)
        return
    with open(FIXTURE, encoding="utf-8") as f:
        if not same(result, json.load(f)):
            sys.exit("The stored fixture is not reproduced")
    print("reproduced")


if __name__ == "__main__":
    main()
