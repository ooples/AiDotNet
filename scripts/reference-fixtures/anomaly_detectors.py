"""Reference fixtures for the tabular anomaly detectors (AiDotNet.AnomalyDetection).

Writes tests/AiDotNet.Tests/UnitTests/AnomalyDetection/ReferenceData/anomaly_detector_reference.json, which
AnomalyDetectorLibraryReferenceTests compares the detectors with:

    LocalOutlierFactor   scikit-learn LocalOutlierFactor (training factors, offset_, labels, novelty scores)
    KNNDetector          PyOD KNN (method largest, mean, median; several metrics)
    HBOSDetector         PyOD HBOS (10, 4 and automatic bins)
    GMMDetector          PyOD GMM (all covariance types, 1 and 3 components)
    MADDetector          PyOD MAD (its own 3.5 cut-off)
    ZScoreDetector, ChiSquareDetector, GrubbsTestDetector   numpy and scipy.stats
    EllipticEnvelopeDetector   scikit-learn EllipticEnvelope (the most frequent of 30 seeds)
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
from pyod.models.gmm import GMM  # noqa: E402
from pyod.models.hbos import HBOS  # noqa: E402
from pyod.models.knn import KNN  # noqa: E402
from pyod.models.mad import MAD  # noqa: E402
from scipy.stats import chi2, t as student  # noqa: E402
from sklearn.covariance import EllipticEnvelope  # noqa: E402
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
    centres = np.array([[0, 0, 0], [12, 0, 4], [0, 15, -5]])
    blobs = np.round(np.r_[[c + rng.normal(size=3) * [1, 2, .5] for c in centres for _ in range(40)]], 6)
    blobs_query = np.round(np.r_[blobs[::12] + .3, rng.uniform(-9, 20, size=(8, 3))], 6)
    counts = rng.integers(0, 3, size=(60, 7)).astype(float)
    counts_query = rng.integers(0, 3, size=(10, 7)).astype(float)
    return {"blobs": (blobs, blobs_query), "counts": (counts, counts_query), "plain": (plain, query), "constant": (constant, constant_query),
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

    # "option" and "metric" name what differs from the AiDotNet detector's defaults
    def add(detector, name, m, k=0, option="", metric="Euclidean", threshold=None):
        x, q = data[name]
        m.fit(x)
        cut = float(m.threshold_ if threshold is None else threshold)
        s = m.decision_function(q)
        cases.append({"detector": detector, "data": name, "k": k, "option": option, "metric": metric,
                      "threshold": cut, "trainFlagged": int((m.decision_scores_ > cut).sum()),
                      "queryScores": numbers(s), "queryLabels": labels(s > cut)})

    for name in ("plain", "constant", "duplicates", "wide"):
        for method in ("largest", "median"):
            for k in (4, 5):
                add("KNNDetector", name, KNN(n_neighbors=k, method=method), k, method)
        for bins in (10, 4, "auto"):
            add("HBOSDetector", name, HBOS(n_bins=bins), 0, str(bins))
    # reg_covar keeps the constant and wide data positive definite, as in scikit-learn
    for name in ("plain", "constant", "duplicates", "wide"):
        for kind in ("full", "tied", "diag", "spherical"):
            add("GMMDetector", name, GMM(covariance_type=kind), 1, kind)
    # Three separated groups and a tight tolerance: every start converges to the same mixture
    for kind in ("full", "tied", "diag", "spherical"):
        add("GMMDetector", "blobs", GMM(n_components=3, covariance_type=kind, tol=1e-12, max_iter=1000,
                                        random_state=0), 3, kind)

    for name, metric, label in (("plain", "manhattan", "Manhattan"), ("plain", "cosine", "Cosine"),
                                ("wide", "manhattan", "Manhattan"), ("wide", "cosine", "Cosine"),
                                ("counts", "hamming", "Hamming"), ("counts", "jaccard", "Jaccard"),
                                ("plain", "mahalanobis", "Mahalanobis")):
        x, q = data[name]
        params = {"VI": np.linalg.inv(np.cov(x.T))} if metric == "mahalanobis" else None
        add("KNNDetector", name, KNN(n_neighbors=5, metric=metric, metric_params=params, algorithm="brute"), 5,
            "largest", label)
        if name != "counts":  # ties make LOF's neighbours ambiguous there
            m = LocalOutlierFactor(20, metric=metric, metric_params=params, algorithm="brute")
            y = m.fit_predict(x)
            nov = LocalOutlierFactor(20, metric=metric, metric_params=params, algorithm="brute", novelty=True).fit(x)
            cases.append({"detector": "LocalOutlierFactor", "data": name, "k": 20, "option": "auto", "metric": label,
                          "threshold": 1.5, "trainFlagged": int((y == -1).sum()),
                          "queryScores": numbers(-nov.score_samples(q)), "queryLabels": [int(v) for v in nov.predict(q)]})

    # The statistical detectors score a row by its worst feature
    for name in ("plain", "duplicates"):
        x, q = data[name]
        n, d = x.shape
        mean, sd0, sd1 = x.mean(0), x.std(0), x.std(0, ddof=1)
        mads = [MAD().fit(x[:, [j]]) for j in range(d)]
        inverse = np.linalg.inv(np.cov(x.T))
        t = student.isf(0.05 / (2 * n), n - 2)
        for detector, score, cut in (
                ("ZScoreDetector", lambda a: np.max(np.abs(a - mean) / sd0, 1), 3.0),
                ("GrubbsTestDetector", lambda a: np.max(np.abs(a - mean) / sd1, 1),
                 (n - 1) / np.sqrt(n) * np.sqrt(t * t / (n - 2 + t * t))),
                ("ChiSquareDetector", lambda a: np.einsum("ij,jk,ik->i", a - mean, inverse, a - mean),
                 chi2.isf(0.05, d)),
                ("MADDetector", lambda a: np.max([m.decision_function(a[:, [j]]) for j, m in enumerate(mads)], 0), 3.5)):
            s = score(q)
            cases.append({"detector": detector, "data": name, "k": 0, "option": "own", "metric": "Euclidean",
                          "threshold": float(cut), "trainFlagged": int((score(x) > cut).sum()),
                          "queryScores": numbers(s), "queryLabels": labels(s > cut)})
    # FastMCD's random starts can end in more than one local optimum: the reference is the most frequent of 30 seeds
    x, q = data["plain"]
    for option, arguments in (("default", {}), ("centered", {"assume_centered": True}),
                              ("support", {"support_fraction": 0.75})):
        fits = [EllipticEnvelope(random_state=s, **arguments).fit(x) for s in range(30)]
        offsets = [round(m.offset_, 8) for m in fits]
        m = fits[offsets.index(max(set(offsets), key=offsets.count))]
        cases.append({"detector": "EllipticEnvelopeDetector", "data": "plain", "k": 0, "option": option,
                      "threshold": float(np.sqrt(-m.offset_)), "trainFlagged": int((m.predict(x) == -1).sum()),
                      "queryScores": numbers(np.sqrt(m.mahalanobis(q))), "queryLabels": [int(v) for v in m.predict(q)]})
    for case in cases:
        case.setdefault("option", "mean" if case["detector"] == "KNNDetector" else "")
        case.setdefault("metric", "Euclidean")

    forests = []
    for name in ("plain", "constant", "duplicates", "wide", "missing"):
        x, q = data[name]
        for max_samples in (64, 256):
            both = np.r_[x, q]
            scores = np.array([-IsolationForest(n_estimators=100, max_samples=min(max_samples, len(x)),
                                                random_state=s).fit(x).score_samples(both)
                               for s in range(FOREST_SEEDS)])
            forests.append({"data": name, "maxSamples": max_samples, "maxFeatures": 1.0, "bootstrap": False,
                            "fraction": None, "seeds": FOREST_SEEDS,
                            "mean": numbers(scores.mean(0)), "sd": numbers(scores.std(0, ddof=1))})
    x, q = data["plain"]
    for features, bootstrap, fraction in ((0.67, False, None), (1.0, True, None), (1.0, False, 0.25)):
        scores = np.array([-IsolationForest(n_estimators=100, max_samples=fraction or 64, max_features=features,
                                            bootstrap=bootstrap, random_state=s).fit(x).score_samples(np.r_[x, q])
                           for s in range(FOREST_SEEDS)])
        forests.append({"data": "plain", "maxSamples": 64, "maxFeatures": features, "bootstrap": bootstrap,
                        "fraction": fraction, "seeds": FOREST_SEEDS, "mean": numbers(scores.mean(0)),
                        "sd": numbers(scores.std(0, ddof=1))})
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
