"""Writes ModelFamilyTests/Classification/ReferenceData/knn.json: scikit-learn's nearest-neighbor classifier and regressor.

Uniform and distance weights are scikit-learn's own. The kernels, ranks and softmax are given to scikit-learn as a weights
function. The kernels follow Hechenbichler and Schliep, "Weighted k-Nearest-Neighbor Techniques and Ordinal Classification"
(2004), with the constants of the R package kknn. The distances come from SciPy, which takes a weight per feature.
"""

import json
import pathlib
import sys

import numpy as np
import scipy.stats
import sklearn
from scipy.spatial.distance import cdist
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

PINNED = "1.10.0"
if sklearn.__version__ != PINNED:
    sys.exit(f"scikit-learn {sklearn.__version__} is installed, {PINNED} is pinned.")

OUT = pathlib.Path(__file__).parents[2] / "tests/AiDotNet.Tests/ModelFamilyTests/Classification/ReferenceData/knn.json"
METRICS = {"Euclidean": "euclidean", "Manhattan": "cityblock", "Chebyshev": "chebyshev", "Minkowski": "minkowski", "Cosine": "cosine"}
KERNELS = {
    "Triangular": lambda u: 1 - u,
    "Epanechnikov": lambda u: 1 - u**2,
    "Biweight": lambda u: (1 - u**2) ** 2,
    "Triweight": lambda u: (1 - u**2) ** 3,
    "Tricube": lambda u: (1 - u**3) ** 3,
    "Cosine": lambda u: np.cos(u * np.pi / 2),
}
rng = np.random.default_rng(47)
x = np.round(rng.normal(size=(90, 4)) * [1, 2, 0.5, 1], 6)
score = x[:, 0] + 0.5 * x[:, 1] * x[:, 2] + 0.5 * rng.normal(size=90)
labels = np.array([3.0, 7.0, 10.0])[np.digitize(score, [-0.5, 0.5])]
targets = np.round(score, 3)
query = np.round(rng.normal(size=(12, 4)) * [1.2, 2.4, 0.6, 1.2], 6)
query[0] = x[5]
feature_weights = [0.5, 2.0, 0.0, 1.25]
cases = []


def weighting(name, k, distances, temperature, bandwidth):
    """The weights argument of scikit-learn; distances has a row per query and a column per training row."""
    if name in ("Uniform", "Distance"):
        return name.lower()
    ordered = np.sort(distances, axis=1)

    def weigh(d):
        if name == "Softmax":
            return np.exp(-(d - d.min(axis=1, keepdims=True)) / temperature)
        if name == "Rank":
            return k + 1 - scipy.stats.rankdata(d, axis=1)
        if bandwidth is None:
            u = np.clip(d / np.maximum(ordered[:, [min(k, distances.shape[1] - 1)]], 1e-6), 1e-6, 1 - 1e-6)
            steep = abs(scipy.stats.norm.ppf(1 / (2 * (k + 1))))
        else:
            u, steep = d / bandwidth, 1.0
        if name == "Gaussian":
            return np.exp(-((u * steep) ** 2) / 2)
        w = np.where(u < 1, KERNELS[name](np.minimum(u, 1)), 0.0)
        nearest = (d == d.min(axis=1, keepdims=True)).astype(float)
        return np.where(w.sum(axis=1, keepdims=True) > 0, w, nearest)

    return weigh


def add(weights="Uniform", k=5, metric="Euclidean", p=2.0, temperature=1.0, bandwidth=None, by_feature=False):
    arguments = {"p": p} if metric == "Minkowski" else {}
    if by_feature:
        arguments["w"] = np.array(feature_weights)
    # SciPy's Chebyshev distance only tells a weight of zero from the rest, so here the columns are scaled instead.
    scale = np.array(feature_weights) if metric == "Chebyshev" and "w" in arguments and arguments.pop("w") is not None else 1.0
    train, rows = (cdist(a * scale, x * scale, METRICS[metric], **arguments) for a in (x, query))
    settings = {"n_neighbors": k, "metric": "precomputed", "weights": weighting(weights, k, rows, temperature, bandwidth)}
    ordered = np.sort(rows, axis=1)
    if k < len(x) and np.min(ordered[:, k] - ordered[:, k - 1]) < 1e-9:
        sys.exit("The nearest rows of a case are not unique.")
    cases.append({
        "weights": weights, "k": k, "metric": metric, "p": p, "temperature": temperature, "bandwidth": bandwidth,
        "byFeature": by_feature,
        "probabilities": KNeighborsClassifier(**settings).fit(train, labels).predict_proba(rows).tolist(),
        "classes": KNeighborsClassifier(**settings).fit(train, labels).predict(rows).tolist(),
        "predictions": KNeighborsRegressor(**settings).fit(train, targets).predict(rows).tolist(),
    })


for metric in METRICS:
    for p in (3.0, 1.5, 0.5) if metric == "Minkowski" else (2.0,):
        add("Distance", 7, metric, p)
        add("Distance", 7, metric, p, by_feature=True)
for k in (1, 5, 90):
    add("Uniform", k)
for name in ["Gaussian", *KERNELS]:
    add(name, 9)
    add(name, 9, bandwidth=1.4)
    add(name, 9, bandwidth=0.05)
    add(name, 90)
add("Rank", 8)
add("Softmax", 8)
add("Softmax", 8, temperature=0.05)
add("Softmax", 8, "Manhattan", temperature=3.0)

OUT.write_text(json.dumps({
    "source": f"scikit-learn {PINNED}, SciPy {scipy.__version__}, numpy {np.__version__}; written by scripts/reference-fixtures/knn.py",
    "x": x.tolist(), "labels": labels.tolist(), "targets": targets.tolist(), "query": query.tolist(),
    "featureWeights": feature_weights, "cases": cases,
}) + "\n")
print(len(cases), "cases,", OUT.stat().st_size, "bytes")
