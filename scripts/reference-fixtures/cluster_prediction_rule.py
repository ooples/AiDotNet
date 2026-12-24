"""Reference comparison of the rules that assign rows to the clusters of a fit (ClusterPredictionRule), with
scikit-learn's labels: moons, rings, blobs, Iris and Wine, three quarters of the rows to train and the rest as new rows.

Writes tests/AiDotNet.Tests/IntegrationTests/Clustering/ReferenceData/cluster_prediction_rule.json, read by
ClusterPredictionRuleTests. Run with the pinned interpreter (see README.md next to this file):
    python -I scripts/reference-fixtures/cluster_prediction_rule.py

For each data set and model, averaged over the splits: the share of training rows whose label the rule changes, and the
adjusted Rand index between the rule's labels of the new rows and the labels of a fit on all rows. The representative
points start from k-means, so they are measured for several seeds: mean and standard deviation. Spectral clustering also
starts from k-means and some splits have several solutions, so its other numbers are the lowest and highest over the seeds.
"""

import importlib.metadata as metadata
import json
import os
import sys

import numpy as np
from sklearn.cluster import AgglomerativeClustering, KMeans, SpectralClustering
from sklearn.datasets import load_iris, load_wine, make_blobs, make_circles, make_moons
from sklearn.metrics import adjusted_rand_score
from sklearn.preprocessing import scale

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUTPUT = os.path.join(ROOT, "tests", "AiDotNet.Tests", "IntegrationTests", "Clustering", "ReferenceData",
                      "cluster_prediction_rule.json")
PINNED = {"scikit-learn": "1.10.0", "scipy": "1.18.1", "numpy": "2.5.5"}
POINTS = 10
SEEDS = 20


def squared(a, b):
    return ((a[:, None] - b[None]) ** 2).sum(2)


def nearest(points, owners, x):
    return owners[squared(x, points).argmin(1)]


def inside(x, labels, wanted, seed):
    points, owners = [], []
    for g in np.unique(labels):
        r = x[labels == g]
        k = min(len(np.unique(r, axis=0)), max(1, round(wanted * len(r) / len(x))))
        centers = np.empty((0, x.shape[1]))
        if k > 1:
            fit = KMeans(k, n_init=1, random_state=seed).fit(r)
            centers = fit.cluster_centers_[np.bincount(fit.labels_, minlength=k) > 1]
        if len(centers) == 0:
            centers = r.mean(0)[None]
        points.append(centers)
        owners += [g] * len(centers)
    return np.vstack(points), np.array(owners)


def match(x, labels, points, owners):
    """Adds points between wrongly assigned rows and the nearest point of their own cluster until no row is wrong."""
    share, rounds = 0.5, 0
    while True:
        d = squared(x, points)
        wrong = np.flatnonzero(owners[d.argmin(1)] != labels)
        if len(wrong) == 0:
            return points, owners
        if rounds == 160:
            sys.exit("a training row keeps a wrong label")
        other = np.where(owners[None] != labels[:, None], d, np.inf).min(1)
        served = np.zeros(len(x), bool)
        before, owned = points, owners  # new points count from the next round on
        for i in wrong[np.argsort(-other[wrong], kind="stable")]:
            if served[i]:
                continue
            own = np.flatnonzero(owned == labels[i])
            j = own[d[i][own].argmin()]
            step = min(1, share * np.sqrt(other[i] / d[i][j]))
            point = x[i] + step * (before[j] - x[i])
            points = np.vstack([points, point])
            owners = np.r_[owners, labels[i]]
            served |= (((x - point) ** 2).sum(1) < other) & (labels == labels[i])
        rounds += 1
        if rounds % 4 == 0:
            share /= 2


def datasets():
    for s in range(3):
        yield "moons", make_moons(400, noise=0.06, random_state=s)[0], 2, 20.0, "single"
        yield "rings", make_circles(400, noise=0.05, factor=0.45, random_state=s)[0], 2, 20.0, "single"
        yield "blobs", make_blobs(400, centers=4, cluster_std=1.5, random_state=s)[0], 4, 0.5, "ward"
    yield "iris", scale(load_iris().data), 3, 0.1, "ward"
    yield "wine", scale(load_wine().data), 3, 0.1, "ward"


def main():
    found = {name: metadata.version(name) for name in PINNED}
    if found != PINNED:
        sys.exit(f"unpinned versions (found, pinned): {found}, {PINNED}")
    sets, results = [], {}
    for name, x, k, gamma, linkage in datasets():
        x = np.round(x, 5)
        models = {"spectral": lambda z, seed: SpectralClustering(k, gamma=gamma, random_state=seed).fit(z).labels_,
                  "agglomerative": lambda z, seed: AgglomerativeClustering(k, linkage=linkage).fit(z).labels_}
        full = {model: fit(x, 0) for model, fit in models.items()}
        splits = [np.random.default_rng(fold).permutation(len(x)) for fold in range(3)]
        cut = len(x) * 3 // 4
        for split in splits:
            train, new = x[split[:cut]], split[cut:]
            for model, fit in models.items():
                cell = results.setdefault(name, {}).setdefault(model, {"changed": [], "center": [], "row": [], "points": []})
                changed, center, row, points = [], [], [], []
                for seed in range(SEEDS):
                    if seed == 0 or model == "spectral":
                        labels = fit(train, seed)
                    ids = np.unique(labels)
                    centers = np.vstack([train[labels == g].mean(0) for g in ids])
                    changed.append(float((nearest(centers, ids, train) != labels).mean()))
                    center.append(adjusted_rand_score(full[model][new], nearest(centers, ids, x[new])))
                    row.append(adjusted_rand_score(full[model][new], nearest(train, labels, x[new])))
                    points.append(adjusted_rand_score(full[model][new], nearest(
                        *match(train, labels, *inside(train, labels, POINTS, seed)), x[new])))
                for key, values in (("changed", changed), ("center", center), ("row", row)):
                    cell[key].append([min(values), max(values)])
                cell["points"].append(points)
        sets.append({"name": name, "clusters": k, "gamma": gamma, "linkage": linkage, "rows": x.tolist(),
                     "splits": [s.tolist() for s in splits], "full": {m: l.tolist() for m, l in full.items()}})
        print(name, flush=True)

    summary = {}
    for name, models in results.items():
        for model, cell in models.items():
            per_seed = np.mean(cell["points"], axis=0)
            summary[f"{name}.{model}"] = {
                "changedByCenter": np.mean(cell["changed"], axis=0).tolist(), "center": np.mean(cell["center"], axis=0).tolist(),
                "row": np.mean(cell["row"], axis=0).tolist(), "points": float(per_seed.mean()), "pointsDeviation": float(per_seed.std(ddof=1))}
            print(name, model, summary[f"{name}.{model}"], flush=True)
    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    with open(OUTPUT, "w", encoding="utf-8", newline="\n") as handle:
        lines = ",\n".join("  " + json.dumps(s, separators=(",", ":")) for s in sets)
        handle.write('{\n "versions": %s,\n "summary": %s,\n "datasets": [\n%s\n ]\n}\n' % (
            json.dumps(found), json.dumps(summary), lines))


if __name__ == "__main__":
    main()
