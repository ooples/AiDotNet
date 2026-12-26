"""Reference answers for the clustering issues #2822-#2825: the fitted labels and the out-of-sample assignment rule of
each model a reference library defines, on the exact data the issues report.

Writes tests/AiDotNet.Tests/ModelFamilyTests/Clustering/ReferenceData/clustering_predict_reference.json, read by
ClusteringIssueReferenceTests. Run with the pinned interpreter (see README.md next to this file):
    python -I scripts/reference-fixtures/clustering_predict.py

Out-of-sample rules (scikit-learn has no predict for DBSCAN, OPTICS or HDBSCAN):
- DBSCAN: the cluster of the nearest core sample within eps, otherwise noise (Ester et al. 1996: a point joins the
  cluster of a core point it is directly density-reachable from).
- OPTICS: the cluster of the nearest clustered sample p with d(q, p) <= core_distance(p), otherwise noise (q is then
  directly density-reachable from p at p's own core distance).
- HDBSCAN: hdbscan.prediction.approximate_predict (McInnes et al.): the mutual-reachability nearest of the 2 * min_samples
  nearest samples, then walk up the condensed tree to the cluster alive at the query's lambda.
- AffinityPropagation, BisectingKMeans: scikit-learn's predict.
- CURE: the cluster of the nearest representative point (Guha et al. 1998, section 4.2 labelling).
"""

import importlib.metadata as metadata
import json
import os
import sys
import warnings

import numpy as np
from sklearn import cluster as skc
from sklearn.cluster._hdbscan._tree import _condense_tree
from sklearn.datasets import make_blobs
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
np.warnings = warnings  # pyclustering 0.10.1.2 still calls numpy.warnings, removed in NumPy 2

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SEEDS_CSV = os.path.join(ROOT, "tests", "AiDotNet.Tests", "IntegrationTests", "ScikitLearnParity",
                         "ReferenceData", "seeds.csv")
OUTPUT = os.path.join(ROOT, "tests", "AiDotNet.Tests", "ModelFamilyTests", "Clustering", "ReferenceData",
                      "clustering_predict_reference.json")
PINNED = {"scikit-learn": "1.10.0", "scipy": "1.18.1", "numpy": "2.5.5", "pyclustering": "0.10.1.2"}


def check_versions():
    found = {name: metadata.version(name) for name in PINNED}
    wrong = {n: (v, PINNED[n]) for n, v in found.items() if v != PINNED[n]}
    if wrong:
        sys.exit(f"unpinned versions (found, pinned): {wrong}")
    return found


def load_seeds():
    rows = []
    with open(SEEDS_CSV, encoding="utf-8") as handle:
        next(handle)
        for line in handle:
            if line.strip():
                rows.append([float(c) for c in line.strip().split(",")[:7]])
    return np.array(rows)


def distances(a, b):
    return np.sqrt(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1))


def queries(data, rng, count, scale, far):
    """Training rows moved by Gaussian noise (scale times each column's spread), plus `far` rows well outside."""
    picked = data[rng.choice(len(data), count, replace=False)]
    moved = picked + rng.normal(0.0, 1.0, picked.shape) * scale * data.std(0)
    outside = data.max(0) + (1.0 + np.arange(far))[:, None] * data.std(0)
    return np.vstack([moved, outside])


def dbscan_predict(model, data, q, eps):
    core = model.core_sample_indices_
    d = distances(q, data[core])
    nearest = d.argmin(1)
    return np.where(d[np.arange(len(q)), nearest] <= eps, model.labels_[core][nearest], -1)


def optics_predict(model, data, q):
    clustered = np.flatnonzero(model.labels_ >= 0)
    d = distances(q, data[clustered])
    core = model.core_distances_[clustered][None, :]
    reach = (d <= core) & np.isfinite(core)  # a point with no core distance (beyond max_eps) reaches nothing
    d = np.where(reach, d, np.inf)
    nearest = d.argmin(1)
    return np.where(np.isfinite(d[np.arange(len(q)), nearest]), model.labels_[clustered][nearest], -1)


def hdbscan_approximate_predict(model, data, q, min_cluster_size, min_samples):
    """hdbscan.prediction.approximate_predict on scikit-learn's fitted tree (hdbscan is not in the pinned env)."""
    tree = _condense_tree(model._single_linkage_tree_, min_cluster_size)
    n = len(data)
    core = np.sort(distances(data, data), 1)[:, min_samples - 1]  # min_samples counts the point itself
    root = tree["parent"].min()
    # A cluster node maps to label L when every point under it carries L: the selected clusters and their descendants
    children = {}
    for row in tree:
        children.setdefault(int(row["parent"]), []).append(int(row["child"]))

    def points_under(node):
        stack, found = [node], []
        while stack:
            current = stack.pop()
            if current < n:
                found.append(current)
            else:
                stack.extend(children.get(current, []))
        return found

    cluster_map = {}
    for node in set(int(p) for p in tree["parent"]):
        under = model.labels_[points_under(node)]
        if len(under) and under[0] >= 0 and np.all(under == under[0]):
            cluster_map[node] = int(under[0])
    birth = {int(r["child"]): (int(r["parent"]), float(r["value"])) for r in tree if r["cluster_size"] > 1}
    leaves_at = {int(r["child"]): (int(r["parent"]), float(r["value"])) for r in tree if r["child"] < n}

    labels = []
    k = min(2 * min_samples, n)
    for point in q:
        d = np.sqrt(((data - point) ** 2).sum(1))
        order = np.argsort(d, kind="stable")[:k]
        point_core = d[order][min(min_samples, k - 1)]
        mr = np.maximum(np.maximum(core[order], point_core), d[order])
        neighbor = order[mr.argmin()]
        lam = 1.0 / mr.min() if mr.min() > 0 else np.finfo(np.double).max
        potential, neighbor_lambda = leaves_at[int(neighbor)]
        if neighbor_lambda > lam:
            while potential > root and potential in birth and birth[potential][1] >= lam:
                potential = birth[potential][0]
        labels.append(cluster_map.get(potential, -1))
    return np.array(labels)


def ints(values):
    return [int(v) for v in values]


def rows(values):
    return [[float(v) for v in row] for row in values]


def main():
    versions = check_versions()
    rng = np.random.default_rng(2825)
    raw = load_seeds()
    z = StandardScaler().fit_transform(raw)
    cases = {}

    # #2822: DBSCAN with its default Epsilon 0.5 and MinPoints 5 on the standardized Seeds rows
    default_dbscan = skc.DBSCAN(eps=0.5, min_samples=5).fit(z)
    cases["DBSCAN.Defaults"] = {
        "reference": "sklearn.cluster.DBSCAN(eps=0.5, min_samples=5)", "data": "seeds_standardized",
        "labels": ints(default_dbscan.labels_)}

    # #2822 / #2825: DBSCAN assignment of new points
    q = queries(z, rng, 60, 0.3, 3)
    dbscan = skc.DBSCAN(eps=0.8, min_samples=5).fit(z)
    cases["DBSCAN.Predict"] = {
        "reference": "sklearn.cluster.DBSCAN(eps=0.8, min_samples=5); new point: nearest core sample within eps",
        "data": "seeds_standardized", "labels": ints(dbscan.labels_), "queries": rows(q),
        "predicted": ints(dbscan_predict(dbscan, z, q, 0.8))}

    # #2825: OPTICS assignment of new points
    q = queries(z, rng, 60, 0.3, 3)
    optics = skc.OPTICS(min_samples=10, xi=0.01, min_cluster_size=21).fit(z)
    cases["OPTICS.Predict"] = {
        "reference": "sklearn.cluster.OPTICS(min_samples=10, xi=0.01, min_cluster_size=21); new point: nearest "
                     "clustered sample whose core distance reaches it",
        "data": "seeds_standardized", "labels": ints(optics.labels_), "queries": rows(q),
        "predicted": ints(optics_predict(optics, z, q))}

    # #2823 / #2825: AffinityPropagation with default options on the raw Seeds rows (AiDotNet standardizes them)
    ap = skc.AffinityPropagation(damping=0.5, max_iter=200, convergence_iter=15, random_state=0).fit(z)
    q_raw = queries(raw, rng, 60, 0.3, 3)
    q_z = (q_raw - raw.mean(0)) / raw.std(0)
    cases["AffinityPropagation.Defaults"] = {
        "reference": "sklearn.cluster.AffinityPropagation(damping=0.5, max_iter=200, convergence_iter=15) on "
                     "StandardScaler rows; predict on the queries standardized with the training mean and std",
        "data": "seeds_raw", "labels": ints(ap.labels_), "exemplars": ints(ap.cluster_centers_indices_),
        "queries": rows(q_raw), "predicted": ints(ap.predict(q_z))}

    # #2824: HDBSCAN on three separated blobs, and approximate_predict for new points
    blobs, _ = make_blobs(n_samples=[60, 60, 60], centers=[[0, 0], [10, 0], [0, 10]], cluster_std=1.0,
                          random_state=0)
    hdb = skc.HDBSCAN(min_cluster_size=5).fit(blobs)
    q = queries(blobs, rng, 60, 0.6, 3)
    cases["HDBSCAN.Blobs"] = {
        "reference": "sklearn.cluster.HDBSCAN(min_cluster_size=5); new point: hdbscan approximate_predict",
        "data": "blobs", "labels": ints(hdb.labels_), "queries": rows(q),
        "predicted": ints(hdbscan_approximate_predict(hdb, blobs, q, 5, 5))}

    # #2825: BisectingKMeans predict walks the bisection tree. The first split separates a tight group at x = -50
    # from a wide group at x = +20, which the second split (largest cluster) halves at y = +-15. A query just right of
    # x = -15 is nearest the left leaf's center but on the right of the first split. Any 2-means start on these groups
    # converges to the same first split, so the reference tree does not depend on the start.
    left = np.array([-50.0, 0.0]) + rng.normal(0, 0.5, (20, 2))
    upper = np.array([20.0, 15.0]) + rng.normal(0, 0.5, (20, 2))
    lower = np.array([20.0, -15.0]) + rng.normal(0, 0.5, (20, 2))
    tree_data = np.vstack([left, upper, lower])
    bisecting = skc.BisectingKMeans(3, n_init=5, bisecting_strategy="largest_cluster", random_state=0).fit(tree_data)
    q = np.array([[-14.0, 0.5], [-14.0, -0.5], [-10.0, 5.0], [-16.0, 0.0], [22.0, 1.0], [18.0, -1.0], [-50.0, 15.0]])
    cases["BisectingKMeans.Tree"] = {
        "reference": "sklearn.cluster.BisectingKMeans(n_clusters=3, n_init=5, bisecting_strategy='largest_cluster')",
        "data": "bisecting_tree", "labels": ints(bisecting.labels_), "queries": rows(q),
        "predicted": ints(bisecting.predict(q))}

    # #2825: CURE labels a new point by its nearest representative point
    from pyclustering.cluster.cure import cure
    model = cure(z.tolist(), 3, 5, 0.3, ccore=False).process()
    labels = np.full(len(z), -1)
    for c, members in enumerate(model.get_clusters()):
        labels[members] = c
    representatives = [(c, np.array(p)) for c, points in enumerate(model.get_representors()) for p in points]
    q = queries(z, rng, 60, 0.3, 3)
    rep = np.array([p for _, p in representatives])
    owner = np.array([c for c, _ in representatives])
    cases["CURE.Predict"] = {
        "reference": "pyclustering.cluster.cure.cure(data, 3, number_represent_points=5, compression=0.3); "
                     "new point: nearest representative point",
        "data": "seeds_standardized", "labels": ints(labels), "queries": rows(q),
        "predicted": ints(owner[distances(q, rep).argmin(1)])}

    # #2823: XMeans with default options on the raw Seeds rows; nothing merges the clusters its BIC splits produce
    from pyclustering.cluster.center_initializer import kmeans_plusplus_initializer
    from pyclustering.cluster.xmeans import xmeans
    from scipy.optimize import linear_sum_assignment

    def xmeans_raw(seed):
        data = raw.tolist()
        model = xmeans(data, kmeans_plusplus_initializer(data, 2, random_state=seed).initialize(), kmax=20,
                       ccore=False, random_state=seed).process()
        labels = np.full(len(raw), -1)
        for c, members in enumerate(model.get_clusters()):
            labels[members] = c
        return labels

    def mismatched(reference, labels):
        ref_ids, ids = np.unique(reference), np.unique(labels)
        table = np.array([[np.sum((reference == r) & (labels == c)) for c in ids] for r in ref_ids])
        r, c = linear_sum_assignment(-table)
        return int(len(reference) - table[r, c].sum())

    anchor = xmeans_raw(0)
    runs = [xmeans_raw(seed) for seed in range(1, 51)]
    per_seed_clusters = [int(len(np.unique(run))) for run in runs]
    per_seed = [mismatched(anchor, run) for run in runs]
    cases["XMeans.Defaults"] = {
        "reference": "pyclustering.cluster.xmeans.xmeans(raw rows, kmeans++ 2 centers, kmax=20, criterion=BIC)",
        "data": "seeds_raw", "labels": ints(anchor), "anchorSeed": 0, "referenceSeeds": [1, 50],
        "perSeed": per_seed, "perSeedClusters": per_seed_clusters}

    datasets = {"seeds_raw": raw, "seeds_standardized": z, "blobs": blobs, "bisecting_tree": tree_data}
    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    lines = ["{", f' "generator": "scripts/reference-fixtures/clustering_predict.py",',
             f' "versions": {json.dumps(versions)},', ' "datasets": {']
    for d, (name, values) in enumerate(datasets.items()):
        body = ",\n".join("   " + json.dumps([float(v) for v in row]) for row in values)
        lines.append(f'  {json.dumps(name)}: [\n{body}\n  ]' + ("," if d < len(datasets) - 1 else ""))
    lines.append(" },")
    lines.append(' "cases": {')
    for c, (key, case) in enumerate(cases.items()):
        lines.append(f"  {json.dumps(key)}: {json.dumps(case)}" + ("," if c < len(cases) - 1 else ""))
    lines.append(" }")
    lines.append("}")
    with open(OUTPUT, "w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(lines) + "\n")
    for key, case in cases.items():
        labels = np.array(case["labels"])
        print(key, "clusters", len(set(labels[labels >= 0])), "noise", int((labels < 0).sum()),
              "predicted", case.get("predicted"), "clusters per seed", case.get("perSeedClusters"),
              "mismatches per seed", case.get("perSeed"))


if __name__ == "__main__":
    main()
