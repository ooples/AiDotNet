"""Exact results of scikit-learn and SciPy for the other clustering models, option by option.

Writes tests/AiDotNet.Tests/IntegrationTests/Clustering/ReferenceData/clustering_options_reference.json. The data is in the
file, rounded so that both libraries read the same doubles.

Run with the pinned interpreter (see README.md next to this file):
    python -I scripts/reference-fixtures/clustering_options.py
"""

import importlib.metadata as metadata
import itertools
import json
import os
import sys
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import kmedoids
import numpy as np
import skfuzzy
from scipy import ndimage
from scipy.cluster import hierarchy
from scipy.spatial.distance import cdist
from sklearn import metrics
from sklearn.cluster import (DBSCAN, HDBSCAN, OPTICS, AffinityPropagation, AgglomerativeClustering, Birch, BisectingKMeans, KMeans,
                             MeanShift, SpectralClustering, estimate_bandwidth)
from sklearn.cluster._agglomerative import _hc_cut
from pyclustering.cluster.clique import clique
from pyclustering.cluster.cure import cure
from scipy.special import log_ndtr
from sklearn.cluster import _birch as birch_module
from sklearn.cluster._hdbscan import hdbscan as hdbscan_module
from sklearn.cluster._hdbscan._tree import _condense_tree
from sklearn.cluster._spectral import discretize
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.datasets import make_moons
from sklearn.manifold import spectral_embedding
from sklearn.neighbors import KernelDensity, kneighbors_graph
from threadpoolctl import threadpool_limits

warnings.filterwarnings("ignore")

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUTPUT = os.path.join(ROOT, "tests", "AiDotNet.Tests", "IntegrationTests", "Clustering", "ReferenceData",
                      "clustering_options_reference.json")
# HDBSCAN with cluster_selection_epsilon fails with numpy 2.4 and later, so numpy is older here than elsewhere.
PINNED = {"scikit-learn": "1.10.0", "scipy": "1.18.1", "numpy": "2.3.5", "pyamg": "5.4.1", "pyclustering": "0.10.1.2",
          "kmedoids": "0.5.5", "scikit-fuzzy": "0.5.0"}


def check_versions():
    found = {name: metadata.version(name) for name in PINNED}
    if found != PINNED:
        sys.exit(f"unpinned versions: found {found}, pinned {PINNED}")
    return found


def plain(value):
    if value is None or isinstance(value, (str, bool, int, float)):
        return value
    return np.asarray(value).tolist()


def blobs(rng, centers, per, spread):
    return np.round(np.vstack([rng.normal(c, spread, size=(per, len(c))) for c in centers]), 4)


def stopped_labels(data, linkage, metric, connectivity):
    """The labels of trees that end at 4 and at 9 clusters."""
    return {str(k): plain(AgglomerativeClustering(k, linkage=linkage, metric=metric, connectivity=connectivity,
                                                  compute_full_tree=False).fit(data).labels_) for k in (4, 9)}


def agglomerative_cases(rng):
    x = blobs(rng, [(1, 1, 1), (4, 2, 1), (1, 6, 3), (4, 5, 5)], 15, 1.0)
    cases = []

    def tree(name, data, linkage, metric, children, distances, labels, clusters, **extra):
        cases.append({
            "name": name, "data": plain(data), "linkage": linkage, "metric": metric, "clusters": int(clusters),
            "children": plain(children), "distances": plain(distances), "labels": plain(labels),
            "cuts": {str(k): plain(_hc_cut(k, children, len(data))) for k in (1, 2, 5, 9)}, **extra,
        })

    def fit(name, data, linkage="ward", metric="euclidean", clusters=4, threshold=None, connectivity=None):
        model = AgglomerativeClustering(
            n_clusters=None if threshold is not None else clusters, linkage=linkage, metric=metric,
            distance_threshold=threshold, connectivity=connectivity, compute_full_tree=True, compute_distances=True)
        model.fit(data)
        tree(name, data, linkage, metric, model.children_, model.distances_, model.labels_, model.n_clusters_,
             threshold=threshold, connectivity=plain(connectivity),
             components=None if connectivity is None else int(model.n_connected_components_),
             stopped=None if connectivity is None or threshold is not None else stopped_labels(data, linkage, metric, connectivity))

    def scipy_tree(name, data, linkage, metric="euclidean", clusters=4):
        merges = hierarchy.linkage(data, method=linkage, metric=metric)
        children = merges[:, :2].astype(int)
        tree(name, data, linkage, metric, children, merges[:, 2], _hc_cut(clusters, children, len(data)), clusters,
             threshold=None, connectivity=None)

    defaults = AgglomerativeClustering().fit(x)
    fit("defaults", x, clusters=2)
    assert np.array_equal(defaults.labels_, cases[-1]["labels"])
    for linkage in ("ward", "complete", "average", "single"):
        fit(linkage, x, linkage)
        fit(linkage + "-threshold", x, linkage, threshold=1.5 if linkage != "single" else 0.9)
    for linkage in ("weighted", "centroid", "median"):
        scipy_tree(linkage, x, linkage)
    for linkage in ("complete", "average", "single"):
        for metric in ("manhattan", "chebyshev", "cosine"):
            fit(f"{linkage}-{metric}", x, linkage, metric)
    scipy_tree("weighted-manhattan", x, "weighted", "cityblock")

    graph = kneighbors_graph(x, 5, include_self=False).toarray()
    sparse = kneighbors_graph(x, 2, include_self=False).toarray()
    for linkage in ("ward", "complete", "average", "single"):
        fit(linkage + "-graph", x, linkage, connectivity=graph)
        fit(linkage + "-graph-in-parts", x, linkage, connectivity=sparse)
    fit("average-graph-manhattan", x, "average", "manhattan", connectivity=graph)
    fit("ward-graph-threshold", x, threshold=2.5, connectivity=graph)

    constant = x.copy()
    constant[:, 1] = 2.5
    fit("constant-column", constant)
    fit("wide", np.round(rng.normal(size=(20, 40)) + np.repeat([[0.0], [2.0]], 10, axis=0), 4))
    # Equal distances everywhere: the order of the merges depends on how ties are broken.
    repeated = np.repeat(np.array([[0.0, 0], [1, 0], [0, 1], [5, 5]]), 4, axis=0)
    for linkage in ("ward", "complete", "average", "single"):
        fit("duplicates-" + linkage, repeated, linkage)
    for linkage in ("centroid", "median"):
        scipy_tree("duplicates-" + linkage, repeated, linkage)
    return cases


def outlier_scores(model, count):
    """GLOSH (Campello et al. 2015): scikit-learn has the tree but not the scores."""
    tree = _condense_tree(model._single_linkage_tree_, model.min_cluster_size)
    parents, children, lambdas = tree["parent"], tree["child"], tree["value"]

    def largest(cluster):
        own = parents == cluster
        inner = [largest(child) for child in children[own] if child >= count]
        return max([lambdas[own].max()] + inner)

    scores = np.zeros(count)
    for parent, child, value in zip(parents, children, lambdas):
        if child < count and np.isfinite(value):
            limit = largest(parent)
            scores[child] = 1.0 if np.isinf(limit) else (limit - value) / limit
    return scores


def stable_process_mst(tree):
    # scikit-learn sorts with numpy's default sort, whose order of equal distances depends on the processor. Equal
    # distances are common here (they are core distances) and decide some labels, so the reference keeps their order.
    return hdbscan_module.make_single_linkage(tree[np.argsort(tree["distance"], kind="stable")])


def hdbscan_cases(rng):
    hdbscan_module._process_mst = stable_process_mst
    x = np.round(np.vstack([
        rng.normal((1, 1), 0.3, size=(35, 2)), rng.normal((4, 2), 0.8, size=(40, 2)), rng.normal((5, 4), 0.35, size=(20, 2)),
        rng.normal((1, 6), 1.0, size=(30, 2)), rng.uniform(-2, 9, size=(15, 2))]), 4)
    cases = []

    def fit(name, data, **options):
        model = HDBSCAN(store_centers="centroid", copy=True, **options).fit(data)
        cases.append({
            "name": name, "data": plain(data), "metric": options.get("metric", "euclidean"),
            "minClusterSize": options.get("min_cluster_size", 5), "minSamples": options.get("min_samples"),
            "selection": options.get("cluster_selection_method", "eom"), "alpha": options.get("alpha", 1.0),
            "epsilon": options.get("cluster_selection_epsilon", 0.0), "single": options.get("allow_single_cluster", False),
            "labels": plain(model.labels_), "probabilities": plain(model.probabilities_),
            "centers": plain(model.centroids_), "outliers": plain(outlier_scores(model, len(data))),
        })

    fit("defaults", x)
    fit("larger-clusters", x, min_cluster_size=12)
    fit("min-samples", x, min_cluster_size=8, min_samples=3)
    fit("one-sample", x, min_samples=1)
    fit("leaf", x, min_cluster_size=8, cluster_selection_method="leaf")
    fit("epsilon", x, min_samples=2, cluster_selection_epsilon=0.6)
    fit("leaf-epsilon", x, cluster_selection_method="leaf", cluster_selection_epsilon=0.5)
    fit("alpha", x, min_cluster_size=8, alpha=0.7)
    fit("alpha-cosine", np.round(x + 3, 4), min_cluster_size=8, metric="cosine", alpha=1.4)
    for metric in ("manhattan", "chebyshev", "cosine"):
        fit(metric, x, min_cluster_size=8, metric=metric)
    fit("one-group", x[:35], allow_single_cluster=True)
    fit("one-group-epsilon", x[:35], allow_single_cluster=True, cluster_selection_epsilon=0.4)
    fit("wide", np.round(rng.normal(size=(24, 40)) + np.repeat([[0.0], [2.0]], 12, axis=0), 4))
    fit("constant-column", np.column_stack([x, np.full(len(x), 2.5)]), min_cluster_size=8)
    fit("no-cluster", np.round(rng.uniform(0, 1, size=(12, 2)), 4), min_cluster_size=7)
    return cases


class FirstRow(np.random.RandomState):
    """Makes `discretize` start from a given row."""

    def __init__(self, row):
        super().__init__(0)
        self.row = row

    def randint(self, *_):
        return self.row


def spectral_cases(rng):
    x = blobs(rng, [(1, 1), (4, 2), (1, 6), (5, 6)], 20, 0.7)
    cases = []

    def fit(name, data, clusters=4, normalized=True, unit_rows=False, **options):
        model = SpectralClustering(n_clusters=clusters, random_state=0, **options).fit(data)
        affinity = model.affinity_matrix_
        affinity = affinity.toarray() if hasattr(affinity, "toarray") else affinity
        # The dense solver gives the most exact eigenvectors. Where several belong to one eigenvalue, only the space they
        # span is defined; `gap` says whether that is so.
        components = options.get("n_components", clusters)
        embedding = spectral_embedding(affinity, n_components=components, eigen_solver="arpack", random_state=0,
                                       norm_laplacian=normalized, drop_first=False)
        weights = (affinity + affinity.T) / 2
        np.fill_diagonal(weights, 0)
        degree = weights.sum(axis=1)
        laplacian = np.diag(degree) - weights
        if normalized:
            root = np.sqrt(np.where(degree == 0, 1, degree))
            laplacian = np.eye(len(degree)) - weights / np.outer(root, root)
        values = np.linalg.eigvalsh(laplacian)[:components + 1]
        if unit_rows:
            # Ng, Jordan and Weiss (2002), which scikit-learn does not have: eigenvectors of the symmetric Laplacian,
            # rows scaled to length 1.
            embedding = np.linalg.eigh(laplacian)[1][:, :components]
            embedding /= np.linalg.norm(embedding, axis=1, keepdims=True)
            embedding *= np.sign(embedding[np.abs(embedding).argmax(axis=0), range(components)])
        labels = model.labels_
        inertias = None
        if "assign_labels" not in options:
            # K-means depends on its random numbers: the range of 100 seeds, in units of the embedding.
            runs = [KMeans(clusters, n_init=10, random_state=seed).fit(embedding) for seed in range(100)]
            inertias = [min(run.inertia_ for run in runs), max(run.inertia_ for run in runs)]
            labels = runs[0].labels_
        # Discretize depends on one random row, so all its possible results are known.
        partitions = None
        if options.get("assign_labels") == "discretize":
            starts = [discretize(embedding, random_state=FirstRow(row)) for row in range(len(data))]
            partitions = sorted({"".join(str(list(dict.fromkeys(run)).index(label)) for label in run) for run in starts})
        cases.append({"name": name, "partitions": partitions, "data": plain(data), "clusters": clusters, "normalized": normalized, "unitRows": unit_rows,
                      "options": options, "affinity": plain(affinity) if len(data) <= 100 else None, "embedding": plain(embedding),
                      "values": plain(values), "gap": float(np.diff(values).min()), "inertias": inertias, "labels": plain(labels)})

    fit("defaults", x, clusters=8)
    fit("rbf", x)
    fit("gamma", x, gamma=0.2)
    fit("components", x, n_components=6)
    fit("neighbors", x, affinity="nearest_neighbors")
    fit("neighbors-in-parts", x, affinity="nearest_neighbors", n_neighbors=4)
    fit("polynomial", x, affinity="poly", gamma=0.1)
    fit("polynomial-options", x, affinity="poly", gamma=0.05, degree=2, coef0=0.5)
    fit("sigmoid", x, affinity="sigmoid", gamma=0.02, coef0=0.1)
    fit("precomputed", np.round(np.exp(-0.5 * ((x[:, None] - x[None]) ** 2).sum(-1)), 6), affinity="precomputed")
    distances = np.round(np.sqrt(((x[:, None] - x[None]) ** 2).sum(-1)), 6)
    fit("precomputed-neighbors", distances, affinity="precomputed_nearest_neighbors")
    fit("unnormalized", x, normalized=False)
    fit("unit-rows", x, unit_rows=True)
    fit("unit-rows-neighbors", x, unit_rows=True, affinity="nearest_neighbors")
    for assignment in ("discretize", "cluster_qr"):
        fit(assignment, x, assign_labels=assignment)
        fit(assignment + "-eight", x, clusters=8, assign_labels=assignment)
    # Large enough for the iterative solvers.
    fit("moons", np.round(make_moons(400, noise=0.06, random_state=3)[0], 4), clusters=2, affinity="nearest_neighbors",
        assign_labels="cluster_qr")
    many = blobs(rng, [(0, 0, 0), (4, 0, 0), (0, 4, 0), (0, 0, 4), (4, 4, 4)], 60, 0.8)
    fit("many-rows", many, clusters=5)
    # A connected graph with few links, solved by scikit-learn with pyamg.
    grid = np.stack(np.meshgrid(np.arange(25), np.arange(16)), -1).reshape(-1, 2).astype(float)
    grid = np.round(grid * [1, 1.05] + rng.normal(scale=0.05, size=grid.shape), 4)
    fit("multigrid", grid, clusters=5, affinity="nearest_neighbors", n_neighbors=8, eigen_solver="amg",
        assign_labels="cluster_qr")
    return cases


def symmetric_distances(*args, **options):
    # Rounding can make the distance from b to a the larger one by a last digit, which swaps the halves of a split. It
    # depends on the processor; the reference uses the same value both ways.
    distances = np.triu(euclidean_distances(*args, **options), 1)
    return distances + distances.T


def birch_cases(rng):
    birch_module.euclidean_distances = symmetric_distances
    x = blobs(rng, [(1, 1, 0), (4, 2, 1), (1, 6, 2), (6, 6, 0)], 50, 0.8)
    x = x[rng.permutation(len(x))]
    cases = []

    def fit(name, data, parts=1, **options):
        model = Birch(**options)
        for part in np.array_split(data, parts):
            model.partial_fit(part)
        cases.append({"name": name, "data": plain(data), "parts": parts, "options": options,
                      "centers": plain(model.subcluster_centers_), "subclusterLabels": plain(model.subcluster_labels_),
                      "labels": plain(model.predict(data)), "lastLabels": plain(model.labels_)})

    fit("defaults", x)
    fit("threshold", x, threshold=0.9, n_clusters=4)
    fit("branching", x, threshold=0.3, branching_factor=4, n_clusters=4)
    fit("all-subclusters", x, threshold=1.2, n_clusters=None)
    fit("too-few-subclusters", x, threshold=3.0, n_clusters=10)
    fit("in-parts", x, parts=4, threshold=0.4, branching_factor=6, n_clusters=4)
    fit("duplicates", np.repeat(x[:12], 5, axis=0), threshold=0.2, branching_factor=3, n_clusters=3)
    fit("constant-column", np.column_stack([x, np.full(len(x), 2.5)]), n_clusters=4)
    fit("wide", np.round(rng.normal(size=(30, 50)) + np.repeat([[0.0], [2.0]], 15, axis=0), 4), threshold=4.0, n_clusters=2)
    return cases


class PaperCure(cure):
    """pyclustering's CURE, always merging the closest pair as in figure 5 of Guha, Rastogi and Shim (1998).

    pyclustering 0.10.1.2 itself can take another pair: it puts the merged cluster into the queue while other clusters
    there still have an old position, and it does not point a cluster to the merged one when that is now its closest.
    """

    def _cure__insert_cluster(self, cluster):
        queue = self._cure__queue
        queue.append(cluster)
        for item in queue:
            if item is not cluster:
                distance = self._cure__cluster_distance(cluster, item)
                if distance < item.distance:
                    item.closest, item.distance = cluster, distance
        queue.sort(key=lambda item: item.distance)


def cure_cases(rng):
    x = blobs(rng, [(0, 0), (5, 1), (1, 6), (6, 7)], 40, 1.1)
    angles = rng.uniform(0, np.pi, size=(2, 70))
    moons = np.round(np.vstack([np.column_stack([np.cos(angles[0]), np.sin(angles[0])]),
                                np.column_stack([1 - np.cos(angles[1]), 0.4 - np.sin(angles[1])])])
                     + rng.normal(scale=0.06, size=(140, 2)), 4)
    cases = []

    def fit(name, data, clusters, representatives=10, shrink=0.3):
        # The Python version: the C++ library that ships with it is not available on every system.
        model = PaperCure(data.tolist(), clusters, representatives, shrink, ccore=False).process()
        labels = np.empty(len(data), dtype=int)
        found = sorted(zip(model.get_clusters(), model.get_representors()), key=lambda cluster: min(cluster[0]))
        for number, (rows, _) in enumerate(found):
            labels[rows] = number
        cases.append({"name": name, "data": plain(data), "clusters": clusters, "representatives": representatives,
                      "shrink": shrink, "labels": plain(labels),
                      "points": [sorted(plain(points)) for _, points in found]})

    fit("defaults", x, 8)
    fit("four", x, 4)
    fit("few-representatives", x, 4, representatives=3)
    fit("many-representatives", x, 4, representatives=25)
    fit("no-shrinking", x, 6, shrink=0.0)
    fit("full-shrinking", x, 6, shrink=1.0)
    fit("moons", moons, 2, shrink=0.2)
    fit("constant-column", np.column_stack([x, np.full(len(x), 2.5)]), 5)
    fit("wide", np.round(rng.normal(size=(30, 50)) + np.repeat([[0.0], [2.0]], 15, axis=0), 4), 2)
    return cases


def exact(values):
    """Rounds to multiples of 1/1024: float holds them, and sums of their squares have no rounding that decides a tie."""
    return np.round(values * 1024) / 1024


def bisecting_cases(rng):
    x = blobs(rng, [(1, 1, 0), (4, 2, 1), (1, 6, 2), (6, 6, 0), (9, 1, 3)], 40, 1.0)
    weights = np.round(rng.uniform(0.1, 4, size=len(x)), 3)
    cases = []

    def first_and_last(data, count, random_state):
        """The starting centers of every bisection, so that nothing is random."""
        return data[[0, -1]]

    def fit(name, data, sample_weight=None, **options):
        model = BisectingKMeans(init=first_and_last, **options).fit(data, sample_weight=sample_weight)
        other = np.round(rng.uniform(data.min(axis=0), data.max(axis=0), size=(60, data.shape[1])), 4)
        cases.append({"name": name, "data": plain(data), "weights": plain(sample_weight), "options": options,
                      "labels": plain(model.labels_), "centers": plain(model.cluster_centers_),
                      "inertia": float(model.inertia_), "other": plain(other), "otherLabels": plain(model.predict(other))})

    fit("defaults", x)
    fit("largest", x, bisecting_strategy="largest_cluster")
    fit("weights", x, weights, n_clusters=6)
    fit("weights-largest", x, weights, n_clusters=6, bisecting_strategy="largest_cluster")
    fit("one-iteration", x, n_clusters=5, max_iter=1)
    fit("tolerance", x, n_clusters=5, tol=0.05)
    fit("one-cluster", x, n_clusters=1)
    fit("every-row", x[::25], n_clusters=8)
    fit("wide", np.round(rng.normal(size=(30, 50)) + np.repeat([[0.0], [2.0]], 15, axis=0), 4), n_clusters=3)
    # The scores of many seeds, for the two random ways to choose the starting centers.
    spread = {init: [float(BisectingKMeans(6, init=init, random_state=seed).fit(x).inertia_) for seed in range(300)]
              for init in ("random", "k-means++")}
    return {"cases": cases, "data": plain(x), "clusters": 6, "random": spread["random"], "plusPlus": spread["k-means++"]}


def mean_shift_cases(rng):
    x = blobs(rng, [(1, 1, 0), (6, 2, 1), (1, 8, 2), (8, 8, 0)], 40, 0.9)
    cases = []

    def fit(name, data, quantile=0.3, **options):
        if quantile != 0.3:
            options["bandwidth"] = estimate_bandwidth(data, quantile=quantile)
        model = MeanShift(**options).fit(data)
        other = np.round(rng.uniform(data.min(axis=0) - 1, data.max(axis=0) + 1, size=(50, data.shape[1])), 4)
        used = options.get("bandwidth") or estimate_bandwidth(data)
        shown = {key: plain(value) for key, value in options.items() if quantile == 0.3 or key != "bandwidth"}
        cases.append({"name": name, "data": plain(data), "options": shown, "quantile": quantile, "bandwidth": float(used),
                      "labels": plain(model.labels_), "centers": plain(model.cluster_centers_),
                      "other": plain(other), "otherLabels": plain(model.predict(other))})

    fit("defaults", x)
    fit("quantile", x, quantile=0.1)
    fit("bandwidth", x, bandwidth=2.0)
    fit("bins", x, bandwidth=1.8, bin_seeding=True)
    fit("frequent-bins", x, bandwidth=1.5, bin_seeding=True, min_bin_freq=3)
    fit("noise", x, bandwidth=1.2, bin_seeding=True, min_bin_freq=6, cluster_all=False)
    fit("seeds", x, bandwidth=2.5, seeds=x[[0, 50, 90]])
    fit("few-moves", x, bandwidth=2.0, max_iter=2)
    fit("no-moves", x, bandwidth=2.0, max_iter=0)
    fit("duplicates", np.repeat(x[::10], 6, axis=0), bandwidth=2.0)
    fit("constant-column", np.column_stack([x, np.full(len(x), 2.5)]))
    fit("wide", np.round(rng.normal(size=(40, 30)) + np.repeat([[0.0], [3.0]], 20, axis=0), 4))
    return cases


def affinity_cases(rng):
    x = exact(blobs(rng, [(1, 1, 0), (6, 2, 1), (1, 8, 2), (8, 8, 0)], 25, 0.9))
    distances = ((x[:, None] - x[None]) ** 2).sum(axis=2)
    cases = []

    def fit(name, data, **options):
        model = AffinityPropagation(random_state=0, **options).fit(data)
        # The noise that breaks ties must not decide the clusters.
        for seed in range(1, 6):
            again = AffinityPropagation(random_state=seed, **options).fit(data)
            assert np.array_equal(model.labels_, again.labels_) and model.n_iter_ == again.n_iter_, name
        other = np.round(rng.uniform(data.min(axis=0) - 1, data.max(axis=0) + 1, size=(50, data.shape[1])), 4)
        cases.append({"name": name, "data": plain(data), "options": {k: plain(v) for k, v in options.items()},
                      "labels": plain(model.labels_), "exemplars": [int(i) for i in model.cluster_centers_indices_],
                      "iterations": int(model.n_iter_), "other": plain(other),
                      # scikit-learn cannot predict from precomputed similarities.
                      "otherLabels": None if "affinity" in options else plain(model.predict(other))})

    fit("defaults", x)
    fit("few", x, preference=-120.0)
    fit("many", x, preference=-6.0)
    fit("damping", x, damping=0.9, max_iter=500)
    fit("short-window", x, preference=-120.0, convergence_iter=4)
    fit("not-converged", x, max_iter=12)
    fit("no-exemplars", x, preference=-5000.0, max_iter=3)
    fit("preferences", x, preference=np.where(np.arange(len(x)) % 7 == 0, -20.0, -90.0))
    fit("precomputed", exact(-np.sqrt(distances)), affinity="precomputed")
    fit("asymmetric", exact(-distances * rng.uniform(0.8, 1.2, size=distances.shape)), affinity="precomputed",
        preference=-60.0)
    fit("equal-rows", np.ones((5, 3)))
    fit("equal-rows-each", np.ones((5, 3)), preference=1.0)
    fit("one-row", np.ones((1, 3)))
    fit("constant-column", np.column_stack([x[:, :2], np.full(len(x), 2.5)]))
    return cases


def optics_cases(rng):
    x = blobs(rng, [(1, 1, 0), (6, 2, 1), (1, 8, 2)], 35, 0.7)
    x = exact(np.vstack([x, rng.uniform(-3, 12, size=(20, 3))]))
    x[:, 1] *= 5  # Columns with other scales: nothing may standardize them.
    cases = []

    def fit(name, data, **options):
        model = OPTICS(**options).fit(data)
        cases.append({"name": name, "data": plain(data),
                      "options": {k: "inf" if v == np.inf else plain(v) for k, v in options.items()},
                      "labels": plain(model.labels_), "ordering": plain(model.ordering_),
                      # JSON has no infinity.
                      "reachability": [None if np.isinf(v) else float(v) for v in model.reachability_],
                      "core": [None if np.isinf(v) else float(v) for v in model.core_distances_],
                      "predecessor": plain(model.predecessor_),
                      "hierarchy": plain(model.cluster_hierarchy_) if hasattr(model, "cluster_hierarchy_") else None})

    fit("defaults", x)
    fit("min-samples", x, min_samples=12)
    fit("max-eps", x, max_eps=6.0)
    fit("xi", x, xi=0.15)
    fit("no-predecessor-correction", x, predecessor_correction=False)
    fit("min-cluster-size", x, min_cluster_size=15)
    fit("min-cluster-fraction", x, min_cluster_size=0.2)
    fit("dbscan", x, cluster_method="dbscan", eps=4.0)
    fit("dbscan-max-eps", x, cluster_method="dbscan", max_eps=5.0)
    fit("manhattan", x, metric="manhattan")
    fit("chebyshev", x, metric="chebyshev", max_eps=8.0)
    fit("cosine", x, metric="cosine")
    fit("all-noise", x, max_eps=0.001)
    fit("duplicates", np.repeat(x[::6], 4, axis=0))
    fit("grid", np.array([[i, j] for i in range(8) for j in range(8)], dtype=float) * 0.125)
    fit("constant-column", np.column_stack([x[:, :2], np.full(len(x), 2.5)]))
    fit("wide", exact(rng.normal(size=(40, 30)) + np.repeat([[0.0], [3.0]], 20, axis=0)))
    return cases


def denclue_cases(rng):
    """The definitions of Hinneburg and Keim (1998), from scikit-learn's kernel density and SciPy's component labels."""
    x = blobs(rng, [(1, 1), (6, 2), (2, 8)], 40, 0.8)
    angles = rng.uniform(0, 2 * np.pi, size=150)
    ring = np.round(np.column_stack([6 * np.cos(angles), 6 * np.sin(angles)]) + rng.normal(scale=0.3, size=(150, 2)), 4)
    ring = np.vstack([ring, np.round(rng.normal(scale=0.5, size=(40, 2)), 4)])
    cases = []

    def fit(name, data, bandwidth, least, connect=False):
        model = KernelDensity(bandwidth=bandwidth).fit(data)

        def density(points):
            return np.exp(model.score_samples(points))

        # Every row climbs along the gradient of the density until it stands on its attractor.
        climbed = data.copy()
        for _ in range(100000):
            weights = np.exp(-((climbed[:, None] - data[None]) ** 2).sum(axis=2) / (2 * bandwidth ** 2))
            moved = weights @ data / weights.sum(axis=1, keepdims=True)
            if np.abs(moved - climbed).max() < 1e-13:
                break
            climbed = moved
        else:
            raise RuntimeError(f"{name} did not converge")
        attractors, labels = [], []
        for point, high in zip(climbed, density(climbed)):
            if high < least:
                labels.append(-1)
                continue
            near = [i for i, other in enumerate(attractors) if np.linalg.norm(point - other) < 1e-3 * bandwidth]
            if not near:
                attractors.append(point)
            labels.append(near[0] if near else len(attractors) - 1)
        clusters = list(range(len(attractors)))
        if connect:
            # The regions of at least that density, on a fine grid.
            low, step = data.min(axis=0) - 3 * bandwidth, bandwidth / 12
            shape = np.ceil((data.max(axis=0) + 3 * bandwidth - low) / step).astype(int) + 1
            grid = np.stack(np.meshgrid(*[low[c] + step * np.arange(shape[c]) for c in range(2)], indexing="ij"), axis=-1)
            regions, _ = ndimage.label(density(grid.reshape(-1, 2)).reshape(shape) >= least)
            cells = np.round((np.array(attractors) - low) / step).astype(int)
            found = [int(regions[tuple(cell)]) for cell in cells]
            assert 0 not in found
            order = list(dict.fromkeys(found))
            clusters = [order.index(region) for region in found]
        other = np.round(rng.uniform(data.min(axis=0) - 1, data.max(axis=0) + 1, size=(40, data.shape[1])), 4)
        cases.append({"name": name, "data": plain(data), "bandwidth": bandwidth, "minDensity": least, "connect": connect,
                      "attractors": plain(np.array(attractors)), "densities": plain(density(np.array(attractors))),
                      "attractorClusters": clusters, "labels": [clusters[i] if i >= 0 else -1 for i in labels],
                      "other": plain(other), "otherDensities": plain(density(other))})

    fit("three-groups", x, 1.0, 0.01)
    fit("small-bandwidth", x, 0.35, 0.02)
    fit("one-group", x, 4.0, 0.0)
    fit("noise", np.vstack([x, [[20.0, 20.0], [-15.0, 3.0]]]), 0.9, 0.005)
    fit("ring", ring, 0.6, 0.004)
    fit("ring-connected", ring, 0.6, 0.004, connect=True)
    fit("ring-partly-connected", ring, 0.6, 0.017, connect=True)
    fit("three-dimensions", blobs(rng, [(1, 1, 0), (6, 2, 1)], 30, 0.7), 0.9, 0.001)
    return cases


def medoid_cases(rng):
    """The package by Schubert and Lenssen from given starts, and CLARANS as Ng and Han (2002) describe it."""
    x = blobs(rng, [(1, 1, 0), (5, 2, 1), (1, 6, 2), (6, 6, 0), (9, 1, 3)], 30, 1.5)
    methods = {"fasterpam": kmedoids.fasterpam, "fastpam1": kmedoids.fastpam1, "pam": kmedoids.pam,
               "alternate": kmedoids.alternating}
    cases = []

    def fit(name, method, data, k, metric="euclidean", build=False, max_iter=300):
        distances = cdist(data, data, metric)
        start = None if build else [int(i) for i in rng.choice(len(data), k, replace=False)]
        medoids = np.array(kmedoids.pam_build(distances, k).medoids if build else start, dtype=np.uint64)
        found = methods[method](distances, medoids, max_iter=max_iter)
        other = np.round(rng.uniform(data.min(axis=0), data.max(axis=0), size=(60, data.shape[1])), 4)
        cases.append({"name": name, "data": plain(data), "clusters": k, "method": method, "metric": metric, "start": start,
                      "maxIterations": max_iter, "medoids": [int(i) for i in found.medoids],
                      "labels": [int(i) for i in found.labels], "loss": float(found.loss), "iterations": int(found.n_iter),
                      "other": plain(other),
                      "otherLabels": plain(cdist(other, data[found.medoids.astype(int)], metric).argmin(axis=1))})

    for method in methods:
        fit(method, method, x, 8)
        fit(method + "-build", method, x, 6, build=True)
        fit(method + "-manhattan", method, x, 5, metric="cityblock")
        fit(method + "-two-iterations", method, x, 8, max_iter=2)
        fit(method + "-one-cluster", method, x, 1)
        fit(method + "-every-row", method, x[::15], 10)
    # Exact sums: replacing a medoid that has no other rows by its neighbor changes nothing, or not measurably.
    fit("many", "fasterpam", exact(x), 40, metric="cityblock")
    fit("wide", "fasterpam", np.round(rng.normal(size=(30, 50)), 4), 4)

    # CLARANS, written as directly as possible: every cost is the full sum of the distances to the nearest medoid.
    distances = cdist(x, x)

    def clarans(clusters, most, seed):
        random = np.random.default_rng(seed)
        medoids = random.choice(len(x), clusters, replace=False)
        cost = distances[medoids].min(axis=0).sum()
        tried = 0
        while tried < most:
            swapped = medoids.copy()
            swapped[random.integers(clusters)] = random.choice(np.setdiff1d(np.arange(len(x)), medoids))
            new = distances[swapped].min(axis=0).sum()
            tried = 0 if new < cost else tried + 1
            if new < cost:
                medoids, cost = swapped, new
        return float(cost)

    return {"cases": cases, "data": plain(x), "clusters": 5, "neighbors": 30,
            "clarans": [clarans(5, 30, seed) for seed in range(300)]}


def fuzzy_cases(rng):
    x = blobs(rng, [(1, 1, 0), (5, 2, 1), (1, 6, 2)], 30, 1.2)
    cases = []

    def fit(name, data, k, m=2.0, error=1e-4, maxiter=300, metric="euclidean"):
        start = np.round(rng.uniform(size=(len(data), k)), 4)
        centers, memberships, _, _, objective, iterations, coefficient = skfuzzy.cmeans(
            data.T, k, m, error, maxiter, init=(start / start.sum(axis=1, keepdims=True)).T, metric=metric)
        other = np.round(rng.uniform(data.min(axis=0), data.max(axis=0), size=(40, data.shape[1])), 4)
        # The centers do not move here, so the random start of cmeans_predict does not matter.
        predicted = skfuzzy.cmeans_predict(other.T, centers, m, error, maxiter, metric=metric)[0]
        cases.append({"name": name, "data": plain(data), "clusters": k, "fuzziness": m, "tolerance": error,
                      "maxIterations": maxiter, "metric": metric, "start": plain(start), "centers": plain(centers),
                      "memberships": plain(memberships.T), "iterations": int(iterations), "objective": float(objective[-1]),
                      "coefficient": float(coefficient), "other": plain(other), "otherMemberships": plain(predicted.T)})

    fit("defaults", x, 3)
    fit("crisp", x, 3, m=1.2)
    fit("very-fuzzy", x, 4, m=3.5)
    fit("tolerance", x, 5, error=0.05)
    fit("few-iterations", x, 5, maxiter=4)
    fit("manhattan", x, 3, metric="cityblock")
    fit("one-cluster", x, 1)
    fit("duplicates", np.repeat(np.array([[0.0, 0], [0, 4], [5, 5], [9, 1]]), [6, 3, 5, 4], axis=0), 4)
    fit("wide", np.round(rng.normal(size=(20, 40)) + np.repeat([[0.0], [2.0]], 10, axis=0), 4), 2)
    return cases


def g_means_cases(rng):
    """G-means as Hamerly and Elkan (2003) describe it, with scikit-learn's k-means for the steps between."""
    cases = []

    def k_means(data, centers):
        model = KMeans(len(centers), init=centers, n_init=1, max_iter=300, tol=1e-6).fit(data)
        return model.cluster_centers_, model.labels_

    def statistic(values):
        n = len(values)
        z = np.sort((values - values.mean()) / values.std(ddof=1))
        total = ((2 * np.arange(1, n + 1) - 1) * (log_ndtr(z) + log_ndtr(-z[::-1]))).sum()
        return (-n - total / n) * (1 + 4 / n - 25 / n ** 2)

    def split(rows, critical):
        if len(rows) < 8 or rows.var(axis=0).sum() == 0:
            return None
        mean = rows.mean(axis=0)
        _, singular, directions = np.linalg.svd(rows - mean, full_matrices=False)
        first = directions[0] * np.sign(directions[0][np.abs(directions[0]).argmax()])
        offset = first * np.sqrt(2 * singular[0] ** 2 / len(rows) / np.pi)
        centers, _ = k_means(rows, np.array([mean - offset, mean + offset]))
        return centers if statistic(rows @ (centers[0] - centers[1])) > critical else None

    # The critical values for these levels, from Stephens' table and from the paper.
    critical = {0.05: 0.787, 0.01: 1.092, 0.0001: 1.8692}

    def fit(name, data, level=0.0001, most=20):
        centers, labels = k_means(data, data.mean(axis=0, keepdims=True))
        while True:
            following = []
            for cluster in range(len(centers)):
                room = len(following) + len(centers) - cluster < most
                parts = split(data[labels == cluster], critical[level]) if room else None
                following += [centers[cluster]] if parts is None else list(parts)
            if len(following) == len(centers):
                break
            centers, labels = k_means(data, np.array(following))
        cases.append({"name": name, "data": plain(data), "level": level, "most": most, "centers": plain(centers),
                      "labels": plain(labels)})

    groups = [(0, 0), (8, 0), (0, 8), (8, 8), (16, 4)]
    x = blobs(rng, groups, 60, 1.0)
    fit("five-groups", x)
    fit("one-group", blobs(rng, [(3, 3, 3)], 200, 1.0))
    fit("uniform", np.round(rng.uniform(size=(400, 2)), 4))
    fit("lenient", np.round(rng.uniform(size=(150, 2)), 4), level=0.05)
    fit("strict", x[::3], level=0.01)
    fit("limited", x, most=3)
    fit("outliers", np.vstack([x[:120], [[60, 60], [61, 60], [60, 61]]]))
    fit("duplicates", np.repeat([[0.0, 0], [5, 5]], 20, axis=0))
    fit("wide", np.round(np.vstack([rng.normal(size=(30, 40)), rng.normal(3, 1, size=(30, 40))]), 4), level=0.01)
    return cases


def seeded_cases(rng):
    """Seeded k-means (Basu et al. 2002): k-means from the means of the seeds. Constrained seeds keep their cluster."""
    x = blobs(rng, [(1, 1, 0), (4, 2, 1), (1, 5, 2)], 40, 1.3)
    cases = []

    def fit(name, seeds, k, constrain=False, max_iter=100, tol=1e-4):
        rows, clusters = np.array(list(seeds)), np.array(list(seeds.values()))
        centers = np.array([x[rows[clusters == c]].mean(axis=0) for c in range(k)])
        if constrain:
            limit = tol * x.var(axis=0).mean()
            previous = None
            for _ in range(max_iter):
                labels = cdist(x, centers).argmin(axis=1)
                labels[rows] = clusters
                updated = np.array([x[labels == c].mean(axis=0) for c in range(k)])
                moved = ((updated - centers) ** 2).sum()
                same = previous is not None and np.array_equal(labels, previous)
                centers, previous = updated, labels
                if same or moved <= limit:
                    break
            labels = cdist(x, centers).argmin(axis=1)
            labels[rows] = clusters
        else:
            model = KMeans(k, init=centers, n_init=1, max_iter=max_iter, tol=tol).fit(x)
            centers, labels = model.cluster_centers_, model.labels_
        cases.append({"name": name, "data": plain(x), "seeds": [[int(r), int(c)] for r, c in seeds.items()], "clusters": k,
                      "constrain": constrain, "maxIterations": max_iter, "tolerance": tol, "centers": plain(centers),
                      "labels": plain(labels)})

    right = {int(r): int(r) // 40 for r in rng.choice(120, 15, replace=False)}
    assert set(right.values()) == {0, 1, 2}
    wrong = {**right, 2: 1, 45: 2, 100: 0, 101: 0}
    fit("seeds", right, 3)
    fit("wrong-seeds", wrong, 3)
    fit("constrained", wrong, 3, constrain=True)
    fit("one-iteration", wrong, 3, max_iter=1)
    fit("tolerance", wrong, 3, tol=0.05)
    fit("two-clusters", {0: 0, 50: 1}, 2)
    return cases


def clique_cases(rng):
    x = exact(np.vstack([blobs(rng, [(1, 1, 0), (6, 2, 5), (2, 8, 3)], 40, 0.7), rng.uniform(-1, 10, size=(30, 3))]))
    cases = []

    def fit(name, data, intervals, most_sparse):
        """A unit with more than most_sparse rows is dense."""
        clusters = clique(data.tolist(), intervals, most_sparse, ccore=False).process().get_clusters()
        labels = np.full(len(data), -1)
        for number, rows in enumerate(clusters):
            labels[rows] = number
        cases.append({"name": name, "data": plain(data), "intervals": intervals, "sparse": most_sparse, "labels": plain(labels)})

    fit("defaults", x, 10, 3)
    fit("coarse", x, 4, 5)
    fit("fine", x[:, :2], 25, 1)
    fit("one-column", x[:, :1], 12, 4)
    fit("every-unit", x, 6, 0)
    fit("nothing-dense", x, 10, 100)
    # No value is on a border between cells: pyclustering counts such a row in both.
    fit("grid", np.array([[i, j] for i in range(9) for j in range(9) if (i + j) % 5], dtype=float), 9, 0)
    fit("four-columns", exact(np.column_stack([x, rng.uniform(0, 3, size=len(x))])), 4, 3)
    return cases


def subclu_cases(rng):
    """The clusters of every subspace whose parts have clusters, from scikit-learn's DBSCAN."""
    x = np.vstack([blobs(rng, [(1, 1, 0), (6, 2, 5)], 30, 0.5), np.round(rng.uniform(-1, 10, size=(40, 3)), 4)])
    x[60:85, 0] = np.round(rng.normal(4, 0.2, size=25), 4)  # a group in the first column only
    x = exact(x)
    cases = []

    def fit(name, data, eps, min_samples, metric="euclidean", most=None):
        found, clustered = [], set()
        for size in range(1, (most or data.shape[1]) + 1):
            for columns in itertools.combinations(range(data.shape[1]), size):
                if size > 1 and not all(part in clustered for part in itertools.combinations(columns, size - 1)):
                    continue
                labels = DBSCAN(eps=eps, min_samples=min_samples, metric=metric).fit(data[:, columns]).labels_
                for label in range(labels.max() + 1):
                    clustered.add(columns)
                    found.append({"columns": list(columns), "rows": plain(np.flatnonzero(labels == label))})
        # A row takes the first cluster of its largest subspace; the labels are numbered as they appear.
        order, labels = {}, []
        for row in range(len(data)):
            mine = [i for i, cluster in enumerate(found) if row in cluster["rows"]]
            best = min(mine, key=lambda i: (-len(found[i]["columns"]), i)) if mine else -1
            labels.append(-1 if best < 0 else order.setdefault(best, len(order)))
        cases.append({"name": name, "data": plain(data), "epsilon": eps, "minPoints": min_samples, "metric": metric,
                      "most": most or 0, "clusters": found, "labels": labels})

    fit("defaults", x, 0.5, 5)
    fit("wide-radius", x, 1.2, 8)
    fit("manhattan", x, 0.9, 6, metric="manhattan")
    fit("chebyshev", x, 0.4, 5, metric="chebyshev")
    fit("two-columns", x, 0.7, 6, most=2)
    fit("nothing", x, 0.001, 5)
    fit("four-columns", exact(np.column_stack([x, x[:, 0] + rng.normal(0, 0.1, size=len(x))])), 0.6, 5)
    return cases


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
    document = {"clusteringVersions": check_versions(), "agglomerative": agglomerative_cases(np.random.default_rng(21)),
                "hdbscan": hdbscan_cases(np.random.default_rng(22)),
                "spectral": spectral_cases(np.random.default_rng(23)),
                "birch": birch_cases(np.random.default_rng(24)),
                "cure": cure_cases(np.random.default_rng(25)),
                "bisecting": bisecting_cases(np.random.default_rng(26)),
                "meanShift": mean_shift_cases(np.random.default_rng(27)),
                "affinityPropagation": affinity_cases(np.random.default_rng(28)),
                "optics": optics_cases(np.random.default_rng(29)),
                "denclue": denclue_cases(np.random.default_rng(30)),
                "medoids": medoid_cases(np.random.default_rng(31)),
                "fuzzy": fuzzy_cases(np.random.default_rng(32)),
                "gMeans": g_means_cases(np.random.default_rng(33)),
                "seeded": seeded_cases(np.random.default_rng(34)),
                "clique": clique_cases(np.random.default_rng(35)),
                "subclu": subclu_cases(np.random.default_rng(36)),
                "agreement": agreement_cases(np.random.default_rng(37)),
                "gap": gap_case(np.random.default_rng(38))}
    with open(OUTPUT, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(document, handle, separators=(",", ":"))
        handle.write("\n")
    for case in document["agglomerative"]:
        print(case["name"], case["clusters"], np.bincount(case["labels"]), round(case["distances"][-1], 4))
    for case in document["hdbscan"]:
        print(case["name"], np.bincount(np.array(case["labels"]) + 1), round(max(case["outliers"]), 3))
    for case in document["spectral"]:
        print(case["name"], np.bincount(case["labels"]), case["gap"], len(case["partitions"] or []))
    for case in document["birch"]:
        print(case["name"], len(case["centers"]), np.bincount(case["labels"]))
    for case in document["cure"]:
        print(case["name"], np.bincount(case["labels"]), [len(points) for points in case["points"]])
    for case in document["bisecting"]["cases"]:
        print(case["name"], np.bincount(case["labels"]), round(case["inertia"], 3))
    for case in document["denclue"]:
        print(case["name"], np.bincount(np.array(case["labels"]) + 1), case["attractorClusters"])
    for case in document["medoids"]["cases"]:
        print(case["name"], np.bincount(case["labels"]), round(case["loss"], 3), case["iterations"])
    print("clarans", np.quantile(document["medoids"]["clarans"], [0, 0.5, 1]).round(2))
    for case in document["gap"]:
        print(case["name"], case["chosen"], np.round(case["gaps"], 3), np.round(case["errors"], 3))
    for case in document["clique"] + document["subclu"]:
        print(case["name"], np.bincount(np.array(case["labels"]) + 1), len(case.get("clusters", [])))
    for case in document["gMeans"] + document["seeded"]:
        print(case["name"], np.bincount(case["labels"]))
    for case in document["fuzzy"]:
        print(case["name"], case["iterations"], round(case["objective"], 3), round(case["coefficient"], 3))
    for case in document["optics"]:
        print(case["name"], np.bincount(np.array(case["labels"]) + 1), len(case["hierarchy"] or []))
    for case in document["affinityPropagation"]:
        print(case["name"], len(case["exemplars"]), case["iterations"], len(case["labels"]))
    for case in document["meanShift"]:
        print(case["name"], np.bincount(np.array(case["labels"]) + 1), case["bandwidth"])
    print({init: np.quantile(document["bisecting"][init], [0, 0.5, 1]).round(2) for init in ("random", "plusPlus")})


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
