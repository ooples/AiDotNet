"""Exact results of scikit-learn and SciPy for the other clustering models, option by option.

Writes tests/AiDotNet.Tests/IntegrationTests/Clustering/ReferenceData/clustering_options_reference.json. The data is in the
file, rounded so that both libraries read the same doubles.

Run with the pinned interpreter (see README.md next to this file):
    python -I scripts/reference-fixtures/clustering_options.py
"""

import importlib.metadata as metadata
import json
import os
import sys
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np
from scipy.cluster import hierarchy
from sklearn.cluster import HDBSCAN, AgglomerativeClustering, Birch, KMeans, SpectralClustering
from sklearn.cluster._agglomerative import _hc_cut
from sklearn.cluster import _birch as birch_module
from sklearn.cluster._hdbscan import hdbscan as hdbscan_module
from sklearn.cluster._hdbscan._tree import _condense_tree
from sklearn.cluster._spectral import discretize
from sklearn.metrics.pairwise import euclidean_distances
from sklearn.datasets import make_moons
from sklearn.manifold import spectral_embedding
from sklearn.neighbors import kneighbors_graph
from threadpoolctl import threadpool_limits

warnings.filterwarnings("ignore")

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUTPUT = os.path.join(ROOT, "tests", "AiDotNet.Tests", "IntegrationTests", "Clustering", "ReferenceData",
                      "clustering_options_reference.json")
# HDBSCAN with cluster_selection_epsilon fails with numpy 2.4 and later, so numpy is older here than elsewhere.
PINNED = {"scikit-learn": "1.10.0", "scipy": "1.18.1", "numpy": "2.3.5", "pyamg": "5.4.1"}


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


def main():
    document = {"clusteringVersions": check_versions(), "agglomerative": agglomerative_cases(np.random.default_rng(21)),
                "hdbscan": hdbscan_cases(np.random.default_rng(22)),
                "spectral": spectral_cases(np.random.default_rng(23)),
                "birch": birch_cases(np.random.default_rng(24))}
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


if __name__ == "__main__":
    with threadpool_limits(1):
        main()
