"""Reference partitions for every AiDotNet clustering model (issue #2809).

Writes tests/AiDotNet.Tests/ModelFamilyTests/Clustering/ReferenceData/clustering_reference.json:
per-row labels from a reference library on the UCI Seeds data, plus, for randomized algorithms, the
per-seed mismatches (the rows each of reference seeds 1-50 differs from the seed-0 anchor labels by).

Run with the pinned interpreter (see README.md next to this file):
    python -I scripts/reference-fixtures/clustering.py
"""

import collections
import importlib.metadata as metadata
import json
import os
import platform
import random
import sys
import time
import types
import warnings

import numpy as np
from scipy.cluster.hierarchy import cut_tree, fcluster, linkage
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import squareform
from sklearn import cluster as skc
from sklearn.cluster import estimate_bandwidth, kmeans_plusplus
from sklearn.mixture import BayesianGaussianMixture, GaussianMixture
from sklearn.preprocessing import StandardScaler

warnings.filterwarnings("ignore")
np.warnings = warnings  # pyclustering 0.10.1.2 still calls numpy.warnings, removed in NumPy 2

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
SEEDS_CSV = os.path.join(ROOT, "tests", "AiDotNet.Tests", "IntegrationTests", "ScikitLearnParity",
                         "ReferenceData", "seeds.csv")
OUTPUT = os.path.join(ROOT, "tests", "AiDotNet.Tests", "ModelFamilyTests", "Clustering", "ReferenceData",
                      "clustering_reference.json")

PINNED = {
    "scikit-learn": "1.10.0", "scipy": "1.18.1", "numpy": "2.5.5", "pyclustering": "0.10.1.2",
    "kmedoids": "0.5.5", "scikit-fuzzy": "0.5.0", "river": "0.27.0", "MiniSom": "2.3.6",
    "active-semi-supervised-clustering": "0.0.1",
}
ANCHOR_SEED = 0
REFERENCE_SEEDS = range(1, 51)
STATISTIC = ("median over AiDotNet seeds 0-9 of the rows differing from the anchor (reference seed 0) labels must "
             "lie within the 5th-95th percentile (linear interpolation) of perSeed: the rows each reference seed "
             "1-50 differs from the anchor by. The anchor seed is excluded (it would add a 0 that biases the "
             "interval low), and 50 seeds sample the reference's own variability; the 5th-95th percentile is "
             "stable where the sample min..max is not")


def check_versions():
    found = {name: metadata.version(name) for name in PINNED}
    wrong = {n: (v, PINNED[n]) for n, v in found.items() if v != PINNED[n]}
    if wrong:
        sys.exit(f"unpinned versions (found, pinned): {wrong}")
    return {"python": platform.python_version(), **found}


def load_seeds():
    rows = []
    with open(SEEDS_CSV, encoding="utf-8") as handle:
        next(handle)
        for line in handle:
            if line.strip():
                cells = line.strip().split(",")
                rows.append([float(c) for c in cells[:8]])
    data = np.array(rows)
    return data[:, :7], data[:, 7].astype(int) - 1


def mismatched_rows(reference, labels):
    """Rows in a different cluster than the reference under the best one-to-one renaming of cluster ids.
    Noise (-1) is a label of its own that maps only to noise."""
    reference, labels = np.asarray(reference), np.asarray(labels)
    matched = int(np.sum((reference == -1) & (labels == -1)))
    ref_ids = [r for r in np.unique(reference) if r != -1]
    ids = [c for c in np.unique(labels) if c != -1]
    if ref_ids and ids:
        table = np.array([[np.sum((reference == r) & (labels == c)) for c in ids] for r in ref_ids])
        rows, cols = linear_sum_assignment(-table)
        matched += int(table[rows, cols].sum())
    return len(reference) - matched


def compact(labels):
    """Labels as 0..k-1 in order of first appearance; noise stays -1."""
    mapping = {}
    out = []
    for label in labels:
        label = int(label)
        if label < 0:
            out.append(-1)
            continue
        out.append(mapping.setdefault(label, len(mapping)))
    return out


def from_clusters(clusters, n, noise_default=-1):
    labels = np.full(n, noise_default)
    for cid, members in enumerate(clusters):
        labels[list(members)] = cid
    return labels


CASES = collections.OrderedDict()
START = time.time()


def progress(key):
    print(f"{time.time() - START:8.1f}s {key}", file=sys.stderr, flush=True)


def deterministic(key, dataset, reference, labels, note=""):
    progress(key)
    CASES[key] = {"dataset": dataset, "reference": reference, "kind": "deterministic",
                  "labels": compact(labels), "maxMismatchedRows": 0, "spread": [0], "note": note}


def randomized(key, dataset, reference, fit, note=""):
    progress(key)
    anchor = np.asarray(fit(ANCHOR_SEED))
    per_seed = [mismatched_rows(anchor, np.asarray(fit(seed))) for seed in REFERENCE_SEEDS]
    CASES[key] = {"dataset": dataset, "reference": reference, "kind": "randomized",
                  "labels": compact(anchor), "anchorSeed": ANCHOR_SEED,
                  "referenceSeeds": [REFERENCE_SEEDS.start, REFERENCE_SEEDS.stop - 1], "perSeed": per_seed,
                  "p5": float(np.percentile(per_seed, 5)), "p95": float(np.percentile(per_seed, 95)),
                  "statistic": STATISTIC, "note": note}


def main():
    versions = check_versions()
    raw, variety = load_seeds()
    z = StandardScaler().fit_transform(raw)
    n = len(z)
    datasets = {"seeds_standardized": z, "seeds_standardized_area_asymmetry": z[:, [0, 5]]}

    # --- scikit-learn: centroid and hierarchical models ---
    randomized("KMeans", "seeds_standardized", "sklearn.cluster.KMeans(n_clusters=3, n_init=10)",
               lambda s: skc.KMeans(3, n_init=10, random_state=s).fit(z).labels_)
    randomized("MiniBatchKMeans", "seeds_standardized",
               "sklearn.cluster.MiniBatchKMeans(n_clusters=3, batch_size=1024, n_init=3)",
               lambda s: skc.MiniBatchKMeans(3, batch_size=1024, n_init=3, random_state=s).fit(z).labels_)
    randomized("BisectingKMeans", "seeds_standardized",
               "sklearn.cluster.BisectingKMeans(n_clusters=3, n_init=5, bisecting_strategy='largest_cluster')",
               lambda s: skc.BisectingKMeans(3, n_init=5, bisecting_strategy="largest_cluster",
                                             random_state=s).fit(z).labels_)
    for linkage_name in ("ward", "complete", "average", "single"):
        key = "AgglomerativeClustering" if linkage_name == "ward" else f"AgglomerativeClustering.{linkage_name}"
        deterministic(key, "seeds_standardized",
                      f"sklearn.cluster.AgglomerativeClustering(n_clusters=3, linkage='{linkage_name}')",
                      skc.AgglomerativeClustering(3, linkage=linkage_name).fit(z).labels_)
    deterministic("BIRCH", "seeds_standardized",
                  "sklearn.cluster.Birch(threshold=0.5, branching_factor=50, n_clusters=3)",
                  skc.Birch(threshold=0.5, branching_factor=50, n_clusters=3).fit(z).labels_)
    deterministic("AffinityPropagation", "seeds_standardized",
                  "sklearn.cluster.AffinityPropagation(damping=0.5, max_iter=200, convergence_iter=15)",
                  skc.AffinityPropagation(damping=0.5, max_iter=200, convergence_iter=15,
                                          random_state=0).fit(z).labels_)
    randomized("SpectralClustering", "seeds_standardized",
               "sklearn.cluster.SpectralClustering(n_clusters=3, affinity='rbf', gamma=0.2)",
               lambda s: skc.SpectralClustering(3, affinity="rbf", gamma=0.2, random_state=s).fit(z).labels_)
    randomized("GaussianMixtureModel", "seeds_standardized",
               "sklearn.mixture.GaussianMixture(n_components=3, covariance_type='full', max_iter=300, tol=1e-4)",
               lambda s: GaussianMixture(3, covariance_type="full", reg_covar=1e-6, max_iter=300, tol=1e-4,
                                         init_params="kmeans", random_state=s).fit(z).predict(z))
    randomized("BayesianGaussianMixtureModel", "seeds_standardized",
               "sklearn.mixture.BayesianGaussianMixture(n_components=3, covariance_type='full', max_iter=300, tol=1e-4)",
               lambda s: BayesianGaussianMixture(n_components=3, max_iter=300, tol=1e-4, random_state=s).fit(z).predict(z))

    # --- scikit-learn: density models ---
    bandwidth = estimate_bandwidth(z, quantile=0.3)
    deterministic("MeanShift", "seeds_standardized",
                  "sklearn.cluster.MeanShift(bandwidth=estimate_bandwidth(X, quantile=0.3), bin_seeding=True)",
                  skc.MeanShift(bandwidth=bandwidth, bin_seeding=True).fit(z).labels_,
                  note=f"bandwidth={bandwidth!r}")
    deterministic("DBSCAN", "seeds_standardized", "sklearn.cluster.DBSCAN(eps=0.8, min_samples=5)",
                  skc.DBSCAN(eps=0.8, min_samples=5).fit(z).labels_)
    deterministic("OPTICS", "seeds_standardized",
                  "sklearn.cluster.OPTICS(min_samples=10, xi=0.01, min_cluster_size=21)",
                  skc.OPTICS(min_samples=10, xi=0.01, min_cluster_size=21).fit(z).labels_)
    # HDBSCAN is deterministic but for equal mutual-reachability distances: scikit-learn sorts the MST edges with an
    # unstable sort, and an equal-weight merge taken in another order moves a point between a cluster and the noise
    # at that very lambda. The spread is over three tie orders of scikit-learn's own MST and tree code.
    from sklearn.cluster._hdbscan._linkage import make_single_linkage, mst_from_mutual_reachability
    from sklearn.cluster._hdbscan._reachability import mutual_reachability_graph
    from sklearn.cluster._hdbscan._tree import tree_to_labels
    from sklearn.metrics import pairwise_distances

    mst = mst_from_mutual_reachability(mutual_reachability_graph(pairwise_distances(z), min_samples=5))
    tie_orders = [np.argsort(mst["distance"]), np.argsort(mst["distance"], kind="stable"),
                  np.lexsort((-np.arange(len(mst)), mst["distance"]))]
    hdbscan_runs = [skc.HDBSCAN(min_cluster_size=5).fit(z).labels_]
    hdbscan_runs += [tree_to_labels(make_single_linkage(mst[order]), 5, "eom", False, 0.0, None)[0]
                     for order in tie_orders]
    progress("HDBSCAN")
    CASES["HDBSCAN"] = {"dataset": "seeds_standardized", "reference": "sklearn.cluster.HDBSCAN(min_cluster_size=5)",
                        "kind": "deterministic up to distance ties", "labels": compact(hdbscan_runs[0]),
                        "maxMismatchedRows": max(mismatched_rows(hdbscan_runs[0], r) for r in hdbscan_runs),
                        "spread": [mismatched_rows(hdbscan_runs[0], r) for r in hdbscan_runs],
                        "note": "spread over scikit-learn's fit and its tree code on the MST edges sorted with "
                                "quicksort, stably and stably with ties reversed"}

    # --- pyclustering ---
    from pyclustering.cluster.center_initializer import kmeans_plusplus_initializer
    from pyclustering.cluster.clique import clique
    from pyclustering.cluster.cure import cure
    from pyclustering.cluster.gmeans import gmeans
    from pyclustering.cluster.xmeans import xmeans

    data = z.tolist()
    deterministic("CURE", "seeds_standardized",
                  "pyclustering.cluster.cure.cure(data, 3, number_represent_points=5, compression=0.3)",
                  from_clusters(cure(data, 3, 5, 0.3, ccore=False).process().get_clusters(), n))

    randomized("XMeans", "seeds_standardized",
               "pyclustering.cluster.xmeans.xmeans(data, kmeans++ 2 centers, kmax=20, criterion=BIC)",
               lambda s: from_clusters(xmeans(data, kmeans_plusplus_initializer(data, 2, random_state=s)
                                              .initialize(), kmax=20, ccore=False, random_state=s)
                                       .process().get_clusters(), n))
    randomized("GMeans", "seeds_standardized",
               "pyclustering.cluster.gmeans.gmeans(data, k_init=1, k_max=20)  # Anderson-Darling at 1%",
               lambda s: from_clusters(gmeans(data, k_init=1, k_max=20, ccore=False, random_state=s)
                                       .process().get_clusters(), n))
    plane = z[:, [0, 5]].tolist()
    clique_model = clique(plane, 10, 3, ccore=False).process()
    deterministic("CLIQUE", "seeds_standardized_area_asymmetry",
                  "pyclustering.cluster.clique.clique(data, amount_intervals=10, density_threshold=3)",
                  from_clusters(clique_model.get_clusters(), len(plane)),
                  note="blocks holding 3 or fewer points are noise (-1)")

    # --- other libraries ---
    import kmedoids
    distances = np.sqrt(((z[:, None, :] - z[None, :, :]) ** 2).sum(-1))
    deterministic("KMedoids", "seeds_standardized", "kmedoids.pam(euclidean distances, 3, init='build')",
                  kmedoids.pam(distances, 3, init="build", max_iter=300).labels)

    # CLARANS (Ng and Han 2002) searches for a k-medoids configuration no sampled swap improves; with maxneighbor
    # well past k(n - k) that is a PAM swap minimum from a random start. pyclustering's clarans is not used: its swap
    # cost compares a medoid's point index with a cluster index and adds infinite distances, and it does not finish.
    randomized("CLARANS", "seeds_standardized",
               "kmedoids.pam(euclidean distances, 3, init='random')  # CLARANS minima are PAM swap minima",
               lambda s: kmedoids.pam(distances, 3, init="random", max_iter=300, random_state=s).labels)

    import skfuzzy
    randomized("FuzzyCMeans", "seeds_standardized",
               "skfuzzy.cmeans(X.T, c=3, m=2, error=1e-4, maxiter=300)  # label = argmax membership",
               lambda s: skfuzzy.cmeans(z.T, 3, 2.0, error=1e-4, maxiter=300, seed=s)[1].argmax(axis=0))

    from river import cluster as river_cluster

    def run_online(seed, passes=20, rate=0.05):
        model = river_cluster.KMeans(n_clusters=3, halflife=rate, seed=seed)
        centers, _ = kmeans_plusplus(z, 3, random_state=seed)
        for c in range(3):
            model.centers[c] = collections.defaultdict(float, {j: float(v) for j, v in enumerate(centers[c])})
        rows = [{j: float(v) for j, v in enumerate(row)} for row in z]
        for _ in range(passes):
            for row in rows:
                model.learn_one(row)
        return [model.predict_one(row) for row in rows]

    randomized("OnlineKMeans", "seeds_standardized",
               "river.cluster.KMeans(n_clusters=3, halflife=0.05)  # k-means++ start, 20 passes in row order",
               run_online, note="labels are the nearest final center of each row")

    from minisom import MiniSom

    def run_som(seed, steps=5000):
        som = MiniSom(3, 3, z.shape[1], sigma=1.5, learning_rate=0.5, neighborhood_function="gaussian",
                      decay_function="linear_decay_to_zero", sigma_decay_function="linear_decay_to_one",
                      random_seed=seed)
        som.train_random(z, steps)
        codebook = som.get_weights().reshape(9, -1)
        neuron_labels = skc.KMeans(3, n_init=1, random_state=seed).fit(codebook).labels_
        winners = [np.ravel_multi_index(som.winner(row), (3, 3)) for row in z]
        return neuron_labels[winners]

    randomized("SelfOrganizingMap", "seeds_standardized",
               "minisom.MiniSom(3, 3, sigma=1.5, learning_rate=0.5, linear decays).train_random(X, 5000)"
               " + sklearn.cluster.KMeans(3) on the codebook", run_som)

    sys.modules.setdefault("metric_learn", types.SimpleNamespace(MMC=None, RCA=None))
    from active_semi_clustering.semi_supervised.labeled_data.seededkmeans import SeededKMeans
    from active_semi_clustering.semi_supervised.pairwise_constraints.copkmeans import COPKMeans

    seeded_rows = [i for c in range(3) for i in np.flatnonzero(variety == c)[:10]]
    partial = np.full(n, -1)
    partial[seeded_rows] = variety[seeded_rows]
    np.random.seed(0)
    deterministic("SeededKMeans", "seeds_standardized",
                  "active_semi_clustering SeededKMeans(n_clusters=3) with the first 10 rows of each variety seeded",
                  SeededKMeans(3, max_iter=300).fit(z, partial).labels_)

    rng = np.random.default_rng(2809)
    must, cannot = [], []
    while len(must) < 15 or len(cannot) < 15:
        a, b = (int(v) for v in rng.choice(n, 2, replace=False))
        if variety[a] == variety[b] and len(must) < 15:
            must.append([a, b])
        elif variety[a] != variety[b] and len(cannot) < 15:
            cannot.append([a, b])

    class FixedCOPKMeans(COPKMeans):
        # The package tests labels[j] > 0 for must-links, so a must-link partner in cluster 0 is ignored;
        # Wagstaff et al. (2001) apply every constraint whose partner is already assigned.
        def _violates_constraints(self, i, cluster_index, labels, ml_graph, cl_graph):
            if any(labels[j] >= 0 and cluster_index != labels[j] for j in ml_graph[i]):
                return True
            return any(cluster_index == labels[j] for j in cl_graph[i])

    def run_cop(seed):
        np.random.seed(seed)
        return FixedCOPKMeans(3, max_iter=300).fit(z, ml=[tuple(p) for p in must],
                                                    cl=[tuple(p) for p in cannot]).labels_

    randomized("COPKMeans", "seeds_standardized",
               "active_semi_clustering COPKMeans(n_clusters=3) with 15 must-link and 15 cannot-link pairs",
               run_cop, note="must-link check fixed to labels[j] >= 0 (the package tests > 0)")
    CASES["COPKMeans"]["mustLink"] = must
    CASES["COPKMeans"]["cannotLink"] = cannot
    CASES["SeededKMeans"]["seeds"] = [[int(i), int(variety[i])] for i in seeded_rows]

    # --- evidence accumulation (Fred and Jain 2005) from scikit-learn and SciPy parts ---
    def run_consensus(seed, members=50):
        rand = np.random.default_rng(seed)
        together = np.zeros((n, n))
        for _ in range(members):
            k = int(rand.integers(2, max(3, int(np.sqrt(n)))))
            labels = skc.KMeans(k, n_init=1, max_iter=100, random_state=int(rand.integers(1 << 30))).fit(z).labels_
            together += labels[:, None] == labels[None, :]
        distance = 1 - together / members
        np.fill_diagonal(distance, 0)
        return fcluster(linkage(squareform(distance, checks=False), "average"), 3, "maxclust")

    randomized("ConsensusClustering", "seeds_standardized",
               "co-association of 50 sklearn KMeans(k in [2, sqrt(n)), n_init=1) runs"
               " + scipy.cluster.hierarchy.linkage(1 - C, 'average') cut at 3", run_consensus)

    # The other Method / FinalAlgorithm values of ConsensusClustering, each against its own reference
    def co_association(rand, members=50):
        together = np.zeros((n, n))
        for _ in range(members):
            k = int(rand.integers(2, max(3, int(np.sqrt(n)))))
            labels = skc.KMeans(k, n_init=1, max_iter=100, random_state=int(rand.integers(1 << 30))).fit(z).labels_
            together += labels[:, None] == labels[None, :]
        return together / members

    def run_evidence_accumulation(seed):
        distance = 1 - co_association(np.random.default_rng(seed))
        np.fill_diagonal(distance, 0)
        return cut_tree(linkage(squareform(distance, checks=False), "single"), n_clusters=3).ravel()

    randomized("ConsensusClustering.evidence_accumulation", "seeds_standardized",
               "Fred and Jain EAC: co-association of 50 sklearn KMeans(k in [2, sqrt(n)), n_init=1) runs"
               " + scipy.cluster.hierarchy.linkage(1 - C, 'single') cut at 3", run_evidence_accumulation)

    def run_spectral_consensus(seed):
        rand = np.random.default_rng(seed)
        together = co_association(rand)
        return skc.SpectralClustering(3, affinity="precomputed",
                                      random_state=int(rand.integers(1 << 30))).fit(together).labels_

    randomized("ConsensusClustering.spectral", "seeds_standardized",
               "co-association of 50 sklearn KMeans(k in [2, sqrt(n)), n_init=1) runs"
               " + sklearn.cluster.SpectralClustering(3, affinity='precomputed') on C", run_spectral_consensus)

    def run_voting(seed, members=50, k=3):
        rand = np.random.default_rng(seed)
        votes = np.zeros((n, k))
        for b in range(members):
            labels = skc.KMeans(k, n_init=1, max_iter=100, random_state=int(rand.integers(1 << 30))).fit(z).labels_
            if b > 0:
                overlap = np.array([[votes[labels == a, c].sum() for c in range(k)] for a in range(k)])
                rows, cols = linear_sum_assignment(-overlap)
                labels = cols[np.argsort(rows)][labels]
            votes[np.arange(n), labels] += 1
        return votes.argmax(axis=1)

    randomized("ConsensusClustering.voting", "seeds_standardized",
               "voting: 50 sklearn KMeans(3, n_init=1) runs, each relabelled by Hungarian matching to the running"
               " vote counts (Dudoit and Fridlyand 2003), label = majority vote", run_voting)

    for key, case in CASES.items():
        noise = sum(1 for v in case["labels"] if v < 0)
        k = len({v for v in case["labels"] if v >= 0})
        print(f"{key:36s} k={k:3d} noise={noise:3d} {case.get('spread') or (case['p5'], case['p95'])}")

    os.makedirs(os.path.dirname(OUTPUT), exist_ok=True)
    lines = ["{", f' "generator": "scripts/reference-fixtures/clustering.py",',
             f' "versions": {json.dumps(versions)},', ' "datasets": {']
    for d, (name, values) in enumerate(datasets.items()):
        rows = ",\n".join("   " + json.dumps([float(v) for v in row]) for row in values)
        lines.append(f'  {json.dumps(name)}: [\n{rows}\n  ]' + ("," if d < len(datasets) - 1 else ""))
    lines.append(" },")
    lines.append(' "cases": {')
    for c, (key, case) in enumerate(CASES.items()):
        lines.append(f"  {json.dumps(key)}: {json.dumps(case)}" + ("," if c < len(CASES) - 1 else ""))
    lines += [" }", "}"]
    with open(OUTPUT, "w", encoding="utf-8", newline="\n") as handle:
        handle.write("\n".join(lines) + "\n")

if __name__ == "__main__":
    main()
