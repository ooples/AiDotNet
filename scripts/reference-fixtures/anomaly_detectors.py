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
    COFDetector          PyOD COF (greedyPath false); the paper's chain written out below (true)
    SOSDetector          PyOD SOS, on distances (squaredDistances false) and on squared distances (true, the paper)
    ABODDetector, FastABODDetector   PyOD ABOD; the paper's weighted variance with numpy
    LOCIDetector (default), INFLODetector, LoOPDetector   the papers' definitions with numpy; no library scores them this way
    PCADetector          the paper's sum of squared projections with numpy; PyOD PCA (projectionDistance false)
    KernelPCADetector    PyOD KPCA with as many components as explain 95% of the variance, and with all of them
    RobustPCADetector    the optimum of Principal Component Pursuit, checked against its optimality conditions
    BayesianDetector     scipy's multivariate_t with the posterior of Murphy (2007), and its F quantile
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

import hdbscan  # noqa: E402
import hdbscan.prediction  # noqa: E402
import numpy as np  # noqa: E402
from pyod.models.abod import ABOD  # noqa: E402
from pyod.models.cof import COF  # noqa: E402
from pyod.models.copod import COPOD  # noqa: E402
from pyod.models.ecod import ECOD  # noqa: E402
from pyod.models.cblof import CBLOF  # noqa: E402
from pyod.models.gmm import GMM  # noqa: E402
from pyod.models.hbos import HBOS  # noqa: E402
from pyod.models.knn import KNN  # noqa: E402
from pyod.models.kpca import KPCA  # noqa: E402
from pyod.models.loci import LOCI  # noqa: E402
from pyod.models.mad import MAD  # noqa: E402
from pyod.models.pca import PCA  # noqa: E402
from pyod.models.sos import SOS  # noqa: E402
from scipy.sparse.csgraph import connected_components, minimum_spanning_tree  # noqa: E402
from scipy.spatial.distance import cdist  # noqa: E402
from scipy.special import erf  # noqa: E402
from scipy.stats import chi2, f as fisher, multivariate_t, t as student  # noqa: E402
from sklearn.cluster import DBSCAN, KMeans  # noqa: E402
from sklearn.covariance import EllipticEnvelope  # noqa: E402
from sklearn.ensemble import IsolationForest  # noqa: E402
from sklearn.metrics.pairwise import pairwise_kernels  # noqa: E402
from sklearn.neighbors import LocalOutlierFactor  # noqa: E402

PINNED = {"numpy": "2.5.5", "scipy": "1.18.1", "scikit-learn": "1.10.0", "pyod": "3.6.10",
          "hdbscan": "0.8.44"}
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
    # Cluster sizes on which He et al.'s and PyOD's split into large and small clusters differ
    corners = np.array([[0, 0], [30, 0], [0, 30], [30, 30], [60, 15]])
    groups = np.round(np.r_[[c + rng.normal(size=2) for c, n in zip(corners, (70, 12, 10, 6, 2)) for _ in range(n)]], 6)
    groups_query = np.round(np.r_[corners + 1.5, rng.uniform(-5, 60, size=(10, 2))], 6)
    # More features than rows on 6 directions, in whole numbers so that the rank is exact. With as many directions as rows
    # minus one ("wide"), the paper's PCA score is (n - 1)^2 / n for every training row, and labels would be left to rounding.
    whole = np.random.default_rng(20261224)
    mixing = whole.integers(-3, 4, size=(6, 40))
    lowrank = (whole.integers(-4, 5, size=(30, 6)) @ mixing).astype(float)
    lowrank_query = (whole.integers(-6, 7, size=(6, 6)) @ mixing).astype(float)
    return {"lowrank": (lowrank, lowrank_query), "groups": (groups, groups_query), "blobs": (blobs, blobs_query), "counts": (counts, counts_query), "plain": (plain, query), "constant": (constant, constant_query),
            "duplicates": (duplicates, duplicates_query), "wide": (wide, wide_query),
            "missing": (missing, missing_query)}


def numbers(values):
    return [None if np.isnan(v) else float(v) for v in np.asarray(values, dtype=float).ravel()]


def labels(outlier):
    return [-1 if o else 1 for o in outlier]


def distances(a, x, metric):
    if metric == "mahalanobis":
        return cdist(a, x, metric, VI=np.linalg.inv(np.cov(x.T)))
    return cdist(a, x, metric)


def nearest(d, k, skip=None):
    order = np.argsort(d, kind="stable")
    return order[order != skip][:k] if skip is not None else order[:k]


def first_equal(q, x):
    same = np.flatnonzero((x == q).all(1))
    return int(same[0]) if len(same) else None


def cof(x, q, k, metric, greedy):
    """Tang et al. (2002): the chain starts at the point and each step adds the neighbour closest to it."""
    dx, dq = distances(x, x, metric), distances(q, x, metric)

    def chain(d, near):
        reached, left, total = [d[j] for j in near], list(range(k)), 0.0
        for step in range(k):
            pick = min(left, key=lambda j: reached[j]) if greedy else step
            left.remove(pick)
            total += 2 * (k - step) / (k * (k + 1)) * reached[pick]
            for j in left:
                reached[j] = min(reached[j], dx[near[j], near[pick]])
        return total

    near = [nearest(dx[i], k, i) for i in range(len(x))]
    chains = np.array([chain(dx[i], near[i]) for i in range(len(x))])

    def factor(c, n):
        mean = chains[n].mean()
        return c / mean if mean > 0 else (np.inf if c > 0 else 1.0)
    query = [nearest(row, k) for row in dq]
    return (np.array([factor(chains[i], near[i]) for i in range(len(x))]),
            np.array([factor(chain(row, n), n) for row, n in zip(dq, query)]))


def sos(x, q, perplexity, metric, squared, eps):
    """PyOD's scores of the training rows; a new row joins them on its own and every bandwidth stays."""
    power = 2 if squared else 1
    m = SOS(contamination=CONTAMINATION, perplexity=perplexity, metric="none", eps=eps)
    d = distances(x, x, metric) ** power
    train = m.fit(d).decision_scores_
    affinity = m._d2a(d)
    n = len(x)
    off = ~np.eye(n, dtype=bool)
    # a = exp(-beta d), so beta is the slope of log a between the nearest row and the farthest one still above 0
    beta = np.empty(n)
    for i in range(n):
        use = off[i] & (affinity[i] > 1e-300)
        far, near = np.argmax(np.where(use, d[i], -1)), np.argmin(np.where(use, d[i], np.inf))
        beta[i] = np.log(affinity[i, near] / affinity[i, far]) / (d[i, far] - d[i, near])
    a = np.exp(-beta[:, None] * distances(q, x, metric).T ** power)
    return train, np.prod(1 - a / (affinity.sum(1)[:, None] + a), 0)


def loci(x, q, alpha, n_min):
    """Papadimitriou et al. (2003): the largest MDEF / sigma_MDEF over all critical radii of the point."""
    def scores(points, indices):
        d = cdist(points, points)
        # A sample changes at d(p, i). Its neighbours' counts change at every d(i, j) / alpha,
        # even when neither endpoint is p. Evaluate the union for all centres on these small fixtures.
        pairs = np.unique(d[d > 0])
        radii = np.union1d(pairs, pairs / alpha)
        if not len(radii):
            return np.zeros(len(indices))
        counts = np.stack([np.searchsorted(np.sort(row), alpha * radii, side="right") for row in d])
        counts_squared = counts * counts
        result = []
        for p in indices:
            within = d[p, :, None] <= radii
            size = within.sum(axis=0)
            total = np.sum(counts, axis=0, where=within)
            squares = np.sum(counts_squared, axis=0, where=within)
            variance = size * squares - total * total
            use = (size >= min(n_min, len(x))) & (variance > 0)
            ratios = (total[use] - size[use] * counts[p, use]) / np.sqrt(variance[use])
            result.append(ratios.max(initial=0.0))  # at the largest radius, every count is equal
        return np.array(result)

    train = scores(x, range(len(x)))
    same = [first_equal(row, x) for row in q]  # a row equal to a training row is that row
    return train, np.array([scores(np.r_[x, row[None]], [len(x)])[0] if i is None else train[i] for row, i in zip(q, same)])


def loci_pyod(x, q, alpha, k):
    """PyOD's scores of the training rows. A new row joins them on its own, by PyOD's loop over its radii alone, since
    PyOD would score every row again for it. PyOD divides 0 by 0 where all counts are equal; 0 here."""
    def score(points, p):
        d = cdist(points, points)
        own, found = d[p][d[p] > 0], 0.0
        for r in np.sort(np.concatenate((own, own / alpha))):
            c = (d[d[p] <= r] < r * alpha).sum(1)
            if c.mean() >= 20:
                found = (c.mean() - (d[p] < r * alpha).sum()) / c.std() if c.std() > 0 else 0.0
                if found > k:
                    break
        return found
    with np.errstate(divide="ignore", invalid="ignore"):
        train = np.nan_to_num(LOCI(alpha=alpha, k=k).fit(x).decision_scores_, nan=0.0)
    assert np.allclose(train, [score(x, i) for i in range(len(x))], rtol=1e-10, atol=1e-12), "PyOD's loop differs"
    same = [first_equal(row, x) for row in q]
    return train, np.array([score(np.r_[x, row[None]], len(x)) if i is None else train[i] for row, i in zip(q, same)])


def abof(p, rows, weighted):
    pa = rows[(rows != p).any(1)] - p
    if len(pa) < 2:
        return -np.inf
    a, b = np.triu_indices(len(pa), 1)
    norm = np.sqrt((pa ** 2).sum(1))
    value = (pa[a] * pa[b]).sum(1) / (norm[a] * norm[b]) ** 2
    weight = 1 / (norm[a] * norm[b]) if weighted else np.ones(len(a))
    return -np.average((value - np.average(value, weights=weight)) ** 2, weights=weight)


def inflo(x, q, k, metric):
    dx = distances(x, x, metric)
    kd = np.array([np.sort(np.delete(dx[i], i))[k - 1] for i in range(len(x))])
    density = 1 / np.maximum(kd, 1e-10)

    def score(row, d):
        keep = np.arange(len(x)) != first_equal(row, x)
        own = np.sort(d[keep])[k - 1]
        return density[keep & ((d <= own) | (d <= kd))].mean() * max(own, 1e-10)
    # The metric is symmetric; scipy's rounding is not always, so a row is compared with the fitted matrix
    return (np.array([score(x[i], dx[:, i]) for i in range(len(x))]),
            np.array([score(row, d) for row, d in zip(q, distances(q, x, metric))]))


def loop(x, q, k, lam, metric):
    dx = distances(x, x, metric)
    near = [nearest(dx[i], k, i) for i in range(len(x))]
    pd = np.array([np.sqrt(np.mean(dx[i][near[i]] ** 2)) for i in range(len(x))])

    def plof(own, n):
        expected = pd[n].mean()
        return own / expected - 1 if expected > 0 else (np.inf if own > 0 else 0.0)
    fitted = np.array([plof(pd[i], near[i]) for i in range(len(x))])
    scale = lam * np.sqrt(np.mean(fitted[np.isfinite(fitted)] ** 2))

    def score(row, d):
        n = nearest(d, k, first_equal(row, x))
        return max(0.0, erf(plof(np.sqrt(np.mean(d[n] ** 2)), n) / (np.sqrt(2) * scale)))
    return (np.array([score(x[i], dx[i]) for i in range(len(x))]),
            np.array([score(row, d) for row, d in zip(q, distances(q, x, metric))]))


def large_clusters(sizes, alpha, beta):
    """He et al. (2003): the first boundary with the share alpha or the ratio beta ends the large clusters."""
    order = np.argsort(-sizes, kind="stable")
    for b in range(1, len(sizes)):
        if sizes[order[:b]].sum() >= alpha * sizes.sum() or sizes[order[b - 1]] >= beta * sizes[order[b]]:
            return order[:b]
    return order


def glosh(x, q, k, samples, metric, alpha):
    """GLOSH with all merges at one distance taken at once (Campello et al. 2013), so ties need no order."""
    n = len(x)
    raw = cdist(x, x, metric)
    core = np.sort(raw, 1)[:, samples]
    reach = np.maximum(raw / alpha, np.maximum(core[:, None], core[None]))
    np.fill_diagonal(reach, 0)
    tree = minimum_spanning_tree(np.where(reach == 0, 1e-300, reach)).toarray()
    exits, cluster_of, parents, deaths = np.zeros(n), np.zeros(n, int), [None], [np.inf]
    todo = [(np.arange(n), 0)]
    while todo:
        members, cluster = todo.pop()
        inner = tree[np.ix_(members, members)]
        distance = inner.max()
        count, part = connected_components(np.where(inner < distance, inner, 0), directed=False)
        groups = [members[part == p] for p in range(count)]
        big = [g for g in groups if len(g) >= k]
        deaths[cluster] = min(deaths[cluster], distance)
        for g in groups:
            if len(g) < k:
                exits[g], cluster_of[g] = distance, cluster
            elif len(big) == 1:
                todo.append((g, cluster))
            else:
                parents.append(cluster)
                deaths.append(np.inf)
                todo.append((g, len(parents) - 1))
    for c in range(len(parents) - 1, 0, -1):
        deaths[parents[c]] = min(deaths[parents[c]], deaths[c])
    deaths = np.array(deaths)[cluster_of]
    rows = cdist(q, x, metric)
    joined = np.maximum(rows / alpha, np.maximum(core, np.sort(rows, 1)[:, [samples]]))
    near = np.array([np.lexsort((r, j))[0] for r, j in zip(rows, joined)])
    lowest = joined[np.arange(len(q)), near]
    new = np.ones(len(q)) if len(parents) == 1 else np.clip(1 - deaths[near] / lowest, 0, 1)
    return 1 - deaths / exits, new


def cluster_cases(data):
    cases = []

    def add(detector, name, train, query, k, option="", metric="Euclidean", threshold=None):
        cut = float(np.percentile(train, 100 * (1 - CONTAMINATION)) if threshold is None else threshold)
        cases.append({"detector": detector, "data": name, "k": k, "option": option, "metric": metric, "threshold": cut,
                      "trainFlagged": int((train > cut).sum()), "trainScores": numbers(train),
                      "queryScores": numbers(query), "queryLabels": labels(query > cut)})

    for name, k in (("groups", 5), ("blobs", 3), ("plain", 2), ("constant", 2), ("duplicates", 3), ("wide", 2)):
        x, q = data[name]
        # Many starts that run to the end: the best of them is the same clustering for every seed
        runs = [KMeans(k, n_init=100, tol=0, random_state=s).fit(x) for s in range(3)]
        assert all(abs(r.inertia_ - runs[0].inertia_) <= 1e-9 * r.inertia_ for r in runs), name
        means, sizes = runs[0], np.bincount(runs[0].labels_)
        kept = means.cluster_centers_[sizes >= 2]
        add("KMeansDetector", name, cdist(x, kept).min(1), cdist(q, kept).min(1), k)

        large = large_clusters(sizes, 0.9, 5)
        dx, dq = means.transform(x), means.transform(q)
        average = np.array([dx[means.labels_ == c, c].mean() for c in range(k)])
        average[average < 1e-12 * np.abs(x).max()] = 1  # all rows on their center: AiDotNet reports the plain distance

        def measured(d):
            own = d.argmin(1)
            return own, np.array([c if c in large else large[r[large].argmin()] for c, r in zip(own, d)])

        for weighted in (True, False):
            scores = [d[np.arange(len(d)), to] * (sizes[own] if weighted else 1) for d in (dx, dq) for own, to in [measured(d)]]
            add("CBLOFDetector", name, *scores, k, "paper" if weighted else "unweighted")
            if name == "blobs":  # three equal clusters: PyOD finds no boundary and gives up
                continue
            library = CBLOF(k, contamination=CONTAMINATION, use_weights=weighted,
                            clustering_estimator=KMeans(k, n_init=100, tol=0, random_state=0)).fit(x)
            add("CBLOFDetector", name, library.decision_scores_, library.decision_function(q), k,
                "pyod-weighted" if weighted else "pyod")
        add("LDCOFDetector", name, *[d[np.arange(len(d)), to] / average[to] for d in (dx, dq) for _, to in [measured(d)]], k)

    # k holds minPts, option epsilon; the labels are scikit-learn's
    for name, points, eps in (("plain", 5, 0.5), ("plain", 6, 1.25), ("groups", 5, 0.5), ("groups", 4, 2.0),
                              ("duplicates", 5, 0.5), ("constant", 5, 1.0), ("wide", 3, 8.0), ("wide", 5, 1.0),
                              ("plain", 1, 0.5)):
        x, q = data[name]
        fitted = DBSCAN(eps=eps, min_samples=points).fit(x)
        core = fitted.core_sample_indices_
        if len(core):
            train, query = cdist(x, x[core]).min(1) / eps, cdist(q, x[core]).min(1) / eps
        else:
            train, query = (np.maximum(np.sort(cdist(a, x), 1)[:, points - 1] / eps, 1 + 2.0 ** -52) for a in (x, q))
        assert np.array_equal(train > 1, fitted.labels_ == -1), (name, eps)
        add("DBSCANDetector", name, train, query, points, str(eps), threshold=1.0)

    # k holds min_cluster_size, option min_samples and alpha; ties make the tree ambiguous on duplicates
    for name, metric, k, samples, alpha in (("plain", "euclidean", 5, None, 1.0), ("plain", "euclidean", 8, 3, 1.0),
                                            ("plain", "cityblock", 5, 4, 1.0), ("groups", "euclidean", 5, None, 1.0),
                                            ("blobs", "euclidean", 10, None, 1.0), ("plain", "euclidean", 5, 4, 1.5)):
        x, q = data[name]
        train, query = glosh(x, q, k, samples or k, metric, alpha)
        # hdbscan breaks ties in the order of a sort, so its scores can depend on the order of the rows. Wherever they
        # do not, they are the scores above
        orders = [np.arange(len(x))] + [np.random.default_rng(s).permutation(len(x)) for s in range(20)]
        runs = []
        for order in orders:
            fitted = hdbscan.HDBSCAN(k, min_samples=samples, alpha=alpha, metric=metric, algorithm="prims_kdtree",
                                     prediction_data=True).fit(x[order])
            runs.append((fitted.outlier_scores_[np.argsort(order)],
                         np.clip(hdbscan.prediction.approximate_predict_scores(fitted, q), 0, 1)))
        for ours, theirs in ((train, np.array([r[0] for r in runs])), (query, np.array([r[1] for r in runs]))):
            steady = np.ptp(theirs, axis=0) < 1e-9
            if ours is query and alpha != 1:  # hdbscan leaves alpha out of the distances of new rows
                continue
            print(name, metric, k, samples, alpha, "steady", steady.sum(), "of", len(ours), file=sys.stderr)
            assert np.allclose(ours[steady], theirs[0][steady], rtol=0, atol=1e-9), (name, k, samples, alpha)
        add("HDBSCANDetector", name, train, query, k, f"{samples or 0}/{alpha}",
            "Manhattan" if metric == "cityblock" else "Euclidean")
    return cases


def neighbour_cases(data):
    cases = []

    def add(detector, name, train, query, k=0, option="", metric="Euclidean", threshold=None):
        largest = np.finfo(float).max
        train, query = np.clip(train, -largest, largest), np.clip(query, -largest, largest)
        cut = float(np.percentile(train, 100 * (1 - CONTAMINATION)) if threshold is None else threshold)
        cases.append({"detector": detector, "data": name, "k": k, "option": option, "metric": metric, "threshold": cut,
                      "trainFlagged": int((train > cut).sum()), "trainScores": numbers(train),
                      "queryScores": numbers(query), "queryLabels": labels(query > cut)})

    metrics = [("plain", m) for m in ("euclidean", "cityblock", "cosine", "mahalanobis")] + [("wide", "euclidean")]
    names = {"cityblock": "Manhattan", "euclidean": "Euclidean", "cosine": "Cosine", "mahalanobis": "Mahalanobis"}
    for name, metric in metrics + [("duplicates", "euclidean"), ("constant", "euclidean")]:
        x, q = data[name]
        label = names[metric]
        for k in (5, 20):
            for greedy in (True, False):
                train, query = cof(x, q, k, metric, greedy)
                if not greedy and metric == "euclidean" and name != "duplicates":
                    library = COF(n_neighbors=k, contamination=CONTAMINATION).fit(x)
                    assert np.allclose(train, library.decision_scores_, rtol=1e-10, atol=0), (name, k)
                    train = library.decision_scores_
                add("COFDetector", name, train, query, k, "greedy" if greedy else "ordered", label)
            add("INFLODetector", name, *inflo(x, q, k, metric), k, "", label)
            add("LoOPDetector", name, *loop(x, q, k, 3 if k == 5 else 1.5, metric), k, "3" if k == 5 else "1.5", label)
        if name != "duplicates":  # its 40 equal rows leave the search without a slope
            for squared in (True, False):
                add("SOSDetector", name, *sos(x, q, 4.5, metric, squared, 1e-5), 0, "squared" if squared else "plain", label)
                add("SOSDetector", name, *sos(x, q, 12, metric, squared, 1e-9), 12, "squared" if squared else "plain", label)

    for name in ("plain", "constant", "duplicates", "wide"):
        x, q = data[name]
        for weighted in (False, True):
            option = "weighted" if weighted else ""
            train = np.array([abof(p, x, weighted) for p in x])
            query = np.array([abof(p, x, weighted) for p in q])
            if not weighted and name != "duplicates":
                library = ABOD(method="default", contamination=CONTAMINATION).fit(x)
                assert np.allclose(train, library.decision_scores_, rtol=1e-8, atol=0), name
                assert np.allclose(query, library.decision_function(q), rtol=1e-8, atol=0), name
            add("ABODDetector", name, train, query, 0, option)
            for k in (5, 12):
                dx, dq = cdist(x, x), cdist(q, x)
                train = np.array([abof(x[i], x[nearest(dx[i], k, i)], weighted) for i in range(len(x))])
                query = np.array([abof(q[i], x[nearest(dq[i], k)], weighted) for i in range(len(q))])
                if not weighted and name != "duplicates":
                    library = ABOD(n_neighbors=k, contamination=CONTAMINATION).fit(x)
                    assert np.allclose(train, library.decision_scores_, rtol=1e-8, atol=0), (name, k)
                    assert np.allclose(query, library.decision_function(q), rtol=1e-8, atol=0), (name, k)
                add("FastABODDetector", name, train, query, k, option)
        train, query = loci(x, q, 0.5, 20)
        add("LOCIDetector", name, train, query, 20, "default", threshold=3.0)
        add("LOCIDetector", name, train, query, 20, "share")
        add("LOCIDetector", name, *loci(x, q, 0.25, 10), 10, "quarter", threshold=2.0)
        if name in ("plain", "duplicates"):  # PyOD takes minutes on more rows
            add("LOCIDetector", name, *loci_pyod(x, q, 0.5, 3), 20, "pyod")
            add("LOCIDetector", name, *loci_pyod(x, q, 0.25, 1.5), 20, "pyod-quarter")
    return cases


def pca(x, q, selected, weighted, standardize):
    """Shyu et al. (2003): the squared projections on the principal axes, each over the variance along its axis."""
    mean, scale = x.mean(0), x.std(0) if standardize else np.ones(x.shape[1])
    scale = np.where(np.ptp(x, 0) == 0, 1, scale)
    z = (x - mean) / scale
    values, vectors = np.linalg.eigh(np.cov(z.T))
    usable = values > 1e-12 * values.max()
    values, vectors = values[usable][:selected], vectors[:, usable][:, :selected]  # smallest first
    return tuple((((a - mean) / scale @ vectors) ** 2 / (values if weighted else 1)).sum(1) for a in (x, q))


def pursuit(x, lam):
    """min ||L||_* + lam ||S||_1 with L + S = x; returns the axes and singular values of L, and S."""
    mu = x.size / (4 * np.abs(x).sum())
    sparse, dual = np.zeros_like(x), np.zeros_like(x)
    for _ in range(200000):
        u, s, v = np.linalg.svd(x - sparse + dual, full_matrices=False)
        s = np.maximum(s - 1 / mu, 0)
        low = u * s @ v
        rest = x - low + dual
        previous, sparse = sparse, np.sign(rest) * np.maximum(np.abs(rest) - lam / mu, 0)
        dual = dual + x - low - sparse
        if max(np.linalg.norm(x - low - sparse), np.linalg.norm(sparse - previous)) <= 1e-14 * np.linalg.norm(x):
            break
    # The multiplier is a subgradient of both terms exactly at the optimum
    y, keep = dual * mu, s > 0
    assert np.abs(y).max() <= lam * (1 + 1e-9) and np.linalg.norm(y, 2) <= 1 + 1e-9
    assert np.allclose(y[sparse != 0], lam * np.sign(sparse[sparse != 0]), atol=1e-9)
    assert np.allclose(u[:, keep].T @ y @ v[keep].T, np.eye(keep.sum()), atol=1e-7)
    return v[keep], s[keep], sparse


def split(row, axes, singular, lam):
    """The sparse part of one row: min sum a^2 / (2 singular) + lam ||row - a axes||_1.

    Solved through its dual, min y'Qy / 2 - y'row over |y| <= lam with Q = axes' diag(singular) axes: the sparse part is
    row - Qy. An active set method: solve for the entries inside the limit, stop at the first that reaches it, and
    release an entry at the limit whose sparse part has the wrong sign.
    """
    q = axes.T * singular @ axes
    small = 1e-11 * np.abs(row).max()
    y, free = np.zeros_like(row), np.diag(q) > 0
    for _ in range(100 * len(row)):
        inside = np.flatnonzero(free)
        change = np.zeros_like(row)
        rest = (row - q @ y)[inside]
        change[inside] = np.linalg.lstsq(q[np.ix_(inside, inside)], rest, rcond=1e-13)[0]
        rest = rest - q[np.ix_(inside, inside)] @ change[inside]
        longest = 1
        if np.abs(rest).max(initial=0) > small:  # no y inside the limits solves it: follow the flat direction to a limit
            change[inside], longest = rest, np.inf
        room = np.full(len(row), np.inf)
        moving = change != 0
        room[moving] = (lam * np.sign(change[moving]) - y[moving]) / change[moving]
        first = int(np.argmin(room))
        y = y + min(longest, room[first]) * change
        if room[first] < longest:
            y[first], free[first] = lam * np.sign(change[first]), False
            continue
        sparse = row - q @ y
        wrong = np.where(free, 0, sparse * np.sign(y))
        if wrong.min() >= -small:
            assert np.abs(sparse[free]).max(initial=0) <= small and np.abs(y).max() <= lam * (1 + 1e-12)
            return np.where(free, 0, sparse)
        free[int(np.argmin(wrong))] = True
    raise AssertionError("not solved")


def bayes(x, q, alpha, strength=0.01, degrees=None, mean=None, covariance=None):
    """Murphy (2007), section 9: minus the log posterior predictive density, and its value at the F cut-off."""
    n, d = x.shape
    degrees = d + 2 if degrees is None else degrees
    mean = x.mean(0) if mean is None else mean
    covariance = np.diag(x.var(0, ddof=1)) if covariance is None else covariance
    centred, off = x - x.mean(0), x.mean(0) - mean
    posterior = strength + n
    scatter = covariance * (degrees - d - 1) + centred.T @ centred + strength * n / posterior * np.outer(off, off)
    location = (strength * mean + n * x.mean(0)) / posterior
    df = degrees + n - d + 1
    shape = scatter * (posterior + 1) / (posterior * df)
    student_t = multivariate_t(location, shape, df=df)
    # A row at the critical squared distance along one principal axis
    values, vectors = np.linalg.eigh(shape)
    edge = location + vectors[:, -1] * np.sqrt(values[-1] * d * fisher.isf(alpha, d, df))
    return -student_t.logpdf(x), -student_t.logpdf(q), float(-student_t.logpdf(edge))


def decomposition_cases(data):
    cases = []

    def add(detector, name, train, query, k=0, option="", threshold=None):
        cut = float(np.percentile(train, 100 * (1 - CONTAMINATION)) if threshold is None else threshold)
        cases.append({"detector": detector, "data": name, "k": k, "option": option, "metric": "Euclidean",
                      "threshold": cut, "trainFlagged": int((train > cut).sum()), "trainScores": numbers(train),
                      "queryScores": numbers(query), "queryLabels": labels(query > cut)})

    for name in ("plain", "constant", "duplicates", "wide"):
        x, q = data[name]
        every = "lowrank" if name == "wide" else name  # all the directions of "wide" give every row the same score
        add("PCADetector", every, *pca(*data[every], None, True, True), 0, "paper")
        add("PCADetector", name, *pca(x, q, 2, True, True), 2, "paper")
        add("PCADetector", every, *pca(*data[every], None, True, False), 0, "paper-raw")
        for option, arguments in (("pyod", {}), ("pyod-raw", {"standardization": False})):
            if (name, option) == ("duplicates", "pyod"):
                continue  # the axes of two standardized columns are (1, 1) and (1, -1): PyOD's sign is a matter of rounding
            for k in (0, 2):
                m = PCA(n_selected_components=k or None, **arguments).fit(x)
                add("PCADetector", name, m.decision_scores_, m.decision_function(q), k, option)
    x, q = data["plain"]
    add("PCADetector", "plain", *pca(x, q, None, False, True), 0, "paper-unweighted")
    m = PCA(weighted=False).fit(x)
    add("PCADetector", "plain", m.decision_scores_, m.decision_function(q), 0, "pyod-unweighted")

    for name, kernel, option in (("plain", "rbf", "RBF"), ("constant", "rbf", "RBF"), ("duplicates", "rbf", "RBF"),
                                 ("wide", "rbf", "RBF"), ("blobs", "rbf", "RBF"), ("plain", "poly", "Polynomial"),
                                 ("wide", "linear", "Linear")):
        x, q = data[name]
        n = len(x)
        gram = pairwise_kernels(x, metric=kernel, **({} if kernel == "linear" else {"gamma": 1 / x.shape[1]}))
        centre = np.eye(n) - 1 / n
        values = np.linalg.eigvalsh(centre @ gram @ centre)[::-1]
        share = int(np.searchsorted(np.cumsum(values), 0.95 * values.sum()) + 1)
        for k in (0, 3):
            m = KPCA(n_components=k or share, kernel=kernel, eigen_solver="dense").fit(x)
            add("KernelPCADetector", name, m.decision_scores_, m.decision_function(q), k, option)
    x, q = data["plain"]
    m = KPCA(n_components=2, kernel="linear", eigen_solver="dense").fit(x)  # a third axis would leave only rounding
    add("KernelPCADetector", "plain", m.decision_scores_, m.decision_function(q), 2, "Linear")
    m = KPCA(n_components=4, kernel="poly", gamma=0.2, degree=2, coef0=0.5, eigen_solver="dense").fit(x)
    add("KernelPCADetector", "plain", m.decision_scores_, m.decision_function(q), 4, "options")

    for name in ("plain", "constant", "duplicates", "wide"):
        x, q = data[name]
        paper = 1 / np.sqrt(max(x.shape))
        for option, lam in (("default", paper), ("0.2", 0.2), ("center", paper)):
            if option == "center":
                x, q = x - x.mean(0), q - x.mean(0)
                x[:, np.ptp(x, axis=0) < 1e-12] = 0
            axes, singular, sparse = pursuit(x, lam)
            train = np.linalg.norm(sparse, axis=1)
            again = np.array([np.linalg.norm(split(r, axes, singular, lam)) if r.any() else 0 for r in x])
            assert np.allclose(train, again, atol=1e-11), (name, option)
            query = np.array([np.linalg.norm(split(r, axes, singular, lam)) if r.any() else 0 for r in q])
            add("RobustPCADetector", name, again, query, 0, option)

    for name in ("plain", "duplicates", "wide"):
        x, q = data[name]
        d = x.shape[1]
        train, query, cut = bayes(x, q, 0.05)
        add("BayesianDetector", name, train, query, 0, "default", cut)
        add("BayesianDetector", name, train, query, 0, "share")
        covariance = np.eye(d) + 0.5
        add("BayesianDetector", name, *(lambda r: (r[0], r[1], 0, "prior", r[2]))(
            bayes(x, q, 0.01, 5, d + 10.5, np.full(d, 0.5), covariance)))
    x, q = data["constant"]
    train, query, cut = bayes(x, q, 0.01, 5, x.shape[1] + 10.5, np.full(x.shape[1], 0.5), np.eye(x.shape[1]) + 0.5)
    add("BayesianDetector", "constant", train, query, 0, "prior", cut)
    return cases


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
    cases += neighbour_cases(data)
    cases += cluster_cases(data)
    cases += decomposition_cases(data)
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
