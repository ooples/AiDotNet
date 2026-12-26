"""Reference fixtures for the anomaly detectors and clustering models at their DEFAULT settings.

Writes tests/AiDotNet.Tests/UnitTests/AnomalyDetection/ReferenceData/offered_models_reference.json, which
OfferedModelReferenceTests compares the models with. anomaly_detectors.py and clustering.py prove the algorithms at chosen
settings; this file proves what a caller gets who changes nothing, and the detectors those two leave out:

    AveragingDetector, MaximumDetector   PyOD's standardizer with average and maximization, over LOF(10), IForest(100), KNN(10)
    SUODDetector              PyOD SUOD's default detectors, standardized and averaged (exact scores: no approximation)
    FeatureBaggingDetector    PyOD FeatureBagging with at most d-1 of d features (Lazarevic and Kumar 2005; PyOD allows all)
    LSCPDetector              PyOD LSCP over the detectors LSCPDetector builds
    ExtendedIsolationForest   Hariri, Carrasco Kind and Brunner (2019), algorithms 1-3, written out with numpy
    FairCutForest             Guha et al. (2016), Definition 1, written out with numpy and scored as an isolation forest
    IQR, Hampel, Percentile, Dixon and generalized ESD detectors   numpy and scipy.stats
    KMeans ... GaussianMixtureModel   scikit-learn, kmedoids and scikit-fuzzy with our defaults written out

A randomized model is compared by distribution: for every row the mean and standard deviation of its score over the seeds, for
a clustering the objective it reaches.

The property "savedByPackage" is not computed here: it holds model files written by package 0.238.0-beta.20261223.4 (commit
a7fa169184c) and what those models answered there. A run keeps it; it cannot be made again with later code.

    python -I scripts/reference-fixtures/offered_models.py
"""
import importlib.metadata
import json
import math
import os
import sys
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "4")

import numpy as np  # noqa: E402
from scipy import stats  # noqa: E402

warnings.filterwarnings("ignore")

PINNED = {"numpy": "2.5.5", "scipy": "1.18.1", "scikit-learn": "1.10.0", "pyod": "3.6.10", "kmedoids": "0.5.5", "scikit-fuzzy": "0.5.0", "pandas": "3.1.2", "statsmodels": "0.15.0"}
HERE = os.path.dirname(os.path.abspath(__file__))
OUTPUT = os.path.join(HERE, "..", "..", "tests", "AiDotNet.Tests", "UnitTests", "AnomalyDetection", "ReferenceData",
                      "offered_models_reference.json")
CONTAMINATION = 0.1
SEEDS = 50


def rounded(values):
    return [float(f"{v:.17g}") for v in np.asarray(values, dtype=float).ravel()]


def detector_data():
    """Breast cancer, the ten mean features, standardized: 357 benign and 30 malignant rows to fit on, 40 others to score."""
    from sklearn.datasets import load_breast_cancer
    x, y = load_breast_cancer(return_X_y=True)
    x = x[:, :10]
    benign, malignant = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    fit = np.concatenate([benign[:337], malignant[:30]])
    query = np.concatenate([benign[337:357], malignant[30:50]])
    mean, scale = x[fit].mean(0), x[fit].std(0)
    truth = np.concatenate([np.zeros(337, int), np.ones(30, int)])
    return np.round((x[fit] - mean) / scale, 4), np.round((x[query] - mean) / scale, 4), truth


# --- detectors: each returns (training scores, query scores)

def lof(k, x, q):
    from pyod.models.lof import LOF
    m = LOF(n_neighbors=k).fit(x)
    return m.decision_scores_, m.decision_function(q)


def pyod(model, x, q):
    model.fit(x)
    return np.asarray(model.decision_scores_, dtype=float), np.asarray(model.decision_function(q), dtype=float)


def combined(models, combine):
    def run(x, q, seed):
        from pyod.utils.utility import standardizer
        parts = [pyod(m, x, q) for m in models(seed)]
        train, query = standardizer(np.column_stack([p[0] for p in parts]), np.column_stack([p[1] for p in parts]))
        return combine(train), combine(query)
    return run


def few(seed):
    from pyod.models.iforest import IForest
    from pyod.models.knn import KNN
    from pyod.models.lof import LOF
    return [LOF(n_neighbors=10), IForest(n_estimators=100, random_state=seed), KNN(n_neighbors=10)]


def suod_models(seed):
    from pyod.models.copod import COPOD
    from pyod.models.hbos import HBOS
    from pyod.models.iforest import IForest
    from pyod.models.lof import LOF
    return [LOF(n_neighbors=15), LOF(n_neighbors=20), HBOS(n_bins=10), HBOS(n_bins=20), COPOD(),
            IForest(n_estimators=50, random_state=3 * seed), IForest(n_estimators=100, random_state=3 * seed + 1),
            IForest(n_estimators=150, random_state=3 * seed + 2)]


def bagging(x, q, seed):
    from pyod.models.feature_bagging import FeatureBagging
    return pyod(FeatureBagging(max_features=x.shape[1] - 1, random_state=seed), x, q)


def lscp(x, q, seed):
    from pyod.models.iforest import IForest
    from pyod.models.knn import KNN
    from pyod.models.lof import LOF
    from pyod.models.lscp import LSCP
    models = []
    for e in range(10):
        k = 10 + e - 1
        models.append([LOF(n_neighbors=k), KNN(n_neighbors=k),
                       IForest(n_estimators=50 + 10 * e, random_state=100 * seed + e)][e % 3])
    return pyod(LSCP(models, random_state=seed), x, q)


def path_constant(n):
    if n <= 1:
        return 0.0
    if n == 2:
        return 1.0
    return 2.0 * (math.log(n - 1) + 0.5772156649) - 2.0 * (n - 1) / n


def extended_forest(x, q, seed, trees=100, samples=256):
    """Algorithms 1-3 of the paper at full extension: normal ~ N(0, 1)^d, intercept uniform in the bounding box of the node."""
    rng = np.random.default_rng(seed)
    samples = min(samples, len(x))
    limit = math.ceil(math.log2(samples))
    rows = np.vstack([x, q])
    depth = np.zeros(len(rows))

    def grow(node, reach, e):
        if e >= limit or len(node) <= 1:
            depth[reach] += e + path_constant(len(node))
            return
        normal = rng.standard_normal(x.shape[1])
        point = rng.uniform(node.min(0), node.max(0))
        left, goes = (node - point) @ normal <= 0, (rows[reach] - point) @ normal <= 0
        grow(node[left], reach[goes], e + 1)
        grow(node[~left], reach[~goes], e + 1)

    for _ in range(trees):
        grow(x[rng.choice(len(x), samples, replace=False)], np.arange(len(rows)), 0)
    score = 2.0 ** (-depth / trees / path_constant(samples))
    return score[:len(x)], score[len(x):]


def range_cut_forest(x, q, seed, trees=100, samples=256):
    """Guha et al. (2016), Definition 1: column with probability range / sum of ranges, cut uniform in it; scored as an isolation forest."""
    rng = np.random.default_rng(seed)
    samples = min(samples, len(x))
    limit = math.ceil(math.log2(samples))
    rows = np.vstack([x, q])
    depth = np.zeros(len(rows))

    def grow(node, reach, e):
        low, width = node.min(0), np.ptp(node, axis=0)
        if e >= limit or len(node) <= 1 or width.max() == 0:
            depth[reach] += e + path_constant(len(node))
            return
        column = rng.choice(len(width), p=width / width.sum())
        cut = low[column] + rng.uniform() * width[column]
        left, goes = node[:, column] <= cut, rows[reach, column] <= cut
        grow(node[left], reach[goes], e + 1)
        grow(node[~left], reach[~goes], e + 1)

    for _ in range(trees):
        grow(x[rng.choice(len(x), samples, replace=False)], np.arange(len(rows)), 0)
    score = 2.0 ** (-depth / trees / path_constant(samples))
    return score[:len(x)], score[len(x):]


def isolation_forest(x, q, seed):
    from sklearn.ensemble import IsolationForest
    m = IsolationForest(random_state=seed).fit(x)
    return -m.score_samples(x), -m.score_samples(q)


def outside(band, x, q):
    """Distance outside [low, high] in units of the width, the largest over the columns."""
    low, high, width = band
    return tuple(np.maximum(0, np.maximum((low - r) / width, (r - high) / width)).max(1) for r in (x, q))


def iqr(x, q):
    a, b = np.quantile(x, [0.25, 0.75], axis=0)
    return outside((a - 1.5 * (b - a), b + 1.5 * (b - a), b - a), x, q)


def percentile(x, q):
    a, b = np.percentile(x, [5, 95], axis=0)
    return outside((a, b, b - a), x, q)


def dixon(x, q):
    s = np.sort(x, axis=0)
    return outside((s[1], s[-2], s[-1] - s[0]), x, q)


def hampel(x, q, window=7):
    def score(rows):
        out = np.zeros(len(rows))
        for i in range(len(rows)):
            part = rows[max(0, i - window // 2):i + window // 2 + 1]
            centre = np.median(part, axis=0)
            spread = np.maximum(1.4826 * np.median(np.abs(part - centre), axis=0), 1e-10)
            out[i] = (np.abs(rows[i] - centre) / spread).max()
        return out
    return score(x), score(q)


def esd_flags(x, most=10, alpha=0.05):
    """Rosner's generalized ESD test per column: the rows it declares outliers in any column."""
    flagged = np.zeros(len(x), bool)
    for column in x.T:
        left, found = list(range(len(column))), 0
        removed = []
        for i in range(1, most + 1):
            values = column[left]
            deviation = np.abs(values - values.mean())
            worst = int(deviation.argmax())
            statistic = deviation[worst] / values.std(ddof=1)
            n = len(column)
            p = 1 - alpha / (2 * (n - i + 1))
            t = stats.t.ppf(p, n - i - 1)
            removed.append(left.pop(worst))
            if statistic > (n - i) * t / math.sqrt((n - i - 1 + t * t) * (n - i + 1)):
                found = i
        flagged[removed[:found]] = True
    return flagged


def deterministic(x, q):
    from pyod.models.abod import ABOD
    from pyod.models.copod import COPOD
    from pyod.models.ecod import ECOD
    from pyod.models.gmm import GMM
    from pyod.models.hbos import HBOS
    from pyod.models.knn import KNN
    sys.path.insert(0, HERE)
    import anomaly_detectors as fixtures
    share = lambda s: float(np.percentile(s, 100 * (1 - CONTAMINATION)))  # noqa: E731
    yield "LocalOutlierFactor", lof(20, x, q), 1.5
    yield "KNNDetector", pyod(KNN(), x, q), share
    yield "COPODDetector", pyod(COPOD(), x, q), share
    yield "ECODDetector", pyod(ECOD(), x, q), share
    yield "HBOSDetector", pyod(HBOS(), x, q), share
    yield "GMMDetector", pyod(GMM(), x, q), share
    yield "FastABODDetector", pyod(ABOD(n_neighbors=5), x, q), share
    yield "COFDetector", fixtures.cof(x, q, 20, "Euclidean", True), share
    yield "INFLODetector", fixtures.inflo(x, q, 10, "Euclidean"), share
    yield "LoOPDetector", fixtures.loop(x, q, 10, 3.0, "Euclidean"), share
    yield "ZScoreDetector", tuple((np.abs(r - x.mean(0)) / x.std(0)).max(1) for r in (x, q)), 3.0
    yield "IQRDetector", iqr(x, q), 0.0
    yield "PercentileDetector", percentile(x, q), 0.0
    yield "DBSCANDetector", dbscan(x, q), 1.0
    yield "DixonQTestDetector", dixon(x, q), None
    yield "HampelDetector", hampel(x, q), 3.0
    yield "HampelDetector window 21", hampel(x, q, 21), 3.0


def dbscan(x, q):
    """DBSCANDetector's defaults: minPts 2 d, epsilon the 90th percentile of the distances to the minPts-th other row."""
    from scipy.spatial.distance import cdist
    from sklearn.cluster import DBSCAN
    points = 2 * x.shape[1]
    farthest = np.sort(np.sort(cdist(x, x), 1)[:, points])
    eps = farthest[int(len(x) * 0.9)]
    fitted = DBSCAN(eps=eps, min_samples=points).fit(x)
    core = x[fitted.core_sample_indices_]
    train, query = (cdist(rows, core).min(1) / eps for rows in (x, q))
    assert np.array_equal(train > 1, fitted.labels_ == -1)
    return train, query


def by_means(kind):
    """Detectors on scikit-learn's KMeans(8, n_init=10): PyOD's CBLOF, the distance to the center, and LDCOF (Amer and Goldstein 2012)."""
    from sklearn.cluster import KMeans

    def run(x, q, seed):
        if kind == "cblof":
            from pyod.models.cblof import CBLOF
            return pyod(CBLOF(clustering_estimator=KMeans(8, n_init=10, random_state=seed), contamination=CONTAMINATION), x, q)
        import anomaly_detectors as fixtures
        m = KMeans(8, n_init=10, random_state=seed).fit(x)
        d = m.transform(x), m.transform(q)
        if kind == "means":
            return tuple(v.min(1) for v in d)
        large = np.array(sorted(fixtures.large_clusters(np.bincount(m.labels_), 0.9, 5)))
        average = np.array([d[0][m.labels_ == c, c].mean() for c in range(8)])
        own = [v.argmin(1) for v in d]
        to = [np.where(np.isin(o, large), o, large[v[:, large].argmin(1)]) for v, o in zip(d, own)]
        if kind == "cblof paper":  # He et al. (2003): the distance times the size of the row's own cluster
            sizes = np.bincount(m.labels_, minlength=8)
            return tuple(v[np.arange(len(v)), t] * sizes[o] for v, t, o in zip(d, to, own))
        return tuple(v[np.arange(len(v)), t] / average[t] for v, t in zip(d, to))
    return run


def arima_css(change, p, q):
    """The scores of ARIMA(p, 1, q) with a constant at the lowest conditional sum of squares of 200 starts whose MA part is invertible."""
    from scipy.optimize import least_squares

    def errors(v):
        e = np.zeros(len(change))
        for t in range(p, len(change)):
            e[t] = change[t] - v[0] - sum(v[1 + i] * change[t - 1 - i] for i in range(p)) \
                - sum(v[1 + p + i] * e[t - 1 - i] for i in range(q) if t - 1 - i >= p)
        return np.clip(e[p:], -1e8, 1e8)

    rng = np.random.default_rng(0)
    fits = [least_squares(errors, np.r_[0, rng.uniform(-0.9, 0.9, p + q)], x_scale=np.r_[100, np.ones(p + q)],
                          xtol=1e-15, ftol=1e-15, gtol=1e-15) for _ in range(200)]
    fits = [f for f in fits if (np.abs(np.roots(np.r_[1, f.x[1 + p:]])) < 1).all()]
    best = min(fits, key=lambda f: f.cost)
    print("ARIMA", p, q, "cost", best.cost, "starts that reach it", sum(f.cost < best.cost * (1 + 1e-8) for f in fits), best.x)
    return [0.5] * (p + 1) + (np.abs(best.fun) / np.sqrt((best.fun ** 2).mean())).tolist()


def series(result):
    """The time series detectors on the Nile flow at settings callers use: scores of the fitted series."""
    import pandas as pd
    from statsmodels.datasets import nile
    from statsmodels.tsa.seasonal import STL
    y = nile.load_pandas().data["volume"].to_numpy(float)
    rolling = pd.Series(y).rolling(20)
    residual = np.asarray(STL(y, period=2, seasonal=7, trend=25).fit().resid)
    cases = {"MovingAverageDetector 20": np.nan_to_num(np.abs(y - rolling.mean().shift(1)) / rolling.std().shift(1)).tolist(),
             "STLDetector 2 25": (np.abs(residual) / np.sqrt((residual ** 2).mean())).tolist()}
    change = np.diff(y)
    for p in (2, 5):  # ARIMA(p, 1, 0) by conditional sum of squares is least squares on p lags and a constant
        lags = np.column_stack([np.ones(len(change) - p)] + [change[p - i - 1:len(change) - i - 1] for i in range(p)])
        error = change[p:] - lags @ np.linalg.lstsq(lags, change[p:], rcond=None)[0]
        cases[f"ARIMADetector {p} 1 0"] = [0.5] * (p + 1) + (np.abs(error) / np.sqrt((error ** 2).mean())).tolist()
    import timeseries_detectors as fixtures
    cases["STLDetector 7 15"] = fixtures.stl_detector_scores(y, 7, 15).tolist()
    for length in (12, 50):  # the exclusion zone is a quarter of the length
        cases[f"MatrixProfileDetector {length}"] = fixtures.matrix_profile_scores(y, length, length // 4).tolist()
    cases["ARIMADetector 2 1 2"] = arima_css(change, 2, 2)
    result["series"] = {"values": y.tolist(), "scores": cases}


def randomized():
    from pyod.models.combination import average, maximization
    from pyod.models.iforest import IForest
    yield "IsolationForest", isolation_forest, SEEDS
    yield "AveragingDetector", combined(few, average), SEEDS
    yield "MaximumDetector", combined(few, maximization), SEEDS
    yield "SUODDetector", combined(suod_models, average), SEEDS
    yield "FeatureBaggingDetector", bagging, SEEDS
    yield "LSCPDetector", lscp, 20
    yield "ExtendedIsolationForest", extended_forest, SEEDS
    yield "FairCutForest", range_cut_forest, SEEDS
    yield "KMeansDetector", by_means("means"), SEEDS
    yield "CBLOFDetector as PyOD", by_means("cblof"), SEEDS
    yield "LDCOFDetector", by_means("ldcof"), SEEDS
    yield "CBLOFDetector", by_means("cblof paper"), SEEDS


# --- clustering

def inertia(x, labels):
    return float(sum(((x[labels == c] - x[labels == c].mean(0)) ** 2).sum() for c in np.unique(labels)))


def clustering_data():
    from sklearn.datasets import load_iris, load_wine
    from sklearn.preprocessing import StandardScaler
    iris = load_iris().data
    wine = np.round(StandardScaler().fit_transform(load_wine().data), 6)
    return {"iris": iris, "wine": wine}


def with_far_pair(x):
    """The rows and two more far away: a cluster too small for the test of G-means."""
    return np.vstack([x, np.full(x.shape[1], 100.0), np.full(x.shape[1], 101.0)])


def g_means(x, critical=1.8692):
    """Hamerly and Elkan (2003), algorithm 1 and section 2.1, at their significance level of 0.0001; k-means is scikit-learn's."""
    from scipy.stats import norm
    from sklearn.cluster import KMeans

    def k_means(rows, centers):
        fit = KMeans(len(centers), init=np.array(centers), n_init=1, max_iter=100, tol=1e-4).fit(rows)
        return fit.cluster_centers_, fit.labels_

    def statistic(values):
        n, i = len(values), np.arange(1, len(values) + 1)
        z = np.sort((values - values.mean()) / values.std(ddof=1))
        a = -n - ((2 * i - 1) * (norm.logcdf(z) + norm.logcdf(-z[::-1]))).sum() / n
        return a * (1 + 4 / n - 25 / n ** 2)

    centers, labels = k_means(x, [x.mean(0)])
    while True:
        following = []
        for c, center in enumerate(centers):
            rows = x[labels == c]
            if len(rows) >= 4:
                variances, components = np.linalg.eigh(np.cov(rows.T, bias=True))
                offset = components[:, -1] * np.sqrt(2 * variances[-1] / np.pi)
                children, _ = k_means(rows, [center - offset, center + offset])
                if statistic(rows @ (children[0] - children[1])) > critical:
                    following += list(children)
                    continue
            following.append(center)
        if len(following) == len(centers):
            return centers, labels
        centers, labels = k_means(x, following)


def self_organizing_map(x, seed):
    """SOM_PAK's sequential training of a 10 by 10 map with 1000 random rows, then k-means of the codebook with 10 groups."""
    from sklearn.cluster import KMeans, kmeans_plusplus
    rng = np.random.default_rng(seed)
    grid = np.array([(c, r) for r in range(10) for c in range(10)], dtype=float)
    apart = ((grid[:, None] - grid[None]) ** 2).sum(2)
    low = x.min(0)
    codebook = low + rng.random((100, x.shape[1])) * (x.max(0) - low)
    for step in range(1000):
        row, left = x[rng.integers(len(x))], 1 - step / 1000
        winner = ((codebook - row) ** 2).sum(1).argmin()
        codebook += (0.5 * left * np.exp(-apart[winner] / (2 * (1 + 4 * left) ** 2)))[:, None] * (row - codebook)
    starts = [kmeans_plusplus(codebook, 10, random_state=100 * seed + i, n_local_trials=1)[0] for i in range(10)]
    best = min((KMeans(10, init=s, n_init=1, tol=0).fit(codebook) for s in starts), key=lambda m: m.inertia_)
    return best.labels_[((x[:, None] - codebook[None]) ** 2).sum(2).argmin(1)]


def online_k_means(x, seed):
    """Sculley (2010), algorithm 1 with batches of one row: one pass in the given order from k-means++ centers."""
    from sklearn.cluster import kmeans_plusplus
    centers = kmeans_plusplus(x, 3, random_state=seed, n_local_trials=1)[0].copy()
    counts = np.zeros(3)
    for row in x:
        c = ((centers - row) ** 2).sum(1).argmin()
        counts[c] += 1
        centers[c] += (row - centers[c]) / counts[c]
    return ((x[:, None] - centers[None]) ** 2).sum(2).argmin(1)


def more_clusterings(x):
    from sklearn.cluster import KMeans, kmeans_plusplus
    yield "SelfOrganizingMap", "SOM_PAK's schedules written out with numpy", lambda s: inertia(x, self_organizing_map(x, s))
    yield "OnlineKMeans", "Sculley (2010) written out with numpy", lambda s: inertia(x, online_k_means(x, s))
    yield "COPKMeans", "Wagstaff et al. (2001) without constraints: sklearn KMeans(3, tol=0) from k-means++ centers", \
        lambda s: float(KMeans(3, init=kmeans_plusplus(x, 3, random_state=s, n_local_trials=1)[0], n_init=1, tol=0, max_iter=100).fit(x).inertia_)
    yield "SeededKMeans", "Basu et al. (2002) without seeds: sklearn KMeans(3, init='random', n_init=1, tol=0)", \
        lambda s: float(KMeans(3, init="random", n_init=1, tol=0, max_iter=100, random_state=s).fit(x).inertia_)


def more(result):
    for name, data in clustering_data().items():
        kept = result["clusterings"][name]
        for key, reference, run in more_clusterings(data):
            values = [run(s) for s in range(200)]
            kept["objectives"][key] = {"reference": reference, "seeds": 200, "mean": float(np.mean(values)),
                                       "sd": float(np.std(values, ddof=1)), "best": min(values)}
            print(name, key, kept["objectives"][key], file=sys.stderr, flush=True)
        kept["gMeans"] = {key: {"centers": centers.tolist(), "labels": labels.tolist()}
                          for key, (centers, labels) in (("rows", g_means(data)), ("withFarPair", g_means(with_far_pair(data))))}


def clusterings(x):
    import kmedoids
    import skfuzzy
    import sklearn.cluster as skc
    from sklearn.mixture import GaussianMixture
    d = np.sqrt(((x[:, None] - x[None]) ** 2).sum(-1))

    def clarans(seed, k=5, starts=2):
        """Ng & Han (1994): swaps of one random medoid with one random other row, until maxneighbor of them in a row do not help."""
        rng = np.random.default_rng(seed)
        n = len(x)
        most = max(250, int(0.0125 * k * (n - k)))
        best = np.inf
        for _ in range(starts):
            medoids = rng.choice(n, k, replace=False)
            cost, failures = d[:, medoids].min(1).sum(), 0
            while failures < most:
                other = medoids.copy()
                other[rng.integers(k)] = rng.choice(np.setdiff1d(np.arange(n), medoids))
                changed = d[:, other].min(1).sum()
                if changed < cost:
                    medoids, cost, failures = other, changed, 0
                else:
                    failures += 1
            best = min(best, cost)
        return float(best)

    def bisecting(seed, strategy, starts):
        m = skc.BisectingKMeans(8, n_init=starts, bisecting_strategy=strategy, random_state=seed).fit(x)
        return inertia(x, m.labels_)

    yield "KMeans", "sklearn KMeans(8)", lambda s: float(skc.KMeans(8, random_state=s).fit(x).inertia_)
    yield "KMeans 10 starts", "sklearn KMeans(8, n_init=10)", lambda s: float(skc.KMeans(8, n_init=10, random_state=s).fit(x).inertia_)
    yield "MiniBatchKMeans", "sklearn MiniBatchKMeans(8)", lambda s: inertia(x, skc.MiniBatchKMeans(8, random_state=s).fit(x).labels_)
    yield "BisectingKMeans", "sklearn BisectingKMeans(8, n_init=5, largest_cluster)", lambda s: bisecting(s, "largest_cluster", 5)
    yield "KMedoids", "kmedoids.pam(8), BUILD", lambda s: float(kmedoids.pam(d, 8, init="build", max_iter=300).loss)
    yield "CLARANS", "Ng & Han (1994), 5 clusters, numlocal 2", clarans
    yield "FuzzyCMeans", "skfuzzy.cmeans(3, m=2)", \
        lambda s: float(skfuzzy.cmeans(x.T, 3, 2.0, error=1e-4, maxiter=300, seed=s)[4][-1])
    yield "GaussianMixtureModel", "sklearn GaussianMixture(2), minus the log likelihood per row", \
        lambda s: -float(GaussianMixture(2, random_state=s).fit(x).score(x))


def exact_clusterings(x):
    import sklearn.cluster as skc
    from sklearn.metrics import adjusted_rand_score
    yield "AffinityPropagation", skc.AffinityPropagation(random_state=0).fit(x).labels_
    yield "DBSCAN", skc.DBSCAN().fit(x).labels_
    first = skc.HDBSCAN(copy=True).fit(x).labels_
    yield "HDBSCAN", first
    # Equal distances: scikit-learn's own answer depends on the order of the rows. The other answer, if there is one
    rng = np.random.default_rng(0)
    for _ in range(60):
        order = rng.permutation(len(x))
        labels = np.empty(len(x), int)
        labels[order] = skc.HDBSCAN(copy=True).fit(x[order]).labels_
        if adjusted_rand_score(first, labels) < 1:
            yield "HDBSCAN other row order", labels
            break
    yield "OPTICS", skc.OPTICS().fit(x).labels_


def row_groups(x):
    """KMeans for 2 to 8 groups with 10 starts and 1000 seeds: the best, the mean over the seeds, and the number of groups with the best silhouette."""
    from sklearn.cluster import KMeans
    from sklearn.metrics import silhouette_score
    runs = {k: [KMeans(k, n_init=10, random_state=s).fit(x) for s in range(1000)] for k in range(2, 9)}
    fits = {k: min(models, key=lambda m: m.inertia_) for k, models in runs.items()}
    scores = {k: float(silhouette_score(x, m.labels_)) for k, m in fits.items()}
    best = max(scores, key=scores.get)
    return {"inertia": [float(fits[k].inertia_) for k in range(2, 9)], "silhouette": [scores[k] for k in range(2, 9)],
            "mean": [float(np.mean([m.inertia_ for m in runs[k]])) for k in range(2, 9)],
            "sd": [float(np.std([m.inertia_ for m in runs[k]], ddof=1)) for k in range(2, 9)],
            "best": best, "labels": fits[best].labels_.tolist()}


def cluster(result):
    result["clusterings"] = {}
    for name, data in clustering_data().items():
        cases = {}
        for key, reference, run in clusterings(data):
            values = [run(s) for s in range(SEEDS)]
            cases[key] = {"reference": reference, "seeds": SEEDS, "mean": float(np.mean(values)), "sd": float(np.std(values, ddof=1)),
                          "best": min(values)}
            print(name, key, cases[key], file=sys.stderr, flush=True)
        exact = {key: np.asarray(labels).tolist() for key, labels in exact_clusterings(data)}
        result["clusterings"][name] = {"columns": data.shape[1], "rows": rounded(data), "objectives": cases, "labels": exact,
                                       "groups": row_groups(data)}
    more(result)


def neural(result):
    """Areas under the ROC curve of the networks in neural_detectors.py on the training rows, one per seed (needs torch)."""
    from sklearn.metrics import roc_auc_score
    sys.path.insert(0, HERE)
    import neural_detectors
    x, q, truth = detector_data()
    result["neural"] = {}
    for name, fit, seeds in (("DeepSVDDDetector", neural_detectors.deep_svdd, 20), ("DAGMMDetector", neural_detectors.dagmm, 8)):
        areas = [float(roc_auc_score(truth, fit(x, q, seed)[0])) for seed in range(seeds)]
        result["neural"][name] = areas
        print(name, areas, file=sys.stderr, flush=True)


def save(result):
    if "savedByPackage" not in result and os.path.exists(OUTPUT):
        with open(OUTPUT, encoding="utf-8") as existing:
            saved = json.load(existing).get("savedByPackage")
        if saved is not None:
            result["savedByPackage"] = saved
    with open(OUTPUT, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(result, handle, separators=(",", ":"))
        handle.write("\n")


def main():
    installed = {p: importlib.metadata.version(p) for p in PINNED}
    if installed != PINNED:
        sys.exit(f"Pinned versions {PINNED}, installed {installed}")
    from sklearn.metrics import roc_auc_score
    x, q, truth = detector_data()
    result = {"generator": "scripts/reference-fixtures/offered_models.py", "versions": installed, "columns": x.shape[1],
              "train": rounded(x), "query": rounded(q), "truth": truth.tolist(), "detectors": {}, "forests": {}, "clusterings": {}}
    for name, (train, query), threshold in deterministic(x, q):
        limit = threshold(train) if callable(threshold) else threshold
        result["detectors"][name] = {"threshold": limit, "train": rounded(train), "query": rounded(query)}
        print(f"{name:28s} AUC {roc_auc_score(truth, train):.4f}", file=sys.stderr, flush=True)
    result["esdFlagged"] = np.flatnonzero(esd_flags(x)).tolist()
    series(result)
    forests(result, x, q, truth)
    cluster(result)
    neural(result)
    save(result)


def forests(result, x, q, truth, only=None):
    from sklearn.metrics import roc_auc_score
    for name, run, seeds in randomized():
        if only and name != only:
            continue
        runs, limits, area = [], [], []
        for seed in range(seeds):
            train, query = run(x, q, seed)
            runs.append(np.concatenate([train, query]))
            limits.append(np.percentile(train, 100 * (1 - CONTAMINATION)))
            area.append(roc_auc_score(truth, train))
        values = np.column_stack([np.array(runs), limits])
        result["forests"][name] = {"seeds": seeds, "mean": rounded(values.mean(0)), "sd": rounded(values.std(0, ddof=1))}
        print(f"{name:28s} AUC {np.mean(area):.4f} +- {np.std(area):.4f}", file=sys.stderr, flush=True)


if __name__ == "__main__":
    # "clusterings", "neural", "series" or the name of a randomized detector renews only that part
    if len(sys.argv) > 1:
        with open(OUTPUT, encoding="utf-8") as existing:
            kept = json.load(existing)
        kept["truth"] = detector_data()[2].tolist()
        parts = {"clusterings": cluster, "more": more, "neural": neural, "series": series}
        if sys.argv[1] in parts:
            parts[sys.argv[1]](kept)
        else:
            forests(kept, *detector_data(), only=sys.argv[1])
        kept["esdFlagged"] = np.flatnonzero(esd_flags(detector_data()[0])).tolist()
        save(kept)
    else:
        main()
