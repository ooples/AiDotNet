"""scikit-learn's exact results for KMeans, MiniBatchKMeans, DBSCAN, PCA, GaussianMixture and
BayesianGaussianMixture, option by option.

Writes tests/AiDotNet.Tests/IntegrationTests/Clustering/ReferenceData/classical_unsupervised_reference.json. The
data is in the file, rounded so that both libraries read the same doubles.

Run with the pinned interpreter (see README.md next to this file):
    python -I scripts/reference-fixtures/classical_unsupervised.py
"""

import importlib.metadata as metadata
import json
import os
import sys
import warnings

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")

import numpy as np
from scipy import stats
from scipy.special import logsumexp
from sklearn.cluster import DBSCAN, KMeans, MiniBatchKMeans
from sklearn.decomposition import PCA
from sklearn.mixture import BayesianGaussianMixture, GaussianMixture
from threadpoolctl import threadpool_limits

warnings.filterwarnings("ignore")

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUTPUT = os.path.join(ROOT, "tests", "AiDotNet.Tests", "IntegrationTests", "Clustering", "ReferenceData",
                      "classical_unsupervised_reference.json")
PINNED = {"scikit-learn": "1.10.0", "scipy": "1.18.1", "numpy": "2.5.5"}
SEEDS = 1000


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


def kmeans_cases(rng):
    x = blobs(rng, [(0, 0, 0), (4, 1, 0), (0, 5, 2), (3, 4, 4)], 30, 1.1)
    new = np.round(rng.normal(2, 3, size=(12, 3)), 4)
    weights = np.round(rng.uniform(0, 3, size=len(x)), 3)
    weights[::7] = 0.0
    start = x[[0, 1, 2, 40, 41]]
    # The last two centers start far away from every row and are empty after the first assignment.
    emptied = np.vstack([x[[0, 40, 70]], [[90, 90, 90], [-90, 80, 70]]])
    repeated = np.repeat(np.array([[0.0, 0], [1, 0], [0, 1], [5, 5]]), 4, axis=0)

    def run(name, data, init, weights=None, **options):
        model = KMeans(n_clusters=len(init), init=init, n_init=1, **options).fit(data, sample_weight=weights)
        probe = new if data.shape[1] == 3 else data
        return {
            "name": name, "data": plain(data), "init": plain(init), "weights": plain(weights),
            "algorithm": options.get("algorithm", "lloyd"), "maxIterations": options.get("max_iter", 300),
            "tolerance": options.get("tol", 1e-4), "labels": plain(model.labels_),
            "centers": plain(model.cluster_centers_), "inertia": float(model.inertia_), "iterations": int(model.n_iter_),
            "newRows": plain(probe), "predicted": plain(model.predict(probe)),
            "distances": plain(model.transform(probe)), "score": float(model.score(probe)),
        }

    cases = []
    for algorithm in ("lloyd", "elkan"):
        cases += [
            run(f"{algorithm}-defaults", x, start, algorithm=algorithm),
            run(f"{algorithm}-one-iteration", x, start, algorithm=algorithm, max_iter=1),
            run(f"{algorithm}-loose-tolerance", x, start, algorithm=algorithm, tol=0.05),
            run(f"{algorithm}-zero-tolerance", x, start, algorithm=algorithm, tol=0.0),
            run(f"{algorithm}-emptied-clusters", x, emptied, algorithm=algorithm),
            run(f"{algorithm}-weighted", x, start, weights, algorithm=algorithm),
            run(f"{algorithm}-weighted-emptied-clusters", x, emptied, weights, algorithm=algorithm),
        ]
    cases.append(run("one-cluster", x, x[[3]]))
    cases.append(run("duplicate-rows", repeated, repeated[[0, 4, 8, 12, 13, 14]]))

    # Overlapping groups, so that different seeds end in different local optima.
    hard = blobs(rng, rng.uniform(0, 6, size=(12, 2)), 20, 0.8)
    inertias = {}
    for init, key in (("k-means++", "kMeansPlusPlus"), ("random", "random")):
        inertias[key] = sorted(
            float(KMeans(n_clusters=8, init=init, n_init=1, random_state=seed).fit(hard).inertia_) for seed in range(SEEDS))
    return {"cases": cases, "seeds": {"data": plain(hard), "inertias": inertias}}


def mini_batch_cases(rng):
    x = blobs(rng, [(0, 0, 0), (4, 1, 0), (0, 5, 2), (3, 4, 4)], 45, 1.1)
    x = x[rng.permutation(len(x))]
    weights = np.round(rng.uniform(0, 3, size=len(x)), 3)
    weights[::7] = 0.0
    start = x[[0, 1, 2, 40, 41]]
    unused = np.vstack([x[[0, 40, 70]], [[90, 90, 90]]])

    def stream(name, init, weights=None):
        # Reassignment is off: it draws random rows. Everything else in partial_fit is deterministic.
        model = MiniBatchKMeans(n_clusters=len(init), init=init, n_init=1, reassignment_ratio=0.0)
        steps = []
        for first in range(0, len(x), 60):
            batch = slice(first, first + 60)
            model.partial_fit(x[batch], sample_weight=None if weights is None else weights[batch])
            steps.append({"data": plain(x[batch]), "weights": None if weights is None else plain(weights[batch]),
                          "centers": plain(model.cluster_centers_), "labels": plain(model.labels_),
                          "inertia": float(model.inertia_)})
        return {"name": name, "init": plain(init), "steps": steps, "predicted": plain(model.predict(x)),
                "distances": plain(model.transform(x)), "data": plain(x)}

    hard = blobs(rng, rng.uniform(0, 6, size=(12, 2)), 40, 0.8)
    hard_weights = np.round(rng.uniform(0, 3, size=len(hard)), 3)
    hard_weights[::5] = 0.0
    seeds = []
    for name, weighted, options in (
            ("defaults", False, {}),
            ("random-starts", False, {"init": "random"}),
            ("small-batches", False, {"batch_size": 32}),
            ("weighted-small-batches", True, {"batch_size": 32}),
            ("tolerance", False, {"batch_size": 32, "tol": 0.01, "max_no_improvement": None, "max_iter": 20}),
            ("one-pass-small-init", False, {"batch_size": 32, "max_iter": 1, "init_size": 24, "n_init": 2}),
            ("strong-reassignment", False, {"batch_size": 32, "reassignment_ratio": 0.4, "max_no_improvement": 3})):
        with threadpool_limits(1):  # the threads cost more than they save on batches this small
            fitted = [MiniBatchKMeans(n_clusters=8, random_state=seed, **options).fit(
                hard, sample_weight=hard_weights if weighted else None) for seed in range(SEEDS)]
        seeds.append({"name": name, "weighted": weighted, "inertias": sorted(float(m.inertia_) for m in fitted),
                      "iterations": sorted(int(m.n_iter_) for m in fitted)})
    return {"streams": [stream("plain", start), stream("weighted", start, weights), stream("unused-center", unused)],
            "seedData": plain(hard), "seedWeights": plain(hard_weights), "seeds": seeds}


def dbscan_cases(rng):
    angle = np.linspace(0, np.pi, 45)
    moons = np.vstack([np.c_[np.cos(angle), np.sin(angle)], np.c_[1 - np.cos(angle), 0.4 - np.sin(angle)]])
    x = np.vstack([moons + rng.normal(0, 0.07, moons.shape), rng.uniform(-2, 3, size=(14, 2))])
    x = np.round(np.vstack([x, x[:6]]), 4) + 3.0  # the last six rows are duplicates; the shift suits cosine distance
    x = np.round(x, 4)
    inverse = np.linalg.inv(np.cov(x.T))
    weights = np.round(rng.uniform(0, 2.5, size=len(x)), 3)
    signed = weights.copy()
    signed[::5] = -1.0
    metrics = {
        "euclidean": (0.22, {}), "manhattan": (0.28, {}), "chebyshev": (0.2, {}),
        "minkowski3": (0.21, {"metric": "minkowski", "p": 3}),
        "mahalanobis": (0.3, {"metric": "mahalanobis", "metric_params": {"VI": inverse}}), "cosine": (0.00015, {}),
    }
    cases = []

    def run(name, metric, eps, weights=None, min_samples=5, data=x, **options):
        options = {"metric": metric, **options}
        model = DBSCAN(eps=eps, min_samples=min_samples, algorithm="brute", **options).fit(data, sample_weight=weights)
        cases.append({
            "name": name, "metric": metric if name.startswith("default") else name.split("-")[0], "eps": eps,
            "minSamples": min_samples, "weights": plain(weights), "data": plain(data),
            "inverseCovariance": plain(options.get("metric_params", {}).get("VI")),
            "labels": plain(model.labels_), "core": plain(model.core_sample_indices_),
        })

    for metric, (eps, extra) in metrics.items():
        extra = dict(extra)
        run(metric, extra.pop("metric", metric), eps, **extra)
        run(f"{metric}-weighted", metrics[metric][1].get("metric", metric), eps, weights, **extra)
    run("euclidean-signed-weights", "euclidean", 0.22, signed)
    run("euclidean-three-points", "euclidean", 0.22, min_samples=3)
    run("euclidean-one-point", "euclidean", 0.1, min_samples=1)
    run("euclidean-all-noise", "euclidean", 0.001, min_samples=4)
    run("default-options", "euclidean", 0.5)
    wide = np.round(np.vstack([rng.normal(0, 0.4, (25, 20)), rng.normal(2, 0.4, (25, 20))]), 4)
    run("euclidean-wide", "euclidean", 2.6, data=wide)
    return cases


def pca_cases(rng):
    mix = rng.normal(size=(5, 5))
    tall = np.round(rng.normal(size=(60, 5)) * [5, 3, 1.5, 0.7, 0.2] @ mix + [100, -20, 3, 0, 7], 5)
    middle = np.round(rng.normal(size=(30, 6)) * [4, 3, 2, 1, 0.5, 0.25] + 1, 5)
    wide = np.round(rng.normal(size=(8, 20)) * np.linspace(3, 0.3, 20), 5)
    first_zero = np.round(rng.normal(size=(24, 4)) * [1, 3, 2, 1], 5)
    first_zero[:, 0] = 0.0
    first_constant = first_zero.copy()
    first_constant[:, 0] = 12.5
    offset = np.round(rng.normal(size=(50, 4)) * [2, 1.2, 0.8, 0.3] + 10000, 3)
    cases = []

    def run(name, data, solver, components, whiten=False):
        model = PCA(n_components=components, whiten=whiten, svd_solver=solver).fit(data)
        unwhitened = PCA(n_components=components, svd_solver=solver).fit(data)
        projected = model.transform(data)
        case = {
            "name": name, "solver": solver, "components": components, "whiten": whiten, "data": plain(data),
            "axes": plain(model.components_), "mean": plain(model.mean_), "variance": plain(model.explained_variance_),
            "ratio": plain(model.explained_variance_ratio_), "singular": plain(model.singular_values_),
            "noise": float(model.noise_variance_), "transformed": plain(projected),
            "restored": plain(model.inverse_transform(projected)),
            # PCA(whiten=True).get_covariance() scales the components twice in scikit-learn 1.10.0: with every component
            # kept it is not np.cov(X), as its documentation says it is. The covariance does not depend on whitening, so
            # the reference is the model without it.
            "covariance": plain(unwhitened.get_covariance()),
        }
        ranked = np.linalg.eigvalsh(unwhitened.get_covariance())
        if ranked[0] > 1e-9 * ranked[-1]:
            case["precision"] = plain(unwhitened.get_precision())
            case["scores"] = plain(unwhitened.score_samples(data))
            case["score"] = float(unwhitened.score(data))
        cases.append(case)

    for solver in ("auto", "full", "covariance_eigh"):
        run(f"tall-{solver}", tall, solver, None)
        run(f"tall-{solver}-2", tall, solver, 2)
        run(f"tall-{solver}-whitened", tall, solver, 3, whiten=True)
        run(f"tall-{solver}-ratio", tall, solver, 0.9)
        run(f"middle-{solver}", middle, solver, 4)
        run(f"offset-{solver}", offset, solver, 2)
        run(f"first-column-zero-{solver}", first_zero, solver, 3)
        run(f"first-column-constant-{solver}", first_constant, solver, 2)
    for solver in ("auto", "full"):
        run(f"wide-{solver}", wide, solver, None if solver == "full" else 5)
    run("wide-covariance_eigh", wide, "covariance_eigh", 5)
    return cases


def gaussian_mixture_cases(rng):
    """Everything but the drawn starts is deterministic, so the cases give all three starting values."""
    mix = np.array([[1.0, 0.0, 0.0], [0.7, 0.6, 0.0], [-0.4, 0.3, 0.9]])
    x = np.round(np.vstack([
        rng.normal(size=(60, 3)) @ mix, rng.normal(size=(45, 3)) * [0.5, 1.4, 0.8] + [4, 1, 0],
        rng.normal(size=(35, 3)) @ mix.T * 0.7 + [0, 4, 3]]), 4)
    x = x[rng.permutation(len(x))]
    new = np.round(rng.uniform(-3, 6, size=(12, 3)), 4)
    start = np.array([[0.5, 0.5, 0.5], [3.0, 1.5, 0.0], [0.5, 3.0, 2.0]])
    cases = []

    def precisions(kind, k, d):
        base = np.eye(d) * 0.8 + 0.1
        return {"full": np.stack([base * (c + 1) for c in range(k)]), "tied": base,
                "diag": np.linspace(0.5, 1.5, k * d).reshape(k, d), "spherical": np.linspace(0.6, 1.2, k)}[kind]

    def run(name, kind, data=x, new=new, means=start, precise=True, weights=None, **options):
        k, d = means.shape
        given = precisions(kind, k, d) if precise else None
        weights = np.linspace(1, 2, k) / np.linspace(1, 2, k).sum() if weights is None else np.asarray(weights)
        model = GaussianMixture(k, covariance_type=kind, weights_init=weights, means_init=means,
                                precisions_init=given, random_state=0, **options).fit(data)
        # In every shape the covariance type has, repeated per component.
        full = {"full": lambda c: c, "tied": lambda c: np.stack([c] * k), "diag": lambda c: np.stack([np.diag(v) for v in c]),
                "spherical": lambda c: np.stack([np.eye(d) * v for v in c])}[kind]
        cases.append({
            "name": name, "covariance": kind, "data": plain(data), "new": plain(new), "initialWeights": plain(weights),
            "initialMeans": plain(means), "initialPrecisions": None if given is None else plain(given.ravel()),
            "initialPrecisionsShape": None if given is None else list(given.shape),
            "maxIterations": options.get("max_iter", 100), "tolerance": options.get("tol", 1e-3),
            "regularization": options.get("reg_covar", 1e-6),
            "weights": plain(model.weights_), "means": plain(model.means_),
            "covariances": plain(full(model.covariances_).ravel()), "precisions": plain(full(model.precisions_).ravel()),
            "lowerBound": float(model.lower_bound_), "labels": plain(model.predict(data)),
            "predicted": plain(model.predict(new)), "probabilities": plain(model.predict_proba(new)),
            "scoreSamples": plain(model.score_samples(new)), "score": float(model.score(data)),
            "bic": float(model.bic(data)), "aic": float(model.aic(data)),
        })

    for kind in ("full", "tied", "diag", "spherical"):
        run(kind, kind)
        run(f"{kind}-three-iterations", kind, max_iter=3)
        run(f"{kind}-converged", kind, tol=1e-9, max_iter=2000)
        run(f"{kind}-strong-regularization", kind, reg_covar=0.3)
        run(f"{kind}-one-component", kind, means=start[:1])
    duplicates = np.vstack([x[:50], x[:50], x[:10]])
    run("duplicates", "full", data=duplicates)
    constant = np.c_[x[:, :2], np.full(len(x), 7.0)]
    constant_start = np.c_[start[:, :2], np.full(3, 7.0)]
    constant_new = np.c_[new[:, :2], np.full(len(new), 7.0)]
    for kind in ("full", "tied", "diag"):
        run(f"{kind}-constant-feature", kind, data=constant, new=constant_new, means=constant_start, reg_covar=1e-3)
    wide = np.round(np.vstack([rng.normal(0, 1, (12, 20)), rng.normal(3, 1, (12, 20))]), 4)
    for kind in ("full", "tied", "diag", "spherical"):
        run(f"{kind}-wide", kind, data=wide, new=np.round(wide[::4] + 0.1, 4), means=np.round(wide[[2, 15]], 1), reg_covar=0.05)

    # The groups lie far apart, so every seed finds the same mixture, up to the order of its components.
    apart = np.round(np.vstack([rng.normal(center, 0.6, size=(40, 2)) for center in ((0, 0), (12, 0), (0, 12))]), 4)
    fitted = GaussianMixture(3, random_state=0, tol=1e-8).fit(apart)
    order = np.lexsort(np.round(fitted.means_, 3).T)
    default = GaussianMixture().fit(apart)

    # Overlapping groups, where the start decides which optimum is found.
    hard = np.round(np.vstack([rng.normal(center, 0.9, size=(25, 2)) for center in rng.uniform(0, 7, size=(6, 2))]), 4)
    seeds = []
    for name, options in (("kmeans", {}), ("k-means++", {}), ("random", {}), ("random_from_data", {}),
                          ("three-runs", {"init_params": "k-means++", "n_init": 3})):
        options = {"init_params": name, **options}
        if name == "three-runs":
            options["init_params"] = "k-means++"
        with threadpool_limits(1):
            bounds = [GaussianMixture(5, covariance_type="diag", reg_covar=1e-2, max_iter=300, random_state=seed, **options)
                      .fit(hard).lower_bound_ for seed in range(SEEDS)]
        seeds.append({"name": name, "bounds": sorted(round(float(bound), 7) for bound in bounds)})
    return {"cases": cases, "seedData": plain(hard), "seeds": seeds,
            "apart": {"data": plain(apart), "means": plain(fitted.means_[order]), "weights": plain(fitted.weights_[order])},
            "defaults": {"means": plain(default.means_), "covariances": plain(default.covariances_.ravel()),
                         "lowerBound": float(default.lower_bound_)}}


def predictive_log_density(model, kind, rows):
    """The posterior predictive density of a fitted BayesianGaussianMixture, which scikit-learn does not have.

    Full and tied precisions have a Wishart posterior, the others gamma posteriors. The updates divide the evidence for a
    tied precision by the number of components, and that for a spherical one by the number of features.
    """
    k, d = model.means_.shape
    parts = []
    for c in range(k):
        freedom = float(np.broadcast_to(model.degrees_of_freedom_, k)[c]) * {"tied": k, "spherical": d}.get(kind, 1)
        cov = model.covariances_ if kind == "tied" else model.covariances_[c]
        spread = 1 + 1 / model.mean_precision_[c]
        if kind in ("full", "tied"):
            left = freedom + 1 - d
            part = stats.multivariate_t(model.means_[c], cov * spread * freedom / left, df=left).logpdf(rows)
        elif kind == "spherical":
            part = stats.multivariate_t(model.means_[c], np.eye(d) * cov * spread, df=freedom).logpdf(rows)
        else:
            part = stats.t(freedom, model.means_[c], np.sqrt(cov * spread)).logpdf(rows).sum(axis=1)
        parts.append(np.log(model.weights_[c]) + part)
    return logsumexp(parts, axis=0)


def bayesian_mixture_cases(rng, mixture):
    """The starts are drawn by k-means. On this data it always finds the same groups, but in any order, and the order counts.

    Each case is therefore the result of one order, and the generator checks that every seed gives the result of its order.
    """
    x = np.round(np.vstack([
        rng.normal(0, 1, size=(40, 2)) @ np.array([[1.0, 0.5], [0.0, 0.8]]), rng.normal(0, 1, size=(30, 2)) * [0.6, 1.2] + [5, 1],
        rng.normal(0, 0.9, size=(20, 2)) + [1.5, 5.5]]), 4)
    x = x[rng.permutation(len(x))]
    new = np.round(rng.uniform(-3, 8, size=(10, 2)), 4)
    cases = []

    def run(name, kind, prior="dirichlet_process", data=x, new=new, k=3, **options):
        def fit(seed):
            return BayesianGaussianMixture(n_components=k, covariance_type=kind, weight_concentration_prior_type=prior,
                                           random_state=seed, **options).fit(data)

        fits = [fit(seed) for seed in range(25)]
        for other in fits:
            twin = next(m for m in fits if np.allclose(m.means_, other.means_, atol=1e-3))
            if not np.allclose(twin.means_, other.means_, rtol=0, atol=1e-10):
                sys.exit(f"{name}: k-means finds more than one start")
        model = fits[0]
        full = {"full": lambda v: v, "tied": lambda v: np.stack([v] * k), "diag": lambda v: np.stack([np.diag(e) for e in v]),
                "spherical": lambda v: np.stack([np.eye(data.shape[1]) * e for e in v])}[kind]
        concentration = model.weight_concentration_
        given = {key: options.get(key) for key in ("weight_concentration_prior", "mean_precision_prior",
                                                   "degrees_of_freedom_prior")}
        covariance = options.get("covariance_prior")
        cases.append({
            "name": name, "covariance": kind, "process": prior == "dirichlet_process", "components": k, "data": plain(data),
            "new": plain(new), "maxIterations": options.get("max_iter", 100), "tolerance": options.get("tol", 1e-3),
            "regularization": options.get("reg_covar", 1e-6), "concentrationPrior": given["weight_concentration_prior"],
            "meanPrecisionPrior": given["mean_precision_prior"], "freedomPrior": given["degrees_of_freedom_prior"],
            "meanPrior": plain(options.get("mean_prior")),
            "covariancePrior": None if covariance is None else plain(np.ravel(covariance)),
            "covariancePriorShape": None if covariance is None else list(np.shape(np.atleast_1d(covariance))),
            "weights": plain(model.weights_), "means": plain(model.means_),
            "covariances": plain(full(model.covariances_).ravel()), "precisions": plain(full(model.precisions_).ravel()),
            "concentration": plain(np.stack(concentration, axis=1) if isinstance(concentration, tuple) else concentration[:, None]),
            "meanPrecision": plain(model.mean_precision_),
            "freedom": plain(np.broadcast_to(model.degrees_of_freedom_, k)),
            "lowerBound": float(np.ravel(model.lower_bound_)[0]), "labels": plain(model.predict(data)),
            "predicted": plain(model.predict(new)), "probabilities": plain(model.predict_proba(new)),
            "scoreSamples": plain(model.score_samples(new)), "score": float(model.score(data)),
            "predictive": plain(predictive_log_density(model, kind, new)),
        })

    priors = {"full": [[1.5, 0.3], [0.3, 0.8]], "tied": [[1.5, 0.3], [0.3, 0.8]], "diag": [1.5, 0.8], "spherical": 1.2}
    for prior in ("dirichlet_process", "dirichlet_distribution"):
        for kind in ("full", "tied", "diag", "spherical"):
            run(f"{prior}-{kind}", kind, prior)
            run(f"{prior}-{kind}-priors", kind, prior, weight_concentration_prior=3.5, mean_precision_prior=0.4,
                mean_prior=[1.0, -0.5], degrees_of_freedom_prior=4.5, covariance_prior=np.array(priors[kind])
                if kind != "spherical" else priors[kind])
            run(f"{prior}-{kind}-three-iterations", kind, prior, max_iter=3, reg_covar=0.2)
        run(f"{prior}-one-component", "full", prior, k=1)
    constant = np.c_[x, np.full(len(x), 3.0)]
    run("constant-feature", "full", data=constant, new=np.c_[new, np.full(len(new), 3.0)], reg_covar=1e-3)
    duplicates = np.vstack([x[:45], x[:45], x[:20]])
    run("duplicates", "full", data=duplicates)
    wide = np.round(np.vstack([rng.normal(0, 1, (12, 20)), rng.normal(5, 1, (12, 20))]), 4)
    run("wide", "full", data=wide, new=np.round(wide[::4] + 0.1, 4), k=2)

    hard = np.array(mixture["seedData"])
    seeds = []
    for name, options in (("process", {}), ("process-random", {"init_params": "random"}),
                          ("distribution", {"weight_concentration_prior_type": "dirichlet_distribution"})):
        with threadpool_limits(1):
            fits = [BayesianGaussianMixture(n_components=7, covariance_type="diag", reg_covar=1e-2, max_iter=300, random_state=seed, **options)
                    .fit(hard) for seed in range(SEEDS)]
        seeds.append({"name": name, "bounds": sorted(round(float(m.lower_bound_), 6) for m in fits),
                      "used": sorted(int((m.weights_ > 0.02).sum()) for m in fits)})
    return {"cases": cases, "seeds": seeds}


def main():
    versions = check_versions()
    document = {
        "versions": versions,
        "kmeans": kmeans_cases(np.random.default_rng(11)),
        "miniBatchKMeans": mini_batch_cases(np.random.default_rng(14)),
        "dbscan": dbscan_cases(np.random.default_rng(12)),
        "pca": pca_cases(np.random.default_rng(13)),
        "gaussianMixture": gaussian_mixture_cases(np.random.default_rng(15)),
    }
    document["bayesianMixture"] = bayesian_mixture_cases(np.random.default_rng(16), document["gaussianMixture"])
    with open(OUTPUT, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(document, handle, separators=(",", ":"))
        handle.write("\n")
    for case in document["dbscan"]:
        labels = np.array(case["labels"])
        print(case["name"], "clusters", labels.max() + 1, "noise", int((labels == -1).sum()), "core", len(case["core"]))
    for case in document["kmeans"]["cases"]:
        print(case["name"], case["iterations"], round(case["inertia"], 4), sorted(set(case["labels"])))
    for key, values in document["kmeans"]["seeds"]["inertias"].items():
        print(key, values[0], values[len(values) // 2], values[-1])
    for case in document["miniBatchKMeans"]["seeds"]:
        values = case["inertias"]
        print(case["name"], values[0], values[len(values) // 2], values[-1], case["iterations"][len(values) // 2])
    for case in document["pca"]:
        print(case["name"], len(case["axes"]), case["noise"], "scores" in case)
    for case in document["gaussianMixture"]["cases"]:
        print(case["name"], round(case["lowerBound"], 5), np.bincount(case["labels"]))
    for case in document["gaussianMixture"]["seeds"]:
        values = case["bounds"]
        print(case["name"], values[0], values[len(values) // 2], values[-1], len(set(np.round(values, 3))))
    for case in document["bayesianMixture"]["cases"]:
        print(case["name"], round(case["lowerBound"], 5), np.bincount(case["labels"]), np.round(case["weights"], 3))
    for case in document["bayesianMixture"]["seeds"]:
        print(case["name"], case["bounds"][0], case["bounds"][-1], len(set(case["bounds"])), np.bincount(case["used"]))


if __name__ == "__main__":
    main()
