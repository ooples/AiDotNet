"""Reference fixtures for the classification model-family tests (issue #2809).

Writes tests/AiDotNet.Tests/ModelFamilyTests/Classification/ReferenceData/:
  datasets.json   the stored train/test splits every fixture uses
  fixtures.json   one fixture per AiDotNet classifier, keyed by type name: the reference's label for every held-out
                  row, its class probabilities where it has them, and the bounds the C# check allows, each with its
                  reason

Each fixture's "reference" is a Python expression that is evaluated here to build the reference estimator, and
the per-model C# test declares the identical string, so the two cannot drift apart.

Run with the pinned interpreter (see README-classification.md):
    python -I scripts/reference-fixtures/classification.py [fixture ...]
"""
from __future__ import annotations

import importlib
import importlib.metadata
import json
import math
import os
import platform
import sys
import warnings
from dataclasses import dataclass, field

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUT = os.path.join(ROOT, "tests", "AiDotNet.Tests", "ModelFamilyTests", "Classification", "ReferenceData")

# Pinned versions. The generator refuses to run against anything else, so a regenerated fixture always comes
# from the same reference code.
PINNED = {
    "numpy": "2.5.5",
    "scipy": "1.18.1",
    "scikit-learn": "1.10.0",
    "statsmodels": "0.15.0",
    "imbalanced-learn": "0.14.2",
    "river": "0.27.0",
    "sktime": "1.3.0",
    "lightgbm": "4.7.0",
    "ngboost": "0.6.1",
    "interpret-core": "0.7.8",
}

# Randomized references: seed 0 is the anchor every run is measured against; seeds 1..50 sample the reference's
# own spread around it. The AiDotNet test runs seeds 0..9.
ANCHOR_SEED = 0
REFERENCE_SEEDS = list(range(1, 51))

# Floating-point floor for probabilities of a reference with no solver or seed freedom: AiDotNet evaluates the
# same closed form in another operation order, so the two differ by accumulated rounding only. 1e-9 is about
# four million ulps of a probability near 1, far above that rounding and far below any algorithmic difference.
ROUNDING_FLOOR = 1e-9


# ----------------------------------------------------------------------------------------------------------
# Datasets
# ----------------------------------------------------------------------------------------------------------

def _split(X, y, test_size=0.3, seed=0):
    from sklearn.model_selection import train_test_split
    return train_test_split(X, y, test_size=test_size, random_state=seed, stratify=y)


def build_datasets():
    from sklearn.datasets import load_breast_cancer, load_diabetes, load_wine

    sets = {}
    wine = load_wine()
    Xtr, Xte, ytr, yte = _split(wine.data, wine.target)
    mean, std = Xtr.mean(axis=0), Xtr.std(axis=0)
    sets["wine_std"] = dict(
        source="UCI Wine (sklearn.datasets.load_wine): 178 rows, 13 features, 3 cultivars. Stratified 70/30 split "
               "(train_test_split random_state=0); features standardized with the training mean and population std.",
        train_x=(Xtr - mean) / std, train_y=ytr, test_x=(Xte - mean) / std, test_y=yte, classes=3)
    sets["wine_counts"] = dict(
        source="UCI Wine, same split as wine_std, raw non-negative measurements (count-like features for "
               "multinomial and complement naive Bayes).",
        train_x=Xtr, train_y=ytr, test_x=Xte, test_y=yte, classes=3)
    edges = [np.quantile(Xtr[:, j], [0.25, 0.5, 0.75]) for j in range(Xtr.shape[1])]

    def binned(X):
        return np.column_stack([np.searchsorted(edges[j], X[:, j], side="right") for j in range(X.shape[1])]).astype(float)

    sets["wine_bins"] = dict(
        source="UCI Wine, same split as wine_std, each feature cut at its training quartiles into categories 0-3.",
        train_x=binned(Xtr), train_y=ytr, test_x=binned(Xte), test_y=yte, classes=3)

    rng = np.random.RandomState(0)
    semi_y = ytr.copy()
    for c in range(3):
        rows = np.flatnonzero(ytr == c)
        hidden = rng.permutation(rows)[: int(round(0.7 * len(rows)))]
        semi_y[hidden] = -1
    sets["wine_semi"] = dict(
        source="wine_std with 70% of each class's training labels hidden (label -1), chosen by "
               "numpy RandomState(0) permutation per class.",
        train_x=sets["wine_std"]["train_x"], train_y=semi_y, test_x=sets["wine_std"]["test_x"], test_y=yte, classes=3)

    diabetes = load_diabetes()
    cuts = np.quantile(diabetes.target, [1 / 3, 2 / 3])
    yd = np.searchsorted(cuts, diabetes.target, side="right")
    Xtr, Xte, ytr, yte = _split(diabetes.data, yd)
    mean, std = Xtr.mean(axis=0), Xtr.std(axis=0)
    sets["diabetes_ordinal"] = dict(
        source="Diabetes (sklearn.datasets.load_diabetes): 442 rows, 10 features; the disease-progression target cut "
               "at its tertiles into ordered classes 0 < 1 < 2. Stratified 70/30 split (random_state=0); features "
               "standardized with the training mean and population std.",
        train_x=(Xtr - mean) / std, train_y=ytr, test_x=(Xte - mean) / std, test_y=yte, classes=3)

    from sktime.datasets import load_arrow_head
    Xtr, ytr = load_arrow_head(split="train", return_type="numpy3D")
    Xte, yte = load_arrow_head(split="test", return_type="numpy3D")
    sets["arrowhead"] = dict(
        source="UCR ArrowHead (bundled with sktime): 3 classes of arrowhead outlines as univariate series of "
               "length 251; the archive's own split, 36 train and 175 test rows.",
        train_x=Xtr[:, 0, :], train_y=ytr.astype(int), test_x=Xte[:, 0, :], test_y=yte.astype(int), classes=3)
    cancer = load_breast_cancer()
    Xtr, Xte, ytr, yte = _split(cancer.data, cancer.target)
    mean, std = Xtr.mean(axis=0), Xtr.std(axis=0)
    sets["breast_cancer_std"] = dict(
        source="Breast Cancer Wisconsin (sklearn.datasets.load_breast_cancer): 569 rows, 30 features, 2 classes, for "
               "the classifiers that are binary by design. Stratified 70/30 split (random_state=0); features "
               "standardized with the training mean and population std.",
        train_x=(Xtr - mean) / std, train_y=ytr, test_x=(Xte - mean) / std, test_y=yte, classes=2)
    return sets


# ----------------------------------------------------------------------------------------------------------
# Reference evaluation
# ----------------------------------------------------------------------------------------------------------

class UnbiasedCovariance:
    """Sample covariance (divisor n - 1), as a scikit-learn covariance_estimator. AiDotNet's QDA documents the
    unbiased per-class estimate; scikit-learn 1.10's own QDA divides by n."""

    def get_params(self, deep=True):
        return {}

    def fit(self, X, y=None):
        self.covariance_ = np.cov(X, rowvar=False, ddof=1)
        return self


class PooledWithinCovariance:
    """A scikit-learn covariance_estimator under which LDA's prior-weighted sum of class covariances is the pooled
    within-class scatter divided by n - K, the estimate AiDotNet's LDA documents (Hastie, Tibshirani and Friedman,
    ESL 4.3); scikit-learn 1.10's own LDA divides by n."""

    def __init__(self, n_samples, n_classes):
        self.n_samples, self.n_classes = n_samples, n_classes

    def get_params(self, deep=True):
        return {"n_samples": self.n_samples, "n_classes": self.n_classes}

    def fit(self, X, y=None):
        centered = X - X.mean(axis=0)
        self.covariance_ = centered.T @ centered * self.n_samples / (len(X) * (self.n_samples - self.n_classes))
        return self


def eager_one_vs_rest(classifier, classes):
    """river's OneVsRestClassifier with a learner for every class from the first row, instead of one created when
    its class is first seen: how an online one-vs-rest model starts a class's learner is the implementation's choice,
    and this is the other end of that choice."""
    import river.multiclass
    model = river.multiclass.OneVsRestClassifier(classifier)
    for c in classes:
        model.classifiers[c] = model.classifier.clone()
    return model


def namespace():
    ns = {"np": np, "UnbiasedCovariance": UnbiasedCovariance, "PooledWithinCovariance": PooledWithinCovariance,
          "eager_one_vs_rest": eager_one_vs_rest}
    for name in ["sklearn", "imblearn", "river", "sktime", "lightgbm", "ngboost", "interpret", "statsmodels"]:
        ns[name] = importlib.import_module(name)
    for sub in ["sklearn.naive_bayes", "sklearn.discriminant_analysis", "sklearn.neighbors", "sklearn.tree",
                "sklearn.ensemble", "sklearn.svm", "sklearn.linear_model", "sklearn.multiclass",
                "sklearn.calibration", "sklearn.semi_supervised", "sklearn.multioutput", "sklearn.model_selection",
                "sklearn.pipeline", "sklearn.preprocessing", "sklearn.neural_network", "imblearn.ensemble", "river.tree", "river.forest",
                "river.naive_bayes", "river.multiclass", "river.linear_model", "river.optim", "sktime.classification.kernel_based", "sktime.classification.interval_based",
                "ngboost.distns", "interpret.glassbox", "statsmodels.miscmodels.ordinal_model"]:
        importlib.import_module(sub)

    class GlorotMLPClassifier(ns["sklearn"].neural_network.MLPClassifier):
        """MLPClassifier started as AiDotNet's domain-adaptation networks start: Glorot-uniform weights with bound
        sqrt(6 / (fan_in + fan_out)) for every activation (scikit-learn narrows it to sqrt(2 / ...) for logistic) and
        zero biases (scikit-learn draws them too). Only the starting point changes; training is scikit-learn's."""

        def _init_coef(self, fan_in, fan_out, dtype):
            bound = np.sqrt(6.0 / (fan_in + fan_out))
            coef = self._random_state.uniform(-bound, bound, (fan_in, fan_out)).astype(dtype, copy=False)
            return coef, np.zeros(fan_out, dtype=dtype)

    ns["GlorotMLPClassifier"] = GlorotMLPClassifier
    return ns


@dataclass
class Spec:
    fixture: str
    aidotnet_type: str
    reference: str
    dataset: str = "wine_std"
    adapter: str = "sklearn"
    # Randomized reference: run over ANCHOR_SEED and REFERENCE_SEEDS with this parameter set to each seed.
    seed_param: str | None = None
    # Deterministic reference: other solvers or settings that reach the same estimator; their spread is the bound.
    alternatives: list[str] = field(default_factory=list)
    alternatives_reason: str = ""
    # Probabilities: compared unless this names why not.
    no_probabilities: str | None = None
    notes: str = ""
    # Online references: the training split is streamed this many times, in order.
    epochs: int = 1


class Fitted:
    """Uniform predict/predict_proba over the adapters."""

    def __init__(self, labels, proba):
        self.labels = np.asarray(labels).astype(int)
        self.proba = None if proba is None else np.asarray(proba, dtype=float)


def fit_predict(spec: Spec, expr: str, data, seed=None) -> Fitted:
    ns = namespace()
    Xtr, ytr, Xte = data["train_x"], data["train_y"], data["test_x"]
    ns["X"], ns["y"] = Xtr, ytr
    if seed is not None and spec.seed_param == "cv":
        # The cross-validation partition is the reference's only randomness: ten shuffled stratified partitions.
        expr = expr.replace("cv=5", f"cv=sklearn.model_selection.StratifiedKFold(5, shuffle=True, random_state={seed})")
    est = eval(expr, ns)
    if seed is not None and spec.seed_param and spec.seed_param != "cv":
        if spec.adapter in ("river",):
            est = eval(expr.rstrip(")") + ("" if expr.endswith("()") else ", ") + f"{spec.seed_param}={seed})", ns)
        else:
            est.set_params(**{spec.seed_param: seed})

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if spec.adapter == "sklearn":
            est.fit(Xtr, ytr)
            proba = est.predict_proba(Xte) if hasattr(est, "predict_proba") and not spec.no_probabilities else None
            return Fitted(est.predict(Xte), proba)
        if spec.adapter == "sktime":
            est.fit(Xtr[:, None, :], ytr)
            proba = est.predict_proba(Xte[:, None, :]) if not spec.no_probabilities else None
            return Fitted(est.predict(Xte[:, None, :]), proba)
        if spec.adapter == "river":
            for _ in range(spec.epochs):
                for row, label in zip(Xtr, ytr):
                    est.learn_one({j: float(v) for j, v in enumerate(row)}, int(label))
            proba = []
            for row in Xte:
                p = est.predict_proba_one({j: float(v) for j, v in enumerate(row)})
                proba.append([p.get(c, 0.0) for c in range(data["classes"])])
            proba = np.array(proba)
            labels = [est.predict_one({j: float(v) for j, v in enumerate(row)}) for row in Xte]
            return Fitted(labels, None if spec.no_probabilities else proba)
        if spec.adapter == "ordered_model":
            # statsmodels OrderedModel is constructed on the training data: the expression names it X and y. An
            # expression that is already a fitted result (an alternative optimizer) is used as it is.
            result = est if hasattr(est, "params") else est.fit(method="bfgs", disp=False, maxiter=10000, gtol=1e-10)
            proba = result.model.predict(result.params, exog=Xte)
            return Fitted(proba.argmax(axis=1), proba)
        if spec.adapter in ("onehot_multioutput", "onehot_chain"):
            # The meta-estimator fits one binary estimator per class on the one-hot label matrix (a chain also
            # passes each earlier label on); the label is the class whose estimator gives the largest probability,
            # and the probabilities are those per-class positive probabilities, not renormalized.
            onehot = (ytr[:, None] == np.arange(data["classes"])[None, :]).astype(int)
            est.fit(Xtr, onehot)
            proba = est.predict_proba(Xte)
            if isinstance(proba, list):
                proba = np.column_stack([p[:, 1] for p in proba])
            return Fitted(proba.argmax(axis=1), proba)
        if spec.adapter == "ordinal_ridge":
            # Ridge regression on the ordered labels. The two borders between the three grades are those with the fewest
            # training errors, found by trying every ordered pair of places between neighbouring predictions; of
            # equally good pairs, the lowest upper and then the lowest lower border. A border lies midway between its
            # neighbours, or one grade outside all predictions.
            assert data["classes"] == 3
            est.fit(Xtr, ytr)
            order = np.argsort(est.predict(Xtr), kind="stable")
            fitted, grades = est.predict(Xtr)[order], ytr[order]
            n = len(fitted)
            wrong = [np.concatenate([[0], np.cumsum(grades != c)]) for c in range(3)]
            places = [k for k in range(n + 1) if k in (0, n) or fitted[k] > fitted[k - 1]]
            _, upper, lower = min(
                (wrong[0][i] + wrong[1][j] - wrong[1][i] + wrong[2][n] - wrong[2][j], j, i)
                for j in places for i in places if i <= j)
            thresholds = np.array([
                fitted[0] - 1 if k == 0 else fitted[-1] + 1 if k == n else (fitted[k - 1] + fitted[k]) / 2
                for k in (lower, upper)])
            labels = (est.predict(Xte)[:, None] > thresholds[None, :]).sum(axis=1)
            return Fitted(labels, None)
    raise ValueError(spec.adapter)


def disagreements(a, b):
    return int(np.sum(np.asarray(a) != np.asarray(b)))


def vote(label_rows, classes):
    counts = np.zeros((label_rows.shape[1], classes), dtype=int)
    for row in label_rows:
        counts[np.arange(len(row)), row] += 1
    return counts.argmax(axis=1)


def make_fixture(spec: Spec, data, versions):
    fixture = {
        "fixture": spec.fixture,
        "aidotnet_type": spec.aidotnet_type,
        "reference": spec.reference,
        "dataset": spec.dataset,
        "generator": "scripts/reference-fixtures/classification.py",
        "versions": versions,
    }
    if spec.notes:
        fixture["notes"] = spec.notes
    if spec.epochs != 1:
        fixture["stream_epochs"] = spec.epochs
    k = data["classes"]

    if spec.seed_param:
        # The anchor is the reference's seed-0 run; seeds 1..50 (the anchor excluded) sample how far a fresh
        # reference run lands from it. AiDotNet's seeds 0..9 are measured against the same anchor, and their median
        # must lie within the 5th..95th percentile of this sample.
        anchor = fit_predict(spec, spec.reference, data, ANCHOR_SEED)
        runs = [fit_predict(spec, spec.reference, data, seed) for seed in REFERENCE_SEEDS]
        per_seed = [disagreements(anchor.labels, r.labels) for r in runs]
        low, high = np.percentile(per_seed, [5, 95])
        source = ("cross-validation partition StratifiedKFold(5, shuffle=True, random_state=s)"
                  if spec.seed_param == "cv" else f"{spec.seed_param}=s")
        fixture["labels"] = {
            "mode": "seed_spread",
            "expected": np.asarray(anchor.labels).tolist(),
            "anchor_seed": ANCHOR_SEED,
            "reference_seeds": list(REFERENCE_SEEDS),
            "per_seed_disagreements": [int(v) for v in per_seed],
            "reason": f"Anchor: the reference's labels with {source.replace('=s', f'={ANCHOR_SEED}')}. "
                      f"Over seeds s = {REFERENCE_SEEDS[0]}..{REFERENCE_SEEDS[-1]}, a reference run differs from the anchor on "
                      f"{min(per_seed)}..{max(per_seed)} rows; the 5th..95th percentile is {low:g}..{high:g}.",
        }
        per_seed_p = ([float(np.abs(np.asarray(r.proba) - np.asarray(anchor.proba)).max(axis=1).mean()) for r in runs]
                      if anchor.proba is not None else [])
        if max(per_seed) == 0 and max(per_seed_p, default=0.0) == 0.0:
            # The seed changes nothing on this data: every run equals the anchor bit for bit, so the reference has
            # no seed freedom here and is checked as an exact answer (a 0..0 percentile range would reject even
            # floating-point rounding of the same algorithm).
            fixture["labels"] = {
                "mode": "exact", "expected": np.asarray(anchor.labels).tolist(), "max_disagreements": 0,
                "reason": f"The reference's {spec.seed_param} changes nothing on this data: runs with seeds "
                          f"{ANCHOR_SEED}..{REFERENCE_SEEDS[-1]} are identical, so its answer is unique and every "
                          "held-out label must match.",
            }
            if anchor.proba is not None:
                fixture["probabilities"] = {
                    "expected": np.asarray(anchor.proba).tolist(), "statistic": "max_abs", "tolerance": ROUNDING_FLOOR,
                    "reason": f"Floating-point rounding only: the reference's runs over seeds {ANCHOR_SEED}.."
                              f"{REFERENCE_SEEDS[-1]} are identical; {ROUNDING_FLOOR:g} is far above double rounding "
                              "of the same computation and far below any algorithmic difference.",
                }
            else:
                fixture["probabilities_omitted_reason"] = (spec.no_probabilities
                                                           or "The reference exposes no predict_proba.")
            return fixture
        if anchor.proba is not None:
            plow, phigh = np.percentile(per_seed_p, [5, 95])
            fixture["probabilities"] = {
                "expected": np.asarray(anchor.proba).tolist(),
                "statistic": "mean_row_max_abs",
                "per_seed": per_seed_p,
                "reason": f"Anchor: the reference's seed-{ANCHOR_SEED} probabilities. Over held-out rows, the mean of each "
                          f"row's largest class-probability difference between a reference run (seeds "
                          f"{REFERENCE_SEEDS[0]}..{REFERENCE_SEEDS[-1]}) and the anchor; its 5th..95th percentile is "
                          f"{plow:.6g}..{phigh:.6g}.",
            }
        else:
            fixture["probabilities_omitted_reason"] = spec.no_probabilities or "The reference exposes no predict_proba."
    else:
        ref = fit_predict(spec, spec.reference, data)
        alts = [(expr, fit_predict(spec, expr, data)) for expr in spec.alternatives]
        spread = [disagreements(ref.labels, a.labels) for _, a in alts]
        bound = max(spread) if spread else 0
        if alts:
            reason = (f"{spec.alternatives_reason} Label differences from the reference: "
                      + "; ".join(f"{e} -> {d}" for (e, _), d in zip(alts, spread)) + ".")
        else:
            reason = ("The reference has no solver or seed freedom on this data, so its answer is unique and every "
                      "held-out label must match.")
        fixture["labels"] = {"mode": "solver_spread" if alts else "exact", "expected": ref.labels.tolist(),
                             "max_disagreements": int(bound), "reason": reason}
        if ref.proba is not None:
            diffs = [float(np.abs(ref.proba - a.proba).max()) for _, a in alts if a.proba is not None]
            tol = max(diffs + [ROUNDING_FLOOR])
            if diffs and max(diffs) > ROUNDING_FLOOR:
                preason = (f"{spec.alternatives_reason} Largest class-probability difference between the reference "
                           f"and those settings: " + ", ".join(f"{d:.3g}" for d in diffs) + ".")
            else:
                preason = ("Floating-point rounding only: the reference has no solver or seed freedom here"
                           + (f" (its alternatives differ by at most {max(diffs):.3g})" if diffs else "")
                           + f"; {ROUNDING_FLOOR:g} is far above double rounding of the same closed form and far "
                             f"below any algorithmic difference.")
            fixture["probabilities"] = {"expected": ref.proba.tolist(), "statistic": "max_abs", "tolerance": tol,
                                        "reason": preason}
        else:
            fixture["probabilities_omitted_reason"] = spec.no_probabilities or "The reference exposes no predict_proba."
    return fixture


# ----------------------------------------------------------------------------------------------------------
# The registry: one entry per concrete AiDotNet IClassifier<T>.
# ----------------------------------------------------------------------------------------------------------

def T(ns, name):
    return f"AiDotNet.Classification.{ns}.{name}`1"


SPECS: list[Spec] = []


def spec(**kw):
    SPECS.append(Spec(**kw))


GNB = "sklearn.naive_bayes.GaussianNB(var_smoothing=0.0)"
LDA_WINE = ("sklearn.discriminant_analysis.LinearDiscriminantAnalysis(solver='lsqr', "
            "covariance_estimator=PooledWithinCovariance(n_samples=124, n_classes=3))")
# Naive Bayes
spec(fixture="GaussianNaiveBayes", aidotnet_type=T("NaiveBayes", "GaussianNaiveBayes"),
     reference="sklearn.naive_bayes.GaussianNB(var_smoothing=0.0)")
spec(fixture="MultinomialNaiveBayes", aidotnet_type=T("NaiveBayes", "MultinomialNaiveBayes"),
     reference="sklearn.naive_bayes.MultinomialNB(alpha=1.0)", dataset="wine_counts")
spec(fixture="ComplementNaiveBayes", aidotnet_type=T("NaiveBayes", "ComplementNaiveBayes"),
     reference="sklearn.naive_bayes.ComplementNB(alpha=1.0, norm=False)", dataset="wine_counts")
spec(fixture="BernoulliNaiveBayes", aidotnet_type=T("NaiveBayes", "BernoulliNaiveBayes"),
     reference="sklearn.naive_bayes.BernoulliNB(alpha=1.0, binarize=0.0)")
spec(fixture="CategoricalNaiveBayes", aidotnet_type=T("NaiveBayes", "CategoricalNaiveBayes"),
     reference="sklearn.naive_bayes.CategoricalNB(alpha=1.0)", dataset="wine_bins")

# Discriminant analysis and neighbours
spec(fixture="LinearDiscriminantAnalysis", aidotnet_type=T("DiscriminantAnalysis", "LinearDiscriminantAnalysis"),
     reference=LDA_WINE,
     alternatives=[LDA_WINE.replace("solver='lsqr'", "solver='eigen'")],
     alternatives_reason="The eigen solver computes the same discriminant by another factorization.",
     notes="The pooled covariance is the within-class scatter over n - K (124 - 3), the estimate AiDotNet documents.")
spec(fixture="QuadraticDiscriminantAnalysis", aidotnet_type=T("DiscriminantAnalysis", "QuadraticDiscriminantAnalysis"),
     reference="sklearn.discriminant_analysis.QuadraticDiscriminantAnalysis(solver='eigen', reg_param=0.0, "
               "covariance_estimator=UnbiasedCovariance())",
     notes="Each class covariance is the sample covariance over n_c - 1, the estimate AiDotNet documents.")
spec(fixture="KNeighborsClassifier", aidotnet_type=T("Neighbors", "KNeighborsClassifier"),
     reference="sklearn.neighbors.KNeighborsClassifier(n_neighbors=5, weights='uniform')",
     alternatives=["sklearn.neighbors.KNeighborsClassifier(n_neighbors=5, weights='uniform', algorithm='brute')",
                   "sklearn.neighbors.KNeighborsClassifier(n_neighbors=5, weights='uniform', algorithm='kd_tree')",
                   "sklearn.neighbors.KNeighborsClassifier(n_neighbors=5, weights='uniform', algorithm='ball_tree')"],
     alternatives_reason="Brute force, k-d tree and ball tree search order equidistant neighbours differently.")

# Trees and forests
spec(fixture="DecisionTreeClassifier", aidotnet_type=T("Trees", "DecisionTreeClassifier"),
     reference="sklearn.tree.DecisionTreeClassifier(criterion='gini', max_depth=3)", seed_param="random_state")
spec(fixture="RandomForestClassifier", aidotnet_type=T("Ensemble", "RandomForestClassifier"),
     reference="sklearn.ensemble.RandomForestClassifier(n_estimators=100, max_features='sqrt', bootstrap=True)",
     seed_param="random_state")
spec(fixture="ExtraTreesClassifier", aidotnet_type=T("Ensemble", "ExtraTreesClassifier"),
     reference="sklearn.ensemble.ExtraTreesClassifier(n_estimators=100, max_features='sqrt', bootstrap=False)",
     seed_param="random_state")
spec(fixture="AdaBoostClassifier", aidotnet_type=T("Ensemble", "AdaBoostClassifier"),
     reference="sklearn.ensemble.AdaBoostClassifier(n_estimators=50, learning_rate=1.0)",
     seed_param="random_state")
spec(fixture="GradientBoostingClassifier", aidotnet_type=T("Ensemble", "GradientBoostingClassifier"),
     reference="sklearn.ensemble.GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3)",
     seed_param="random_state")
spec(fixture="HistGradientBoostingClassifier", aidotnet_type=T("Boosting", "HistGradientBoostingClassifier"),
     reference="sklearn.ensemble.HistGradientBoostingClassifier(max_iter=100, learning_rate=0.1, max_depth=6, "
               "min_samples_leaf=20, l2_regularization=0.0, max_bins=255, early_stopping=False)",
     seed_param="random_state",
     no_probabilities="AiDotNet's HistGradientBoostingClassifier exposes no class probabilities; labels are compared.")
spec(fixture="DARTClassifier", aidotnet_type=T("Boosting", "DARTClassifier"),
     reference="lightgbm.LGBMClassifier(boosting_type='dart', n_estimators=100, learning_rate=0.1, drop_rate=0.1, "
               "max_depth=3, num_leaves=8, min_child_samples=1, verbose=-1)",
     seed_param="random_state")
spec(fixture="NGBoostClassifier", aidotnet_type=T("Boosting", "NGBoostClassifier"),
     reference="ngboost.NGBClassifier(Dist=ngboost.distns.k_categorical(3), n_estimators=500, learning_rate=0.01, "
               "minibatch_frac=0.5, verbose=False)",
     dataset="diabetes_ordinal", seed_param="random_state",
     notes="On Wine the categorical natural gradient diverges for the reference itself (the Fisher information "
           "is singular once a class probability reaches 0 or 1 on separable data), so the overlapping Diabetes "
           "tertile classes are used.")
spec(fixture="ExplainableBoostingClassifier", aidotnet_type=T("Boosting", "ExplainableBoostingClassifier"),
     reference="interpret.glassbox.ExplainableBoostingClassifier(interactions=0, n_jobs=1)",
     dataset="breast_cancer_std", seed_param="random_state",
     notes="AiDotNet's EBM is binary by design (it refuses more than two classes), so it is checked on a "
           "two-class dataset.")

# Imbalanced-learn ensembles
spec(fixture="BalancedBaggingClassifier", aidotnet_type=T("ImbalancedEnsemble", "BalancedBaggingClassifier"),
     reference="imblearn.ensemble.BalancedBaggingClassifier(n_estimators=10)", seed_param="random_state",
     no_probabilities="AiDotNet's BalancedBaggingClassifier exposes no class probabilities; labels are compared.")
spec(fixture="BalancedRandomForestClassifier", aidotnet_type=T("ImbalancedEnsemble", "BalancedRandomForestClassifier"),
     reference="imblearn.ensemble.BalancedRandomForestClassifier(n_estimators=100, sampling_strategy='auto', "
               "replacement=False, bootstrap=True)",
     seed_param="random_state",
     no_probabilities="AiDotNet's BalancedRandomForestClassifier exposes no class probabilities; labels are compared.")
spec(fixture="EasyEnsembleClassifier", aidotnet_type=T("ImbalancedEnsemble", "EasyEnsembleClassifier"),
     reference="imblearn.ensemble.EasyEnsembleClassifier(n_estimators=10)", dataset="breast_cancer_std",
     seed_param="random_state",
     no_probabilities="AiDotNet's EasyEnsembleClassifier exposes no class probabilities; labels are compared.",
     notes="AiDotNet's EasyEnsembleClassifier is binary by design (it refuses more than two classes), so it is "
           "checked on a two-class dataset.")

# Meta-estimators
spec(fixture="BaggingClassifier", aidotnet_type=T("Meta", "BaggingClassifier"),
     reference=f"sklearn.ensemble.BaggingClassifier(estimator={GNB}, n_estimators=10, max_samples=1.0, "
               "max_features=1.0, bootstrap=True)",
     seed_param="random_state")
spec(fixture="OneVsRestClassifier", aidotnet_type=T("Meta", "OneVsRestClassifier"),
     reference=f"sklearn.multiclass.OneVsRestClassifier({GNB})")
spec(fixture="OneVsOneClassifier", aidotnet_type=T("Meta", "OneVsOneClassifier"),
     reference=f"sklearn.multiclass.OneVsOneClassifier({GNB})",
     no_probabilities="scikit-learn's OneVsOneClassifier exposes no predict_proba.")
_cal = f"sklearn.calibration.CalibratedClassifierCV(estimator={GNB}, method='isotonic', cv=5, ensemble=False)"
spec(fixture="CalibratedClassifier", aidotnet_type=T("Calibration", "CalibratedClassifier"),
     reference=_cal, seed_param="cv")
_stack = (f"sklearn.ensemble.StackingClassifier(estimators=[('gnb', {GNB})], "
          "final_estimator=sklearn.neighbors.KNeighborsClassifier(n_neighbors=5), cv=5, stack_method='predict_proba')")
spec(fixture="StackingClassifier", aidotnet_type=T("Meta", "StackingClassifier"),
     reference=_stack, seed_param="cv",
     notes="k-nearest neighbours as the final estimator: the out-of-fold naive Bayes probabilities on Wine are mostly "
           "0 or 1, so a naive Bayes final estimator sees near-zero-variance columns where its variance floor, not "
           "the stacking, decides the answer.")
spec(fixture="VotingClassifier", aidotnet_type=T("Meta", "VotingClassifier"),
     reference=f"sklearn.ensemble.VotingClassifier(estimators=[('gnb', {GNB}), "
               f"('lda', {LDA_WINE}), "
               "('knn', sklearn.neighbors.KNeighborsClassifier())], voting='soft')")
spec(fixture="ClassifierChain", aidotnet_type=T("Meta", "ClassifierChain"),
     reference="sklearn.multioutput.ClassifierChain(sklearn.neighbors.KNeighborsClassifier(n_neighbors=5), "
               "order=[0, 1, 2], chain_method='predict')",
     notes="k-nearest neighbours as the base estimator: Gaussian naive Bayes meets a zero-variance chained label "
           "column, where its variance floor (scikit-learn adds 1e-9 times the largest variance, AiDotNet clamps at "
           "1e-9) decides the answer instead of the chain.",
     adapter="onehot_chain")
spec(fixture="MultiOutputClassifier", aidotnet_type=T("Meta", "MultiOutputClassifier"),
     reference=f"sklearn.multioutput.MultiOutputClassifier({GNB})", adapter="onehot_multioutput")

# Support vector machines
spec(fixture="SupportVectorClassifier", aidotnet_type=T("SVM", "SupportVectorClassifier"),
     reference="sklearn.svm.SVC(C=1.0, kernel='rbf', gamma='scale', tol=0.001)",
     no_probabilities="The reference is configured with probability=False (scikit-learn's default, matching AiDotNet's SVMOptions.Probability = false), so it has no predict_proba; labels are compared.")
spec(fixture="NuSupportVectorClassifier", aidotnet_type=T("SVM", "NuSupportVectorClassifier"),
     reference="sklearn.svm.NuSVC(nu=0.5, kernel='rbf', gamma='scale', tol=0.001)",
     no_probabilities="The reference is configured with probability=False (scikit-learn's default, matching AiDotNet's SVMOptions.Probability = false), so it has no predict_proba; labels are compared.")
spec(fixture="LinearSupportVectorClassifier", aidotnet_type=T("SVM", "LinearSupportVectorClassifier"),
     reference="sklearn.svm.LinearSVC(C=1.0, max_iter=100000, tol=1e-06)",
     seed_param="random_state")

# Linear models
spec(fixture="RidgeClassifier", aidotnet_type=T("Linear", "RidgeClassifier"),
     reference="sklearn.linear_model.RidgeClassifier(alpha=1.0, solver='svd')",
     alternatives=["sklearn.linear_model.RidgeClassifier(alpha=1.0, solver='cholesky')",
                   "sklearn.linear_model.RidgeClassifier(alpha=1.0, solver='lsqr', tol=1e-10)"],
     alternatives_reason="Cholesky and LSQR solve the same ridge system.",
     no_probabilities="scikit-learn's RidgeClassifier exposes no predict_proba.")
spec(fixture="SGDClassifier", aidotnet_type=T("Linear", "SGDClassifier"),
     reference="sklearn.linear_model.SGDClassifier(loss='hinge', penalty='l2', alpha=0.0001, "
               "learning_rate='constant', eta0=0.01, max_iter=1000, tol=None)",
     seed_param="random_state",
     no_probabilities="scikit-learn's SGDClassifier with hinge loss exposes no predict_proba.")
spec(fixture="PassiveAggressiveClassifier", aidotnet_type=T("Linear", "PassiveAggressiveClassifier"),
     reference="sklearn.linear_model.SGDClassifier(loss='hinge', penalty=None, learning_rate='pa1', eta0=1.0, "
               "max_iter=1000, tol=None)",
     seed_param="random_state",
     no_probabilities="The passive-aggressive reference (hinge loss) exposes no predict_proba.")
spec(fixture="PerceptronClassifier", aidotnet_type=T("Linear", "PerceptronClassifier"),
     reference="sklearn.linear_model.Perceptron(max_iter=1000, tol=None)",
     seed_param="random_state",
     no_probabilities="scikit-learn's Perceptron exposes no predict_proba.")

# Online learners
spec(fixture="HoeffdingTreeClassifier", aidotnet_type=T("Online", "HoeffdingTreeClassifier"),
     reference="river.tree.HoeffdingTreeClassifier(grace_period=50, delta=0.01, tau=0.05, max_depth=20, "
               "leaf_prediction='mc')",
     adapter="river", epochs=20,
     notes="The training split is streamed 20 times in order (2480 samples): a Hoeffding tree splits only once "
           "the Hoeffding bound separates the best two splits, which 124 samples never do.",
     no_probabilities="AiDotNet's HoeffdingTreeClassifier exposes no class probabilities; labels are compared.")
spec(fixture="AdaptiveRandomForestClassifier", aidotnet_type=T("Online", "AdaptiveRandomForestClassifier"),
     reference="river.forest.ARFClassifier(n_models=10, lambda_value=6, grace_period=200, delta=1e-07, tau=0.05, "
               "max_depth=20)",
     adapter="river", seed_param="seed",
     no_probabilities="AiDotNet's AdaptiveRandomForestClassifier exposes no class probabilities; labels are compared.")
spec(fixture="OnlineNaiveBayesClassifier", aidotnet_type=T("Online", "OnlineNaiveBayesClassifier"),
     reference=GNB,
     notes="Gaussian naive Bayes kept from running sums is the batch model on the same rows; scikit-learn's "
           "GaussianNB (whose fit is one partial_fit) is the reference because river's adds 1e-9 to every density.")

spec(fixture="OnlineSGDClassifier", aidotnet_type="AiDotNet.OnlineLearning.OnlineSGDClassifier`1",
     reference="river.multiclass.OneVsRestClassifier(river.linear_model.LogisticRegression("
               "optimizer=river.optim.SGD(0.01), l2=0.0001))",
     alternatives=["eager_one_vs_rest(river.linear_model.LogisticRegression(optimizer=river.optim.SGD(0.01), "
                   "l2=0.0001), classes=[0, 1, 2])"],
     alternatives_reason="The same one-vs-rest logistic SGD with every class's learner started at the first row "
                         "rather than when its class is first seen; where a class's learner starts is not fixed by "
                         "the algorithm (river starts it at zero on first sight; AiDotNet, which keeps one learner "
                         "while two classes are known, starts the second class as that learner's negation).",
     adapter="river")
spec(fixture="OnlinePassiveAggressiveClassifier", aidotnet_type="AiDotNet.OnlineLearning.OnlinePassiveAggressiveClassifier`1",
     reference="river.multiclass.OneVsRestClassifier(river.linear_model.PAClassifier(C=1.0, mode=1))",
     adapter="river",
     no_probabilities="AiDotNet's OnlinePassiveAggressiveClassifier exposes no class probabilities; labels are compared.")

# Ordinal
_om = "statsmodels.miscmodels.ordinal_model.OrderedModel(y, X, distr='logit')"
_om_alts = [_om + ".fit(method='newton', disp=False)", _om + ".fit(method='lbfgs', disp=False)",
            _om + ".fit(method='bfgs', disp=False)"]
_om_reason = ("The same maximum-likelihood fit reached by statsmodels' own optimizers at their default stopping "
              "tolerances (Newton, L-BFGS, BFGS) instead of BFGS at gtol=1e-10.")
spec(fixture="OrdinalLogisticRegression", aidotnet_type=T("Ordinal", "OrdinalLogisticRegression"),
     reference=_om, dataset="diabetes_ordinal", adapter="ordered_model",
     alternatives=_om_alts, alternatives_reason=_om_reason)
spec(fixture="OrdinalRegression", aidotnet_type="AiDotNet.Classification.OrdinalRegression`1",
     reference=_om, dataset="diabetes_ordinal", adapter="ordered_model",
     alternatives=_om_alts, alternatives_reason=_om_reason)
spec(fixture="OrdinalRidgeRegression", aidotnet_type=T("Ordinal", "OrdinalRidgeRegression"),
     reference="sklearn.linear_model.Ridge(alpha=1.0)", dataset="diabetes_ordinal", adapter="ordinal_ridge",
     alternatives=["sklearn.linear_model.Ridge(alpha=1.0, solver='cholesky')",
                   "sklearn.linear_model.Ridge(alpha=1.0, solver='svd')"],
     alternatives_reason="Cholesky and SVD solve the same ridge system.",
     no_probabilities="A ridge regression with borders between the grades defines no class probabilities; labels "
                      "are compared.")

# Semi-supervised
spec(fixture="LabelPropagation", aidotnet_type=T("SemiSupervised", "LabelPropagation"),
     reference="sklearn.semi_supervised.LabelPropagation(kernel='rbf', gamma=0.1, max_iter=1000, tol=0.001)",
     dataset="wine_semi")
spec(fixture="LabelSpreading", aidotnet_type=T("SemiSupervised", "LabelSpreading"),
     reference="sklearn.semi_supervised.LabelSpreading(kernel='rbf', gamma=0.1, alpha=0.2, max_iter=1000, tol=0.001)",
     dataset="wine_semi")
spec(fixture="SelfTrainingClassifier", aidotnet_type=T("SemiSupervised", "SelfTrainingClassifier"),
     reference=f"sklearn.semi_supervised.SelfTrainingClassifier({GNB}, threshold=0.75, max_iter=10)",
     dataset="wine_semi",
     no_probabilities="AiDotNet's SelfTrainingClassifier exposes no class probabilities; labels are compared.")

# Time-series classifiers (sktime)
spec(fixture="RocketClassifier", aidotnet_type=T("TimeSeries", "RocketClassifier"),
     reference="sktime.classification.kernel_based.RocketClassifier(num_kernels=10000)",
     dataset="arrowhead", adapter="sktime", seed_param="random_state",
     no_probabilities="sktime's RocketClassifier ends in RidgeClassifierCV, whose predict_proba is a one-hot vote.")
spec(fixture="MiniRocketClassifier", aidotnet_type=T("TimeSeries", "MiniRocketClassifier"),
     reference="sktime.classification.kernel_based.RocketClassifier(num_kernels=10000, rocket_transform='minirocket')",
     dataset="arrowhead", adapter="sktime", seed_param="random_state",
     no_probabilities="sktime's RocketClassifier ends in RidgeClassifierCV, whose predict_proba is a one-hot vote.")
spec(fixture="TimeSeriesForestClassifier", aidotnet_type=T("TimeSeries", "TimeSeriesForestClassifier"),
     reference="sktime.classification.interval_based.TimeSeriesForestClassifier(n_estimators=200)",
     dataset="arrowhead", adapter="sktime", seed_param="random_state",
     no_probabilities="AiDotNet's TimeSeriesForestClassifier exposes no class probabilities; labels are compared.")

# Deep domain adaptation. Trained without target-domain data each method is its source classifier alone: one hidden
# layer, softmax cross-entropy, minibatch SGD with heavy-ball momentum and L2 on the weights (not the biases). That is
# MLPClassifier with nesterovs_momentum=False, started from AiDotNet's initialisation (GlorotMLPClassifier above). sklearn adds alpha * W / batch to the batch-mean gradient where AiDotNet
# adds WeightDecay * W, so alpha = WeightDecay * BatchSize (5e-4 * 32 = 0.016). The random draws themselves differ,
# which is seed freedom, so the bound is the reference's own seed spread.
spec(fixture="DeepCoralClassifier", aidotnet_type="AiDotNet.TransferLearning.DomainAdaptation.DeepCoralClassifier`1",
     reference="GlorotMLPClassifier(hidden_layer_sizes=(32,), activation='relu', solver='sgd', learning_rate='constant', learning_rate_init=0.01, momentum=0.9, nesterovs_momentum=False, alpha=0.016, batch_size=32, max_iter=100, shuffle=True, tol=0.0, n_iter_no_change=101)",
     seed_param="random_state",
     notes="Source-only Deep CORAL (Sun and Saenko 2016) is its ReLU source network; WeightDecay 5e-4 x BatchSize 32.")
spec(fixture="DeepAdaptationNetwork", aidotnet_type="AiDotNet.TransferLearning.DomainAdaptation.DeepAdaptationNetwork`1",
     reference="GlorotMLPClassifier(hidden_layer_sizes=(32,), activation='relu', solver='sgd', learning_rate='constant', learning_rate_init=0.01, momentum=0.9, nesterovs_momentum=False, alpha=0.016, batch_size=32, max_iter=100, shuffle=True, tol=0.0, n_iter_no_change=101)",
     seed_param="random_state",
     notes="Source-only DAN (Long et al. 2015) is its ReLU source network; WeightDecay 5e-4 x BatchSize 32.")
spec(fixture="DomainAdversarialNeuralNetwork",
     aidotnet_type="AiDotNet.TransferLearning.DomainAdaptation.DomainAdversarialNeuralNetwork`1",
     reference="GlorotMLPClassifier(hidden_layer_sizes=(32,), activation='logistic', solver='sgd', learning_rate='constant', learning_rate_init=0.01, momentum=0.9, nesterovs_momentum=False, alpha=0.0, batch_size=32, max_iter=100, shuffle=True, tol=0.0, n_iter_no_change=101)",
     seed_param="random_state",
     notes="Source-only DANN (Ganin et al. 2016) is its sigmoid source network; the test sets LearningRateDecayAlpha=0, "
           "which makes the annealed rate the constant learning_rate_init, and DANN's WeightDecay is 0.")


# ----------------------------------------------------------------------------------------------------------

def versions():
    found = {}
    for dist, want in PINNED.items():
        have = importlib.metadata.version(dist)
        if have != want:
            raise SystemExit(f"{dist} {have} is installed; the fixtures are pinned to {want}.")
        found[dist] = have
    found["python"] = platform.python_version()
    return found


def to_jsonable(d):
    out = {}
    for key, value in d.items():
        if isinstance(value, np.ndarray):
            value = value.tolist()
        out[key] = value
    return out


def main(argv):
    v = versions()
    os.makedirs(OUT, exist_ok=True)
    sets = build_datasets()
    serial = {name: to_jsonable(s) for name, s in sets.items()}
    with open(os.path.join(OUT, "datasets.json"), "w", newline="\n") as f:
        json.dump({"generator": "scripts/reference-fixtures/classification.py", "versions": v, **serial}, f)
        f.write("\n")
    wanted = set(argv)
    failed = []
    fixtures_path = os.path.join(OUT, "fixtures.json")
    fixtures = {}
    if wanted and os.path.exists(fixtures_path):
        with open(fixtures_path) as f:
            fixtures = json.load(f)["fixtures"]
    for s in SPECS:
        if wanted and s.fixture not in wanted:
            continue
        try:
            fixture = make_fixture(s, sets[s.dataset], v)
        except Exception as error:  # report every failing reference, then fail the run
            failed.append(s.fixture)
            print(f"{s.fixture:36s} FAILED: {type(error).__name__}: {error}")
            continue
        fixtures[s.fixture] = fixture
        lab = fixture["labels"]
        spread = (f"p5..p95={np.percentile(lab['per_seed_disagreements'], 5):g}..{np.percentile(lab['per_seed_disagreements'], 95):g}"
                  if lab["mode"] == "seed_spread" else f"bound={lab['max_disagreements']}")
        print(f"{s.fixture:36s} {lab['mode']:13s} {spread:16s} "
              f"acc={np.mean(np.array(lab['expected']) == sets[s.dataset]['test_y']):.3f} "
              f"ptol={fixture.get('probabilities', {}).get('tolerance', float('nan')):.3g}")
    ordered = {name: fixtures[name] for name in sorted(fixtures)}
    with open(fixtures_path, "w", newline="\n") as f:
        json.dump({"generator": "scripts/reference-fixtures/classification.py", "versions": v, "fixtures": ordered},
                  f, indent=1)
        f.write("\n")
    if failed:
        raise SystemExit(f"References failed: {failed}")


if __name__ == "__main__":
    main(sys.argv[1:])
