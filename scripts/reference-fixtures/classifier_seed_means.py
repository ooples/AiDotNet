"""Class probabilities of classifiers at the references' defaults, averaged over seeds, for ClassifierSeedMeansTests.

A forest's answer depends on its seed, so the test compares means over GROUP seeds. How far such a mean may lie from the
reference's is measured on the reference itself: the largest distance between the mean of one group of GROUP seeds and the
mean of all its other seeds. A model of AiDotNet that gives the same answer for every seed is compared as a single run, so
its group is one seed.

Run with the versions pinned below: python scripts/reference-fixtures/classifier_seed_means.py [model ...]
"""
import json
import os
import sys
import warnings
from importlib import metadata

import lightgbm as lgb
import numpy as np
from imblearn.ensemble import BalancedBaggingClassifier, BalancedRandomForestClassifier, EasyEnsembleClassifier
from sklearn.calibration import CalibratedClassifierCV
from sklearn.datasets import load_breast_cancer, load_wine, make_classification
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.ensemble import (AdaBoostClassifier, BaggingClassifier, ExtraTreesClassifier, GradientBoostingClassifier,
                              HistGradientBoostingClassifier, RandomForestClassifier, StackingClassifier,
                              VotingClassifier)
from sklearn.linear_model import LogisticRegression, Perceptron, RidgeClassifier, SGDClassifier
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.multiclass import OneVsOneClassifier, OneVsRestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.semi_supervised import SelfTrainingClassifier
from sklearn.svm import SVC, LinearSVC, NuSVC
from sklearn.tree import DecisionTreeClassifier

warnings.filterwarnings("ignore")
ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
OUTPUT = os.path.join(ROOT, "tests", "AiDotNet.Tests", "ModelFamilyTests", "Classification", "ReferenceData",
                      "classifier_seed_means.json")
PINNED = {"scikit-learn": "1.10.0", "numpy": "2.5.5", "imbalanced-learn": "0.14.2", "lightgbm": "4.7.0",
          "ngboost": "0.6.1", "interpret-core": "0.7.8"}
GROUP = 5
RF = RandomForestClassifier


def ngboost(seed, classes):
    from ngboost import NGBClassifier
    from ngboost.distns import k_categorical
    return NGBClassifier(Dist=k_categorical(classes), random_state=seed, verbose=False)


def ebm(seed, classes):
    from interpret.glassbox import ExplainableBoostingClassifier
    return ExplainableBoostingClassifier(random_state=seed, n_jobs=1, interactions=0 if classes > 2 else "3x")


class PaperDart:
    """Algorithm 1 of the DART paper (Rashmi and Gilad-Bachrach 2015) around LightGBM's trees.

    Every earlier tree is dropped with probability RATE, and a random one if none was. With k trees dropped the new tree is
    scaled by 1 / (k + 1) and the dropped ones by k / (k + 1). As in LightGBM's own DART, the start (the class priors)
    belongs to the first tree.
    """
    ROUNDS, RATE = 100, 0.1

    def __init__(self, seed):
        self.random = np.random.default_rng(seed)

    def fit(self, X, y):
        self.classes_, y = np.unique(y, return_inverse=True)
        k = len(self.classes_)
        task = {"objective": "multiclass", "num_class": k} if k > 2 else {"objective": "binary"}
        settings = {**task, "learning_rate": 1.0, "max_depth": 3, "num_leaves": 8, "min_data_in_leaf": 1,
                    "boost_from_average": False, "verbose": -1, "num_threads": 2}
        share = np.bincount(y) / len(y)
        self.start = np.log(share) if k > 2 else np.log(share[1] / share[0])
        self.trees, outputs, self.weights = [], [], np.zeros(0)
        for _ in range(self.ROUNDS):
            dropped = self.random.random(len(outputs)) < self.RATE
            if outputs and not dropped.any():
                dropped[self.random.integers(len(outputs))] = True
            shape = (len(y), k) if k > 2 else (len(y),)
            score = np.zeros(shape)
            for output, weight, out in zip(outputs, self.weights, dropped):
                if not out:
                    score = score + weight * output
            if not outputs:
                score = score + self.start
            rows = lgb.Dataset(X, y, init_score=score.ravel(order="F"))
            tree = lgb.train(settings, rows, num_boost_round=1)
            output = tree.predict(X, raw_score=True) + (0.0 if outputs else self.start)
            count = int(dropped.sum())
            self.weights = np.append(np.where(dropped, self.weights * count / (count + 1), self.weights), 1 / (count + 1))
            self.trees.append(tree)
            outputs.append(output)
        return self

    def predict_proba(self, X):
        score = sum(w * (t.predict(X, raw_score=True) + (self.start if i == 0 else 0.0))
                    for i, (t, w) in enumerate(zip(self.trees, self.weights)))
        if score.ndim == 1:
            p = 1 / (1 + np.exp(-score))
            return np.column_stack([1 - p, p])
        e = np.exp(score - score.max(1, keepdims=True))
        return e / e.sum(1, keepdims=True)


# name: (number of seeds, model from seed and number of classes). 1 seed: nothing in the model is random.
MODELS = {
    "RandomForestClassifier": (40, lambda s, k: RF(random_state=s)),
    "ExtraTreesClassifier": (40, lambda s, k: ExtraTreesClassifier(random_state=s)),
    "GradientBoostingClassifier": (40, lambda s, k: GradientBoostingClassifier(random_state=s)),
    "HistGradientBoostingClassifier": (1, lambda s, k: HistGradientBoostingClassifier()),
    "DecisionTreeClassifier": (40, lambda s, k: DecisionTreeClassifier(random_state=s)),
    "AdaBoostClassifier": (40, lambda s, k: AdaBoostClassifier(random_state=s)),
    "BaggingClassifier": (40, lambda s, k: BaggingClassifier(random_state=s)),
    "BalancedBaggingClassifier": (40, lambda s, k: BalancedBaggingClassifier(random_state=s)),
    "BalancedRandomForestClassifier": (40, lambda s, k: BalancedRandomForestClassifier(random_state=s)),
    "EasyEnsembleClassifier": (20, lambda s, k: EasyEnsembleClassifier(random_state=s)),
    "DARTClassifier": (40, lambda s, k: PaperDart(s)),
    "NGBoostClassifier": (15, ngboost),
    "ExplainableBoostingClassifier": (15, ebm),
    "SupportVectorClassifier": (1, lambda s, k: SVC()),
    "NuSupportVectorClassifier": (1, lambda s, k: NuSVC()),
    "LinearSupportVectorClassifier": (1, lambda s, k: LinearSVC(max_iter=1000000)),
    "RidgeClassifier": (1, lambda s, k: RidgeClassifier()),
    "LogisticRegression": (1, lambda s, k: LogisticRegression(max_iter=20000, tol=1e-10)),
    "PerceptronClassifier": (40, lambda s, k: Perceptron(random_state=s)),
    "SGDClassifier": (40, lambda s, k: SGDClassifier(random_state=s)),
    # The members these AiDotNet classifiers use when none are given.
    # Platt (1999), section 2.2: one sigmoid for all held-out predictions and a machine trained on every row, so
    # ensemble=False. AiDotNet deals the rows to the folds at random.
    "CalibratedClassifier": (40, lambda s, k: CalibratedClassifierCV(
        GaussianNB(), ensemble=False, cv=StratifiedKFold(5, shuffle=True, random_state=s))),
    "OneVsRestClassifier": (20, lambda s, k: OneVsRestClassifier(RF(random_state=s))),
    "OneVsOneClassifier": (20, lambda s, k: OneVsOneClassifier(RF(random_state=s))),
    "VotingClassifier": (20, lambda s, k: VotingClassifier(
        [("a", RF(random_state=s)), ("b", HistGradientBoostingClassifier()), ("c", LinearDiscriminantAnalysis())])),
    "StackingClassifier": (10, lambda s, k: StackingClassifier(
        [("a", RF(random_state=s)), ("b", KNeighborsClassifier()), ("c", LinearDiscriminantAnalysis())],
        final_estimator=LogisticRegression(max_iter=5000))),
    "SelfTrainingClassifier": (20, lambda s, k: SelfTrainingClassifier(RF(random_state=s))),
}

# AiDotNet's trees break ties between equally good splits by feature order whatever the seed; scikit-learn draws lots.
SINGLE = {"DecisionTreeClassifier"}
# These give labels only, so their references do too.
LABELS = {"BalancedBaggingClassifier", "BalancedRandomForestClassifier", "EasyEnsembleClassifier", "SelfTrainingClassifier"}
# These take two classes only.
TWO_CLASSES = {"EasyEnsembleClassifier", "ExplainableBoostingClassifier"}


def data():
    X, y = load_wine(return_X_y=True)
    wine = train_test_split(X, y, test_size=0.3, random_state=0, stratify=y)
    X, y = make_classification(n_samples=500, n_features=8, n_informative=5, n_redundant=0, flip_y=0.15, class_sep=0.8,
                               weights=[0.65], random_state=7)
    noisy = train_test_split(np.round(X, 3), y, test_size=0.3, random_state=0, stratify=y)
    X, y = load_breast_cancer(return_X_y=True)
    tumours = train_test_split(X[:300, :8], y[:300], test_size=0.3, random_state=0, stratify=y[:300])
    return {"wine": wine, "noisy": noisy, "tumours": tumours}


def sets_of(name):
    return ("noisy", "tumours") if name in TWO_CLASSES else ("wine", "noisy")


def answer(model, X, labels):
    if hasattr(model, "predict_proba") and not labels:
        try:
            return model.predict_proba(X)
        except AttributeError:
            pass  # a hard vote has no probabilities
    return (np.asarray(model.predict(X))[:, None] == model.classes_[None, :]).astype(float)


def distance(a, b):
    return float(np.sqrt(np.mean((a - b) ** 2)))


def main(argv):
    found = {name: metadata.version(name) for name in PINNED}
    if found != PINNED:
        sys.exit(f"unpinned versions (found, pinned): {found}, {PINNED}")
    sets = data()
    header = {"generator": "scripts/reference-fixtures/classifier_seed_means.py", "versions": found, "group": GROUP,
              "sets": {k: {"trainX": s[0].tolist(), "testX": s[1].tolist(), "trainY": s[2].tolist(), "testY": s[3].tolist()}
                       for k, s in sets.items()}}
    cases = {}
    if argv and os.path.exists(OUTPUT):
        with open(OUTPUT, encoding="utf-8") as handle:
            old = json.load(handle)
        differ = [key for key in header if old.get(key) != header[key]]
        if differ:
            sys.exit(f"the fixture was made with other {', '.join(differ)}: run without model names to make all of it again")
        cases = {(c["model"], c["data"]): c for c in old["cases"] if c["data"] in sets_of(c["model"])}
    for name in argv or MODELS:
        seeds, create = MODELS[name]
        size = 1 if name in SINGLE else GROUP
        for key in sets_of(name):
            X, Xt, y, yt = sets[key]
            try:
                runs = np.array([answer(create(s, len(np.unique(y))).fit(X, y), Xt, name in LABELS) for s in range(seeds)])
            except ValueError as error:  # ngboost's categorical fit can diverge on separable classes
                print(f"{name:32} {key:6} left out: {error}", flush=True)
                continue
            groups = [list(range(i, i + size)) for i in range(0, seeds - size + 1, size)] if seeds > 1 else []
            spread = max([distance(runs[g].mean(0), np.delete(runs, g, 0).mean(0)) for g in groups], default=0.0)
            mean = runs.mean(0)
            cases[name, key] = {"model": name, "data": key, "seeds": seeds, "group": size, "spread": spread,
                                "accuracy": float(np.mean([(r.argmax(1) == yt).mean() for r in runs])),
                                "mean": np.round(mean, 10).tolist()}
            print(f"{name:32} {key:6} spread {spread:.5f} accuracy {cases[name, key]['accuracy']:.4f}", flush=True)
        with open(OUTPUT, "w", encoding="utf-8", newline="\n") as handle:
            json.dump({**header, "cases": list(cases.values())}, handle)
            handle.write("\n")

if __name__ == "__main__":
    main(sys.argv[1:])
