"""Writes ModelFamilyTests/Classification/ReferenceData/naive_bayes.json: scikit-learn's five naive Bayes classifiers,
and self-training on the Gaussian one.

BernoulliNB of scikit-learn 1.10.0 fails for an array of alphas unless there are as many features as classes, because it adds
the array to the class counts. Those cases are put together from one fit per feature.
"""

import json
import pathlib
import sys

import numpy as np
import sklearn
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import BernoulliNB, CategoricalNB, ComplementNB, GaussianNB, MultinomialNB
from sklearn.semi_supervised import SelfTrainingClassifier

PINNED = "1.10.0"
if sklearn.__version__ != PINNED:
    sys.exit(f"scikit-learn {sklearn.__version__} is installed, {PINNED} is pinned.")

OUT = pathlib.Path(__file__).parents[2] / "tests/AiDotNet.Tests/ModelFamilyTests/Classification/ReferenceData/naive_bayes.json"
rng = np.random.default_rng(53)
group = rng.choice(3, size=80, p=[0.5, 0.3, 0.2])
labels = np.array([2.0, 5.0, 9.0])
rates = np.array([[4, 1, 0.5, 2, 0.1], [1, 3, 0.5, 1, 1], [0.5, 0.5, 4, 2, 0.3]])
CENTERS = np.array([[0, 0, 0, 0, 0], [1, -1, 0, 2, 0], [-1, 1, 1, 0, 0]])
DATA = {
    "numbers": (np.round((CENTERS[group] + rng.normal(size=(80, 5))) * [1, 1, 30, 0.01, 1], 5),
                np.round((CENTERS[rng.integers(3, size=10)] + rng.normal(size=(10, 5))) * [1, 1, 30, 0.01, 1], 5)),
    "counts": (rng.poisson(rates[group]).astype(float), rng.poisson(rates[rng.integers(3, size=10)]).astype(float)),
    "categories": (np.minimum(rng.poisson(rates[group]), [5, 4, 5, 6, 2]).astype(float),
                   np.minimum(rng.poisson(rates[rng.integers(3, size=10)]), [4, 3, 4, 4, 1]).astype(float)),
}
weights = np.round(rng.uniform(0.1, 3.0, 80), 3)
weights[::7] = 0.0
FEATURE_ALPHAS = [0.5, 1.0, 2.0, 0.1, 3.0]
cases = []


def add(model, data, two=False, weighted=False, **options):
    """Fits one case. The options have our names; two leaves out the third class."""
    names = {"alpha": "alpha", "featureAlphas": "alpha", "fitPriors": "fit_prior", "varianceSmoothing": "var_smoothing",
             "minCategories": "min_categories", "normalize": "norm", "threshold": "binarize",
             "classPriors": "priors" if model is GaussianNB else "class_prior"}
    arguments = {names[k]: np.array(v) if k == "featureAlphas" else v for k, v in options.items()}
    x, query = DATA[data]
    rows = group < 2 if two else np.full(80, True)
    row_weights = weights[rows] if weighted else None
    if model is BernoulliNB and "featureAlphas" in options:
        parts = [model(alpha=a, fit_prior=False).fit(x[rows][:, [j]], labels[group[rows]], sample_weight=row_weights)
                 for j, a in enumerate(FEATURE_ALPHAS)]
        prior = model().fit(x[rows], labels[group[rows]], sample_weight=row_weights).class_log_prior_
        joint = prior + sum(part.predict_log_proba(query[:, [j]]) for j, part in enumerate(parts))
        log_probabilities = joint - np.logaddexp.reduce(joint, axis=1, keepdims=True)
        classes = labels[log_probabilities.argmax(axis=1)]
    else:
        fitted = model(**arguments).fit(x[rows], labels[group[rows]], sample_weight=row_weights)
        log_probabilities, classes = fitted.predict_log_proba(query), fitted.predict(query)
    cases.append({
        "model": model.__name__, "data": data, "two": two, "weighted": weighted, "options": options,
        "logProbabilities": log_probabilities.tolist(), "classes": classes.tolist(),
    })


for two in (False, True):
    priors = [0.2, 0.8] if two else [0.2, 0.7, 0.1]
    for weighted in (False, True):
        add(GaussianNB, "numbers", two, weighted)
        add(GaussianNB, "numbers", two, weighted, varianceSmoothing=1e-3, classPriors=priors)
        for model in (MultinomialNB, ComplementNB, BernoulliNB, CategoricalNB):
            data = "categories" if model is CategoricalNB else "counts"
            add(model, data, two, weighted)
            add(model, data, two, weighted, alpha=0.05, fitPriors=False)
            if model is not ComplementNB:
                add(model, data, two, weighted, classPriors=priors)
            if model is not CategoricalNB:
                add(model, data, two, weighted, featureAlphas=FEATURE_ALPHAS)
        add(ComplementNB, "counts", two, weighted, normalize=True)
        add(BernoulliNB, "counts", two, weighted, threshold=1.0)
        add(CategoricalNB, "categories", two, weighted, minCategories=[9])
        add(CategoricalNB, "categories", two, weighted, minCategories=[7, 8, 7, 9, 5])
add(GaussianNB, "counts")
add(MultinomialNB, "counts", classPriors=[2.0, 7.0, 1.0])
add(BernoulliNB, "numbers")

# Self-training on Gaussian naive Bayes: the first 25 rows have labels, the others do not.
numbers, numbers_query = DATA["numbers"]
self_training = SelfTrainingClassifier(GaussianNB(), threshold=0.75, max_iter=10).fit(
    numbers, np.where(np.arange(80) < 25, labels[group], -1))

# The whole of Iris with default settings: normalizing the complement weights loses nearly all of the accuracy.
iris_x, iris_y = load_iris(return_X_y=True)
train_x, test_x, train_y, test_y = train_test_split(iris_x, iris_y, test_size=0.25, random_state=42, stratify=iris_y)
iris = {"x": train_x.tolist(), "y": train_y.tolist(), "query": test_x.tolist(), "queryY": test_y.tolist()}
for name, model in (("plain", ComplementNB()), ("normalized", ComplementNB(norm=True))):
    model.fit(train_x, train_y)
    iris[name] = {"classes": model.predict(test_x).astype(float).tolist(), "accuracy": model.score(test_x, test_y),
                  "logProbabilities": model.predict_log_proba(test_x).tolist()}

OUT.write_text(json.dumps({
    "source": f"scikit-learn {PINNED}, numpy {np.__version__}; written by scripts/reference-fixtures/naive_bayes.py",
    "y": labels[group].tolist(), "weights": weights.tolist(),
    "datasets": {name: {"x": x.tolist(), "query": query.tolist()} for name, (x, query) in DATA.items()}, "cases": cases,
    "iris": iris,
    "selfTraining": {
        "labeled": 25, "added": int((self_training.labeled_iter_ > 0).sum()),
        "logProbabilities": self_training.predict_log_proba(numbers_query).tolist(),
        "classes": self_training.predict(numbers_query).tolist(),
    },
}) + "\n")
print({name: iris[name]["accuracy"] for name in ("plain", "normalized")})
print(len(cases), "cases,", OUT.stat().st_size, "bytes")
