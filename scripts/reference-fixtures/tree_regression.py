"""Generate the option-by-option reference answers for the regression tree and its ensembles.

Writes tests/AiDotNet.Tests/IntegrationTests/Regression/ReferenceData/tree_regression_reference.json, read by
TreeRegressionReferenceTests. Run from the repository root with the environment described in README.md:

    python -I scripts/reference-fixtures/tree_regression.py

scikit-learn visits the features in a random order, so two features with equally good splits make its answer depend on
random_state. Every case is therefore fitted with 25 random states and refused unless all of them agree: a stored answer
never rests on a tie. Features are multiples of 1/64, which float32 (scikit-learn's own feature type) holds exactly.
"""

import json
import os
import platform
import sys

import numpy as np
import sklearn
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.tree import DecisionTreeRegressor

PINNED = {"sklearn": "1.10.0", "numpy": "2.5.5"}
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "tests", "AiDotNet.Tests", "IntegrationTests", "Regression", "ReferenceData",
                   "tree_regression_reference.json")
STATES = range(25)


def dataset(kind, seed):
    rng = np.random.default_rng(seed)
    n, held_out = 160, 60
    x = np.round(rng.uniform(-2, 2, size=(n + held_out, 5)) * 64) / 64
    y = 3 * x[:, 0] - 2 * np.sin(2 * x[:, 1]) + x[:, 2] * x[:, 0] + rng.normal(scale=0.4, size=n + held_out)
    y = np.round(y * 4096) / 4096
    if kind == "ties":
        x[:, 1:3] = np.round(x[:, 1:3] * 2) / 2
    if kind == "constant":
        x[:, 3] = 7.0
    if kind == "missing":
        # Missing more often where the target is large, so the side a missing value takes matters.
        x[rng.random(n + held_out) < np.where(y > 1, 0.45, 0.05), 0] = np.nan
        x[rng.random(n + held_out) < 0.15, 1] = np.nan
        # Feature 2 is complete in training and missing in some held-out rows.
        x[n:, 2][rng.random(held_out) < 0.3] = np.nan
    weights = np.round(rng.uniform(0, 3, size=n) * 8) / 8
    weights[:10] = 0.0
    return x[:n], y[:n], x[n:], weights


def stable_fit(make, x, y, x_test, weights):
    first = None
    for state in STATES:
        model = make(state).fit(x, y, sample_weight=weights)
        answer = np.concatenate([model.predict(x), model.predict(x_test), model.feature_importances_])
        if first is None:
            first, fitted = answer, model
        elif not np.allclose(first, answer, rtol=1e-12, atol=1e-12):
            return None
    return fitted


TREE_CASES = [
    # name, dataset, scikit-learn arguments, AiDotNet options, weighted
    ("squared_error", "plain", dict(max_depth=4), dict(), False),
    ("mean_squared_error_name", "plain", dict(max_depth=4), dict(criterion="MeanSquaredError"), False),
    ("friedman_name", "plain", dict(max_depth=4), dict(criterion="FriedmanMSE"), False),
    ("absolute_error", "plain", dict(max_depth=3, criterion="absolute_error"), dict(criterion="MeanAbsoluteError"), False),
    ("absolute_error_min_leaf", "ties", dict(max_depth=3, criterion="absolute_error", min_samples_leaf=9),
     dict(criterion="MeanAbsoluteError"), False),
    ("tied_values", "ties", dict(max_depth=3), dict(), False),
    ("constant_feature", "constant", dict(max_depth=4), dict(), False),
    ("missing", "missing", dict(max_depth=4), dict(), False),
    ("missing_absolute_error", "missing", dict(max_depth=3, criterion="absolute_error"),
     dict(criterion="MeanAbsoluteError"), False),
    ("min_samples_leaf", "plain", dict(max_depth=5, min_samples_leaf=12), dict(), False),
    ("min_samples_split", "plain", dict(max_depth=6, min_samples_split=40), dict(), False),
    ("min_impurity_decrease", "plain", dict(max_depth=8, min_impurity_decrease=0.1), dict(), False),
    ("weighted", "plain", dict(max_depth=3), dict(), True),
    ("weighted_min_leaf", "ties", dict(max_depth=3, min_samples_leaf=8), dict(), True),
    ("weighted_absolute_error", "plain", dict(max_depth=3, criterion="absolute_error"),
     dict(criterion="MeanAbsoluteError"), True),
    ("weighted_missing", "missing", dict(max_depth=3), dict(), True),
]
BOOSTING_CASES = [
    ("boosting", "plain", dict(n_estimators=30, max_depth=2)),
    ("boosting_shrunk", "constant", dict(n_estimators=20, max_depth=2, learning_rate=0.3, min_samples_leaf=6)),
]
OPTION_NAMES = {"max_depth": "maxDepth", "min_samples_leaf": "minSamplesLeaf", "min_samples_split": "minSamplesSplit",
                "min_impurity_decrease": "minImpurityDecrease", "n_estimators": "trees", "learning_rate": "learningRate"}


def rows(a):
    # JSON has no NaN; null stands for a missing value.
    return [[None if np.isnan(v) else float(v) for v in row] for row in a]


def record(name, kind, estimator, args, options, weighted):
    for seed in range(200):
        x, y, x_test, weights = dataset(kind, seed)
        weights = weights if weighted else None
        model = stable_fit(lambda state: estimator(random_state=state, **args), x, y, x_test, weights)
        if model is not None:
            break
    else:
        sys.exit(f"{name}: no dataset gives an answer that is independent of random_state")
    settings = {OPTION_NAMES[k]: v for k, v in args.items() if k in OPTION_NAMES}
    return {
        "name": name, "reference": f"{estimator.__name__}({', '.join(f'{k}={v!r}' for k, v in args.items())})",
        "options": {**settings, **options}, "x": rows(x), "y": y.tolist(),
        "weights": None if weights is None else weights.tolist(), "xTest": rows(x_test),
        "train": model.predict(x).tolist(), "test": model.predict(x_test).tolist(),
        "importances": model.feature_importances_.tolist(), "datasetSeed": seed,
    }


def main():
    actual = {"sklearn": sklearn.__version__, "numpy": np.__version__}
    if actual != PINNED:
        sys.exit(f"Pinned versions required {PINNED}; found {actual}")
    trees = [record(n, k, DecisionTreeRegressor, a, o, w) for n, k, a, o, w in TREE_CASES]
    boosting = [record(n, k, GradientBoostingRegressor, a, {}, False) for n, k, a in BOOSTING_CASES]
    # The files saved by release 0.236.1 come from another program (see README.md), so they are kept.
    with open(OUT, encoding="utf-8") as f:
        released = json.load(f)["released"]
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"versions": {**actual, "python": platform.python_version()},
                   "generator": "scripts/reference-fixtures/tree_regression.py",
                   "trees": trees, "boosting": boosting, "released": released}, f)
        f.write("\n")
    for case in trees + boosting:
        print(case["name"], "dataset seed", case["datasetSeed"])


if __name__ == "__main__":
    main()
