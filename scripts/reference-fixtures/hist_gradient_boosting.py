"""Generate the option-by-option reference answers for histogram gradient boosting.

Writes tests/AiDotNet.Tests/IntegrationTests/Regression/ReferenceData/hist_gradient_boosting_reference.json, read by
HistGradientBoostingReferenceTests. Run from the repository root with the environment described in README.md:

    python -I scripts/reference-fixtures/hist_gradient_boosting.py

Each case stores scikit-learn's raw scores for the training rows and for new rows. The cases avoid every random draw
(feature sampling, held-out rows, more than 200,000 rows), and each is refused unless five random states agree. The two
random options are stored as distributions instead: the error on new rows for 40 random states.

scikit-learn has no L1 penalty. Those cases come from the exhaustive split search below, which must equal scikit-learn
without the penalty and LightGBM (reg_alpha) with it before anything is stored.
"""

import json
import os
import sys

import lightgbm
import numpy as np
import sklearn
from scipy.special import log_expit, log_softmax
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

PINNED = {"sklearn": "1.10.0", "numpy": "2.5.5", "lightgbm": "4.7.0"}
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "tests", "AiDotNet.Tests", "IntegrationTests", "Regression", "ReferenceData",
                   "hist_gradient_boosting_reference.json")
ROWS = 300
NEW_ROWS = 60
SEEDS = 40
NAMES = {
    "max_iter": "NumberOfIterations", "learning_rate": "LearningRate", "max_leaf_nodes": "MaxLeafNodes",
    "max_depth": "MaxDepth", "min_samples_leaf": "MinSamplesLeaf", "l2_regularization": "L2Regularization",
    "max_bins": "MaxBins", "categorical_features": "CategoricalFeatures", "monotonic_cst": "MonotonicConstraints",
    "interaction_cst": "InteractionConstraints", "early_stopping": "UseEarlyStopping",
    "validation_fraction": "ValidationFraction", "n_iter_no_change": "EarlyStoppingRounds", "tol": "Tolerance",
    "max_features": "MaxFeatures",
}
LOSSES = {"squared_error": "SquaredError", "absolute_error": "AbsoluteError", "gamma": "Gamma", "poisson": "Poisson",
          "quantile": "Quantile"}

matrices = {}
cases = []


def features(rows, seed):
    # Multiples of 1/64, which float holds exactly, so the single-precision test sees the same data.
    return np.round(np.random.RandomState(seed).randn(rows, 5) * 64) / 64


def rows_of(matrix):
    return [[None if np.isnan(v) else float(v) for v in row] for row in matrix]


def add(name, x, y, new="new", loss="squared_error", weights=None, quantile=None, **options):
    options.setdefault("max_iter", 12)

    def fit(state):
        if loss == "log_loss":
            model = HistGradientBoostingClassifier(random_state=state, **options)
        else:
            model = HistGradientBoostingRegressor(loss=loss, quantile=quantile, random_state=state, **options)
        return model.fit(matrices[x], y, sample_weight=weights)

    model = fit(0)
    train, test = model._raw_predict(matrices[x]), model._raw_predict(matrices[new])
    for state in range(1, 5):
        other = fit(state)
        if not (np.array_equal(train, other._raw_predict(matrices[x]))
                and np.array_equal(test, other._raw_predict(matrices[new]))):
            sys.exit(f"{name}: scikit-learn's answer depends on random_state")

    # scikit-learn has no log-probabilities for this model, so they come from its scores.
    probabilities = log_probabilities = None
    if loss == "log_loss" and len(set(y)) > 1:
        probabilities = model.predict_proba(matrices[new]).tolist()
        log_probabilities = (np.hstack([log_expit(-test), log_expit(test)]) if test.shape[1] == 1
                             else log_softmax(test, axis=1)).tolist()

    settings = {NAMES[key]: value for key, value in options.items()}
    if "validation_fraction" in options and options["validation_fraction"] is None:
        settings["ValidationFraction"] = 0
    cases.append({
        "name": name, "loss": LOSSES.get(loss), "quantile": quantile, "options": settings, "x": x, "new": new,
        "y": [float(v) for v in y], "weights": None if weights is None else [float(v) for v in weights],
        "train": train.tolist(), "test": test.tolist(), "probabilities": probabilities,
        "logProbabilities": log_probabilities, "iterations": int(model.n_iter_),
    })


def shrink(gradient, l1):
    return np.sign(gradient) * max(0.0, abs(gradient) - l1)


def grow(x, gradients, hessians, l1, l2, min_leaf=20):
    """Tries every threshold between two values of the whole feature; leaves are numbers, splits are tuples."""
    values = [np.unique(column) for column in x.T]

    def leaf_value(gradient, hessian):
        return -shrink(gradient, l1) / (hessian + l2 + 1e-15)

    def node(rows, value):
        gradient, hessian = gradients[rows].sum(), hessians[rows].sum()
        best_gain, best = 0.0, None
        for f, edges in enumerate(values):
            for low, high in zip(edges[:-1], edges[1:]):
                threshold = low / 2 + high / 2
                left = x[rows, f] <= threshold
                count = left.sum()
                if count < min_leaf or len(rows) - count < min_leaf:
                    continue
                g, h = gradients[rows[left]].sum(), hessians[rows[left]].sum()
                if h < 1e-3 or hessian - h < 1e-3:
                    continue
                left_value, right_value = leaf_value(g, h), leaf_value(gradient - g, hessian - h)
                gain = (shrink(gradient, l1) * value - shrink(g, l1) * left_value
                        - shrink(gradient - g, l1) * right_value)
                if gain > best_gain:
                    best_gain, best = gain, (f, threshold, left, left_value, right_value)
        if best is None:
            return value
        f, threshold, left, left_value, right_value = best
        return f, threshold, node(rows[left], left_value), node(rows[~left], right_value)

    return node(np.arange(len(x)), 0.0)


def apply_tree(tree, x):
    if not isinstance(tree, tuple):
        return np.full(len(x), tree)
    left = x[:, tree[0]] <= tree[1]
    out = np.empty(len(x))
    out[left], out[~left] = apply_tree(tree[2], x[left]), apply_tree(tree[3], x[~left])
    return out


def add_l1(name, y, l1, l2, binary=False, trees=12):
    x, new = matrices["whole"], matrices["whole_new"]

    def boost(l1):
        start = np.log(y.mean() / (1 - y.mean())) if binary else y.mean()
        train, test = np.full(len(x), start), np.full(len(new), start)
        for _ in range(trees):
            p = 1 / (1 + np.exp(-train))
            g, h = (p - y, p * (1 - p)) if binary else (train - y, np.ones(len(x)))
            tree = grow(x, g.astype(np.float32).astype(float), h.astype(np.float32).astype(float), l1, l2)
            train, test = train + 0.1 * apply_tree(tree, x), test + 0.1 * apply_tree(tree, new)
        return train, test

    model = (HistGradientBoostingClassifier if binary else HistGradientBoostingRegressor)(
        max_iter=trees, l2_regularization=l2, max_leaf_nodes=None).fit(x, y)
    for scores, rows in zip(boost(0.0), (x, new)):
        if np.abs(scores - model._raw_predict(rows)[:, 0]).max() > 1e-12:
            sys.exit(f"{name}: the split search differs from scikit-learn without L1")
    train, test = boost(l1)
    if not binary:
        # On the binary data LightGBM breaks ties between equal splits differently, with or without L1.
        model = lightgbm.LGBMRegressor(n_estimators=trees, num_leaves=200, min_data_in_bin=1, reg_alpha=l1, reg_lambda=l2,
                                       deterministic=True, force_col_wise=True, n_jobs=1, verbose=-1).fit(x, y)
        for scores, rows in ((train, x), (test, new)):
            if np.abs(scores - model.predict(rows)).max() > 1e-6:
                sys.exit(f"{name}: the split search differs from LightGBM with L1")

    cases.append({
        "name": name, "loss": None if binary else "SquaredError", "quantile": None,
        "options": {"NumberOfIterations": trees, "MaxLeafNodes": None, "L1Regularization": l1, "L2Regularization": l2},
        "x": "whole", "new": "whole_new", "y": y.tolist(), "weights": None, "train": train[:, None].tolist(),
        "test": test[:, None].tolist(), "probabilities": None, "logProbabilities": None, "iterations": trees,
    })


def distribution(name, y, y_new, **options):
    errors = []
    for state in range(SEEDS):
        model = HistGradientBoostingRegressor(random_state=state, **options).fit(matrices["plain"], y)
        errors.append(float(np.mean((model.predict(matrices["new"]) - y_new) ** 2)))
    return {"name": name, "options": {NAMES[key]: value for key, value in options.items()},
            "mean": float(np.mean(errors)), "deviation": float(np.std(errors, ddof=1)), "seeds": SEEDS}


def main():
    found = {"sklearn": sklearn.__version__, "numpy": np.__version__, "lightgbm": lightgbm.__version__}
    if found != PINNED:
        sys.exit(f"expected {PINNED}, found {found}")

    r = np.random.RandomState(1)
    x = matrices["plain"] = features(ROWS, 1)
    new = matrices["new"] = features(NEW_ROWS, 99)
    y = 2 * x[:, 0] - x[:, 1] ** 2 + np.sin(3 * x[:, 2]) + x[:, 0] * x[:, 3] + 0.3 * r.randn(ROWS)
    w = r.randint(0, 4, ROWS) + np.round(r.rand(ROWS), 3)
    w[::11] = 0
    two = (y > 0).astype(float)
    three = np.digitize(y, [-1.5, 1]).astype(float)

    add("defaults", "plain", y, max_iter=100)
    add("unlimited_leaves", "plain", y, max_leaf_nodes=None)
    add("leaf_limit", "plain", y, max_leaf_nodes=5)
    add("depth", "plain", y, max_depth=2)
    add("min_leaf", "plain", y, min_samples_leaf=3)
    add("l2", "plain", y, l2_regularization=5.0)
    add("learning_rate", "plain", y, learning_rate=0.4)
    add("more_rows_than_bins", "plain", y, max_bins=16)
    add("two_bins", "plain", y, max_bins=2)
    add("weights", "plain", y, weights=w)
    add("weights_few_bins", "plain", y, weights=w, max_bins=16)

    counts = r.poisson(np.exp(0.4 * x[:, 0])).astype(float)
    amounts = np.round(r.gamma(2, np.exp(0.4 * x[:, 0])), 4) + 0.01
    for suffix, weights in (("", None), ("_weights", w)):
        add("absolute_error" + suffix, "plain", y, loss="absolute_error", weights=weights)
        add("quantile" + suffix, "plain", y, loss="quantile", quantile=0.8, weights=weights)
        add("poisson" + suffix, "plain", counts, loss="poisson", weights=weights)
        add("gamma" + suffix, "plain", amounts, loss="gamma", weights=weights)
        add("binary" + suffix, "plain", two, loss="log_loss", weights=weights)
        add("multiclass" + suffix, "plain", three, loss="log_loss", weights=weights)
    add("one_class", "plain", np.zeros(ROWS), loss="log_loss")

    missing = x.copy()
    missing[r.rand(*x.shape) < 0.15] = np.nan
    missing[x[:, 1] > 0.5, 1] = np.nan
    matrices["missing"] = missing
    missing_new = new.copy()
    missing_new[r.rand(*new.shape) < 0.2] = np.nan
    matrices["missing_new"] = missing_new
    add("missing", "missing", y, "missing_new")
    add("missing_only_in_prediction", "plain", y, "missing_new")
    add("missing_weights", "missing", y, "missing_new", weights=w)
    add("missing_few_bins", "missing", y, "missing_new", max_bins=10)
    add("missing_binary", "missing", two, "missing_new", loss="log_loss")

    ties = np.round(x * 2)
    ties[:, 4] = 7
    matrices["ties"] = ties
    matrices["ties_new"] = np.round(new * 2)
    add("ties_and_constant_feature", "ties", y, "ties_new")

    rare = x.copy()
    rare[:, 0] = np.where(np.arange(ROWS) < 3, -50, np.where(x[:, 0] > 0, 1, 0))
    matrices["rare"] = rare
    lifted = y + 5 * (np.arange(ROWS) < 3)
    add("rare_low_value", "rare", lifted, min_samples_leaf=1, max_bins=5)
    add("rare_low_value_binary", "rare", (np.arange(ROWS) < 3).astype(float), loss="log_loss", min_samples_leaf=1, max_bins=5)

    # The categories are not 0, 1, 2 ..., and the new rows hold some that training has not seen.
    codes = r.randint(0, 6, ROWS)
    category = x.copy()
    category[:, 2] = codes * 2.5 - 7
    matrices["category"] = category
    category_new = new.copy()
    category_new[:, 2] = r.randint(0, 8, NEW_ROWS) * 2.5 - 7
    matrices["category_new"] = category_new
    by_category = y + np.array([3, -2, 0, 1, -4, 2.0])[codes]
    add("categorical", "category", by_category, "category_new", categorical_features=[2])
    add("categorical_weights", "category", by_category, "category_new", weights=w, categorical_features=[2])
    add("categorical_binary", "category", (by_category > 0).astype(float), "category_new", loss="log_loss",
        categorical_features=[2])
    category_missing = category.copy()
    category_missing[r.rand(ROWS) < 0.2, 2] = np.nan
    matrices["category_missing"] = category_missing
    category_missing_new = category_new.copy()
    category_missing_new[::7, 2] = np.nan
    matrices["category_missing_new"] = category_missing_new
    add("categorical_missing", "category_missing", by_category, "category_missing_new", categorical_features=[2])

    add("monotonic", "plain", y, monotonic_cst=[1, 0, -1, 0, 0])
    add("monotonic_missing", "missing", y, "missing_new", monotonic_cst=[1, -1, 0, 0, 0])
    add("monotonic_binary", "plain", two, loss="log_loss", monotonic_cst=[1, 0, -1, 0, 0])
    add("interactions", "plain", y, interaction_cst=[[0, 1], [1, 2]])
    add("stop_on_training_loss", "plain", y, max_iter=100, early_stopping=True, validation_fraction=None,
        n_iter_no_change=4, tol=0.02, learning_rate=0.3)
    add("stop_on_training_loss_multiclass", "plain", three, loss="log_loss", weights=w, max_iter=100, early_stopping=True,
        validation_fraction=None, n_iter_no_change=3, tol=0.01, learning_rate=0.3)

    r = np.random.RandomState(3)
    whole = matrices["whole"] = r.randint(1, 40, (ROWS, 5)).astype(float)
    matrices["whole_new"] = r.randint(1, 40, (NEW_ROWS, 5)).astype(float)
    y_whole = 3 * np.sin(whole[:, 0] / 6) + 0.1 * whole[:, 1] - 0.1 * np.abs(whole[:, 2] - 20) + 0.3 * r.randn(ROWS)
    add_l1("l1", y_whole, 2.0, 0.0)
    add_l1("l1_and_l2", y_whole, 2.0, 3.0)
    add_l1("l1_binary", (y_whole > np.median(y_whole)).astype(float), 2.0, 0.0, binary=True)

    y_new = 2 * new[:, 0] - new[:, 1] ** 2 + np.sin(3 * new[:, 2]) + new[:, 0] * new[:, 3]
    distributions = [
        distribution("feature_sampling", y, y_new, max_iter=30, max_features=0.4),
        distribution("held_out_rows", y, y_new, max_iter=100, early_stopping=True, validation_fraction=0.2,
                     n_iter_no_change=5, learning_rate=0.2),
    ]

    data = {"versions": found, "matrices": {k: rows_of(v) for k, v in matrices.items()}, "cases": cases,
            "distributions": distributions}
    with open(OUT, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(data, handle, separators=(",", ":"), allow_nan=False)
        handle.write("\n")
    print(f"{len(cases)} cases, {os.path.getsize(OUT) // 1024} KB")


if __name__ == "__main__":
    main()
