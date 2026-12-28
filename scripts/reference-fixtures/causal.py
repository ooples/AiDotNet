"""Reference standard errors for the causal estimators (issue #2842).

Writes tests/AiDotNet.Tests/UnitTests/CausalInference/ReferenceData/causal_standard_errors.json, read by
CausalStandardErrorReferenceTests.

Data (the issue's): n = 2000, numpy.random.default_rng(5); X ~ N(0, I3); T ~ Bernoulli(sigmoid(0.8 x1 - 0.5 x2)) drawn
as rng.random(n) < p (953 treated); Y = 1 + 2 x1 + x2 - x3 + (3 + 2 x1) T + N(0, 1).

Each estimator is re-implemented with scikit-learn exactly as AiDotNet's defaults define it (the point estimates are
checked against AiDotNet too), and its standard error is the nonparametric bootstrap that refits the whole estimator,
propensity model included, on every resample (econml's BootstrapInference, DoWhy's bootstrap; Efron and Tibshirani
1993). AiDotNet draws 100 resamples, so the reference records, for reference seeds 1..50, the standard deviation
(ddof = 1) of 100 refitted estimates: the spread of what a correct 100-resample bootstrap reports.

- SLearner: Ridge(alpha = n * 0.01) on [X, T]; effect = coef_T.
- TLearner: Ridge(alpha = n_g * 0.01) per arm; effect = mu1(x) - mu0(x).
- XLearner (Kunzel et al. 2019): T-learner arms, imputed effects D1 = Y1 - mu0(X1), D0 = mu1(X0) - Y0 regressed by
  Ridge(alpha = n_g * 0.01); tau = e tau0 + (1 - e) tau1, e from the propensity model.
- Propensity model: LogisticRegression(C = 1) solved to convergence (newton-cg, tol 1e-12), DoWhy's default.
- InverseProbabilityWeighting: Hajek with propensities clipped to [0.01, 0.99]; ATT reweights controls by e / (1 - e).
- DoublyRobustEstimator: AIPW with least-squares outcome arms and the clipped propensity.
- PropensityScoreMatching: nearest neighbour on the propensity with replacement within caliper 0.2, ATT from treated
  matched to controls, ATC from controls matched to treated, ATE = (ATT n1 + ATC n0) / n (DoWhy's estimator).

- CausalForest: econml.grf.CausalForest (Athey, Tibshirani and Wager 2019), the generalized random forest on the raw
  outcome and treatment. The bootstrap uncertainty comparison retains this external benchmark. The structural
  settings match AiDotNet: 100 trees, max_depth 10,
  min_samples_leaf 5, max_features 1 (AiDotNet's floor(sqrt(3))), max_samples 0.5 drawn without replacement,
  honest with a 50/50 structure/estimation split, the heterogeneity splitting criterion ("het": AiDotNet's
  weighted squared deviation of the child effects from the parent's) and no balance constraint
  (min_balancedness_tol 0.5). The effect is predict_tree_average, the mean of the trees' own leaf effects, which is
  how AiDotNet aggregates (econml's predict instead solves one GRF-weighted regression and lands about 0.3 higher on
  this data). What cannot be matched: econml grows its trees on a gradient approximation of the criterion while
  AiDotNet evaluates it exactly, and the two draw their subsamples and feature candidates from different
  generators. So the forests are compared as distributions: for reference seeds 1..50 the standard deviation
  (ddof = 1) of 50 refitted forests (AiDotNet's resample count), each forest seeded from the resample's own
  generator, and the ATE and ATT of forests seeded 1..50 on the full data.
- CausalForestExact: the locally centered forest from #3370. Subtract the clipped full-sample propensity from
  T and subtract the fitted ridge mean from Y, fitting ridge separately on the two halves of every honest tree.
  An unpartitioned tree uses the full-sample ridge mean. The effect is the slope through the origin on those
  residuals. Honest trees use half-size subsamples without replacement, split 50/50 into structure and estimation
  rows (partitioning by original subject on bootstrap resamples so copies of one subject never split across both
  halves, matching AiDotNet's FitResample). At each node consider max_features features, every midpoint between
  distinct sorted values with at least min_samples_leaf rows and a treated and a control row on each side, scored
  by the size-weighted squared deviation of the two children's residual slopes from the node's; nodes stop at
  max_depth, below 2 min_samples_leaf rows, or with fewer than min_samples_leaf treated or control rows; the
  estimation rows re-estimate every node and prune a split whose child lacks a treated or a control row; the
  effect is the mean over trees. It records the ATE and ATT of forests seeded 1..50 at AiDotNet's defaults
  (max_features 1), their 50-resample refitting bootstrap standard errors for reference seeds 1..50. On this fixture their median
  is lower than for the raw-outcome econml forest. The file also records the predictions of one unrandomised tree (all rows, not honest, all
  three features) that AiDotNet must reproduce exactly.

Run with the pinned interpreter:  python -I scripts/reference-fixtures/causal.py [model ...]
Naming models regenerates only those and merges them into the existing file.

Environment: numpy 2.5.5, scikit-learn 1.10.0, econml 0.17.1 and sparse 0.19.3 (the PINNED dictionary; the script
refuses any other version). econml 0.17.1 declares scikit-learn < 1.10, which would downgrade the pinned core, so
install it without dependencies; its other requirements (scipy, numba, joblib, statsmodels, pandas, lightgbm) are
already in the environment and shap is only needed for econml's interpretation helpers:
    python -m pip install --no-deps econml==0.17.1 sparse==0.19.3
"""

import importlib.metadata as metadata
import json
import os
import sys
import warnings

import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression, Ridge

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUTPUT = os.path.join(ROOT, "tests", "AiDotNet.Tests", "UnitTests", "CausalInference", "ReferenceData",
                      "causal_standard_errors.json")
PINNED = {"scikit-learn": "1.10.0", "numpy": "2.5.5", "econml": "0.17.1", "sparse": "0.19.3"}
warnings.filterwarnings("ignore", category=FutureWarning)  # scikit-learn 1.10 deprecates C in favour of alpha = 1 / C
LAMBDA = 0.01
RESAMPLES = 100
REFERENCE_SEEDS = range(1, 51)
FOREST_RESAMPLES = 50


def data():
    rng = np.random.default_rng(5)
    n = 2000
    x = rng.normal(size=(n, 3))
    p = 1 / (1 + np.exp(-(0.8 * x[:, 0] - 0.5 * x[:, 1])))
    t = (rng.random(n) < p).astype(int)
    y = 1 + 2 * x[:, 0] + x[:, 1] - x[:, 2] + (3 + 2 * x[:, 0]) * t + rng.normal(size=n)
    return x, t, y


def ridge(x, y):
    return Ridge(alpha=len(y) * LAMBDA).fit(x, y)


def propensity(x, t):
    return LogisticRegression(C=1.0, solver="newton-cg", tol=1e-12, max_iter=1000).fit(x, t).predict_proba(x)[:, 1]


def s_learner(x, t, y):
    tau = np.full(len(y), ridge(np.column_stack([x, t]), y).coef_[-1])
    return tau.mean(), tau[t == 1].mean()


def t_learner(x, t, y):
    tau = ridge(x[t == 1], y[t == 1]).predict(x) - ridge(x[t == 0], y[t == 0]).predict(x)
    return tau.mean(), tau[t == 1].mean()


def x_learner(x, t, y):
    m1, m0 = ridge(x[t == 1], y[t == 1]), ridge(x[t == 0], y[t == 0])
    tau1 = ridge(x[t == 1], y[t == 1] - m0.predict(x[t == 1]))
    tau0 = ridge(x[t == 0], m1.predict(x[t == 0]) - y[t == 0])
    e = propensity(x, t)
    tau = e * tau0.predict(x) + (1 - e) * tau1.predict(x)
    return tau.mean(), tau[t == 1].mean()


def ipw(x, t, y):
    e = np.clip(propensity(x, t), 0.01, 0.99)
    w1, w0 = t / e, (1 - t) / (1 - e)
    ate = (w1 * y).sum() / w1.sum() - (w0 * y).sum() / w0.sum()
    odds = (1 - t) * e / (1 - e)
    att = y[t == 1].mean() - (odds * y).sum() / odds.sum()
    return ate, att


def doubly_robust(x, t, y):
    e = np.clip(propensity(x, t), 0.01, 0.99)
    mu1 = LinearRegression().fit(x[t == 1], y[t == 1]).predict(x)
    mu0 = LinearRegression().fit(x[t == 0], y[t == 0]).predict(x)
    ate = np.mean(mu1 - mu0 + t * (y - mu1) / e - (1 - t) * (y - mu0) / (1 - e))
    att = np.sum((t - (1 - t) * e / (1 - e)) * (y - mu0)) / t.sum()
    return ate, att


def matched(e, t, y, group, caliper=0.2):
    sources, targets = np.flatnonzero(t == group), np.flatnonzero(t != group)
    gap = np.abs(e[sources][:, None] - e[targets][None, :])
    nearest = gap.argmin(1)
    ok = gap[np.arange(len(sources)), nearest] <= caliper
    effect = y[sources[ok]] - y[targets[nearest[ok]]]
    return (effect if group == 1 else -effect).mean(), int(ok.sum())


def matching(x, t, y):
    e = propensity(x, t)
    att, n1 = matched(e, t, y, 1)
    atc, n0 = matched(e, t, y, 0)
    return (att * n1 + atc * n0) / (n1 + n0), att


def causal_forest(x, t, y, seed):
    from econml.grf import CausalForest

    forest = CausalForest(n_estimators=100, criterion="het", max_depth=10, min_samples_leaf=5, max_features=1,
                          max_samples=0.5, min_balancedness_tol=0.5, honest=True, inference=False,
                          fit_intercept=True, random_state=seed, n_jobs=1).fit(x, t, y)
    tau = np.asarray(forest.predict_tree_average(x)).reshape(len(y), -1)[:, 0]
    return tau.mean(), tau[t == 1].mean()


def forest_case(x, t, y):
    n = len(y)
    fits = np.array([causal_forest(x, t, y, seed) for seed in REFERENCE_SEEDS])
    ate_se, att_se = [], []
    for seed in REFERENCE_SEEDS:
        rng = np.random.default_rng(seed)
        draws = []
        for _ in range(FOREST_RESAMPLES):
            i = rng.integers(0, n, n)
            draws.append(causal_forest(x[i], t[i], y[i], int(rng.integers(2 ** 31))))
        draws = np.array(draws)
        ate_se.append(float(draws[:, 0].std(ddof=1)))
        att_se.append(float(draws[:, 1].std(ddof=1)))
    return {"resamples": FOREST_RESAMPLES, "ates": fits[:, 0].tolist(), "atts": fits[:, 1].tolist(),
            "ateStandardErrors": ate_se, "attStandardErrors": att_se}


MIN_LEAF, MAX_DEPTH = 5, 10


def leaf_effect(moments, rows):
    wy, ww = moments[rows].sum(axis=0)
    return wy / ww if ww > 1e-12 else 0.0


def both_groups(t, rows):
    treated = t[rows].sum()
    return len(rows) >= 2 and 0 < treated < len(rows)


def best_split(x, t, moments, rows, features):
    m, k = len(rows), len(rows) - 1
    parent, total_treated = leaf_effect(moments, rows), t[rows].sum()
    best_gain, best = 0.0, None
    for feature in features:  # the first best wins: candidate order, then ascending threshold
        order = np.argsort(x[rows, feature], kind="stable")
        ordered = rows[order]
        v, tt = x[ordered, feature], t[ordered]
        n_left = np.arange(1, m)
        treated_left = np.cumsum(tt)[:k]
        control_left = n_left - treated_left
        treated_right = total_treated - treated_left
        control_right = (m - n_left) - treated_right
        cumulative = np.cumsum(moments[ordered], axis=0)
        wy_left, ww_left = cumulative[:k].T
        wy_right, ww_right = (cumulative[k] - cumulative[:k]).T
        with np.errstate(divide="ignore", invalid="ignore"):
            left = wy_left / ww_left
            right = wy_right / ww_right
            gain = n_left / m * (left - parent) ** 2 + (m - n_left) / m * (right - parent) ** 2
        valid = ((v[:k] != v[1:]) & (n_left >= MIN_LEAF) & (m - n_left >= MIN_LEAF) & (treated_left >= 1)
                 & (control_left >= 1) & (treated_right >= 1) & (control_right >= 1)
                 & (ww_left > 1e-12) & (ww_right > 1e-12))
        gain = np.where(valid, gain, -np.inf)
        position = int(np.argmax(gain))
        if gain[position] > best_gain:
            lower, upper = v[position], v[position + 1]
            threshold = lower * 0.5 + upper * 0.5
            best_gain, best = gain[position], (feature, threshold if threshold < upper else lower)
    return best


def grow(x, t, moments, rows, depth, rng, max_features):
    node = {"effect": leaf_effect(moments, rows)}
    treated = t[rows].sum()
    if depth >= MAX_DEPTH or len(rows) < 2 * MIN_LEAF or treated < MIN_LEAF or len(rows) - treated < MIN_LEAF:
        return node
    split = best_split(x, t, moments, rows, rng.permutation(x.shape[1])[:max_features])
    if split is None:
        return node
    feature, threshold = split
    goes_left = x[rows, feature] <= threshold
    node.update(feature=feature, threshold=threshold,
                left=grow(x, t, moments, rows[goes_left], depth + 1, rng, max_features),
                right=grow(x, t, moments, rows[~goes_left], depth + 1, rng, max_features))
    return node


def estimate_honestly(node, x, t, moments, rows):
    node["effect"] = leaf_effect(moments, rows)
    if "feature" not in node:
        return
    goes_left = x[rows, node["feature"]] <= node["threshold"]
    left, right = rows[goes_left], rows[~goes_left]
    if not both_groups(t, left) or not both_groups(t, right):
        for key in ("feature", "threshold", "left", "right"):
            del node[key]
        return
    estimate_honestly(node["left"], x, t, moments, left)
    estimate_honestly(node["right"], x, t, moments, right)


def add_predictions(node, x, rows, sums):
    if "feature" not in node:
        sums[rows] += node["effect"]
        return
    goes_left = x[rows, node["feature"]] <= node["threshold"]
    add_predictions(node["left"], x, rows[goes_left], sums)
    add_predictions(node["right"], x, rows[~goes_left], sums)


def exact_tree(x, t, y, w, structure, estimation, rng, max_features):
    # Robinson score sufficient statistics. No outcome from the other partition enters the fit.
    moments = np.empty((len(y), 2))
    for rows in (structure, estimation):
        if rows is None:
            continue
        features = x[rows]
        residual = y[rows] - ridge(features, y[rows]).predict(features)
        moments[rows, 0] = w[rows] * residual
        moments[rows, 1] = w[rows] ** 2
    node = grow(x, t, moments, structure, 0, rng, max_features)
    if estimation is not None:
        estimate_honestly(node, x, t, moments, estimation)
    return node


def exact_forest(x, t, y, w, seed, trees=100, sample_fraction=0.5, max_features=1, subjects=None):
    rng = np.random.default_rng(seed)
    n = len(y)
    size = int(n * sample_fraction)
    structure_size = size // 2
    sums = np.zeros(n)
    if subjects is not None:
        rows_of = {}
        order = []
        for row, subject in enumerate(subjects):
            if subject not in rows_of:
                rows_of[subject] = []
                order.append(subject)
            rows_of[subject].append(row)
        order = np.array(order)
    for _ in range(trees):
        while True:
            if subjects is None:
                sample = rng.permutation(n)[:size]
                structure, estimation = sample[:structure_size], sample[structure_size:]
            else:
                perm = rng.permutation(order)
                structure_rows, estimation_rows = [], []
                for subject in perm:
                    if len(structure_rows) + len(estimation_rows) >= size:
                        break
                    (structure_rows if len(structure_rows) < structure_size else estimation_rows).extend(rows_of[subject])
                structure = np.array(structure_rows, dtype=int)
                estimation = np.array(estimation_rows, dtype=int)
            if both_groups(t, structure) and both_groups(t, estimation):
                break
        add_predictions(exact_tree(x, t, y, w, structure, estimation, rng, max_features), x, np.arange(n), sums)
    return sums / trees


def exact_forest_case(x, t, y):
    w = t - np.clip(propensity(x, t), 0.01, 0.99)
    fits = []
    for seed in REFERENCE_SEEDS:
        tau = exact_forest(x, t, y, w, seed)
        fits.append((tau.mean(), tau[t == 1].mean()))
    fits = np.array(fits)
    n = len(y)
    ate_se, att_se = [], []
    for seed in REFERENCE_SEEDS:
        rng = np.random.default_rng(seed)
        draws = []
        for _ in range(FOREST_RESAMPLES):
            i = rng.integers(0, n, n)
            xb, tb, yb = x[i], t[i], y[i]
            wb = tb - np.clip(propensity(xb, tb), 0.01, 0.99)
            tau = exact_forest(xb, tb, yb, wb, int(rng.integers(2 ** 31)), subjects=i)
            draws.append((tau.mean(), tau[tb == 1].mean()))
        draws = np.array(draws)
        ate_se.append(float(draws[:, 0].std(ddof=1)))
        att_se.append(float(draws[:, 1].std(ddof=1)))
    single = np.zeros(n)
    add_predictions(exact_tree(x, t, y, w, np.arange(n), None, np.random.default_rng(0), 3), x, np.arange(n), single)
    return {"resamples": FOREST_RESAMPLES, "ates": fits[:, 0].tolist(), "atts": fits[:, 1].tolist(),
            "ateStandardErrors": ate_se, "attStandardErrors": att_se, "fullTreeEffects": single.tolist()}


MODELS = {"SLearner": s_learner, "TLearner": t_learner, "XLearner": x_learner,
          "InverseProbabilityWeighting": ipw, "DoublyRobustEstimator": doubly_robust,
          "PropensityScoreMatching": matching}


def main():
    found = {name: metadata.version(name) for name in PINNED}
    if found != PINNED:
        sys.exit(f"unpinned versions (found, pinned): {found}, {PINNED}")
    x, t, y = data()
    n = len(y)
    names = sys.argv[1:] or [*MODELS, "CausalForest", "CausalForestExact"]
    cases = {}
    if sys.argv[1:]:
        with open(OUTPUT, encoding="utf-8") as handle:
            cases = json.load(handle)["cases"]
    if "CausalForestExact" in names:
        cases["CausalForestExact"] = case = exact_forest_case(x, t, y)
        print("CausalForestExact ATE p5..p95", np.percentile(case["ates"], [5, 50, 95]).round(4),
              "ATT", np.percentile(case["atts"], [5, 50, 95]).round(4),
              "ATE SE", np.percentile(case["ateStandardErrors"], [5, 50, 95]).round(4),
              "ATT SE", np.percentile(case["attStandardErrors"], [5, 50, 95]).round(4), flush=True)
    if "CausalForest" in names:
        cases["CausalForest"] = case = forest_case(x, t, y)
        print("CausalForest ATE p5..p95", np.percentile(case["ates"], [5, 50, 95]).round(4),
              "ATE SE", np.percentile(case["ateStandardErrors"], [5, 50, 95]).round(4),
              "ATT SE", np.percentile(case["attStandardErrors"], [5, 50, 95]).round(4), flush=True)
    for name, estimator in MODELS.items():
        if name not in names:
            continue
        ate, att = estimator(x, t, y)
        ate_se, att_se = [], []
        for seed in REFERENCE_SEEDS:
            rng = np.random.default_rng(seed)
            draws = np.array([estimator(x[i], t[i], y[i]) for i in (rng.integers(0, n, n) for _ in range(RESAMPLES))])
            ate_se.append(float(draws[:, 0].std(ddof=1)))
            att_se.append(float(draws[:, 1].std(ddof=1)))
        cases[name] = {"ate": float(ate), "att": float(att), "ateStandardErrors": ate_se, "attStandardErrors": att_se}
        print(name, round(ate, 6), round(att, 6), "ATE SE p5..p95", np.percentile(ate_se, [5, 50, 95]).round(4),
              "ATT SE", np.percentile(att_se, [5, 50, 95]).round(4), flush=True)
    result = {"generator": "scripts/reference-fixtures/causal.py", "versions": found, "resamples": RESAMPLES,
              "referenceSeeds": [REFERENCE_SEEDS.start, REFERENCE_SEEDS.stop - 1],
              "x": x.tolist(), "t": t.tolist(), "y": y.tolist(), "cases": cases}
    with open(OUTPUT, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(result, handle)
        handle.write("\n")


if __name__ == "__main__":
    main()
