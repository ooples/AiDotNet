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

- SLearner: linear regression on [X, T]; effect = coef_T.
- TLearner: linear regression per arm; effect = mu1(x) - mu0(x).
- XLearner (Kunzel et al. 2019): T-learner arms, imputed effects D1 = Y1 - mu0(X1), D0 = mu1(X0) - Y0 regressed by
  linear regression; tau = e tau0 + (1 - e) tau1, e from the propensity model.
- Propensity model: LogisticRegression(C = 1) solved to convergence (newton-cg, tol 1e-12), DoWhy's default.
- InverseProbabilityWeighting: Hajek with propensities clipped to [0.05, 0.95]; ATT reweights controls by e / (1 - e).
- DoublyRobustEstimator: AIPW with one linear regression on [X, T] and propensities clipped to [1e-6, 1 - 1e-6], as econml's
  DRLearner without cross-fitting.
- PropensityScoreMatching: nearest neighbour on the propensity with replacement, ATT from treated
  matched to controls, ATC from controls matched to treated, ATE = (ATT n1 + ATC n0) / n (DoWhy's estimator).

causal_effects.py covers the causal forest.

Run with the pinned interpreter:  python -I scripts/reference-fixtures/causal.py [model ...]
Naming models regenerates only those and merges them into the existing file.

Environment: numpy 2.5.5 and scikit-learn 1.10.0 (the PINNED dictionary; the script refuses any other version).
"""

import importlib.metadata as metadata
import json
import os
import sys
import warnings

import numpy as np
from sklearn.linear_model import LinearRegression, LogisticRegression

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUTPUT = os.path.join(ROOT, "tests", "AiDotNet.Tests", "UnitTests", "CausalInference", "ReferenceData",
                      "causal_standard_errors.json")
PINNED = {"scikit-learn": "1.10.0", "numpy": "2.5.5"}
warnings.filterwarnings("ignore", category=FutureWarning)  # scikit-learn 1.10 deprecates C in favour of alpha = 1 / C
RESAMPLES = 100
REFERENCE_SEEDS = range(1, 51)


def data():
    rng = np.random.default_rng(5)
    n = 2000
    x = rng.normal(size=(n, 3))
    p = 1 / (1 + np.exp(-(0.8 * x[:, 0] - 0.5 * x[:, 1])))
    t = (rng.random(n) < p).astype(int)
    y = 1 + 2 * x[:, 0] + x[:, 1] - x[:, 2] + (3 + 2 * x[:, 0]) * t + rng.normal(size=n)
    return x, t, y


def regression(x, y):
    return LinearRegression().fit(x, y)


def propensity(x, t):
    return LogisticRegression(C=1.0, solver="newton-cg", tol=1e-12, max_iter=1000).fit(x, t).predict_proba(x)[:, 1]


def s_learner(x, t, y):
    tau = np.full(len(y), regression(np.column_stack([x, t]), y).coef_[-1])
    return tau.mean(), tau[t == 1].mean()


def t_learner(x, t, y):
    tau = regression(x[t == 1], y[t == 1]).predict(x) - regression(x[t == 0], y[t == 0]).predict(x)
    return tau.mean(), tau[t == 1].mean()


def x_learner(x, t, y):
    m1, m0 = regression(x[t == 1], y[t == 1]), regression(x[t == 0], y[t == 0])
    tau1 = regression(x[t == 1], y[t == 1] - m0.predict(x[t == 1]))
    tau0 = regression(x[t == 0], m1.predict(x[t == 0]) - y[t == 0])
    e = propensity(x, t)
    tau = e * tau0.predict(x) + (1 - e) * tau1.predict(x)
    return tau.mean(), tau[t == 1].mean()


def ipw(x, t, y):
    e = np.clip(propensity(x, t), 0.05, 0.95)
    w1, w0 = t / e, (1 - t) / (1 - e)
    ate = (w1 * y).sum() / w1.sum() - (w0 * y).sum() / w0.sum()
    odds = (1 - t) * e / (1 - e)
    att = y[t == 1].mean() - (odds * y).sum() / odds.sum()
    return ate, att


def doubly_robust(x, t, y):
    e = np.clip(propensity(x, t), 1e-6, 1 - 1e-6)
    model = regression(np.column_stack([x, t]), y)
    mu1, mu0 = (model.predict(np.column_stack([x, np.full(len(y), arm)])) for arm in (1, 0))
    ate = np.mean(mu1 - mu0 + t * (y - mu1) / e - (1 - t) * (y - mu0) / (1 - e))
    att = np.sum((t - (1 - t) * e / (1 - e)) * (y - mu0)) / t.sum()
    return ate, att


def matched(e, t, y, group):
    sources, targets = np.flatnonzero(t == group), np.flatnonzero(t != group)
    gap = np.abs(e[sources][:, None] - e[targets][None, :])
    nearest = gap.argmin(1)
    effect = y[sources] - y[targets[nearest]]
    return (effect if group == 1 else -effect).mean(), len(sources)


def matching(x, t, y):
    e = propensity(x, t)
    att, n1 = matched(e, t, y, 1)
    atc, n0 = matched(e, t, y, 0)
    return (att * n1 + atc * n0) / (n1 + n0), att


MODELS = {"SLearner": s_learner, "TLearner": t_learner, "XLearner": x_learner,
          "InverseProbabilityWeighting": ipw, "DoublyRobustEstimator": doubly_robust,
          "PropensityScoreMatching": matching}


def main():
    found = {name: metadata.version(name) for name in PINNED}
    if found != PINNED:
        sys.exit(f"unpinned versions (found, pinned): {found}, {PINNED}")
    x, t, y = data()
    n = len(y)
    names = sys.argv[1:] or list(MODELS)
    cases = {}
    if sys.argv[1:]:
        with open(OUTPUT, encoding="utf-8") as handle:
            cases = json.load(handle)["cases"]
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
