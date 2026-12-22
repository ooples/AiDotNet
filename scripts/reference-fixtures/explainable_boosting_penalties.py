"""Generate the L1 and L2 reference answers for the explainable boosting models.

Prints the case table used by ExplainableBoostingPenaltyTests. Run from the repository root with
interpret-core installed (see README.md):

    python -I scripts/reference-fixtures/explainable_boosting_penalties.py

One feature, one bag, no held-out rows, no random cuts: every remaining step is deterministic, and each case is refused
unless three random states agree.
"""

import sys

import numpy as np
from interpret import __version__
from interpret.glassbox import ExplainableBoostingClassifier, ExplainableBoostingRegressor

PINNED = "0.7.8"
COUNTS = [(9, 1), (7, 4), (8, 6), (3, 9), (5, 5), (2, 12), (10, 3), (1, 8)]
CASES = [(0.0, 0.0), (0.5, 0.0), (2.0, 0.0), (0.0, 1.0), (0.0, 10.0), (1.0, 5.0), (100.0, 0.0)]


def fit(kind, l1, l2, x, y, levels, max_leaves):
    answers = []
    for seed in (1, 2, 3):
        model = kind(
            interactions=0, outer_bags=1, inner_bags=0, validation_size=0, early_stopping_rounds=0, smoothing_rounds=0,
            greedy_ratio=0, learning_rate=0.1, max_rounds=40, max_leaves=max_leaves, min_samples_leaf=2,
            min_hessian=1e-4, reg_alpha=l1, reg_lambda=l2, n_jobs=1, random_state=seed).fit(x, y)
        answers.append(model.predict_proba(levels)[:, 1] if hasattr(model, "predict_proba") else model.predict(levels))
    if not all(np.array_equal(answers[0], a) for a in answers):
        sys.exit(f"case {l1}, {l2} depends on the random state")
    return ", ".join(repr(float(v)) for v in answers[0])


def main():
    if __version__ != PINNED:
        sys.exit(f"interpret {__version__} is installed; the stored answers come from {PINNED}")
    x = np.concatenate([np.full(a + b, float(i)) for i, (a, b) in enumerate(COUNTS)]).reshape(-1, 1)
    y = np.concatenate([np.r_[np.zeros(a), np.ones(b)] for a, b in COUNTS]).astype(int)
    levels = np.arange(len(COUNTS), dtype=float).reshape(-1, 1)
    for l1, l2 in CASES:
        print("classifier", l1, l2, fit(ExplainableBoostingClassifier, l1, l2, x, y, levels, max_leaves=2))
    for l1, l2 in CASES:
        print("regressor", l1, l2, fit(ExplainableBoostingRegressor, l1, l2, x, 10.0 * y, levels, max_leaves=3))


if __name__ == "__main__":
    main()
