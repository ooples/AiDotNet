"""Generate the reference values for models whose features depend on each other.

    python -I scripts/reference-fixtures/singular_systems.py

Writes tests/AiDotNet.Tests/UnitTests/LinearAlgebra/ReferenceData/singular_systems.json. The learners without a penalty are
compared with scikit-learn's LinearRegression, policy evaluation without regularization with numpy.linalg.lstsq. The points to
predict don't share the dependence of the training rows, so they show which of the many solutions was taken. The script refuses
to run against other versions.
"""

import json
import os
import sys

import numpy as np
import sklearn
from sklearn.linear_model import LinearRegression

PINNED = ("2.5.5", "1.10.0")
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tests", "AiDotNet.Tests", "UnitTests", "LinearAlgebra",
                   "ReferenceData", "singular_systems.json")


def learners(name, x, new, rng):
    t = np.arange(len(x)) % 2
    y = 1.5 + x @ np.linspace(1.0, -0.5, x.shape[1]) + t * (2.0 + 0.7 * x[:, 0]) + 0.1 * rng.normal(size=len(x))
    treated, control = (LinearRegression().fit(x[t == g], y[t == g]) for g in (1, 0))
    single = LinearRegression().fit(np.column_stack([t, x]), y)
    return {"name": name, "rows": len(x), "columns": x.shape[1], "x": x.ravel().tolist(), "treatment": t.tolist(), "y": y.tolist(),
            "new": new.ravel().tolist(), "tLearner": (treated.predict(new) - control.predict(new)).tolist(), "sLearner": float(single.coef_[0])}


def policy(rng):
    gamma = 0.9
    s, following = rng.normal(size=(2, 12, 2))
    s, following = (np.column_stack([v, v[:, 0] + 10.0 * v[:, 1]]) for v in (s, following))
    reward, done = rng.normal(size=12), np.arange(12) % 4 == 3
    a = s.T @ (s - gamma * following * ~done[:, None])
    return {"gamma": gamma, "states": s.ravel().tolist(), "next": following.ravel().tolist(), "rewards": reward.tolist(), "done": done.tolist(),
            "weights": np.linalg.lstsq(a, s.T @ reward, rcond=None)[0].tolist()}


def main():
    if (np.__version__, sklearn.__version__) != PINNED:
        sys.exit(f"needs NumPy and scikit-learn {PINNED}, found {(np.__version__, sklearn.__version__)}")
    rng = np.random.default_rng(7)
    base = rng.normal(size=(24, 2))
    scaled = np.column_stack([base[:, 0], 10.0 * base[:, 0] - 3.0, base[:, 1], base.sum(axis=1)])
    result = {"learners": [learners("dependent", scaled, rng.normal(size=(5, 4)), rng),
                           learners("wide", rng.normal(size=(10, 8)), rng.normal(size=(5, 8)), rng)],
              "policy": policy(rng)}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        json.dump(result, f, separators=(",", ":"), allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
