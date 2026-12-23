"""Reference results for the models in src/CausalInference.

Writes tests/AiDotNet.Tests/UnitTests/CausalInference/ReferenceData/causal_effects_reference.json, read by
CausalEffectsReferenceTests: data with a confounded treatment and an effect that differs between people, and what EconML and
DoWhy estimate on it with the same models that the test gives to AiDotNet. "linear" uses linear and logistic regression,
"nearest" uses the k nearest neighbours, which need no random numbers.

The folds, the rows of each tree and their honest halves are random in EconML, so they are written too and the test fits with
them. The results then have to agree exactly, including the forest's intervals and average effects.

DoWhy matches one neighbour. More neighbours, a caliper and the balance before and after matching are computed here from their
definitions.

"seconds" is the time of each EconML fit and prediction on this machine, for orientation only.

pip install econml==0.17.1 dowhy==0.14 scikit-learn
python scripts/reference-fixtures/causal_effects.py
"""
import json
import pathlib
import time
import warnings

import dowhy
import numpy as np
import pandas as pd
from econml.dml import CausalForestDML
from econml.dr import LinearDRLearner
from econml.metalearners import SLearner, TLearner, XLearner
from scipy.special import logit
from sklearn.linear_model import LinearRegression, LogisticRegression
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor

warnings.filterwarnings("ignore")
OUT = (pathlib.Path(__file__).resolve().parents[2] / "tests/AiDotNet.Tests/UnitTests/CausalInference"
       / "ReferenceData/causal_effects_reference.json")
SEED, ROWS, NEW_ROWS = 7, 200, 25


def draw(r, n):
    x = np.column_stack([r.normal(3, 1, n), r.uniform(20, 60, n), r.normal(0, 2, n)])
    t = (r.random(n) < 1 / (1 + np.exp(-(0.8 * (x[:, 0] - 3) + 0.04 * (x[:, 1] - 40))))).astype(int)
    effect = 1 + np.where(x[:, 0] > 3, 1.5, 0) + 0.3 * x[:, 2]
    y = 10 + x[:, 0] ** 2 + 0.1 * x[:, 1] + effect * t + r.normal(0, 0.5, n)
    return np.round(x, 6), t, np.round(y, 6)


def logistic():
    return LogisticRegression(C=1, solver="newton-cholesky", tol=1e-12, max_iter=1000)


MODELS = {
    "linear": (LinearRegression, logistic),
    "nearest": (lambda: KNeighborsRegressor(7), lambda: KNeighborsClassifier(25)),
}

r = np.random.default_rng(SEED)
x, t, y = draw(r, ROWS)
new = draw(r, NEW_ROWS)[0]
folds = np.empty(ROWS, int)
for group in (0, 1):
    members = r.permutation(np.flatnonzero(t == group))
    folds[members] = np.arange(len(members)) % 2
splits = [(np.flatnonzero(folds != k), np.flatnonzero(folds == k)) for k in range(2)]
result = {"x": x, "treatment": t, "outcome": y, "new": new, "folds": folds, "seconds": {}}


def timed(name, action):
    start = time.perf_counter()
    value = action()
    result["seconds"][name] = round(time.perf_counter() - start, 3)
    return value


for name, (regressor, classifier) in MODELS.items():
    learners = {
        "s": SLearner(overall_model=regressor()),
        "t": TLearner(models=regressor()),
        "x": XLearner(models=regressor(), propensity_model=classifier()),
    }
    out = {key: timed(f"{name} {key}", lambda: learner.fit(y, t, X=x).effect(new)) for key, learner in learners.items()}
    if name == "nearest":
        # EconML shows the model the treatment twice, as "untreated" and as "treated", which doubles its share in a distance.
        # AiDotNet adds the one indicator of the definition (Kuenzel et al. 2019).
        single = regressor().fit(np.column_stack([x, t]), y)
        out["s"] = single.predict(np.column_stack([new, np.ones(NEW_ROWS)])) - single.predict(np.column_stack([new, np.zeros(NEW_ROWS)]))
    for key, cv in (("dr", 1), ("dr_folds", splits)):
        learner = LinearDRLearner(model_regression=regressor(), model_propensity=classifier(), cv=cv)
        learner.fit(y, t, X=x)
        out[key] = learner.effect(new)
        out[key + "_ate"] = float(learner.ate(x))

    forests = {
        "forest": dict(n_estimators=40, min_samples_leaf=5, min_samples_split=10, max_samples=0.45, min_balancedness_tol=0.45),
        "forest_options": dict(n_estimators=24, min_samples_leaf=3, min_samples_split=20, max_samples=0.3, max_depth=2,
                               min_balancedness_tol=0.2),
        "forest_dishonest": dict(n_estimators=12, min_samples_leaf=8, max_samples=0.5, honest=False),
    }
    for key, options in forests.items():
        forest = CausalForestDML(model_y=regressor(), model_t=classifier(), discrete_treatment=True, cv=splits,
                                 random_state=3, max_features=None, n_jobs=1, **options)
        effects = timed(f"{name} {key}", lambda: forest.fit(y, t, X=x).effect(new))
        inner = forest.model_cate.estimators_[0]
        chosen = inner.get_subsample_inds()
        halves = [tree.get_train_test_split_inds() for tree in inner]
        lower, upper = forest.effect_interval(new, alpha=0.1)
        out[key] = {
            "effects": effects, "lower": lower, "upper": upper,
            "ate": float(np.ravel(forest.ate_)[0]), "ate_error": float(np.ravel(forest.ate_stderr_)[0]),
            "att": float(np.ravel(forest.att_(T=1))[0]), "att_error": float(np.ravel(forest.att_stderr_(T=1))[0]),
            "structure": [rows[a] for rows, (a, _) in zip(chosen, halves)],
            "estimation": [rows[b] for rows, (_, b) in zip(chosen, halves)],
        }
    result[name] = out

# DoWhy: propensity score matching and weighting with its default model, logistic regression.
frame = pd.DataFrame(x, columns=["a", "b", "c"]).assign(t=t.astype(bool), y=y)
def estimate(method, units, **init):
    # A new model each time: DoWhy keeps the first estimator of a method and ignores later settings.
    model = dowhy.CausalModel(frame, treatment="t", outcome="y", common_causes=["a", "b", "c"])
    estimand = model.identify_effect(proceed_when_unidentifiable=True)
    params = {"init_params": {"propensity_score_model": logistic(), **init}}
    return float(model.estimate_effect(estimand, method_name=f"backdoor.propensity_score_{method}", target_units=units,
                                       method_params=params).value)


scores = logistic().fit(x, t).predict_proba(x)[:, 1]
result["scores"] = scores
result["dowhy"] = {
    **{f"matching_{u}": estimate("matching", u) for u in ("ate", "att")},
    **{f"weighting_{w}": estimate("weighting", "ate", weighting_scheme=w)
       for w in ("ips_weight", "ips_normalized_weight", "ips_stabilized_weight")},
    "weighting_att": estimate("weighting", "att", weighting_scheme="ips_normalized_weight"),
}


def matched_effect(source, neighbours, width):
    """Mean over the source rows with a match of the outcome difference to the matched rows of the other group."""
    rows, others = np.flatnonzero(t == source), np.flatnonzero(t != source)
    differences, use = [], np.zeros(ROWS)
    for row in rows:
        distance = np.abs(logit(scores[others]) - logit(scores[row])) if np.isfinite(width) else np.abs(scores[others] - scores[row])
        near = others[np.argsort(distance, kind="stable")[:neighbours]]
        near = near[np.abs(logit(scores[near]) - logit(scores[row])) <= width]
        if len(near):
            differences.append((y[row] - y[near].mean()) * (1 if source else -1))
            use[near] += 1 / len(near)
            use[row] = 1
    return np.mean(differences), len(differences), use


def spread(values):
    return np.sqrt((values[t == 1].var(axis=0, ddof=1) + values[t == 0].var(axis=0, ddof=1)) / 2)


result["matching"] = []
for neighbours, caliper in ((1, None), (3, None), (3, 0.2), (1, 0.05)):
    width = np.inf if caliper is None else caliper * spread(logit(scores))
    treated, n1, use = matched_effect(1, neighbours, width)
    control, n0, _ = matched_effect(0, neighbours, width)
    treated_rows = (t == 1) & (use > 0)
    weights = np.where(t == 0, use, 0)
    result["matching"].append({
        "neighbours": neighbours, "caliper": caliper, "att": treated, "treated_matched": n1,
        "ate": (treated * n1 + control * n0) / (n1 + n0),
        "before": (x[t == 1].mean(0) - x[t == 0].mean(0)) / spread(x),
        "after": (x[treated_rows].mean(0) - np.average(x, axis=0, weights=weights)) / spread(x),
    })

OUT.parent.mkdir(parents=True, exist_ok=True)
OUT.write_text(json.dumps(result, default=lambda v: v.item() if isinstance(v, np.generic) else v.tolist()) + "\n", newline="\n")
print(OUT, OUT.stat().st_size, result["seconds"], result["dowhy"])
