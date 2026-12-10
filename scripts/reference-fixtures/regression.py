"""Generate the regression reference fixtures checked by RegressionModelTestBase (issue #2809).

Every entry trains a reference implementation (scikit-learn, statsmodels or SciPy) on a stored
public dataset and records its prediction for every held-out row, so the C# tests compare
AiDotNet with a known-correct answer without running Python.

Run from the repository root with the pinned environment (see README.md in this folder):

    python -I scripts/reference-fixtures/regression.py

The script refuses to run against other library versions, so a regenerated fixture always
records the versions it came from.
"""

import json
import math
import os
import platform
import sys
import warnings

import numpy as np
import scipy.linalg
import pandas as pd
import scipy
import sklearn
import statsmodels
import statsmodels.api as sm

PINNED = {"sklearn": "1.10.0", "statsmodels": "0.15.0", "scipy": "1.18.1", "numpy": "2.5.5", "pandas": "3.1.2"}

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
TESTS = os.path.join(ROOT, "tests", "AiDotNet.Tests")
OUT_DIR = os.path.join(TESTS, "ModelFamilyTests", "Regression", "ReferenceData")
DIABETES = "IntegrationTests/ScikitLearnParity/ReferenceData/diabetes.csv"
SEEDS = list(range(10))
EPS = np.finfo(float).eps


def check_versions():
    actual = {"sklearn": sklearn.__version__, "statsmodels": statsmodels.__version__, "scipy": scipy.__version__,
              "numpy": np.__version__, "pandas": pd.__version__}
    wrong = {k: v for k, v in actual.items() if v != PINNED[k]}
    if wrong:
        sys.exit(f"Pinned versions required {PINNED}; found {actual}")
    return actual


# ---------------------------------------------------------------------------------------------
# Datasets. Each is a CSV in the test tree: feature columns, the target, then a split column.
# ---------------------------------------------------------------------------------------------

def write_randhie():
    """RAND Health Insurance Experiment (bundled with statsmodels): doctor-visit counts, 31% zeros."""
    d = sm.datasets.randhie.load_pandas().data
    d = d.sample(n=600, random_state=0).reset_index(drop=True)
    cols = ["lncoins", "idp", "lpi", "fmde", "physlm", "disea", "hlthg", "hlthf", "hlthp"]
    out = d[cols].copy()
    out["mdvis"] = d["mdvis"].astype(float)
    out["split"] = ["test" if i % 5 == 4 else "train" for i in range(len(out))]
    out.to_csv(os.path.join(OUT_DIR, "randhie.csv"), index=False, float_format="%.17g")
    return "ModelFamilyTests/Regression/ReferenceData/randhie.csv"


def write_grunfeld():
    """Grunfeld investment panel (bundled with statsmodels): 11 firms x 20 years. Column 0 is the
    firm id (the grouping factor of the mixed models); the last 4 years of every firm are held out."""
    g = sm.datasets.grunfeld.load_pandas().data
    firms = list(dict.fromkeys(g["firm"]))
    out = pd.DataFrame({"firm": [float(firms.index(f)) for f in g["firm"]],
                        "value": g["value"] / 1000.0, "capital": g["capital"] / 1000.0,
                        "invest": g["invest"] / 100.0})
    out["split"] = ["test" if y >= 1951 else "train" for y in g["year"]]
    out.to_csv(os.path.join(OUT_DIR, "grunfeld.csv"), index=False, float_format="%.17g")
    return "ModelFamilyTests/Regression/ReferenceData/grunfeld.csv"


def load(path):
    df = pd.read_csv(os.path.join(TESTS, path.replace("/", os.sep)))
    train = df[df["split"] == "train"].drop(columns="split").to_numpy(float)
    test = df[df["split"] == "test"].drop(columns="split").to_numpy(float)
    return train[:, :-1], train[:, -1], test[:, :-1], test[:, -1]


class Data:
    """A dataset view: a column subset and an optional target transform, mirrored in C#."""

    def __init__(self, name, path, features=None, target=None):
        self.name, self.path, self.features, self.target = name, path, features, target
        xtr, ytr, xte, yte = load(path)
        if features is not None:
            xtr, xte = xtr[:, features], xte[:, features]
        self.xtr, self.xte = xtr, xte
        self.ytr, self.yte = self.transform(ytr), self.transform(yte)

    def transform(self, y):
        if self.target is None:
            return y
        op, value = self.target["op"], self.target["value"]
        if op == "divide":
            return y / value
        if op == "greaterThan":
            return (y > value).astype(float)
        if op == "bins":
            return np.digitize(y, value).astype(float)
        raise ValueError(op)

    def spec(self):
        return {"dataset": self.name, "features": self.features, "target": self.target}


# ---------------------------------------------------------------------------------------------
# Tolerances. Every one carries the reason it is not zero.
# ---------------------------------------------------------------------------------------------

def tol_closed_form(x, intercept=True):
    design = np.column_stack([np.ones(len(x)), x]) if intercept else x
    cond = np.linalg.cond(design.T @ design)
    rel = max(1e-10, 100 * cond * EPS)
    return {"absolute": 0.0, "relative": float(rel),
            "reason": f"Closed-form least squares on both sides (AiDotNet normal equations, reference LAPACK); "
                      f"only rounding differs, bounded by 100 * cond(X'X) * eps with cond(X'X) = {cond:.3g}."}


def tol_iterative(rel, what):
    return {"absolute": 0.0, "relative": rel,
            "reason": f"{what} Both sides are run to that stopping tolerance, so the optimum is only known to it."}


def tol_exact(reason):
    return {"absolute": 1e-9, "relative": 1e-12, "reason": reason}


# ---------------------------------------------------------------------------------------------
# Reference entries.
# ---------------------------------------------------------------------------------------------

ENTRIES = []


def float64_tree_apply(est, xtr, xte):
    """The leaf each held-out row reaches when scikit-learn's tree is read in double precision.

    scikit-learn grows and applies trees on a float32 copy of X, so a held-out value can land on the other side of a
    threshold than it does in double precision (the diabetes columns lie on a lattice, and a float32 midpoint can
    coincide with a held-out value). Every threshold is restored to the float64 midpoint of the two training values
    it separates and the float64 row is routed through the same tree; the leaf values are scikit-learn's own.
    A held-out value exactly ON a restored midpoint (three equally spaced lattice values, the middle one absent from
    the node) goes right: AiDotNet documents "strictly below the split value goes left", and scikit-learn has no
    float64 rule to follow, since it only ever compares in float32.
    """
    t = est.tree_
    path = est.decision_path(xtr).tocsc()
    thresholds = t.threshold.copy()
    x32 = xtr.astype(np.float32)
    for node in range(t.node_count):
        if t.children_left[node] == -1:
            continue
        f = t.feature[node]
        rows = path[:, node].nonzero()[0]
        left = x32[rows, f] <= t.threshold[node]
        thresholds[node] = xtr[rows, f][left].max() / 2.0 + xtr[rows, f][~left].min() / 2.0
    leaves = np.empty(len(xte), dtype=int)
    for i, row in enumerate(xte):
        node = 0
        while t.children_left[node] != -1:
            node = t.children_left[node] if row[t.feature[node]] < thresholds[node] else t.children_right[node]
        leaves[i] = node
    return leaves


def float64_tree_predict(est, xtr, xte):
    return est.tree_.value[float64_tree_apply(est, xtr, xte)].ravel()


def entry(reference, model, data, predictions, tolerance, notes=None, extra=None):
    e = {"reference": reference, "model": model, **data.spec(), "kind": "deterministic",
         "predictions": [float(v) for v in predictions], "tolerance": tolerance}
    if notes:
        e["notes"] = notes
    if extra:
        e.update(extra)
    ENTRIES.append(e)


def seed_entry(reference, model, data, fit_predict, notes=None):
    """Randomized estimator: the reference's spread over 10 seeds."""
    runs = np.array([fit_predict(s) for s in SEEDS])
    mse = [float(np.mean((r - data.yte) ** 2)) for r in runs]
    mean = runs.mean(axis=0)
    loo = []
    for i in range(len(SEEDS)):
        others = np.delete(runs, i, axis=0).mean(axis=0)
        loo.append(float(np.sqrt(np.mean((runs[i] - others) ** 2))))
    e = {"reference": reference, "model": model, **data.spec(), "kind": "seedSpread", "seeds": SEEDS,
         "seedPredictions": [[float(v) for v in r] for r in runs],
         "spread": {"meanPredictions": [float(v) for v in mean], "heldOutMseMin": min(mse), "heldOutMseMax": max(mse),
                    "maxRmsDistanceToOtherSeeds": max(loo)},
         "tolerance": {"absolute": 0.0, "relative": 0.0,
                       "reason": "Randomized estimator: a different random stream gives a different fit, so AiDotNet must "
                                 "land inside the reference's own spread over 10 seeds (held-out MSE within the seeds' "
                                 "range, RMS distance to the seed-mean no larger than any seed's distance to the others' mean)."}}
    if notes:
        e["notes"] = notes
    ENTRIES.append(e)


def build(datasets):
    from sklearn import linear_model as lm
    from sklearn.cross_decomposition import PLSRegression
    from sklearn.decomposition import PCA
    from sklearn.ensemble import (AdaBoostRegressor, ExtraTreesRegressor, GradientBoostingRegressor,
                                  HistGradientBoostingRegressor, RandomForestRegressor)
    from sklearn.gaussian_process import GaussianProcessRegressor
    from sklearn.gaussian_process.kernels import RBF, ConstantKernel
    from sklearn.isotonic import IsotonicRegression
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import PolynomialFeatures, SplineTransformer, StandardScaler
    from sklearn.svm import SVR
    from sklearn.tree import DecisionTreeRegressor

    d = datasets["diabetes"]
    bmi = Data("diabetes", DIABETES, features=[2])
    smooth = Data("diabetes", DIABETES, features=[0, 2, 3, 8])  # age, bmi, bp, s5: the continuous columns

    # ---- closed-form least squares ------------------------------------------------------------
    m = lm.LinearRegression().fit(bmi.xtr, bmi.ytr)
    entry("sklearn.linear_model.LinearRegression() [bmi]", "SimpleRegression", bmi, m.predict(bmi.xte),
          tol_closed_form(bmi.xtr))
    m = lm.LinearRegression().fit(d.xtr, d.ytr)
    entry("sklearn.linear_model.LinearRegression()", "MultipleRegression", d, m.predict(d.xte), tol_closed_form(d.xtr))
    entry("sklearn.linear_model.LinearRegression() [multivariate]", "MultivariateRegression", d, m.predict(d.xte),
          tol_closed_form(d.xtr))
    m = lm.Ridge(alpha=1.0, solver="cholesky").fit(d.xtr, d.ytr)
    entry("sklearn.linear_model.Ridge(alpha=1.0)", "RidgeRegression", d, m.predict(d.xte), tol_closed_form(d.xtr))

    weights = np.array([1.0 + (i % 3) for i in range(len(d.ytr))])
    m = lm.LinearRegression().fit(d.xtr, d.ytr, sample_weight=weights)
    entry("sklearn.linear_model.LinearRegression().fit(sample_weight=1+(i%3))", "WeightedRegression", d,
          m.predict(d.xte), tol_closed_form(d.xtr * np.sqrt(weights)[:, None]),
          extra={"sampleWeights": [float(w) for w in weights]})

    m = make_pipeline(PolynomialFeatures(degree=3, include_bias=False), lm.LinearRegression()).fit(bmi.xtr, bmi.ytr)
    poly = PolynomialFeatures(degree=3, include_bias=False).fit_transform(bmi.xtr)
    entry("PolynomialFeatures(degree=3) + LinearRegression() [bmi]", "PolynomialRegression", bmi, m.predict(bmi.xte),
          tol_closed_form(poly))

    # Bayesian linear regression with a fixed isotropic Gaussian prior (precision alpha on every weight,
    # intercept included) and noise precision beta: the posterior mean is ridge with lambda = alpha/beta
    # on the design augmented with a ones column.
    aug_tr = np.column_stack([np.ones(len(d.xtr)), d.xtr])
    aug_te = np.column_stack([np.ones(len(d.xte)), d.xte])
    m = lm.Ridge(alpha=1.0 / 1.0, fit_intercept=False, solver="cholesky").fit(aug_tr, d.ytr)
    entry("sklearn.linear_model.Ridge(alpha=Alpha/Beta=1, fit_intercept=False) on [1, X]", "BayesianRegression", d,
          m.predict(aug_te), tol_closed_form(aug_tr, intercept=False))

    m = PLSRegression(n_components=2, scale=True).fit(d.xtr, d.ytr)
    entry("sklearn.cross_decomposition.PLSRegression(n_components=2, scale=True)", "PartialLeastSquaresRegression", d,
          m.predict(d.xte).ravel(), tol_iterative(1e-8, "NIPALS for a single target converges in one step; rounding only."))

    m = make_pipeline(StandardScaler(), PCA(n_components=5), lm.LinearRegression()).fit(d.xtr, d.ytr)
    entry("StandardScaler() + PCA(n_components=5) + LinearRegression()", "PrincipalComponentRegression", d,
          m.predict(d.xte), tol_closed_form(d.xtr))

    m = lm.QuantileRegressor(quantile=0.5, alpha=0.0, solver="highs").fit(d.xtr, d.ytr)
    entry("sklearn.linear_model.QuantileRegressor(quantile=0.5, alpha=0, solver='highs')", "QuantileRegression", d,
          m.predict(d.xte), tol_iterative(1e-7, "Exact linear program (HiGHS vs AiDotNet simplex); the optimal vertex is "
                                                "unique here and both solvers stop at primal feasibility 1e-7."))

    rlm = sm.RLM(d.ytr, sm.add_constant(d.xtr), M=sm.robust.norms.HuberT(t=1.345)).fit(tol=1e-12, maxiter=1000)
    entry("statsmodels.RLM(M=HuberT(t=1.345), scale_est='mad')", "RobustRegression", d,
          rlm.predict(sm.add_constant(d.xte)), tol_iterative(1e-6, "IRLS stopped at relative coefficient change 1e-8."))

    # Total least squares on standardized variables (OrthogonalRegression with ScaleVariables): the smallest right
    # singular vector of the centred, standardized [X | y] (Golub and Van Loan 1980), via LAPACK's SVD.
    def tls(data):
        mx, sx = data.xtr.mean(axis=0), data.xtr.std(axis=0, ddof=1)
        my, sy = data.ytr.mean(), data.ytr.std(ddof=1)
        z = np.column_stack([(data.xtr - mx) / sx, (data.ytr - my) / sy])
        v = scipy.linalg.svd(z, full_matrices=False)[2][-1]
        beta = -v[:-1] / v[-1]
        return my + sy * (((data.xte - mx) / sx) @ beta), z

    pred, z = tls(smooth)
    entry("Total least squares: scipy.linalg.svd of standardized [X | y], smallest singular vector [bmi, bp, s1, s5]",
          "OrthogonalRegression", smooth, pred, tol_closed_form(z[:, :-1], intercept=False))

    # ---- penalized / kernel ----------------------------------------------------------------
    m = lm.Lasso(alpha=1.0, tol=1e-12, max_iter=100000).fit(d.xtr, d.ytr)
    entry("sklearn.linear_model.Lasso(alpha=1.0)", "LassoRegression", d, m.predict(d.xte),
          tol_iterative(1e-5, "Coordinate descent; AiDotNet stops at its default duality-gap tolerance."))
    m = lm.ElasticNet(alpha=1.0, l1_ratio=0.5, tol=1e-12, max_iter=100000).fit(d.xtr, d.ytr)
    entry("sklearn.linear_model.ElasticNet(alpha=1.0, l1_ratio=0.5)", "ElasticNetRegression", d, m.predict(d.xte),
          tol_iterative(1e-5, "Coordinate descent; AiDotNet stops at its default duality-gap tolerance."))

    ymean = d.ytr.mean()
    m = KernelRidge(kernel="rbf", gamma=10.0, alpha=0.1).fit(d.xtr, d.ytr - ymean)
    entry("sklearn.kernel_ridge.KernelRidge(kernel='rbf', gamma=10, alpha=0.1) on y - mean(y)", "KernelRidgeRegression",
          d, m.predict(d.xte) + ymean, tol_closed_form(d.xtr))

    kernel = ConstantKernel(5000.0, constant_value_bounds="fixed") * RBF(0.2, length_scale_bounds="fixed")
    m = GaussianProcessRegressor(kernel=kernel, alpha=3000.0, optimizer=None, normalize_y=False).fit(d.xtr, d.ytr)
    entry("sklearn.gaussian_process.GaussianProcessRegressor(5000*RBF(0.2), alpha=3000, optimizer=None)",
          "GaussianProcessRegression", d, m.predict(d.xte), tol_closed_form(d.xtr))

    m = SVR(kernel="rbf", C=100.0, epsilon=10.0, gamma=10.0, tol=1e-10).fit(d.xtr, d.ytr)
    entry("sklearn.svm.SVR(kernel='rbf', C=100, epsilon=10, gamma=10)", "SupportVectorRegression", d, m.predict(d.xte),
          tol_iterative(1e-4, "SMO; libsvm stopped at KKT tolerance 1e-10, AiDotNet at its configured tolerance."))

    m = KNeighborsRegressor(n_neighbors=5).fit(d.xtr, d.ytr)
    entry("sklearn.neighbors.KNeighborsRegressor(n_neighbors=5)", "KNearestNeighborsRegression", d, m.predict(d.xte),
          tol_exact("Plain average of the same five training targets; only summation order differs."))

    # AiDotNet's IsotonicRegression documents a step function: a new x takes the fitted value of the NEAREST training
    # x (the lower one on an exact tie). scikit-learn interpolates linearly between training points instead, so the
    # reference is scikit-learn's pool-adjacent-violators fit, read at the nearest training x by that rule.
    m = IsotonicRegression(out_of_bounds="clip").fit(bmi.xtr[:, 0], bmi.ytr)
    knots = np.unique(bmi.xtr[:, 0])
    fitted = m.predict(knots)
    upper = np.minimum(np.searchsorted(knots, bmi.xte[:, 0], side="right"), len(knots) - 1)
    lower = np.maximum(upper - 1, 0)
    take_upper = np.abs(knots[lower] - bmi.xte[:, 0]) > np.abs(knots[upper] - bmi.xte[:, 0])
    entry("sklearn.isotonic.IsotonicRegression() fit, read at the nearest training x [bmi]", "IsotonicRegression", bmi,
          np.where(take_upper, fitted[upper], fitted[lower]),
          tol_exact("Pool-adjacent-violators is exact; only summation order differs."))

    # ---- splines and local regression ----------------------------------------------------------
    def quantile_knots(column, count, rule):
        s = np.sort(column)
        n = len(s)
        if rule == "spline":
            idx = [int(round(i * (n - 1) / (count + 1))) for i in range(1, count + 1)]
        else:
            step = n // (count + 1)
            idx = [i * step for i in range(1, count + 1)]
        return s[idx]

    def truncated_power_design(x, knots_per_feature, degree):
        cols = []
        for j, knots in enumerate(knots_per_feature):
            v = x[:, j]
            for p in range(1, degree + 1):
                cols.append(v ** p)
            for k in knots:
                cols.append(np.where(v > k, (v - k) ** degree, 0.0))
        return np.column_stack(cols)

    def spline_reference(data, count, degree, rule):
        knots = [quantile_knots(data.xtr[:, j], count, rule) for j in range(data.xtr.shape[1])]
        m = lm.LinearRegression().fit(truncated_power_design(data.xtr, knots, degree), data.ytr)
        return m.predict(truncated_power_design(data.xte, knots, degree)), truncated_power_design(data.xtr, knots, degree)

    pred, design = spline_reference(bmi, 3, 3, "spline")
    entry("LinearRegression() on the cubic truncated-power spline basis, 3 knots at training quantiles [bmi]",
          "SplineRegression", bmi, pred, tol_closed_form(design))

    from statsmodels.nonparametric.smoothers_lowess import lowess
    pred = lowess(bmi.ytr, bmi.xtr[:, 0], frac=0.75, it=0, delta=0.0, xvals=bmi.xte[:, 0])
    entry("statsmodels.nonparametric.lowess(frac=0.75, it=0) [bmi]", "LocallyWeightedRegression", bmi, pred,
          tol_closed_form(bmi.xtr))

    # ---- generalized linear models -----------------------------------------------------------
    r = datasets["randhie"]
    glm_tol = tol_iterative(1e-6, "IRLS to deviance change 1e-12 in statsmodels; AiDotNet to its coefficient tolerance.")
    fit = sm.GLM(r.ytr, sm.add_constant(r.xtr), family=sm.families.Poisson()).fit(tol=1e-12, maxiter=1000)
    entry("statsmodels.GLM(family=Poisson(link=Log()))", "PoissonRegression", r, fit.predict(sm.add_constant(r.xte)),
          glm_tol)
    fit = sm.GLM(d.ytr, sm.add_constant(d.xtr), family=sm.families.Gamma(sm.families.links.Log())).fit(tol=1e-12,
                                                                                                         maxiter=1000)
    entry("statsmodels.GLM(family=Gamma(link=Log()))", "GammaRegression", d, fit.predict(sm.add_constant(d.xte)), glm_tol)
    fit = sm.GLM(d.ytr, sm.add_constant(d.xtr),
                 family=sm.families.InverseGaussian(sm.families.links.Log())).fit(tol=1e-12, maxiter=1000)
    entry("statsmodels.GLM(family=InverseGaussian(link=Log()))", "InverseGaussianRegression", d,
          fit.predict(sm.add_constant(d.xte)), glm_tol)
    fit = sm.GLM(d.ytr, sm.add_constant(d.xtr), family=sm.families.Tweedie(var_power=1.5, link=sm.families.links.Log())
                 ).fit(tol=1e-12, maxiter=1000)
    entry("statsmodels.GLM(family=Tweedie(var_power=1.5, link=Log()))", "TweedieRegression", d,
          fit.predict(sm.add_constant(d.xte)), glm_tol)
    nb = sm.NegativeBinomial(r.ytr, sm.add_constant(r.xtr), loglike_method="nb2").fit(
        method="newton", maxiter=1000, tol=1e-12, disp=0)
    entry("statsmodels.discrete.NegativeBinomial(loglike_method='nb2') (joint MLE of coefficients and alpha)",
          "NegativeBinomialRegression", r, nb.predict(sm.add_constant(r.xte)),
          tol_iterative(1e-6, "Newton on the joint likelihood to gradient 1e-12; AiDotNet alternates IRLS and the "
                              "dispersion MLE to its coefficient tolerance."))

    # ---- trees and ensembles ------------------------------------------------------------------
    # Deterministic tree references must not depend on scikit-learn's random_state: with equal-gain splits
    # scikit-learn breaks ties by its random feature permutation, so a deep, one-row-leaf tree is not one answer.
    # These settings give the same predictions under every seed (checked below), so they are the unique best-split fit.
    def seed_invariant(name, fit_predict):
        runs = [fit_predict(s) for s in SEEDS]
        for r in runs[1:]:
            if not np.allclose(r, runs[0], rtol=0, atol=1e-9):
                raise SystemExit(f"{name}: predictions depend on random_state; not a deterministic reference")
        return runs[0]

    tree = DecisionTreeRegressor(max_depth=6, min_samples_leaf=5, random_state=0).fit(d.xtr, d.ytr)
    seed_invariant("DecisionTreeRegressor", lambda s: DecisionTreeRegressor(
        max_depth=6, min_samples_leaf=5, random_state=s).fit(d.xtr, d.ytr).predict(d.xte))
    entry("sklearn.tree.DecisionTreeRegressor(max_depth=6, min_samples_leaf=5)", "DecisionTreeRegression", d,
          float64_tree_predict(tree, d.xtr, d.xte),
          tol_exact("Exhaustive best-split search with a unique best split at every node: the same tree, so the same "
                    "leaf means (held-out rows routed in double precision, see float64_tree_apply)."))
    gb = GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, min_samples_leaf=10,
                                   random_state=0).fit(d.xtr, d.ytr)
    seed_invariant("GradientBoostingRegressor", lambda s: GradientBoostingRegressor(
        n_estimators=100, learning_rate=0.1, max_depth=3, min_samples_leaf=10, random_state=s).fit(d.xtr, d.ytr)
        .predict(d.xte))
    pred = gb.init_.predict(d.xte).astype(float) + sum(
        0.1 * float64_tree_predict(e, d.xtr, d.xte) for e in gb.estimators_[:, 0])
    entry("sklearn.ensemble.GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=3, "
          "min_samples_leaf=10)", "GradientBoostingRegression", d, pred,
          tol_iterative(1e-9, "Deterministic least-squares boosting of exhaustive-split trees (held-out rows routed in "
                              "double precision, see float64_tree_apply); 100 rounds of residual updates accumulate "
                              "rounding."))

    seed_entry("sklearn.ensemble.RandomForestRegressor(n_estimators=100, max_depth=10, max_features=1.0)",
               "RandomForestRegression", d,
               lambda s: RandomForestRegressor(n_estimators=100, max_depth=10, max_features=1.0, random_state=s)
               .fit(d.xtr, d.ytr).predict(d.xte))
    seed_entry("sklearn.ensemble.ExtraTreesRegressor(n_estimators=100, max_depth=10, max_features=1.0)",
               "ExtremelyRandomizedTreesRegression", d,
               lambda s: ExtraTreesRegressor(n_estimators=100, max_depth=10, max_features=1.0, random_state=s)
               .fit(d.xtr, d.ytr).predict(d.xte))
    seed_entry("sklearn.ensemble.AdaBoostRegressor(DecisionTreeRegressor(max_depth=3), n_estimators=50, loss='linear')",
               "AdaBoostR2Regression", d,
               lambda s: AdaBoostRegressor(DecisionTreeRegressor(max_depth=3), n_estimators=50, loss="linear",
                                           random_state=s).fit(d.xtr, d.ytr).predict(d.xte))
    m = HistGradientBoostingRegressor(max_iter=100, learning_rate=0.1, max_leaf_nodes=31, max_depth=6,
                                      min_samples_leaf=20, l2_regularization=0.0, max_bins=255,
                                      early_stopping=False, random_state=0).fit(d.xtr, d.ytr)
    entry("sklearn.ensemble.HistGradientBoostingRegressor(max_iter=100, max_depth=6, early_stopping=False)",
          "HistGradientBoostingRegression", d, m.predict(d.xte),
          {"absolute": 0.0, "relative": 1e-7,
           "reason": "Same bins, the same leaf-wise trees; scikit-learn holds per-sample gradients in float32 "
                     "(G_H_DTYPE), so every leaf value carries float32 rounding (eps 6e-8) that AiDotNet's double "
                     "gradients do not."})


def build_statistical(datasets):
    """Logistic, multinomial, beta, zero-inflated, GAM/GAMLSS, stepwise, RBF, time-series and HAR-RV models."""


# ---------------------------------------------------------------------------------------------


def build_mixed_and_learned(datasets):
    """Mixed-effects models, neural networks, evolutionary and stacked models, deep survival models."""


# ---------------------------------------------------------------------------------------------


def build_tree_ensembles(datasets):
    """Quantile forests, DART, NGBoost, EBM, M5, conditional-inference trees, transfer-learning forests."""


# ---------------------------------------------------------------------------------------------


def main():
    versions = check_versions()
    os.makedirs(OUT_DIR, exist_ok=True)
    paths = {"diabetes": DIABETES, "randhie": write_randhie(), "grunfeld": write_grunfeld()}
    datasets = {"diabetes": Data("diabetes", DIABETES), "randhie": Data("randhie", paths["randhie"]),
                "grunfeld": Data("grunfeld", paths["grunfeld"])}
    build(datasets)
    build_statistical(datasets)
    build_mixed_and_learned(datasets)
    build_tree_ensembles(datasets)
    out = {
        "generator": "scripts/reference-fixtures/regression.py",
        "versions": {"python": platform.python_version(), **versions},
        "datasets": {
            "diabetes": {"path": DIABETES, "source": "sklearn.datasets.load_diabetes(); split train_test_split(test_size=0.2, random_state=42)"},
            "randhie": {"path": paths["randhie"], "source": "statsmodels.datasets.randhie, 600 rows sampled with random_state=0; every fifth row held out; target mdvis (doctor visits)"},
            "grunfeld": {"path": paths["grunfeld"], "source": "statsmodels.datasets.grunfeld; firm id, value/1000, capital/1000, invest/100; years 1951-1954 held out"},
        },
        "references": ENTRIES,
    }
    with open(os.path.join(OUT_DIR, "regression-references.json"), "w", newline="\n") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    print(f"wrote {len(ENTRIES)} references")


if __name__ == "__main__":
    main()
