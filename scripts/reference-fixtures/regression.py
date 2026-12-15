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
# Randomized references (the shared seed-distribution bar of issue #2809): the reference's statistic is stored for
# reference seeds 1..50, AiDotNet runs seeds 0..9, and AiDotNet's median must lie within the reference's 5th-95th
# percentile (linear interpolation). Seed 0 is AiDotNet's first seed and is left out of the reference sample.
REFERENCE_SEEDS = list(range(1, 51))
AIDOTNET_SEEDS = list(range(10))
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
    the node) goes left, by scikit-learn's own comparison x <= threshold. That is also where scikit-learn's float32
    arithmetic usually puts it: on Iris, float32(2.9) / 2 + float32(3.1) / 2 is exactly 3.0, and 3.0 goes left.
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
            node = t.children_left[node] if row[t.feature[node]] <= thresholds[node] else t.children_right[node]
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
    """Randomized estimator: its held-out MSE under reference seeds 1..50 (the statistic measured against the fixed
    anchor, the held-out targets)."""
    mse = [float(np.mean((np.asarray(fit_predict(s)) - data.yte) ** 2)) for s in REFERENCE_SEEDS]
    e = {"reference": reference, "model": model, **data.spec(), "kind": "seedSpread",
         "statistic": "heldOutMse", "referenceSeeds": REFERENCE_SEEDS, "referenceValues": mse,
         "aidotnetSeeds": AIDOTNET_SEEDS,
         "percentiles": {"p5": float(np.percentile(mse, 5)), "p95": float(np.percentile(mse, 95))},
         "tolerance": {"absolute": 0.0, "relative": 0.0,
                       "reason": "Randomized estimator: a different random stream gives a different fit. AiDotNet runs "
                                 "seeds 0-9 and its median held-out MSE must lie within the 5th-95th percentile (linear "
                                 "interpolation) of the reference's held-out MSE over seeds 1-50."}}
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
    entry("Total least squares: scipy.linalg.svd of standardized [X | y], smallest singular vector [age, bmi, bp, s5]",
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


EXTRA_DATASETS = {}


def write_macro():
    """US macroeconomic quarterly series 1959Q1-2009Q3 (bundled with statsmodels), in time order: real GDP/10000,
    3-month T-bill rate/10, target real private investment/1000. The last 40 quarters are held out, so the held-out
    rows continue the training series."""
    m = sm.datasets.macrodata.load_pandas().data
    out = pd.DataFrame({"realgdp": m["realgdp"] / 10000.0, "tbilrate": m["tbilrate"] / 10.0,
                        "realinv": m["realinv"] / 1000.0})
    out["split"] = ["test" if i >= len(out) - 40 else "train" for i in range(len(out))]
    out.to_csv(os.path.join(OUT_DIR, "macrodata.csv"), index=False, float_format="%.17g")
    path = "ModelFamilyTests/Regression/ReferenceData/macrodata.csv"
    EXTRA_DATASETS["macrodata"] = {"path": path, "source": "statsmodels.datasets.macrodata in time order; realgdp/10000, "
                                   "tbilrate/10, target realinv/1000; the last 40 quarters held out"}
    return path


def har_design(rv):
    """Corsi (2009) HAR-RV regressors for every t with a full month behind it and a next value: the daily RV_t, the
    weekly mean of RV_(t-4..t), the monthly mean of RV_(t-21..t); target RV_(t+1)."""
    rows = []
    for t in range(21, len(rv) - 1):
        rows.append([rv[t], np.mean(rv[t - 4:t + 1]), np.mean(rv[t - 21:t + 1]), rv[t + 1]])
    return np.array(rows)


def write_har():
    """HAR-RV design built from the yearly sunspot numbers 1700-2008 (bundled with statsmodels; activity/100) taken
    as the realized-variance series: a long-memory, non-negative series. Columns daily, weekly, monthly, next value;
    the last 57 rows are held out."""
    rv = sm.datasets.sunspots.load_pandas().data["SUNACTIVITY"].to_numpy(float) / 100.0
    design = har_design(rv)
    out = pd.DataFrame(design, columns=["rv_daily", "rv_weekly", "rv_monthly", "rv_next"])
    out["split"] = ["test" if i >= len(out) - 57 else "train" for i in range(len(out))]
    out.to_csv(os.path.join(OUT_DIR, "har-sunspots.csv"), index=False, float_format="%.17g")
    path = "ModelFamilyTests/Regression/ReferenceData/har-sunspots.csv"
    EXTRA_DATASETS["har-sunspots"] = {"path": path, "source": "statsmodels.datasets.sunspots SUNACTIVITY/100 as the "
                                      "realized-variance series; Corsi (2009) HAR regressors (RV_t, mean of 5, mean of 22) "
                                      "and target RV_(t+1); the last 57 rows held out"}
    return path


def gam_knots(column, count):
    """GeneralizedAdditiveModel's knots: sorted training values at positions i * (n // (count + 1)), i = 1..count."""
    s = np.sort(column)
    step = len(s) // (count + 1)
    return s[[i * step for i in range(1, count + 1)]]


def additive_spline_design(x, knots_per_feature, degree):
    """Per feature: x, x^2, ..., x^degree, then (x - k)_+^degree for every knot (the truncated-power spline basis)."""
    cols = []
    for j, knots in enumerate(knots_per_feature):
        v = x[:, j]
        cols += [v ** p for p in range(1, degree + 1)]
        cols += [np.where(v > k, (v - k) ** degree, 0.0) for k in knots]
    return np.column_stack(cols)


def forward_stepwise(x, y, min_improvement):
    """Forward selection by adjusted R^2 (scikit-learn LinearRegression fits): add the feature giving the best adjusted
    R^2 while it improves the current model's adjusted R^2 by at least min_improvement (the first feature always)."""
    from sklearn.linear_model import LinearRegression
    n = len(y)
    selected, remaining, current = [], list(range(x.shape[1])), None
    while remaining:
        scores = []
        for f in remaining:
            cols = selected + [f]
            r2 = LinearRegression().fit(x[:, cols], y).score(x[:, cols], y)
            scores.append(1 - (1 - r2) * (n - 1) / (n - len(cols) - 1))
        best = int(np.argmax(scores))
        if current is not None and scores[best] - current < min_improvement:
            break
        current = scores[best]
        selected.append(remaining.pop(best))
    return selected


def farthest_point_centers(x, k):
    """RadialBasisFunctionRegression's deterministic seeding: row 0, then repeatedly the first row farthest from the
    centers chosen so far."""
    centers = [x[0]]
    d2 = ((x - x[0]) ** 2).sum(axis=1)
    for _ in range(1, k):
        i = int(np.argmax(d2))
        centers.append(x[i])
        d2 = np.minimum(d2, ((x - x[i]) ** 2).sum(axis=1))
    return np.array(centers)


def converged(model, fit, gtol=1e-8):
    """A statsmodels maximum-likelihood fit whose score (gradient of the log-likelihood) is zero to gtol."""
    score = np.abs(model.score(np.asarray(fit.params).ravel(order="F"))).max()
    if score > gtol:
        raise SystemExit(f"{type(model).__name__}: score {score:.3g} at the returned parameters; not converged")
    return fit


def build_statistical(datasets):
    """Logistic, multinomial, beta, zero-inflated, GAM/GAMLSS, stepwise, RBF, time-series and HAR-RV models."""
    import scipy.optimize
    from sklearn import linear_model as lm
    from sklearn.cluster import KMeans
    from statsmodels.othermod.betareg import BetaModel

    def const(x):
        return sm.add_constant(x, has_constant="add")

    d = datasets["diabetes"]
    r = datasets["randhie"]
    smooth = Data("diabetes", DIABETES, features=[0, 2, 3, 8])

    # ---- classification GLMs -----------------------------------------------------------------
    binary = Data("diabetes", DIABETES, target={"op": "greaterThan", "value": 140.0})
    logit = sm.Logit(binary.ytr, const(binary.xtr))
    fit = converged(logit, logit.fit(method="newton", maxiter=100, tol=1e-12, disp=0))
    entry("statsmodels.Logit(y > 140) [probabilities]", "LogisticRegression", binary, fit.predict(const(binary.xte)),
          tol_iterative(1e-6, "Unpenalized maximum likelihood: statsmodels Newton to score 1e-8, AiDotNet "
                              "L-BFGS on the mean log loss to gradient 1e-12."))

    classes = Data("diabetes", DIABETES, target={"op": "bins", "value": [100.0, 200.0]})
    mnlogit = sm.MNLogit(classes.ytr, const(classes.xtr))
    fit = converged(mnlogit, mnlogit.fit(method="newton", maxiter=100, tol=1e-12, disp=0))
    proba = np.asarray(fit.predict(const(classes.xte)))
    top = np.sort(proba, axis=1)
    if (top[:, -1] - top[:, -2]).min() < 1e-3:
        raise SystemExit("MNLogit: a held-out row is a near tie between two classes; the label is not one answer")
    mn_tol = tol_iterative(1e-6, "Unpenalized maximum likelihood by Newton on both sides (statsmodels to score 1e-8, "
                                 " AiDotNet to step 1e-12).")
    entry("statsmodels.MNLogit(bins [100, 200]) [labels]", "MultinomialLogisticRegression", classes,
          proba.argmax(axis=1).astype(float),
          tol_exact("The arg-max class of the same maximum-likelihood fit; no held-out row is within 1e-3 of a tie."))
    for k in range(proba.shape[1]):
        entry(f"statsmodels.MNLogit(bins [100, 200]) [P(class {k})]", "MultinomialLogisticRegression", classes,
              proba[:, k], mn_tol)

    # ---- beta, zero-inflated and GAMLSS likelihoods --------------------------------------------
    rate = Data("diabetes", DIABETES, target={"op": "divide", "value": 400.0})
    beta = BetaModel(rate.ytr, const(rate.xtr))
    fit = converged(beta, beta.fit(method="newton", maxiter=1000, tol=1e-12, disp=0))
    entry("statsmodels.othermod.betareg.BetaModel(link=Logit(), constant precision) on y/400", "BetaRegression", rate,
          fit.predict(const(rate.xte)),
          tol_iterative(1e-6, "Maximum likelihood of mean and precision: statsmodels Newton to score 1e-8, "
                              "AiDotNet Fisher scoring to log-likelihood change 1e-12."))

    zip_model = sm.ZeroInflatedPoisson(r.ytr, const(r.xtr), exog_infl=const(r.xtr), inflation="logit")
    fit = zip_model.fit(method="bfgs", maxiter=100000, gtol=1e-10, disp=0)
    fit = converged(zip_model, zip_model.fit(start_params=fit.params, method="newton", maxiter=100, tol=1e-12, disp=0))
    entry("statsmodels.ZeroInflatedPoisson(exog_infl=X, inflation='logit') [mean]", "ZeroInflatedRegression", r,
          fit.predict(const(r.xte), exog_infl=const(r.xte), which="mean"),
          tol_iterative(1e-5, "Maximum likelihood: statsmodels BFGS then Newton to score 1e-8, AiDotNet EM to "
                              "log-likelihood change 1e-12 (EM converges linearly, so its last step bounds the error "
                              "only loosely)."))

    # Without the three self-rated-health dummies: with them, an inflation coefficient runs off to -infinity (a rare
    # dummy separates the structural zeros) and the ZINB maximum likelihood does not exist.
    rz = Data("randhie", r.path, features=[0, 1, 2, 3, 4, 5])
    zinb_model = sm.ZeroInflatedNegativeBinomialP(rz.ytr, const(rz.xtr), exog_infl=const(rz.xtr), inflation="logit", p=2)
    fit = zinb_model.fit(method="bfgs", maxiter=100000, gtol=1e-10, disp=0)
    fit = converged(zinb_model, zinb_model.fit(start_params=fit.params, method="newton", maxiter=100, tol=1e-12, disp=0))
    entry("statsmodels.ZeroInflatedNegativeBinomialP(p=2, exog_infl=X, inflation='logit') [mean] [no health dummies]",
          "ZeroInflatedRegression", rz, fit.predict(const(rz.xte), exog_infl=const(rz.xte), which="mean"),
          tol_iterative(1e-5, "Joint maximum likelihood of the count and inflation coefficients and alpha: statsmodels "
                              "BFGS then Newton to score 1e-8, AiDotNet EM (dispersion M-step by Newton) to "
                              "log-likelihood change 1e-12 (EM converges linearly, so its last step bounds the error "
                              "only loosely)."))

    # Normal GAMLSS with linear predictors for the mean and the log standard deviation, fitted by maximum likelihood.
    xg, yg = const(d.xtr), (d.ytr - d.ytr.mean()) / d.ytr.std()
    p = xg.shape[1]

    def nll(theta):
        mu, log_sigma = xg @ theta[:p], xg @ theta[p:]
        z = (yg - mu) * np.exp(-log_sigma)
        value = np.sum(log_sigma + 0.5 * z * z)
        grad = np.concatenate([-xg.T @ (z * np.exp(-log_sigma)), xg.T @ (1 - z * z)])
        return value, grad

    start = np.concatenate([np.linalg.lstsq(xg, yg, rcond=None)[0], np.zeros(p)])
    theta = scipy.optimize.minimize(nll, start, jac=True, method="BFGS", options={"gtol": 1e-8, "maxiter": 100000}).x
    for _ in range(50):  # Newton polish with the exact Hessian
        mu, log_sigma = xg @ theta[:p], xg @ theta[p:]
        w = np.exp(-log_sigma)
        z = (yg - mu) * w
        h = np.block([[xg.T @ (xg * (w * w)[:, None]), xg.T @ (xg * (2 * z * w)[:, None])],
                      [xg.T @ (xg * (2 * z * w)[:, None]), xg.T @ (xg * (2 * z * z)[:, None])]])
        theta = theta - np.linalg.solve(h, nll(theta)[1])
    if np.abs(nll(theta)[1]).max() > 1e-9:
        raise SystemExit("GAMLSS reference did not converge")
    entry("Normal GAMLSS (mu ~ X, log sigma ~ X) by maximum likelihood: scipy.optimize.minimize(BFGS)",
          "GAMLSSRegression", d, d.ytr.mean() + d.ytr.std() * (const(d.xte) @ theta[:p]),
          tol_iterative(1e-6, "Joint maximum likelihood of the mean and scale coefficients: SciPy BFGS then exact-Hessian Newton to gradient 1e-9, "
                              "AiDotNet RS cycles to deviance change 1e-12."))

    # ---- additive regression splines, stepwise selection, RBF network ---------------------------
    knots = [gam_knots(smooth.xtr[:, j], 3) for j in range(smooth.xtr.shape[1])]
    design = additive_spline_design(smooth.xtr, knots, 3)
    m = lm.LinearRegression().fit(design, smooth.ytr)
    entry("LinearRegression() on the additive cubic truncated-power basis, 3 knots per feature [age, bmi, bp, s5]",
          "GeneralizedAdditiveModel", smooth, m.predict(additive_spline_design(smooth.xte, knots, 3)),
          tol_closed_form(design))

    selected = forward_stepwise(d.xtr, d.ytr, 0.001)
    m = lm.LinearRegression().fit(d.xtr[:, selected], d.ytr)
    entry(f"Forward selection by adjusted R^2 (min improvement 0.001) with LinearRegression(); selects {selected}",
          "StepwiseRegression", d, m.predict(d.xte[:, selected]), tol_closed_form(d.xtr[:, selected]))

    centers = farthest_point_centers(d.xtr, 10)
    km = KMeans(n_clusters=10, init=centers, n_init=1, algorithm="lloyd", tol=0.0, max_iter=100).fit(d.xtr)
    if km.n_iter_ >= 100:
        raise SystemExit("RBF reference: k-means did not converge in 100 iterations")

    def rbf_design(x):
        d2 = ((x[:, None, :] - km.cluster_centers_[None, :, :]) ** 2).sum(axis=2)
        return np.column_stack([x, np.exp(-10.0 * d2)])

    m = lm.LinearRegression().fit(rbf_design(d.xtr), d.ytr)
    entry("KMeans(10, lloyd, farthest-point init from row 0) centers + LinearRegression() on [X, exp(-10 |x - c|^2)]",
          "RadialBasisFunctionRegression", d, m.predict(rbf_design(d.xte)), tol_closed_form(rbf_design(d.xtr)))

    # ---- time series: lag regression with Cochrane-Orcutt, HAR-RV ----------------------------------
    macro = Data("macrodata", write_macro())

    def lag_design(x, y):
        """[x_t, x_(t-1), y_(t-1), t] for t = 1..n-1 (trend counts the design rows from 1)."""
        n = len(y)
        return np.column_stack([x[1:], x[:-1], y[:-1], np.arange(1, n, dtype=float)])

    xd, yd = lag_design(macro.xtr, macro.ytr), macro.ytr[1:]
    first = sm.OLS(yd, const(xd)).fit()
    e = first.resid
    rho = float(sm.OLS(e[1:], e[:-1]).fit().params[0])
    if abs(rho) >= 0.99:
        raise SystemExit("TimeSeriesRegression reference: rho at the 0.99 clamp")
    second = sm.OLS(yd[1:] - rho * yd[:-1], const(xd[1:] - rho * xd[:-1])).fit()
    prev_row, prev_y, prev_x = xd[-1], macro.ytr[-1], macro.xtr[-1]
    forecasts = []
    for t in range(len(macro.yte)):
        row = np.concatenate([macro.xte[t], prev_x, [prev_y], [len(yd) + t + 1.0]])
        pred = float(second.params[0] + (row - rho * prev_row) @ second.params[1:] + rho * prev_y)
        forecasts.append(pred)
        prev_row, prev_y, prev_x = row, pred, macro.xte[t]
    entry("statsmodels.OLS on [x_t, x_(t-1), y_(t-1), trend] + two-step Cochrane-Orcutt, recursive forecast",
          "TimeSeriesRegression", macro, forecasts, tol_closed_form(xd))

    har = Data("har-sunspots", write_har())
    fit = sm.OLS(har.ytr, const(har.xtr)).fit()
    entry("statsmodels.OLS(RV_(t+1) ~ RV_t + RV_week + RV_month) (Corsi 2009 HAR-RV)", "HarRvModel", har,
          fit.predict(const(har.xte)), tol_closed_form(har.xtr))

    # ---- multi-output: one independent least-squares head per output --------------------------
    from sklearn.multioutput import MultiOutputRegressor
    from sklearn.linear_model import LinearRegression
    yy = np.column_stack([d.ytr, binary.ytr])
    m = MultiOutputRegressor(LinearRegression()).fit(d.xtr, yy)
    pred = m.predict(d.xte)
    entry("sklearn.multioutput.MultiOutputRegressor(LinearRegression()) [output 0: y]", "MultiOutputRegressor", d,
          pred[:, 0], tol_closed_form(d.xtr))
    entry("sklearn.multioutput.MultiOutputRegressor(LinearRegression()) [output 1: y > 140]", "MultiOutputRegressor",
          binary, pred[:, 1], tol_closed_form(d.xtr))


# ---------------------------------------------------------------------------------------------


def mixedlm_conditional(data, reml):
    """statsmodels MixedLM with a random intercept per firm (column 0), read CONDITIONALLY: the fixed part plus the
    group's BLUP, because AiDotNet's mixed models add each row's group effect at prediction (statsmodels' predict
    returns the fixed part only). BFGS to gradient 1e-12 agrees with an exact one-dimensional profile-likelihood
    solution to 3e-9 relative on these predictions (lbfgs's default stop only to 1.5e-6)."""
    xtr = sm.add_constant(data.xtr[:, 1:])
    xte = sm.add_constant(data.xte[:, 1:])
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        fit = sm.MixedLM(data.ytr, xtr, groups=data.xtr[:, 0]).fit(reml=reml, method="bfgs", gtol=1e-12, maxiter=1000)
    blup = {k: float(np.asarray(v)[0]) for k, v in fit.random_effects.items()}
    return fit.predict(xte) + np.array([blup[g] for g in data.xte[:, 0]])


def build_mixed_and_learned(datasets):
    """Mixed-effects models, neural networks, evolutionary and stacked models, deep survival models."""
    g = datasets["grunfeld"]
    mixed_tol = tol_iterative(1e-7, "Random-intercept variance components: statsmodels BFGS to gradient 1e-12, AiDotNet "
                                    "EM to log-likelihood change 1e-12 (EM converges linearly, so the variance ratio "
                                    "and the BLUP shrinkage are known to about 1e-8).")
    entry("statsmodels.MixedLM(groups=firm, reml=True) fixed part + BLUP", "LinearMixedModel", g,
          mixedlm_conditional(g, True), mixed_tol)
    entry("statsmodels.MixedLM(groups=firm, reml=True) fixed part + BLUP [MixedEffectsModel]", "MixedEffectsModel", g,
          mixedlm_conditional(g, True), mixed_tol)
    # Gaussian family, identity link: PQL's working response is y with unit weights, so the GLMM is one maximum-
    # likelihood linear mixed fit (MASS::glmmPQL fits its inner lme with method="ML").
    entry("statsmodels.MixedLM(groups=firm, reml=False) fixed part + BLUP [GLMM Gaussian/identity, PQL]",
          "GeneralizedLinearMixedModel", g, mixedlm_conditional(g, False), mixed_tol)

    # Poisson GLMM by the Laplace approximation (lme4's nAGQ = 1 criterion). No installed library fits a frequentist
    # Laplace GLMM (statsmodels' mixed GLMs are Bayesian), so this is an independent SciPy implementation: Newton for each
    # firm's conditional mode of the random intercept, the Laplace log-likelihood summed over firms, maximized over
    # (beta, sigma) by Nelder-Mead then BFGS. Target: investment counts (invest/100 rounded to whole units by bins).
    counts = Data("grunfeld", g.path, target={"op": "bins", "value": [k + 0.5 for k in range(40)]})
    xg = np.column_stack([counts.xtr[:, 1:], np.ones(len(counts.xtr))])
    firms = np.unique(counts.xtr[:, 0])

    def laplace_modes(theta):
        b, s = theta[:3], theta[3]
        total, modes = 0.0, {}
        for k in firms:
            m = counts.xtr[:, 0] == k
            off, yy, v = xg[m] @ b, counts.ytr[m], 0.0
            for _ in range(100):
                mu = np.exp(off + s * v)
                step = (s * np.sum(yy - mu) - v) / (s * s * np.sum(mu) + 1.0)
                v += step
                if abs(step) < 1e-14:
                    break
            mu = np.exp(off + s * v)
            total += np.sum(yy * np.log(mu) - mu - scipy.special.gammaln(yy + 1)) - 0.5 * v * v \
                - 0.5 * np.log(s * s * np.sum(mu) + 1.0)
            modes[k] = s * v
        return -total, modes

    import scipy.special
    res = scipy.optimize.minimize(lambda t: laplace_modes(t)[0], [0.1, 0.1, 1.0, 0.5], method="Nelder-Mead",
                                  options={"xatol": 1e-10, "fatol": 1e-12, "maxiter": 200000, "maxfev": 200000})
    res = scipy.optimize.minimize(lambda t: laplace_modes(t)[0], res.x, method="BFGS", options={"gtol": 1e-10})
    _, modes = laplace_modes(res.x)
    xte = np.column_stack([counts.xte[:, 1:], np.ones(len(counts.xte))])
    entry("SciPy Laplace-approximation Poisson GLMM (random intercept per firm), exp(fixed part + conditional mode)",
          "GeneralizedLinearMixedModel", counts,
          np.exp(xte @ res.x[:3] + np.array([modes[k] for k in counts.xte[:, 0]])),
          tol_iterative(1e-5, "Same Laplace criterion on both sides: SciPy BFGS to gradient 1e-10, AiDotNet Nelder-Mead to "
                              "relative spread 1e-12; the flat optimum leaves the parameters known to about 1e-6."))

    # ---- neural networks: sklearn MLPRegressor seed spread, same architecture and training schedule ----------
    from sklearn.neural_network import MLPRegressor
    d = datasets["diabetes"]
    epochs = 200

    def mlp(seed, x_scale, y_ddof, shuffle, epochs=epochs):
        """One hidden layer of 10 ReLU units, identity output, Adam(lr=0.001, betas 0.9/0.999, eps 1e-8), batches of 32,
        no L2 penalty, a fixed number of epochs (no early stop). The target is standardized as AiDotNet does it."""
        xtr, xte = d.xtr, d.xte
        if x_scale:
            mu, sd = xtr.mean(axis=0), xtr.std(axis=0)
            xtr, xte = (xtr - mu) / sd, (xte - mu) / sd
        ym, ys = d.ytr.mean(), d.ytr.std(ddof=y_ddof)
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            m = MLPRegressor(hidden_layer_sizes=(10,), activation="relu", solver="adam", learning_rate_init=0.001,
                             beta_1=0.9, beta_2=0.999, epsilon=1e-8, alpha=0.0, batch_size=32, max_iter=epochs,
                             shuffle=shuffle, tol=0.0, n_iter_no_change=epochs + 1, random_state=seed)
            m.fit(xtr, (d.ytr - ym) / ys)
        return m.predict(xte) * ys + ym

    # MultilayerPerceptronRegression standardizes the features (population sd) and the target (sample sd) and
    # walks the rows in order every epoch.
    # 50 epochs keeps 10 AiDotNet fits fast; the seed spread is still narrow enough to expose a wrong initialization.
    seed_entry("sklearn.neural_network.MLPRegressor((10,), relu, adam lr=0.001, batch 32, 50 epochs, shuffle=False) "
               "on standardized X and y", "MultilayerPerceptronRegression", d, lambda s: mlp(s, True, 1, False, 50))
    # NeuralNetworkRegression standardizes the target only (population sd) and reshuffles every epoch.
    # 100 epochs: on the raw, small-scale diabetes columns the fit is still shaped by the initialization, so the check
    # compares the two seed distributions (the same Glorot-uniform initialization on both sides) and 10 AiDotNet fits
    # stay fast.
    seed_entry("sklearn.neural_network.MLPRegressor((10,), relu, adam lr=0.001, batch 32, 100 epochs, shuffle=True) "
               "on raw X, standardized y", "NeuralNetworkRegression", d, lambda s: mlp(s, False, 0, True, 100))

    # ---- super learner: out-of-fold base predictions, convex-combination least squares ---------------------------
    from sklearn import linear_model as lm
    from sklearn.model_selection import KFold, cross_val_predict
    from sklearn.neighbors import KNeighborsRegressor
    from sklearn.linear_model import LogisticRegression

    def super_learner(seed):
        """van der Laan, Polley and Hubbard (2007) with SuperLearner's method.CC_LS: 5-fold out-of-fold predictions of
        LinearRegression, Ridge(alpha=1) and KNeighbors(5); weights minimize ||Z w - y||^2 subject to w >= 0, sum w = 1
        (SciPy SLSQP to 1e-15); the base learners are refit on all rows. The fold shuffle is the only randomness."""
        bases = [lm.LinearRegression(), lm.Ridge(alpha=1.0, solver="cholesky"), KNeighborsRegressor(n_neighbors=5)]
        folds = KFold(n_splits=5, shuffle=True, random_state=seed)
        z = np.column_stack([cross_val_predict(b, d.xtr, d.ytr, cv=folds) for b in bases])
        k = z.shape[1]
        res = scipy.optimize.minimize(lambda w: np.sum((z @ w - d.ytr) ** 2), np.full(k, 1.0 / k), method="SLSQP",
                                      bounds=[(0.0, None)] * k,
                                      constraints=[{"type": "eq", "fun": lambda w: np.sum(w) - 1.0}],
                                      options={"ftol": 1e-15, "maxiter": 1000})
        full = np.column_stack([b.fit(d.xtr, d.ytr).predict(d.xte) for b in bases])
        return full @ res.x

    import scipy.optimize
    seed_entry("SuperLearner(LinearRegression, Ridge(alpha=1), KNeighbors(5); 5-fold CV; convex least-squares weights)",
               "SuperLearner", d, super_learner)

    # ---- DeepSurv with no hidden layer: a linear Cox model ------------------------------------------------------
    # The risk score is linear in x, so the Cox partial likelihood (Breslow ties) is the whole objective: statsmodels
    # PHReg's maximum is the answer. Every row is an event (Train(x, y) takes y as the event time). AiDotNet's Predict
    # is the expected survival time of the Breslow survival curve S(t | x) = exp(-H0(t) exp(x b)): the exact area of
    # the step function up to the last event time, plus the documented tail S(t_last) / rate with
    # rate = exp(x b) H0(t_last) / t_last.
    def cox_expected_time(data):
        fit = sm.PHReg(data.ytr, data.xtr, status=np.ones(len(data.ytr)), ties="breslow").fit(
            method="newton", tol=1e-12, maxiter=200, disp=0)
        b = fit.params
        risk_tr = np.exp(data.xtr @ b)
        times = np.unique(data.ytr)
        increments = np.array([np.sum(data.ytr == t) / np.sum(risk_tr[data.ytr >= t]) for t in times])
        hazard = np.cumsum(increments)
        out = []
        for r in np.exp(data.xte @ b):
            prev_hazard = np.concatenate([[0.0], hazard[:-1]])
            widths = np.diff(np.concatenate([[0.0], times]))
            area = np.sum(np.exp(-r * prev_hazard) * widths)
            rate = r * hazard[-1] / times[-1]
            out.append(area + np.exp(-r * hazard[-1]) / rate)
        return np.array(out)

    entry("statsmodels.PHReg(ties='breslow') (DeepSurv, no hidden layer); expected time of the Breslow survival curve",
          "DeepSurv", d, cox_expected_time(d),
          tol_iterative(5e-4, "statsmodels Newton to 1e-12; AiDotNet runs full-batch Adam on the same partial likelihood "
                              "and keeps the last epoch whose mean loss improved by more than 1e-7, a stopping rule that "
                              "fixes the coefficients only to about sqrt(1e-7) relative (measured 1.5e-4 on predictions)."))

    # ---- DeepHit with no hidden layer, one risk, no ranking term, no censoring: multinomial logistic regression -----
    # The network is then one softmax over the time bins, linear in x, and its loss is the negative log-likelihood of
    # each subject's bin: exactly unpenalized multinomial logistic regression of the bin index. AiDotNet's grid: K equal
    # bins from min(t) to max(t) + 1% of the range, bin = number of interior edges <= t; Predict = sum_k p_k * center_k.
    hit = Data("diabetes", DIABETES, features=[2, 8])
    bins = 5
    lo, hi = hit.ytr.min(), hit.ytr.max()
    hi = hi + 0.01 * (hi - lo)
    edges = lo + np.arange(bins + 1) * ((hi - lo) / bins)
    labels = np.searchsorted(edges[1:-1], hit.ytr, side="right")
    assert len(np.unique(labels)) == bins
    centers = (edges[:-1] + edges[1:]) / 2
    clf = LogisticRegression(C=np.inf, solver="lbfgs", tol=1e-12, max_iter=100000).fit(hit.xtr, labels)
    entry("sklearn LogisticRegression(C=inf, no penalty) on the time bin (DeepHit, no hidden layer, 5 bins, no ranking "
          "loss); expected bin center [bmi, s5]", "DeepHit", hit, clf.predict_proba(hit.xte) @ centers,
          tol_iterative(5e-4, "lbfgs to 1e-12; AiDotNet runs full-batch Adam on the same likelihood and keeps the last epoch "
                              "whose mean loss improved by more than 1e-7, which fixes the coefficients only to about "
                              "sqrt(1e-7) relative."))


# ---------------------------------------------------------------------------------------------


def float64_route(est, xfit, x, ties_left=True):
    """Leaf of every row of x when est's tree (grown on xfit, e.g. a bootstrap sample) is read in double precision.

    The float64_tree_apply rule, but the thresholds are restored from the rows the tree was GROWN on: a forest's tree
    places its midpoint between the in-bag values it saw, not between all training values. ties_left (the default)
    sends a value exactly ON a restored midpoint left, as scikit-learn's x <= threshold does and as every AiDotNet
    tree now routes; False keeps the old "strictly below goes left" reading.
    """
    t = est.tree_
    path = est.decision_path(xfit).tocsc()
    thresholds = t.threshold.copy()
    x32 = xfit.astype(np.float32)
    for node in range(t.node_count):
        if t.children_left[node] == -1:
            continue
        f = t.feature[node]
        rows = path[:, node].nonzero()[0]
        left = x32[rows, f] <= t.threshold[node]
        thresholds[node] = xfit[rows, f][left].max() / 2.0 + xfit[rows, f][~left].min() / 2.0
    leaves = np.empty(len(x), dtype=int)
    for i, row in enumerate(x):
        node = 0
        while t.children_left[node] != -1:
            v, thr = row[t.feature[node]], thresholds[node]
            node = t.children_left[node] if (v <= thr if ties_left else v < thr) else t.children_right[node]
        leaves[i] = node
    return leaves


def meinshausen_quantile(forest, xtr, ytr, xte, alpha):
    """Meinshausen (2006) quantile regression forest read from a fitted scikit-learn forest.

    Every training observation is dropped down every tree; a new point x gives observation i the weight
    w_i(x) = (1/K) sum_t 1{X_i in leaf_t(x)} / #{j : X_j in leaf_t(x)}, and the alpha-quantile is
    inf{y : sum_i w_i(x) 1{Y_i <= y} >= alpha}.
    """
    from sklearn.ensemble._forest import _generate_sample_indices
    n = len(xtr)
    weights = np.zeros((len(xte), n))
    for est in forest.estimators_:
        inbag = _generate_sample_indices(est.random_state, n, n, None)
        train_leaf = float64_route(est, xtr[inbag], xtr)
        test_leaf = float64_route(est, xtr[inbag], xte)
        same = test_leaf[:, None] == train_leaf[None, :]
        weights += same / same.sum(axis=1, keepdims=True)
    weights /= len(forest.estimators_)
    order = np.argsort(ytr, kind="stable")
    cumulative = np.cumsum(weights[:, order], axis=1)
    return ytr[order][np.argmax(cumulative >= alpha, axis=1)]


def require_seed_invariant(name, fit_predict):
    """The seed_invariant check of build(): a deterministic tree reference must not depend on random_state."""
    runs = [fit_predict(s) for s in SEEDS]
    for r in runs[1:]:
        if not np.allclose(r, runs[0], rtol=0, atol=1e-9):
            raise SystemExit(f"{name}: predictions depend on random_state; not a deterministic reference")
    return runs[0]


def ctree_fit_predict(xtr, ytr, xte, alpha=0.05, minsplit=20, minbucket=7, maxdepth=30):
    """Conditional inference tree, Hothorn, Hornik and Zeileis (2006), Algorithm 1, for a numeric response.

    Step 1: for every covariate the linear statistic T_j = sum_i x_ji y_i (g and h the identity) is standardized by its
    conditional mean and variance under permutation (Strasser and Weber 1999, the paper's equations 3-4) and referred
    to chi-square(1) (scipy.stats.chi2.sf); p-values are Bonferroni-adjusted (times the number of covariates) and the
    node is a leaf unless the smallest adjusted p-value is below alpha. Step 2: the most significant covariate is split
    at the observed value s maximizing the standardized two-sample statistic of {x <= s} over splits leaving minbucket
    rows per side (the next most significant covariate if it has none). Leaves predict the mean response.
    """
    from scipy.stats import chi2

    def quadratic(g, h):
        n = len(h)
        eh = h.mean()
        vh = ((h - eh) ** 2).mean()
        sg, sgg = g.sum(), (g * g).sum()
        var = n / (n - 1) * vh * sgg - 1 / (n - 1) * vh * sg * sg
        return np.nan if not var > 0 else (g @ h - sg * eh) ** 2 / var

    def grow(rows, depth):
        y = ytr[rows]
        node = {"value": y.mean()}
        if len(rows) < minsplit or depth >= maxdepth:
            return node
        stats = np.array([quadratic(xtr[rows, j], y) for j in range(xtr.shape[1])])
        for j in sorted(range(len(stats)), key=lambda j: -np.nan_to_num(stats[j], nan=-np.inf)):
            if np.isnan(stats[j]) or not min(1.0, chi2.sf(stats[j], 1) * len(stats)) < alpha:
                break
            x = xtr[rows, j]
            best, split = -np.inf, None
            for s in np.unique(x)[:-1]:
                left = x <= s
                if left.sum() < minbucket or (~left).sum() < minbucket:
                    continue
                c = quadratic(left.astype(float), y)
                if c > best:
                    best, split = c, s
            if split is not None:
                return {"feature": j, "split": split, "left": grow(rows[x <= split], depth + 1),
                        "right": grow(rows[x > split], depth + 1)}
        return node

    tree = grow(np.arange(len(ytr)), 0)
    out = []
    for row in xte:
        node = tree
        while "feature" in node:
            node = node["left"] if row[node["feature"]] <= node["split"] else node["right"]
        out.append(node["value"])
    return np.array(out)


def ngboost_normal(xtr, ytr, xte, seed, n_estimators=500, learning_rate=0.01, max_depth=3, tol=1e-4):
    """NGBoost (Duan et al. 2019, Algorithm 1) with a Normal distribution and the log score, in numpy.

    Parameters theta = (mu, log sigma), initialised at the marginal MLE (mean, population std). Each iteration takes
    the natural gradient of every row, I(theta_i)^-1 grad S = (mu - y, (1 - (y - mu)^2 / sigma^2) / 2) for the Fisher
    information diag(1 / sigma^2, 2); fits one sklearn DecisionTreeRegressor(max_depth=3) per parameter to it; finds
    the scaling rho by the line search of the authors' implementation (double from 1 while the mean score does not
    rise, up to 256; then halve until it is below the start or the step's mean row norm is below tol, and that norm is
    below 5); and updates theta -= learning_rate * rho * f(x). It stops early once the fitted step's mean row norm is
    below tol. Held-out rows are routed in double precision (float64_tree_apply). Returns the predicted means mu.
    """
    from sklearn.tree import DecisionTreeRegressor

    def score(theta, y):
        mu, logs = theta
        return np.mean(logs + 0.5 * np.log(2 * np.pi) + 0.5 * ((y - mu) / np.exp(logs)) ** 2)

    n = len(ytr)
    init = np.array([ytr.mean(), np.log(ytr.std())])
    theta = np.repeat(init[:, None], n, axis=1)
    test = np.repeat(init[:, None], len(xte), axis=1)
    for _ in range(n_estimators):
        mu, sigma = theta[0], np.exp(theta[1])
        grads = np.array([mu - ytr, (1 - ((ytr - mu) / sigma) ** 2) / 2])
        trees = [DecisionTreeRegressor(max_depth=max_depth, random_state=seed).fit(xtr, g) for g in grads]
        fit = np.array([t.predict(xtr) for t in trees])
        start = score(theta, ytr)
        rho = 1.0
        while True:
            loss = score(theta - rho * fit, ytr)
            if not np.isfinite(loss) or loss > start or rho > 256:
                break
            rho *= 2
        while True:
            loss = score(theta - rho * fit, ytr)
            norm = np.mean(np.linalg.norm(rho * fit, axis=0))
            if np.isfinite(loss) and (loss < start or norm < tol) and norm < 5.0:
                break
            rho *= 0.5
        theta = theta - learning_rate * rho * fit
        test = test - learning_rate * rho * np.array([float64_tree_predict(t, xtr, xte) for t in trees])
        if np.mean(np.linalg.norm(fit, axis=0)) < tol:
            break
    return test[0]


def m5_fit_predict(xtr, ytr, xte, min_leaf=4, smoothing=15.0, max_depth=30):
    """M5 model tree, Quinlan (1992) "Learning with continuous classes", in numpy.

    Grow: split on the feature/midpoint maximizing SDR = sd(T) - sum |T_i|/|T| sd(T_i) (population sd), each side at
    least min_leaf cases; a node stays a leaf when no split reduces sd, when sd < 5% of the root's, or at max_depth.
    Models: at every node, least squares (numpy.linalg.lstsq) of its cases on the attributes tested in its subtree,
    greedily dropping the attribute whose removal most lowers the estimated error (n + v)/(n - v) * mean|residual|
    while it falls. Prune bottom-up where the node model's estimated error is <= the case-weighted error of its
    children. Smooth: from the leaf up, PV = (n_child * PV + k * M_node) / (n_child + k). Rows <= threshold go left.
    """
    root_sd = ytr.std()

    def est_error(rows, attrs):
        a = np.column_stack([np.ones(len(rows))] + [xtr[rows, j] for j in attrs])
        beta = np.linalg.lstsq(a, ytr[rows], rcond=None)[0]
        n, v = len(rows), len(attrs) + 1
        err = (n + v) / (n - v) * np.mean(np.abs(ytr[rows] - a @ beta)) if n > v else np.inf
        model = np.zeros(xtr.shape[1] + 1)
        model[0] = beta[0]
        for k, j in enumerate(attrs):
            model[j + 1] = beta[k + 1]
        return model, err

    def grow(rows, depth):
        y = ytr[rows]
        node = {"rows": rows, "attrs": set()}
        best, split = 0.0, None
        if depth < max_depth and len(rows) >= 2 * min_leaf and y.std() >= 0.05 * root_sd:
            for j in range(xtr.shape[1]):
                order = rows[np.argsort(xtr[rows, j], kind="stable")]
                xs, ys = xtr[order, j], ytr[order]
                for k in range(min_leaf, len(rows) - min_leaf + 1):
                    if not xs[k - 1] < xs[k]:
                        continue
                    sdr = y.std() - k / len(rows) * ys[:k].std() - (len(rows) - k) / len(rows) * ys[k:].std()
                    if sdr > best:
                        best, split = sdr, (j, xs[k - 1] + (xs[k] - xs[k - 1]) / 2)
        if split is not None:
            j, t = split
            node.update(feature=j, threshold=t, left=grow(rows[xtr[rows, j] <= t], depth + 1),
                        right=grow(rows[xtr[rows, j] > t], depth + 1))
            node["attrs"] = {j} | node["left"]["attrs"] | node["right"]["attrs"]
        attrs = sorted(node["attrs"])
        model, err = est_error(rows, attrs)
        while attrs:
            trials = [(est_error(rows, [a for a in attrs if a != d]), [a for a in attrs if a != d]) for d in attrs]
            (m2, e2), a2 = min(trials, key=lambda t: t[0][1])
            if not e2 < err:
                break
            model, err, attrs = m2, e2, a2
        node["model"], node["error"] = model, err
        return node

    def prune(node):
        if "feature" not in node:
            return node["error"]
        el, er = prune(node["left"]), prune(node["right"])
        nl, nr = len(node["left"]["rows"]), len(node["right"]["rows"])
        sub = (nl * el + nr * er) / (nl + nr)
        if node["error"] <= sub:
            for key in ("feature", "threshold", "left", "right"):
                del node[key]
            return node["error"]
        return sub

    tree = grow(np.arange(len(ytr)), 0)
    prune(tree)
    out = []
    for row in xte:
        path, node = [], tree
        while "feature" in node:
            child = node["left"] if row[node["feature"]] <= node["threshold"] else node["right"]
            path.append((node, len(child["rows"])))
            node = child
        value = node["model"][0] + node["model"][1:] @ row
        for parent, n in reversed(path):
            value = (n * value + smoothing * (parent["model"][0] + parent["model"][1:] @ row)) / (n + smoothing)
        out.append(value)
    return np.array(out)


def build_tree_ensembles(datasets):
    """Quantile forests, DART, NGBoost, EBM, M5, conditional-inference trees, transfer-learning forests."""
    from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor

    d = datasets["diabetes"]

    # ---- quantile regression forest (Meinshausen 2006) -----------------------------------------
    seed_entry("Meinshausen (2006) quantile regression forest, median: leaf co-membership weights of the training "
               "targets over sklearn.ensemble.RandomForestRegressor(n_estimators=100, max_depth=10, max_features=1.0)",
               "QuantileRegressionForests", d,
               lambda s: meinshausen_quantile(
                   RandomForestRegressor(n_estimators=100, max_depth=10, max_features=1.0, random_state=s)
                   .fit(d.xtr, d.ytr), d.xtr, d.ytr, d.xte, 0.5))

    # ---- DART (Rashmi and Gilad-Bachrach 2015) ----------------------------------------------------
    # With dropout rate 0 no tree is ever dropped and every normalization factor is 1, so DART is exactly
    # least-squares gradient boosting from the mean: F_m = F_{m-1} + lr * tree_m(y - F_{m-1}).
    def gbr(seed):
        return GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=6, min_samples_leaf=20,
                                         random_state=seed).fit(d.xtr, d.ytr)

    require_seed_invariant("GradientBoostingRegressor [DART]", lambda s: gbr(s).predict(d.xte))
    gb = gbr(0)
    pred = gb.init_.predict(d.xte).astype(float) + sum(
        0.1 * e.tree_.value[float64_route(e, d.xtr, d.xte, ties_left=True)].ravel() for e in gb.estimators_[:, 0])
    entry("sklearn.ensemble.GradientBoostingRegressor(n_estimators=100, learning_rate=0.1, max_depth=6, "
          "min_samples_leaf=20) [DART with DropoutRate=0]", "DARTRegression", d, pred,
          tol_iterative(1e-9, "Deterministic least-squares boosting of exhaustive-split trees (held-out rows routed in "
                              "double precision with DART's ties-left rule, see float64_route); 100 rounds of residual "
                              "updates accumulate rounding."))

    # ---- conditional inference tree (Hothorn, Hornik and Zeileis 2006) ---------------------------------------
    entry("Conditional inference tree (Hothorn et al. 2006, Algorithm 1): Strasser-Weber permutation test, chi-square(1) "
          "via scipy.stats.chi2, Bonferroni, alpha=0.05, minsplit=20, minbucket=7", "ConditionalInferenceTreeRegression",
          d, ctree_fit_predict(d.xtr, d.ytr, d.xte),
          tol_exact("The same tests, the same split points and the same leaf means; only summation order differs."))

    # ---- NGBoost (Duan et al. 2019) ------------------------------------------------------------------------
    pred = require_seed_invariant("NGBoost Normal", lambda s: ngboost_normal(d.xtr, d.ytr, d.xte, s))
    entry("NGBoost(Dist=Normal, Score=LogScore, Base=DecisionTreeRegressor(max_depth=3), n_estimators=500, "
          "learning_rate=0.01, minibatch_frac=1.0) per Duan et al. 2019 Algorithm 1, numpy", "NGBoostRegression", d, pred,
          tol_iterative(1e-9, "Deterministic natural-gradient boosting of exhaustive-split trees (held-out rows routed in "
                              "double precision); 500 rounds of parameter updates and line searches accumulate "
                              "rounding."))

    # ---- M5 model tree (Quinlan 1992) ------------------------------------------------------------------------
    entry("M5 model tree (Quinlan 1992): SDR splits, min 4 cases per side, subtree-attribute linear models with greedy "
          "elimination, pruning, smoothing k=15; numpy", "M5ModelTree", d, m5_fit_predict(d.xtr, d.ytr, d.xte),
          tol_closed_form(d.xtr))

    # ---- transfer-learning wrapper: same-domain MappedRandomForestModel is the wrapped random forest -----------
    seed_entry("sklearn.ensemble.RandomForestRegressor(n_estimators=100, max_depth=10, max_features=1.0) "
               "[MappedRandomForestModel, same-domain LinearFeatureMapper]", "MappedRandomForestModel", d,
               lambda s: RandomForestRegressor(n_estimators=100, max_depth=10, max_features=1.0, random_state=s)
               .fit(d.xtr, d.ytr).predict(d.xte))


# ---------------------------------------------------------------------------------------------


def build_issue_cases(datasets):
    """The exact cases reported in issues #2812-#2820: diabetes, all ten features, each model with the settings the
    issue used (its parameterless constructor unless the issue names others)."""
    from sklearn import linear_model as lm
    from sklearn.kernel_ridge import KernelRidge
    from sklearn.svm import SVR

    d = datasets["diabetes"]

    # #2812: NegativeBinomialRegression on the issue's diabetes data. AiDotNet estimates the dispersion alpha jointly
    # with the coefficients (NB2), so the reference is statsmodels' joint NB2 MLE rather than GLM's fixed alpha = 1.
    nb = sm.NegativeBinomial(d.ytr, sm.add_constant(d.xtr), loglike_method="nb2").fit(
        method="newton", maxiter=1000, tol=1e-12, disp=0)
    entry("statsmodels.discrete.NegativeBinomial(loglike_method='nb2') on diabetes, default options (#2812)",
          "NegativeBinomialRegression", d, nb.predict(sm.add_constant(d.xte)),
          tol_iterative(1e-5, "Newton on the joint likelihood to gradient 1e-12; AiDotNet alternates IRLS and the "
                              "dispersion MLE to its default relative coefficient change 1e-6."))

    # #2815: total least squares with all ten features (the issue's numpy snippet), parameterless OrthogonalRegression.
    mx, sx = d.xtr.mean(axis=0), d.xtr.std(axis=0, ddof=1)
    my, sy = d.ytr.mean(), d.ytr.std(ddof=1)
    z = np.column_stack([(d.xtr - mx) / sx, (d.ytr - my) / sy])
    v = scipy.linalg.svd(z, full_matrices=False)[2][-1]
    pred = my + (d.xte - mx) @ (-v[:-1] / v[-1] * sy / sx)
    entry("Total least squares: scipy.linalg.svd of standardized [X | y], smallest singular vector, all 10 features, "
          "default options (#2815)", "OrthogonalRegression", d, pred, tol_closed_form(z[:, :-1], intercept=False))

    # #2817: KernelRidgeRegression defaults: RBF with gamma = 1 / sum_j Var(X_j), LambdaKRR = 1, centred target.
    gamma = 1.0 / d.xtr.var(axis=0).sum()
    m = KernelRidge(alpha=1.0, kernel="rbf", gamma=gamma).fit(d.xtr, d.ytr - d.ytr.mean())
    entry("sklearn.kernel_ridge.KernelRidge(alpha=1, kernel='rbf', gamma=1/sum Var(X_j)) on y - mean(y), default "
          "options (#2817)", "KernelRidgeRegression", d, m.predict(d.xte) + d.ytr.mean(), tol_closed_form(d.xtr))

    # #2820: LocallyWeightedRegression defaults: local linear LOESS, span 0.75 (q = floor(0.75 n) nearest training rows by
    # Euclidean distance), tricube weights, no ridge -- the issue's textbook LOESS with ridge 0.
    design = np.column_stack([np.ones(len(d.xtr)), d.xtr])
    q = int(np.floor(0.75 * len(d.xtr)))
    preds, worst = [], 0.0
    for x in d.xte:
        dist = np.sqrt(((d.xtr - x) ** 2).sum(axis=1))
        u = dist / np.sort(dist)[q - 1]
        w = np.where(u <= 1, (1 - u ** 3) ** 3, 0.0)
        local = design * np.sqrt(w)[:, None]
        b = np.linalg.lstsq(local, d.ytr * np.sqrt(w), rcond=None)[0]
        preds.append(b[0] + x @ b[1:])
        worst = max(worst, np.linalg.cond(local.T @ local))
    entry("Local linear LOESS: tricube weights over the floor(0.75 n) nearest rows, numpy lstsq, all 10 features, "
          "default options (#2820)", "LocallyWeightedRegression", d, preds,
          {"absolute": 0.0, "relative": float(max(1e-10, 100 * worst * EPS)),
           "reason": f"Weighted least squares per query on both sides; only rounding differs, bounded by "
                     f"100 * cond(X'WX) * eps with the worst local cond(X'WX) = {worst:.3g}."})

    # #2820: WeightedRegression defaults (unit weights) is ordinary least squares.
    m = lm.LinearRegression().fit(d.xtr, d.ytr)
    entry("sklearn.linear_model.LinearRegression() as WeightedRegression with default unit weights (#2820)",
          "WeightedRegression", d, m.predict(d.xte), tol_closed_form(d.xtr))

    # #2819: epsilon-SVR. libsvm (scikit-learn's SVR) at its default stopping rule (maximal KKT violation 1e-3) with
    # second-order working-set selection; AiDotNet's solver runs the same selection and stopping rule. The bound is twice
    # the largest relative distance between libsvm's own 1e-3 stop and its converged (tol 1e-12) solution: any solver
    # stopped by that rule is only known to within that distance of the optimum.
    def svr_case(reference, **params):
        stop = SVR(kernel="rbf", **params).fit(d.xtr, d.ytr).predict(d.xte)
        exact = SVR(kernel="rbf", tol=1e-12, shrinking=False, **params).fit(d.xtr, d.ytr).predict(d.xte)
        rel = 2.0 * float(np.max(np.abs(stop - exact) / np.abs(exact)))
        entry(reference, "SupportVectorRegression", d, stop, tol_iterative(
            rel, f"SMO with libsvm's working-set selection stopped at maximal KKT violation 1e-3 on both sides; libsvm's "
                 f"own 1e-3 stop lies {rel / 2:.3g} (relative) from its tol 1e-12 solution, doubled for the two solvers' "
                 f"different floating-point paths (libsvm caches the kernel in float32)."))

    svr_case("sklearn.svm.SVR(C=std(y), epsilon=0.05*range(y), gamma=1/sum Var(X_j)) (#2819 issue settings)",
             C=float(d.ytr.std()), epsilon=float(0.05 * (d.ytr.max() - d.ytr.min())),
             gamma=float(1.0 / d.xtr.var(axis=0).sum()))
    svr_case("sklearn.svm.SVR() defaults: C=1, epsilon=0.1, gamma='scale' (#2819)")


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
    build_issue_cases(datasets)
    out = {
        "generator": "scripts/reference-fixtures/regression.py",
        "versions": {"python": platform.python_version(), **versions},
        "datasets": {
            "diabetes": {"path": DIABETES, "source": "sklearn.datasets.load_diabetes(); split train_test_split(test_size=0.2, random_state=42)"},
            "randhie": {"path": paths["randhie"], "source": "statsmodels.datasets.randhie, 600 rows sampled with random_state=0; every fifth row held out; target mdvis (doctor visits)"},
            "grunfeld": {"path": paths["grunfeld"], "source": "statsmodels.datasets.grunfeld; firm id, value/1000, capital/1000, invest/100; years 1951-1954 held out"},
            **EXTRA_DATASETS,
        },
        "references": ENTRIES,
    }
    with open(os.path.join(OUT_DIR, "regression-references.json"), "w", newline="\n") as f:
        json.dump(out, f, indent=1)
        f.write("\n")
    print(f"wrote {len(ENTRIES)} references")


if __name__ == "__main__":
    main()
