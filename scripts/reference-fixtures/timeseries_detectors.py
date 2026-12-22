"""Reference fixtures for the time-series anomaly detectors (AiDotNet.AnomalyDetection.TimeSeries).

Writes tests/AiDotNet.Tests/UnitTests/AnomalyDetection/ReferenceData/timeseries_detector_reference.json: for each
detector with an independent reference, a real public series, the detector's parameters, and the scores and labels
a standard library computes for that detector's method on the whole series (the detector is fitted on the series
and scores it). TimeSeriesDetectorReferenceTests compares each detector's scores and labels with its case within
the case's stored tolerance (a multiple of the series' population standard deviation, with the reason it is not
zero) and holds every detector in the namespace to a reference case or a written exemption with exact-answer tests.

    detector                   reference
    MovingAverageDetector      pandas rolling(window).mean().shift(1) and rolling(window).std().shift(1)
    STLDetector                statsmodels STL (period, seasonal 7, trend window, the other defaults)
    SeasonalHybridESDDetector  statsmodels STL as R's stl(periodic, robust), median/MAD, scipy.stats.t ESD values
    MatrixProfileDetector      numpy brute-force z-normalised matrix profile
    ARIMADetector              ARMA(1,1) conditional sum of squares minimised by scipy least_squares

Labels follow AnomalyDetectorBase's contamination rule (S-H-ESD: the generalized ESD test's anomalies; moving
average: score above the detector's standard-deviation threshold).

Nothing here runs at test time. Run it with the pinned reference interpreter, isolated (-I); it refuses to run when
the library versions differ from the pinned ones, so a regenerated fixture always records what produced it:

    python -I scripts/reference-fixtures/timeseries_detectors.py           # verify the stored fixture is reproduced
    python -I scripts/reference-fixtures/timeseries_detectors.py --write   # regenerate it
"""
import argparse
import json
import math
import os
import sys
import warnings

import numpy as np
import pandas as pd
import scipy
import scipy.optimize
import scipy.stats
import sklearn
import statsmodels
import statsmodels.api as sm
from statsmodels.tsa.arima.model import ARIMA
from statsmodels.tsa.seasonal import STL

PINNED = {"numpy": "2.5.5", "scipy": "1.18.1", "statsmodels": "0.15.0", "scikit-learn": "1.10.0", "pandas": "3.1.2"}
FIXTURE = os.path.join("tests", "AiDotNet.Tests", "UnitTests", "AnomalyDetection", "ReferenceData",
                       "timeseries_detector_reference.json")

warnings.simplefilter("ignore")

# Each case scores a whole real series and labels it: -1 for the points above the detector's threshold, +1
# otherwise. Scores are of order 1 to 10 and the series' standard deviations 2 to 170, so a tolerance of 1e-9
# series standard deviations is 2e-9 to 2e-7 in score units.
TOL_SCORE_CLOSED_FORM = (
    1e-9, "the score is closed form (moving statistics, a loess decomposition, a brute-force distance profile, order "
          "statistics): only floating-point rounding (about 1e-13 of a score after the few thousand operations "
          "behind each one) and the fixture's 12 significant digits separate the two implementations; 1e-9 "
          "series standard deviations is 2e-9 to 2e-7 in score units")


def datasets():
    nile = sm.datasets.nile.load_pandas().data["volume"].to_numpy(float)
    sunspots = sm.datasets.sunspots.load_pandas().data["SUNACTIVITY"].to_numpy(float)
    # Monthly Pacific sea-surface temperatures 1950-2010 (statsmodels.datasets.elnino): seasonal, no trend.
    elnino = sm.datasets.elnino.load_pandas().data.iloc[:, 1:].to_numpy(float).ravel()
    return nile, sunspots, elnino


def as_list(values):
    return [float(v) for v in np.asarray(values, dtype=float).ravel()]


def contamination_labels(scores, contamination=0.1):
    """AnomalyDetectorBase's rule, pyod's threshold_: the threshold is numpy.percentile(scores, 100 (1 - contamination))
    (linear interpolation between order statistics), and a point is an anomaly (-1) when its score is strictly above it."""
    scores = np.asarray(scores, float)
    threshold = np.percentile(scores, 100 * (1 - contamination))
    return np.where(scores > threshold, -1.0, 1.0)


# Provenance-only fields a stored case may carry (for example "generated_with" when one case was regenerated with a
# library version other than the pinned ones). They record how the numbers were produced, not the numbers, so
# verification ignores them; --write regenerates every case with the pinned versions and drops them.
PROVENANCE_FIELDS = ("generated_with",)


def without_provenance(fixture):
    """The fixture with provenance-only fields removed from every case, for the reproducibility comparison."""
    cases = {name: {k: v for k, v in body.items() if k not in PROVENANCE_FIELDS}
             for name, body in fixture.get("cases", {}).items()}
    return {**fixture, "cases": cases}


def case(detector, series, dataset, reference, scores, labels, tolerance, **parameters):
    return {"detector": detector, "dataset": dataset, "reference": reference, "series": as_list(series),
            "parameters": parameters, "score": as_list(scores), "labels": as_list(labels),
            "tolerance": {"relative_to_series_sd": tolerance[0], "reason": tolerance[1]}}


def moving_average_scores(y, window):
    """|x_t - mean| / std over the PREVIOUS window x[t - window .. t - 1]: pandas rolling(window).mean().shift(1) and
    rolling(window).std().shift(1) (sample std, ddof 1), std floored at 1e-10; the first `window` points, which pandas
    leaves NaN, score 0."""
    s = pd.Series(y)
    mean = s.rolling(window).mean().shift(1).to_numpy()
    std = np.maximum(s.rolling(window).std().shift(1).to_numpy(), 1e-10)
    return np.nan_to_num(np.abs(y - mean) / std, nan=0.0)


def matrix_profile_scores(y, m, zone, weight=0.1):
    """The matrix profile by brute force: every z-normalised subsequence of length m (population std floored at
    1e-10), its Euclidean distance to every other outside the exclusion zone |i - j| <= zone, the minimum. A point's
    score is the largest profile value over the subsequences containing it divided by 2 sqrt(m) (the largest
    z-normalised distance), plus 0.1 x |x - mean| / std of the series, capped at 1 (MatrixProfileDetector's
    combination)."""
    n = len(y)
    p = n - m + 1
    subs = np.array([y[i:i + m] for i in range(p)])
    z = (subs - subs.mean(1, keepdims=True)) / np.maximum(subs.std(1, keepdims=True), 1e-10)
    d = np.sqrt(np.maximum(((z[:, None, :] - z[None, :, :]) ** 2).sum(-1), 0))
    for i in range(p):
        d[i, max(0, i - zone):min(p, i + zone + 1)] = np.inf
    profile = d.min(1)
    point = np.array([max(0.0, max(profile[max(0, t - m + 1):min(p, t + 1)])) for t in range(n)])
    deviation = np.abs(y - y.mean()) / y.std()
    return np.minimum(point / (2 * math.sqrt(m)) + weight * deviation, 1.0)


def stl_detector_scores(y, period, trend):
    """STLDetector: statsmodels STL with the period, seasonal 7, the given trend window and the other defaults;
    score |resid| / sqrt(mean(resid^2))."""
    r = STL(y, period=period, seasonal=7, trend=trend, robust=False).fit()
    resid = np.asarray(r.resid)
    return np.abs(resid) / max(math.sqrt(np.mean(resid ** 2)), 1e-10)


def mad(x):
    return 1.4826 * np.median(np.abs(x - np.median(x)))


def shesd(y, period, alpha=0.05, max_share=0.10):
    """Seasonal hybrid ESD (Hochenbaum, Vallis and Kejariwal 2017; Twitter's AnomalyDetection): the seasonal component
    of R's stl(s.window='periodic', robust=TRUE) -- statsmodels STL with seasonal 10 n + 1 of degree 0, trend and
    low-pass windows and jumps as R chooses them, one inner and fifteen outer passes, averaged over each phase --
    removed together with the median; then the generalized ESD test (Rosner 1983) with the median and the MAD, its
    critical values from scipy's t quantile."""
    n = len(y)
    ns = 10 * n + 1
    nextodd = lambda v: v + 1 if v % 2 == 0 else v
    nt = nextodd(int(math.ceil(1.5 * period / (1 - 1.5 / ns))))
    nl = nextodd(period)
    r = STL(y, period=period, seasonal=ns, trend=nt, low_pass=nl, seasonal_deg=0, trend_deg=1, low_pass_deg=1,
            seasonal_jump=math.ceil(ns / 10), trend_jump=math.ceil(nt / 10), low_pass_jump=math.ceil(nl / 10),
            robust=True).fit(inner_iter=1, outer_iter=15)
    seasonal = np.asarray(r.seasonal)
    pattern = np.array([seasonal[k::period].mean() for k in range(period)])
    resid = y - pattern[np.arange(n) % period] - np.median(y)
    scores = np.abs(resid - np.median(resid)) / mad(resid)
    remaining = list(range(n))
    removed, count = [], 0
    for i in range(1, int(max_share * n) + 1):
        values = resid[remaining]
        sigma = mad(values)
        if sigma == 0:
            break
        dev = np.abs(values - np.median(values)) / sigma
        worst = int(np.argmax(dev))
        removed.append(remaining.pop(worst))
        p = 1 - alpha / (2 * (n - i + 1))
        t = scipy.stats.t.ppf(p, n - i - 1)
        lam = t * (n - i) / math.sqrt((n - i - 1 + t * t) * (n - i + 1))
        if dev[worst] > lam:
            count = i
    anomalies = removed[:count]
    labels = np.ones(n)
    labels[anomalies] = -1.0
    # The detector flags the points scoring above the largest score among those the test kept; that is the test's
    # set when its anomalies are the top scores, which is checked here.
    kept = np.delete(scores, anomalies)
    if count and not np.all(scores[anomalies] > kept.max()):
        raise RuntimeError("the ESD anomalies are not the highest-scoring points on this series")
    return scores, labels, count


def css_arma11(y):
    """ARMA(1,1) with a constant by conditional sum of squares (zero pre-sample innovation, the first value taken
    as given), minimised by BFGS from the Hannan-Rissanen start. Returns (c, phi, theta)."""
    y = np.asarray(y, float)
    start = ARIMA(y - y.mean(), order=(1, 0, 1), trend="n").fit(method="hannan_rissanen").params
    x0 = np.array([y.mean() * (1 - start[0]), start[0], start[1]])
    result = scipy.optimize.minimize(lambda v: float(np.sum(css_errors(y, v)[1:] ** 2)), x0, method="BFGS",
                                     options={"gtol": 1e-10, "maxiter": 10000})
    return result.x


def level_to_constant(v):
    return np.array([v[0] * (1 - v[1]), v[1], v[2]])


def css_errors(y, v):
    """The conditional one-step errors of ARMA(1,1) with a constant v = (c, phi, theta): zero at time 0, the MA term
    only on errors from time 1 on."""
    c, phi, theta = v
    err = np.zeros(len(y))
    for t in range(1, len(y)):
        pred = c + phi * y[t - 1] + (theta * err[t - 1] if t - 1 >= 1 else 0.0)
        err[t] = y[t] - pred
    return err


def css_scores(y, v):
    err = css_errors(y, v)
    out = np.abs(err) / math.sqrt(np.mean(err[1:] ** 2))
    out[0] = 0.5
    return out


def arima_case(nile):
    # ARIMA(1,0,1) with a constant by conditional sum of squares on the Nile; the score is the standardised absolute
    # one-step error, 0.5 at the first p + d = 1 time, which has no prediction. The minimum is found by
    # Levenberg-Marquardt on the error vector (scipy least_squares, tolerances 1e-15) from the BFGS fit, in the
    # coordinates (level mu = c / (1 - phi), phi, theta): BFGS on the sum alone stops about 1e-6 of a score short.
    c, phi, theta = css_arma11(nile)
    x = scipy.optimize.least_squares(lambda v: css_errors(nile, level_to_constant(v))[1:],
                                     np.array([c / (1 - phi), phi, theta]), method="lm",
                                     xtol=1e-15, ftol=1e-15, gtol=1e-15).x
    s = css_scores(nile, level_to_constant(x))

    # The scores are fixed only up to the rounding of the objective: every parameter whose per-value sum of squares
    # is within its rounding floor f n 2^-52 of the minimum is a minimiser to double precision. Those lie in the
    # box |dx_i| <= sqrt(2 f n 2^-52 (H^-1)_ii), over which the scores move by at most |J| times the box.
    def objective(v):
        err = css_errors(nile, level_to_constant(v))
        return float(np.mean(err[1:] ** 2))

    hess = np.zeros((3, 3))
    h = 1e-4 * np.maximum(np.abs(x), 1e-2)
    for i in range(3):
        for j in range(3):
            ei, ej = np.eye(3)[i] * h[i], np.eye(3)[j] * h[j]
            hess[i, j] = (objective(x + ei + ej) - objective(x + ei - ej) - objective(x - ei + ej)
                          + objective(x - ei - ej)) / (4 * h[i] * h[j])
    box = np.sqrt(2 * objective(x) * len(nile) * 2.0 ** -52 * np.diag(np.linalg.inv(hess)))
    jac = np.zeros((len(nile), 3))
    for i in range(3):
        d = np.eye(3)[i] * 1e-6 * max(abs(x[i]), 1e-2)
        jac[:, i] = (css_scores(nile, level_to_constant(x + d)) - css_scores(nile, level_to_constant(x - d))) / (2 * d[i])
    spread = float(np.max(np.abs(jac) @ box))
    tolerance = (float(f"{max(spread / np.std(nile), TOL_SCORE_CLOSED_FORM[0]):.2g}"),
                 "both sides minimise the same conditional sum of squares to its rounding floor: the parameters whose "
                 "per-value sum of squares is within f n 2^-52 of the minimum all minimise it in double precision, and "
                 "over them the scores move by at most this many series standard deviations (|J| sqrt(2 f n 2^-52 "
                 "diag H^-1))")
    return case("ARIMADetector", nile, "Nile flow 1871-1970 (statsmodels.datasets.nile), all 100 years",
                "|CSS one-step error| / its root mean square, ARIMA(1,0,1) with a constant (scipy least_squares LM)",
                s, contamination_labels(s), tolerance, p=1, d=0, q=1)


def build():
    nile, sunspots, elnino = datasets()
    cases = {}

    # The committed values of this case were generated with pandas 2.3.3, not the pinned 3.1.2, and the case is
    # tagged "generated_with" in the fixture (drop the tag when regenerating everything with the pinned versions).
    # rolling(window).mean()/std() with shift(1) is the same computation in both versions.
    s = moving_average_scores(nile, 10)
    cases["pandas rolling(window=10).shift(1) z-score"] = case(
        "MovingAverageDetector", nile, "Nile flow 1871-1970 (statsmodels.datasets.nile), all 100 years",
        "|x_t - mean| / sample std of the previous 10 values (pandas rolling(10).mean().shift(1), "
        "rolling(10).std().shift(1), std floored at 1e-10; the first 10 points score 0), anomaly when above 2.5",
        s, np.where(s > 2.5, -1.0, 1.0), TOL_SCORE_CLOSED_FORM, window=10, std_threshold=2.5)

    s = stl_detector_scores(elnino, 12, 23)
    cases["statsmodels STL(period=12, seasonal=7, trend=23) residual z-score"] = case(
        "STLDetector", elnino,
        "El Nino sea-surface temperatures, monthly 1950-2010 (statsmodels.datasets.elnino, 732 months)",
        "|STL residual| / its root mean square (statsmodels STL, period 12, seasonal 7, trend 23)",
        s, contamination_labels(s), TOL_SCORE_CLOSED_FORM, period=12, trend=23)

    s, labels, count = shesd(elnino, 12)
    cases["S-H-ESD (statsmodels STL periodic robust, scipy.stats.t generalized ESD)"] = case(
        "SeasonalHybridESDDetector", elnino,
        "El Nino sea-surface temperatures, monthly 1950-2010 (statsmodels.datasets.elnino, 732 months)",
        "seasonal hybrid ESD: R stl(periodic, robust) via statsmodels STL, median and MAD, scipy t critical values",
        s, labels, TOL_SCORE_CLOSED_FORM, period=12, alpha=0.05, anomaly_count=count)

    s = matrix_profile_scores(sunspots, 12, 3)
    cases["matrix profile (numpy brute force, m=12, exclusion zone 3)"] = case(
        "MatrixProfileDetector", sunspots, "sunspots 1700-2008 (statsmodels.datasets.sunspots, all 309 years)",
        "brute-force z-normalised matrix profile (numpy), MatrixProfileDetector's point score",
        s, contamination_labels(s), TOL_SCORE_CLOSED_FORM, subsequence_length=12, exclusion_zone=3)

    cases["ARIMA(1,0,1) conditional sum of squares residual z-score (scipy least_squares)"] = arima_case(nile)
    return cases


def versions():
    return {"python": sys.version.split()[0], "numpy": np.__version__, "scipy": scipy.__version__,
            "statsmodels": statsmodels.__version__, "scikit-learn": sklearn.__version__, "pandas": pd.__version__}


def round_floats(obj):
    if isinstance(obj, float):
        return float(f"{obj:.12g}") if math.isfinite(obj) else obj
    if isinstance(obj, list):
        return [round_floats(v) for v in obj]
    if isinstance(obj, dict):
        return {k: round_floats(v) for k, v in obj.items()}
    return obj


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true", help="regenerate the fixture (default: verify it)")
    args = parser.parse_args()
    v = versions()
    mismatched = {k: (v[k], want) for k, want in PINNED.items() if v[k] != want}
    if mismatched:
        sys.exit(f"library versions differ from the pinned ones: {mismatched}")
    fixture = round_floats({"generator": "scripts/reference-fixtures/timeseries_detectors.py", "versions": v,
                            "cases": build()})
    text = json.dumps(fixture, indent=1) + "\n"
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    path = os.path.join(root, FIXTURE)
    if args.write:
        os.makedirs(os.path.dirname(path), exist_ok=True)
        with open(path, "w", newline="\n") as handle:
            handle.write(text)
        print(f"wrote {path} ({len(fixture['cases'])} cases)")
        return
    with open(path) as handle:
        stored = json.load(handle)
    if without_provenance(stored) != json.loads(text):
        sys.exit("the stored fixture differs from a fresh run; regenerate with --write")
    print("the stored fixture is reproduced")


if __name__ == "__main__":
    main()
