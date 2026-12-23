"""Reference values of Granger's test.

Writes tests/AiDotNet.Tests/IntegrationTests/CausalDiscovery/ReferenceData/causal_granger_reference.json, read by
GrangerReferenceTests. "pairs" holds the p-value of statsmodels' grangercausalitytests (ssr_ftest) for each [cause][target], and the
slopes and p-values, [cause][target][lag - 1], of the full least-squares model. "conditional" holds the same with the past of all
columns in both models, from two OLS fits, and "recordings" the first with the lags of three recordings built separately.

pip install statsmodels==0.15.0
python scripts/reference-fixtures/causal_granger.py
"""
import json
import pathlib

import numpy as np
import statsmodels.api as sm
from statsmodels.tsa.stattools import grangercausalitytests

OUT = (pathlib.Path(__file__).resolve().parents[2] / "tests/AiDotNet.Tests/IntegrationTests/CausalDiscovery"
       / "ReferenceData/causal_granger_reference.json")
LAG = 2


def series(rng, rows):
    x = np.zeros((rows + 50, 4))
    for t in range(2, len(x)):
        x[t] = 0.4 * x[t - 1] + rng.normal(size=4)
        x[t, 1] += 0.5 * x[t - 1, 0]
        x[t, 2] += 0.5 * x[t - 2, 0]
        x[t, 3] -= 0.3 * x[t - 1, 2]
    return np.round(x[50:] + [5, 0, -3, 100], 5)


def tests(parts, conditional):
    d = parts[0].shape[1]
    now = np.concatenate([p[LAG:] for p in parts])
    past = np.concatenate([np.stack([p[LAG - lag:len(p) - lag] for lag in range(1, LAG + 1)], 2) for p in parts])
    p_values, slopes, lag_p = np.ones((d, d)), np.zeros((d, d, LAG)), np.ones((d, d, LAG))
    for cause in range(d):
        for target in range(d):
            if cause == target:
                continue
            fixed = [v for v in range(d) if v != cause] if conditional else [target]
            restricted = sm.add_constant(past[:, fixed].reshape(len(now), -1))
            full = sm.OLS(now[:, target], np.column_stack([past[:, cause], restricted])).fit()
            p_values[cause, target] = full.compare_f_test(sm.OLS(now[:, target], restricted).fit())[1]
            slopes[cause, target], lag_p[cause, target] = full.params[:LAG], full.pvalues[:LAG]
    return dict(pValues=p_values.tolist(), slopes=slopes.tolist(), lagPValues=lag_p.tolist())


def main():
    rng = np.random.default_rng(3)
    x = series(rng, 150)
    parts = [series(rng, n) for n in (40, 70, 55)]
    pairs = tests([x], False)
    for cause in range(4):
        for target in range(4):
            if cause != target:
                official = grangercausalitytests(x[:, [target, cause]], [LAG])[LAG][0]["ssr_ftest"][1]
                assert abs(official - pairs["pValues"][cause][target]) < 1e-10
                pairs["pValues"][cause][target] = official
    OUT.write_text(json.dumps(dict(lag=LAG, data=x.tolist(), pairs=pairs, conditional=tests([x], True),
                                   lengths=[len(p) for p in parts], recorded=np.concatenate(parts).tolist(),
                                   recordings=tests(parts, False))) + "\n", newline="\n")
    print(np.round(pairs["pValues"], 4), np.round(tests([x], True)["pValues"], 4))


if __name__ == "__main__":
    main()
