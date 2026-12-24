"""Reference graphs for PC, FCI, GES and PCMCI.

Writes tests/AiDotNet.Tests/IntegrationTests/CausalDiscovery/ReferenceData/causal_discovery_reference.json, read by
CausalDiscoveryReferenceTests.

causal-learn gives the graphs of PC, FCI and GES as mark codes: marks[i][j] is the mark at the j end of the edge
between i and j (0 none, 1 tail, 2 arrow, 3 circle). tigramite gives, for PCMCI with ParCorr, the link strings, values
and p-values per (source, target, lag). Data: random linear models with noise in [0.5, 1.5] and column means around 3,
drawn with numpy.random.default_rng(seed) and rounded to six decimals before use, so that C# reads the same values.

The FCI cases are data on which causal-learn 0.1.4.8 and AiDotNet agree. CausalDiscoveryReferenceTests lists the data
sets on which they do not, and why.

pip install causal-learn==0.1.4.8 tigramite==5.2.10.1 statsmodels==0.15.0
python scripts/reference-fixtures/causal_discovery.py
"""
import json
import pathlib

import numpy as np
import tigramite.data_processing as pp
from causallearn.search.ConstraintBased.FCI import fci
from causallearn.search.ConstraintBased.PC import pc
from causallearn.search.ScoreBased.GES import ges
from statsmodels.stats.multitest import multipletests
from tigramite.independence_tests.parcorr import ParCorr
from tigramite.pcmci import PCMCI

OUT = (pathlib.Path(__file__).resolve().parents[2] / "tests/AiDotNet.Tests/IntegrationTests/CausalDiscovery"
       / "ReferenceData/causal_discovery_reference.json")


def linear_model(seed, d, n, hidden=0, density=0.4):
    rng = np.random.default_rng(seed)
    total = d + hidden
    order = rng.permutation(total)
    x = np.zeros((n, total))
    for position, v in enumerate(order):
        x[:, v] = rng.normal(size=n) * rng.uniform(0.5, 1.5)
        for u in order[:position]:
            if rng.random() < density:
                x[:, v] += rng.choice([-1, 1]) * rng.uniform(0.5, 1.2) * x[:, u]
    return np.round(x[:, :d] + rng.normal(3, 1, size=d), 6)


def vector_autoregression(seed, d, n):
    rng = np.random.default_rng(seed)
    a = np.zeros((2, d, d))
    a[0][np.diag_indices(d)] = 0.5
    for i in range(d):
        for j in range(d):
            if i != j and rng.random() < 0.3:
                a[rng.integers(2), i, j] = rng.choice([-1, 1]) * rng.uniform(0.25, 0.4)
    x = np.zeros((n + 100, d))
    for t in range(2, n + 100):
        x[t] = x[t - 1] @ a[0] + x[t - 2] @ a[1] + rng.normal(size=d)
        x[t, 1] += 0.4 * x[t, 0]
    return np.round(x[100:] + 5, 6)


def marks(graph):
    """causal-learn: graph[j, i] is the mark at j of the edge i - j; -1 tail, 1 arrow, 2 circle."""
    code = {0: 0, -1: 1, 1: 2, 2: 3}
    d = graph.shape[0]
    return [[code[int(graph[j, i])] for j in range(d)] for i in range(d)]


def main():
    cases = []
    for seed, d, n, alpha in [(1, 5, 300, 0.05), (2, 6, 300, 0.05), (3, 6, 1000, 0.01), (4, 7, 200, 0.2)]:
        x = linear_model(seed, d, n)
        cases.append(dict(algorithm="PC", alpha=alpha, data=x.tolist(),
                          marks=marks(pc(x, alpha=alpha, show_progress=False).G.graph)))
        cases.append(dict(algorithm="GES", alpha=None, data=x.tolist(),
                          marks=marks(ges(x, score_func="local_score_BIC")["G"].graph)))
    for seed, d, n, alpha in [(11, 5, 500, 0.05), (12, 6, 500, 0.01), (13, 6, 1000, 0.05), (14, 7, 1000, 0.01)]:
        x = linear_model(seed, d, n, hidden=2)
        graph, _ = fci(x, alpha=alpha, show_progress=False)
        cases.append(dict(algorithm="FCI", alpha=alpha, data=x.tolist(), marks=marks(graph.graph)))

    lagged = []
    for seed, d, n, tau_max, alpha, pc_alpha, tau_min, fdr in [
            (21, 3, 200, 1, 0.05, None, None, None), (22, 4, 300, 2, 0.05, None, None, None),
            (23, 5, 250, 3, 0.01, None, None, None), (24, 4, 200, 3, 0.05, 0.01, None, None),
            (25, 4, 200, 3, 0.05, None, 2, None), (26, 5, 200, 2, 0.1, None, None, "BenjaminiHochberg"),
            (26, 5, 200, 2, 0.1, None, None, "BenjaminiYekutieli")]:
        x = vector_autoregression(seed, d, n)
        run = PCMCI(pp.DataFrame(x), ParCorr(), verbosity=0).run_pcmci(
            tau_min=tau_min or 0, tau_max=tau_max, alpha_level=alpha, pc_alpha=pc_alpha or 0.2,
            fdr_method="fdr_bh" if fdr == "BenjaminiHochberg" else "none")
        graph, p_values = run["graph"].copy(), run["p_matrix"].copy()
        if fdr == "BenjaminiYekutieli":
            # tigramite has no such correction: statsmodels corrects its p-values, those of the lagged links only.
            p_values[:, :, 1:] = multipletests(p_values[:, :, 1:].ravel(), method="fdr_by")[1].reshape(d, d, tau_max)
            graph[:, :, 1:] = np.where(p_values[:, :, 1:] <= alpha, "-->", "")
        lagged.append(dict(alpha=alpha, maxLag=tau_max, selectionAlpha=pc_alpha, minLag=tau_min, correction=fdr,
                           data=x.tolist(), graph=graph.tolist(), values=run["val_matrix"].tolist(),
                           pValues=p_values.tolist()))

    OUT.write_text(json.dumps(dict(graphs=cases, lagged=lagged)) + "\n", newline="\n")


if __name__ == "__main__":
    main()
