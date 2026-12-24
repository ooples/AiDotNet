"""Generate the reference fixture of the Hodrick-Prescott filter (statsmodels).

    python -I scripts/reference-fixtures/hodrick_prescott.py

Writes tests/AiDotNet.Tests/IntegrationTests/DecompositionMethods/ReferenceData/hodrick_prescott.json. statsmodels has only
the two-sided filter. The one-sided trend (Stock and Watson, 1999) is by definition the last value that the two-sided filter
gives for each beginning of the series, so it is computed that way. The script refuses to run against other versions.
"""

import json
import os
import sys

import numpy as np
import statsmodels
from statsmodels.tsa.filters.hp_filter import hpfilter

PINNED = {"numpy": "2.5.5", "statsmodels": "0.15.0"}
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "tests", "AiDotNet.Tests", "IntegrationTests", "DecompositionMethods", "ReferenceData", "hodrick_prescott.json")


def one_sided(y, lamb):
    ends = [hpfilter(y[: t + 1], lamb)[1][-1] for t in range(3, len(y))]
    # Three values, which statsmodels can't filter: the cycle is D'z with (1 / lambda + 6) z = y0 - 2 y1 + y2.
    return [y[0], y[1], y[2] - (y[0] - 2 * y[1] + y[2]) / (1 / lamb + 6)] + ends


def main():
    found = {"numpy": np.__version__, "statsmodels": statsmodels.__version__}
    if found != PINNED:
        sys.exit(f"needs {PINNED}, found {found}")
    r = np.random.default_rng(20261227)
    cases = []
    for n in (5, 30, 120):
        y = 100 + 0.6 * np.arange(n) + r.normal(0, 1, n).cumsum() + 4 * np.sin(np.arange(n) / 3)
        for lamb in (6.25, 1600.0, 129600.0):
            cases.append({"series": y.tolist(), "lambda": lamb, "TwoSided": hpfilter(y, lamb)[1].tolist(),
                          "OneSided": [float(v) for v in one_sided(y, lamb)]})
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"generator": "scripts/reference-fixtures/hodrick_prescott.py", "versions": PINNED, "cases": cases}, f, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
