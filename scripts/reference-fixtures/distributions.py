"""Generate the reference values of the distributions.

    python -I scripts/reference-fixtures/distributions.py

Writes tests/AiDotNet.Tests/IntegrationTests/Distributions/ReferenceData/distributions.json: densities, log densities, shares and
quantiles by SciPy. The script refuses to run against another version.
"""

import json
import math
import os
import sys

import scipy
from scipy import stats

PINNED = "1.18.1"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tests", "AiDotNet.Tests", "IntegrationTests",
                   "Distributions", "ReferenceData", "distributions.json")

# The name, the parameters of the C# constructor, SciPy's distribution, and points.
POSITIVE = [1e-8, 1e-3, 0.2, 0.9, 2.5, 7.0, 30.0]
REAL = [-20.0, -2.5, -0.3, 0.0, 0.4, 1.7, 9.0]
CASES = [
    ("Normal", [0.4, 2.25], stats.norm(0.4, 1.5), REAL),
    ("Laplace", [0.4, 1.5], stats.laplace(0.4, 1.5), REAL),
    ("StudentT", [0.4, 1.5, 3.5], stats.t(3.5, 0.4, 1.5), REAL),
    ("LogNormal", [0.5, 0.8], stats.lognorm(0.8, scale=math.exp(0.5)), POSITIVE),
    ("Gamma", [3.0, 6.0], stats.gamma(3.0, scale=1 / 6.0), POSITIVE),
    ("Gamma", [0.6, 0.5], stats.gamma(0.6, scale=2.0), POSITIVE),
    ("Exponential", [1.7], stats.expon(scale=1 / 1.7), POSITIVE),
    ("Weibull", [1.8, 2.0], stats.weibull_min(1.8, scale=2.0), POSITIVE),
    ("Beta", [2.0, 3.5], stats.beta(2.0, 3.5), [1e-8, 1e-3, 0.2, 0.5, 0.9, 0.999]),
    ("HalfNormal", [0.7], stats.halfnorm(scale=0.7), [0.0] + POSITIVE[:-1]),
    ("HalfNormal", [25.0], stats.halfnorm(scale=25.0), [0.0] + POSITIVE),
    ("HalfCauchy", [0.7], stats.halfcauchy(scale=0.7), [0.0] + POSITIVE + [1e12]),
    ("HalfCauchy", [25.0], stats.halfcauchy(scale=25.0), [0.0] + POSITIVE),
]
SHARES = [1e-6, 0.01, 0.3, 0.5, 0.9, 0.999]


def main():
    if scipy.__version__ != PINNED:
        sys.exit(f"needs SciPy {PINNED}, found {scipy.__version__}")
    result = []
    for name, parameters, law, points in CASES:
        case = {"name": name, "parameters": parameters, "x": points, "pdf": law.pdf(points).tolist(), "logPdf": law.logpdf(points).tolist(),
                "cdf": law.cdf(points).tolist(), "p": SHARES, "quantiles": law.ppf(SHARES).tolist()}
        if math.isfinite(law.mean()):
            case["mean"], case["variance"] = float(law.mean()), float(law.var())
        result.append(case)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"scipy": PINNED, "cases": result}, f, separators=(",", ":"), allow_nan=False)
        f.write("\n")


if __name__ == "__main__":
    main()
