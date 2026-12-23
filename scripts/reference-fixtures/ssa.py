"""Generate the reference fixture of singular spectrum analysis.

    python -I scripts/reference-fixtures/ssa.py

Writes tests/AiDotNet.Tests/IntegrationTests/DecompositionMethods/ReferenceData/ssa.json. The elementary series of the
basic variant come from pyts. No Python library offers the Toeplitz variant, so it is computed here from its definition
(Vautard and Ghil, 1989) with NumPy's symmetric eigensolver. The script refuses to run against other versions.
"""

import json
import os
import sys

import numpy as np
import pyts
from pyts.decomposition import SingularSpectrumAnalysis

PINNED = {"numpy": "2.5.5", "pyts": "0.14.2"}
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "tests", "AiDotNet.Tests", "IntegrationTests", "DecompositionMethods", "ReferenceData", "ssa.json")
KEPT = 6


def averaged(matrix):
    flipped = matrix[::-1]
    return np.array([flipped.diagonal(d).mean() for d in range(1 - matrix.shape[0], matrix.shape[1])])


def basic(y, window):
    x = np.lib.stride_tricks.sliding_window_view(y, window).T
    parts = SingularSpectrumAnalysis(window_size=window).fit_transform(y[None, :])
    parts = parts.reshape(-1, len(y))[:KEPT]
    return np.linalg.svd(x, compute_uv=False)[:KEPT], parts


def toeplitz(y, window):
    n = len(y)
    x = np.lib.stride_tricks.sliding_window_view(y, window).T
    lagged = np.array([y[:n - k] @ y[k:] / (n - k) for k in range(window)])
    vectors = np.linalg.eigh(lagged[np.abs(np.subtract.outer(np.arange(window), np.arange(window)))])[1]
    courses = vectors.T @ x
    size = np.linalg.norm(courses, axis=1)
    order = np.argsort(-size)[:KEPT]
    return size[order], np.array([averaged(np.outer(vectors[:, k], courses[k])) for k in order])


def main():
    found = {"numpy": np.__version__, "pyts": pyts.__version__}
    if found != PINNED:
        sys.exit(f"needs {PINNED}, found {found}")
    r = np.random.default_rng(20261224)
    t = np.arange(96)
    seasonal = 100 + 0.8 * t + 12 * np.sin(2 * np.pi * t / 12) + 5 * np.cos(2 * np.pi * t / 4) + r.normal(0, 1, 96)
    s = np.arange(61)
    stationary = 3 * np.sin(2 * np.pi * s / 7.3) + 1.2 * np.cos(2 * np.pi * s / 3.1) + r.normal(0, 0.4, 61)
    cases = []
    for name, y, window in (("seasonal", seasonal, 24), ("seasonal", seasonal, 48), ("stationary", stationary, 20)):
        entry = {"name": name, "window": window, "series": y.tolist()}
        for method in (basic, toeplitz):
            values, parts = method(y, window)
            entry[method.__name__] = {"values": values.tolist(), "components": parts.tolist()}
        cases.append(entry)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"libraries": found, "cases": cases}, f, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
