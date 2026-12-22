"""Generate the matrix-decomposition reference fixture (NumPy and SciPy).

    python -I scripts/reference-fixtures/decompositions.py

Writes tests/AiDotNet.Tests/IntegrationTests/DecompositionMethods/ReferenceData/decompositions.json:
for each hard matrix the entries, the singular values, the numerical rank in double and in float,
the minimum-norm least-squares solution for one right-hand side, and the QR factors without and with
column pivoting. "symmetric" holds SciPy's LDL^T factors, "general" its Hessenberg form and eigenvalues. The script refuses to run against another NumPy or SciPy version.
"""

import json
import os
import sys

import numpy as np
import scipy
import scipy.linalg

PINNED = "2.5.5"
PINNED_SCIPY = "1.18.1"
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "tests", "AiDotNet.Tests", "IntegrationTests", "DecompositionMethods", "ReferenceData",
                   "decompositions.json")

def matrices():
    r = np.random.default_rng(20261222)

    def with_zero_column(column):
        a = r.normal(size=(20, 5))
        a[:, column] = 0
        return a

    zero_cross = r.normal(size=(9, 9))
    zero_cross[0] = 0
    zero_cross[:, 0] = 0
    return {
        "tall": r.normal(size=(20, 5)),
        "wide": r.normal(size=(5, 12)),
        "square": r.normal(size=(30, 30)),
        "zero_first_column": with_zero_column(0),
        "zero_middle_column": with_zero_column(2),
        "zero_last_column": with_zero_column(4),
        "zero_first_row_and_column": zero_cross,
        "zero_on_bidiagonal": np.diag([1.0, 0, 2, 3]) + np.diag([1.0, 1, 1], 1),
        "strictly_upper": np.triu(np.ones((4, 4)), 1),
        "shift": np.eye(5, k=1),
        "rank_two": r.normal(size=(12, 2)) @ r.normal(size=(2, 8)),
        "rank_three_tall": r.normal(size=(50, 3)) @ r.normal(size=(3, 10)),
        "ones": np.ones((6, 4)),
        "zeros": np.zeros((4, 3)),
        "one_by_one": np.array([[-3.0]]),
        "one_row": r.normal(size=(1, 7)),
        "one_column": r.normal(size=(7, 1)),
        "repeated_values": np.linalg.qr(r.normal(size=(8, 8)))[0] * 3,
        "badly_scaled": r.normal(size=(8, 8)) * 10.0 ** np.arange(-8, 8, 2),
        "tiny": r.normal(size=(6, 4)) * 1e-20,
        "huge": r.normal(size=(6, 4)) * 1e20,
        "hilbert": 1.0 / (np.add.outer(np.arange(8), np.arange(8)) + 1.0),
    }

def qr(a):
    """Reduced factors of NumPy, and R, the permutation and the rank of SciPy's pivoted factorization."""
    q, upper = np.linalg.qr(a)
    count = min(a.shape)

    def pivoted(x):
        factor, order = scipy.linalg.qr(x, mode="r", pivoting=True)
        return factor[:count], order

    def rank(x, epsilon):
        d = np.abs(np.diag(pivoted(x.astype(np.float64))[0]))
        return int(np.sum(d > max(a.shape) * epsilon * d[0]))

    factor, order = pivoted(a)
    return {
        "q": q.ravel().tolist(),
        "r": upper.ravel().tolist(),
        "pivotedR": factor.ravel().tolist(),
        "permutation": order.tolist(),
        "rank": rank(a, np.finfo(np.float64).eps),
        "rankSingle": rank(a.astype(np.float32), float(np.finfo(np.float32).eps)),
    }

def symmetric_matrices():
    r = np.random.default_rng(31)

    def symmetric(n):
        a = r.normal(size=(n, n))
        return a + a.T

    positive = r.normal(size=(9, 9))
    zero_line = symmetric(6)
    zero_line[2] = 0
    zero_line[:, 2] = 0
    arrow = np.diag([0.0, 1, 2, 3, 4])
    arrow[0, 1:] = arrow[1:, 0] = 5
    return {
        "exchange": np.array([[0.0, 1], [1, 0]]),
        "zero_diagonal": np.array([[0.0, 1, 2], [1, 0, 3], [2, 3, 0]]),
        "indefinite": symmetric(12),
        "indefinite_larger": symmetric(40),
        "positive_definite": positive @ positive.T,
        "small_first_pivot": np.array([[1e-12, 1, 0], [1, 1, 1], [0, 1, 2.0]]),
        "zero_line": zero_line,
        "arrow": arrow,
        "zeros": np.zeros((3, 3)),
        "one_by_one": np.array([[-2.0]]),
        "tiny": symmetric(5) * 1e-20,
        "huge": symmetric(5) * 1e20,
    }

def general_matrices():
    r = np.random.default_rng(32)
    return {
        "rotation": np.array([[0.0, -1], [1, 0]]),
        "small": r.normal(size=(6, 6)),
        "larger": r.normal(size=(30, 30)),
        "cycle": np.roll(np.eye(5), 1, axis=0),
        "jordan_block": 2 * np.eye(4) + np.eye(4, k=1),
        "jordan_block_transposed": 2 * np.eye(4) + np.eye(4, k=-1),
        "nilpotent": np.eye(5, k=-1),
        "triangular": np.triu(r.normal(size=(6, 6))),
        "symmetric": np.diag([1.0, 2, 3, 4]) + np.ones((4, 4)),
        "singular": r.normal(size=(7, 3)) @ r.normal(size=(3, 7)),
        "badly_scaled": r.normal(size=(6, 6)) * 10.0 ** np.arange(-6, 6, 2),
        "zeros": np.zeros((3, 3)),
        "identity": np.eye(4),
        "one_by_one": np.array([[-3.0]]),
        "tiny": r.normal(size=(5, 5)) * 1e-20,
        "huge": r.normal(size=(5, 5)) * 1e20,
    }

def ldl(a):
    lower, d, order = scipy.linalg.ldl(a, lower=True)
    return {
        "order": a.shape[0],
        "values": a.ravel().tolist(),
        "l": lower.ravel().tolist(),
        "d": d.ravel().tolist(),
        "permutation": order.tolist(),
    }

def eigen(a):
    """Hessenberg form, and the eigenvalues with the condition number of the most sensitive one."""
    h, q = scipy.linalg.hessenberg(a, calc_q=True)
    values, left, right = scipy.linalg.eig(a, left=True, right=True)
    overlap = np.min(np.abs(np.sum(left.conj() * right, axis=0)))
    return {
        "order": a.shape[0],
        "values": a.ravel().tolist(),
        "norm": float(np.linalg.norm(a, 2)),
        "h": h.ravel().tolist(),
        "q": q.ravel().tolist(),
        "eigenReal": values.real.tolist(),
        "eigenImaginary": values.imag.tolist(),
        # No digit of the eigenvalues of a defective matrix is determined well enough to compare.
        "eigenCondition": float(1 / overlap) if overlap > 1e-8 else None,
    }

def main():
    if scipy.__version__ != PINNED_SCIPY:
        sys.exit(f"SciPy {PINNED_SCIPY} required; found {scipy.__version__}")
    if np.__version__ != PINNED:
        sys.exit(f"NumPy {PINNED} required; found {np.__version__}")
    r = np.random.default_rng(7)
    cases = {}
    for name, a in matrices().items():
        b = r.normal(size=a.shape[0])
        single = a.astype(np.float32)
        values = np.linalg.svd(a, compute_uv=False)
        rank = int(np.linalg.matrix_rank(a))
        # Beyond this condition number no digit of the solution is determined well enough to compare.
        comparable = rank == 0 or values[0] / values[rank - 1] < 1e11
        cases[name] = {
            "rows": a.shape[0],
            "columns": a.shape[1],
            "values": a.ravel().tolist(),
            "singularValues": values.tolist(),
            "rank": rank,
            "rankSingle": int(np.linalg.matrix_rank(single)),
            "rightHandSide": b.tolist(),
            "leastSquares": np.linalg.lstsq(a, b, rcond=None)[0].tolist() if comparable else None,
            "qr": qr(a),
        }
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"numpy": np.__version__, "scipy": scipy.__version__, "matrices": cases,
                   "symmetric": {name: ldl(a) for name, a in symmetric_matrices().items()},
                   "general": {name: eigen(a) for name, a in general_matrices().items()}}, f, indent=1)
        f.write("\n")
    for name, c in cases.items():
        print(name, c["rank"], c["rankSingle"], c["singularValues"][:3], c["singularValues"][-1])

if __name__ == "__main__":
    main()
