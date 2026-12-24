"""Subspaces that CLIQUE keeps with the pruning of section 3.1.2 of the paper (Agrawal et al. 1998).

Needs only numpy. Prints the lists used by SubspaceClusteringReferenceTests.Clique_PruningKeepsTheSubspacesOfThePapersRule.
No published implementation of the pruning was found, so this follows the formula in the paper.
"""
import numpy as np

INTERVALS, MIN_ROWS = 10, 8


def value(i, j):
    if j < 4 and i % (3 * j + 4) != 0:
        return (0, 4, 9)[i % 3] + (i * (j + 3) % 7) * 0.13  # near one of three centers
    return i * (6 * j + 5) % 62 * 0.151  # spread out


data = np.array([[value(i, j) for j in range(7)] for i in range(90)])


def bits(value):
    return np.log2(np.maximum(value, 1))


def prune(level):
    ranked = sorted(((sum(map(len, units.values())), dims) for dims, units in level.items()), key=lambda q: (-q[0], q[1]))
    rows = np.array([q[0] for q in ranked], float)
    if len(rows) < 2:
        return level

    def length(part):
        mean = np.ceil(part.mean())
        return bits(mean) + bits(abs(part - mean)).sum()

    lengths = [length(rows[:cut]) + length(rows[cut:]) for cut in range(1, len(rows))]
    cut = 1 + next(k for k, value in enumerate(lengths) if value <= min(lengths) + 1e-9)
    return {dims: level[dims] for _, dims in ranked[:cut]}


def search(pruned):
    low, high = data.min(0), data.max(0)
    scaled = (data - low) / ((high - low) / INTERVALS)
    inner = (scaled > 1e-9) & (scaled < INTERVALS - 1e-9)
    assert abs(scaled - np.round(scaled))[inner].min() > 1e-6  # no value on a border, where rounding would decide
    cells = np.clip(np.floor(scaled), 0, INTERVALS - 1).astype(int)

    def units(dims):
        found = {}
        for row, cell in enumerate(map(tuple, cells[:, dims])):
            found.setdefault(cell, []).append(row)
        return {cell: rows for cell, rows in found.items() if len(rows) >= MIN_ROWS}

    level = {(j,): units((j,)) for j in range(data.shape[1])}
    result = []
    while level := {dims: found for dims, found in level.items() if found}:
        if pruned:
            level = prune(level)
        result.append(sorted(level))
        joined = [a + b[-1:] for a in level for b in level if a[:-1] == b[:-1] and a[-1] < b[-1]]
        level = {dims: units(dims) for dims in joined if all(dims[:i] + dims[i + 1:] in level for i in range(len(dims)))}
    return result


if __name__ == "__main__":
    for pruned in (False, True):
        found = search(pruned)
        print("pruned" if pruned else "all", [len(level) for level in found], found if pruned else "")
