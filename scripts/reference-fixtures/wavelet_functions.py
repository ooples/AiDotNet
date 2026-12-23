"""Generate the reference fixture of the wavelet functions (PyWavelets, SciPy).

    python -I scripts/reference-fixtures/wavelet_functions.py

Writes tests/AiDotNet.Tests/IntegrationTests/WaveletFunctions/ReferenceData/wavelet_functions.json: the filters, the values
of the wavelets at some points, and one level of the reverse biorthogonal transforms. PyWavelets' wavefun gives a wavelet
only as the steps of a finite refinement. The values here are therefore the exact ones at dyadic points, from the
eigenvector of the two-scale equation, and the script checks that wavefun comes near them. They have
the sign that the filters give; wavefun draws most biorthogonal wavelets with the other sign. The wavelets without a
continuous function (rbio2.2, rbio3.1, rbio3.3) have the values that wavefun draws at level 8. The Meyer wavelet comes from
the integral of its spectrum. The script refuses to run against other versions.
"""

import importlib.metadata
import json
import os
import sys

import numpy as np
import pywt
from scipy import integrate

PINNED = {"numpy": "2.5.5", "scipy": "1.18.1", "PyWavelets": "1.10.0"}
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "tests", "AiDotNet.Tests", "IntegrationTests", "WaveletFunctions", "ReferenceData", "wavelet_functions.json")
DRAWN = ("rbio2.2", "rbio3.1", "rbio3.3")
NAMES = [f"db{n}" for n in range(1, 11)] + ["sym2", "sym4", "sym6", "sym8"] + [f"coif{n}" for n in range(1, 6)] \
    + [k + p for k in ("bior", "rbio") for p in ("1.1", "1.3", "1.5", "2.2", "2.4", "2.6", "2.8", "3.1", "3.3", "3.5", "3.7", "3.9", "4.4", "5.5", "6.8")]


def drawn(w):
    """The steps of eight refinements: psi on [k / 256, (k + 1) / 256)."""
    steps = np.array(w.rec_hi) * 2 ** 0.5
    for _ in range(7):
        up = np.zeros(2 * len(steps))
        up[::2] = steps
        steps = np.convolve(up, np.array(w.rec_lo) * 2 ** 0.5)
    found, ours = np.trim_zeros(w.wavefun(level=8)[-2]), np.trim_zeros(steps)
    assert len(found) == len(ours) and min(abs(found - ours).max(), abs(found + ours).max()) < 1e-9, w.name
    return steps


def exact(w, level=6):
    """psi at the multiples of 2^-(level + 1)."""
    low, high = np.array(w.rec_lo) * 2 ** 0.5, np.array(w.rec_hi) * 2 ** 0.5
    nonzero = np.flatnonzero(low)
    first, low = nonzero[0], low[nonzero[0]: nonzero[-1] + 1]
    n = max(1, len(low) - 1)
    m = np.array([[low[2 * i - j] if 0 <= 2 * i - j < len(low) else 0.0 for j in range(n)] for i in range(n)])
    values, vectors = np.linalg.eig(m)
    v = vectors[:, np.argmin(abs(values - 1))].real
    phi = np.append(v / v.sum(), np.zeros(len(low) - n))
    for _ in range(level):
        step = (len(phi) - 1) // (len(low) - 1)
        finer = np.zeros(2 * step * (len(low) - 1) + 1)
        for k, h in enumerate(low):
            at = np.arange(len(finer)) - k * step
            ok = (at >= 0) & (at < len(phi))
            finer[ok] += h * phi[at[ok]]
        phi = finer
    step = 2 ** level
    psi = np.zeros(2 * (len(high) + first + len(low)) * step + 1)
    for k, g in enumerate(high):
        at = np.arange(len(psi)) - (k + first) * step
        ok = (at >= 0) & (at < len(phi))
        psi[ok] += g * phi[at[ok]]
    return psi  # psi[i] = psi(i / 2^(level + 1))


def points(w):
    length = len(w.rec_lo) - 1
    at = np.unique(np.linspace(0, length * 64 - 1, 23).astype(int))
    if w.name in DRAWN:
        steps = drawn(w)
        # The middle of the steps: rounding can't move such a point to the next one.
        return [[(4 * i + 0.5) / 256, steps[4 * i]] for i in at]
    level = 5
    psi = exact(w, level)
    if len(np.trim_zeros(w.rec_lo)) > 2:
        found = w.wavefun(level=12)
        x, y = found[-1], found[-2]
        i = np.arange(0, length * 64, 7)
        error = min(np.abs(sign * np.interp(i / 64, x, y) - psi[i]).max() for sign in (1, -1))
        assert error < (0.3 if w.name == "rbio3.5" else 0.07), (w.name, error)
    return [[i / 64, psi[i]] for i in at]


def step(v):
    v = np.clip(v, 0, 1)
    return v ** 4 * (35 - 84 * v + 70 * v ** 2 - 20 * v ** 3)


def meyer():
    def psi(x):
        third = 2 * np.pi / 3
        rising = lambda w: np.sin(np.pi / 2 * step(w / third - 1))
        falling = lambda w: np.cos(np.pi / 2 * step(w / (2 * third) - 1))
        t = abs(x - 0.5)
        return sum(integrate.quad(f, a, b, weight="cos", wvar=t, epsabs=1e-13, limit=400)[0]
                   for f, a, b in ((rising, third, 2 * third), (falling, 2 * third, 4 * third))) / np.pi

    response = lambda w: 2 ** 0.5 * np.cos(np.pi / 2 * step(3 * w / np.pi - 1))
    tap = lambda k: sum(integrate.quad(response, a, b, weight="cos", wvar=k, epsabs=1e-13, limit=400)[0]
                        for a, b in ((0, np.pi / 3), (np.pi / 3, 2 * np.pi / 3))) / np.pi
    return {"values": [[x, psi(x)] for x in (-7.3, -2.0, -0.25, 0.0, 0.5, 1.0, 1.7, 3.0, 9.6)],
            "filter": [tap(k) for k in range(41)], "dmey": list(pywt.Wavelet("dmey").rec_lo)}


def main():
    found = {name: importlib.metadata.version(name) for name in PINNED}
    if found != PINNED:
        sys.exit(f"needs {PINNED}, found {found}")
    r = np.random.default_rng(20261226)
    signals = [r.normal(0, 1, n).tolist() for n in (32, 21, 4)]
    wavelets, transforms = [], []
    for name in NAMES:
        w = pywt.Wavelet(name)
        wavelets.append({"name": name, "low": list(w.rec_lo), "high": list(w.rec_hi), "values": points(w)})
        if name.startswith("rbio"):
            for boundary, mode in (("Periodic", "periodization"), ("Symmetric", "reflect"), ("ZeroPadding", "zero")):
                for i, x in enumerate(signals):
                    a, d = pywt.dwt(x, w, mode)
                    transforms.append({"name": name, "boundary": boundary, "signal": i, "approximation": a.tolist(), "detail": d.tolist()})
    out = {"generator": "scripts/reference-fixtures/wavelet_functions.py", "versions": PINNED, "signals": signals,
           "wavelets": wavelets, "transforms": transforms, "meyer": meyer()}
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        json.dump(out, f, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
