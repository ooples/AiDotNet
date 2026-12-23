"""Generate the reference fixture of the wavelet decomposition (PyWavelets).

    python -I scripts/reference-fixtures/wavelets.py

Writes tests/AiDotNet.Tests/IntegrationTests/DecompositionMethods/ReferenceData/wavelets.json. PyWavelets has the MODWT
only as the normalized stationary transform, which runs the filters the other way: on the reversed series it is the same
up to a circular shift. The MODWT is therefore computed from its definition (Percival and Walden, 2000), and the script
checks that relation where PyWavelets can compute it. The script refuses to run against other versions.
"""

import importlib.metadata
import json
import os
import sys

import numpy as np
import pywt

PINNED = {"numpy": "2.5.5", "PyWavelets": "1.10.0"}
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "tests", "AiDotNet.Tests", "IntegrationTests", "DecompositionMethods", "ReferenceData", "wavelets.json")
LEVELS = 3
WAVELETS = ("haar", "db4", "sym6", "bior3.5")


def modwt(x, name):
    w = pywt.Wavelet(name)
    low, high, n = np.array(w.dec_lo)[::-1] / 2 ** 0.5, np.array(w.dec_hi)[::-1] / 2 ** 0.5, len(x)
    details, v = [], x
    for level in range(LEVELS):
        at = (np.arange(n)[:, None] - 2 ** level * np.arange(len(low))) % n
        details.append(v[at] @ high)
        v = v[at] @ low
    if n % 2 ** LEVELS == 0:
        reference = pywt.swt(x[::-1], name, level=LEVELS, norm=True)
        for level in range(LEVELS):
            ours = details[level][::-1]
            assert any(np.allclose(np.roll(ours, s), reference[LEVELS - 1 - level][1]) for s in range(n)), (name, level)
    return v, details


def parts(x, name, transform):
    trend, *details = pywt.mra(x, name, level=LEVELS, transform=transform, **({"mode": "symmetric"} if transform == "dwt" else {}))
    return {"trend": trend.tolist(), "seasonal": details[0].tolist(), "residual": (details[1] + details[2]).tolist()}


def main():
    import warnings
    warnings.simplefilter("ignore")
    found = {"numpy": np.__version__, "PyWavelets": importlib.metadata.version("PyWavelets")}
    if found != PINNED:
        sys.exit(f"needs {PINNED}, found {found}")
    r = np.random.default_rng(20261225)
    cases = []
    for n in (64, 77):
        t = np.arange(n)
        x = 20 + 0.3 * t + 4 * np.sin(2 * np.pi * t / 12) + r.normal(0, 1, n)
        for name in WAVELETS:
            entry = {"wavelet": name, "series": x.tolist()}
            low, *details = pywt.wavedec(x, name, mode="symmetric", level=LEVELS)
            entry["DWT"] = {"approximation": low.tolist(), "details": [d.tolist() for d in details[::-1]], **parts(x, name, "dwt")}
            low, details = modwt(x, name)
            entry["MODWT"] = {"approximation": low.tolist(), "details": [d.tolist() for d in details]}
            if n % 2 ** LEVELS == 0:
                entry["MODWT"].update(parts(x, name, "swt"))
                levels = pywt.swt(x, name, level=LEVELS)
                entry["SWT"] = {"approximation": levels[0][0].tolist(), "details": [d.tolist() for _, d in levels[::-1]], **parts(x, name, "swt")}
            cases.append(entry)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"libraries": found, "cases": cases}, f, indent=1)
        f.write("\n")


if __name__ == "__main__":
    main()
