"""Generate the reference fixture of empirical mode decomposition (PyEMD).

    python -I scripts/reference-fixtures/emd.py

Writes tests/AiDotNet.Tests/IntegrationTests/DecompositionMethods/ReferenceData/emd.json: series of standard deviation 1,
their oscillations by EMD, EEMD and CEEMDAN, and the noise the last two were given. The script refuses to run against
other versions.
"""

import importlib.metadata
import json
import os
import sys

import numpy as np
from PyEMD import CEEMDAN, EMD

PINNED = {"numpy": "2.5.5", "scipy": "1.18.1", "EMD-signal": "1.10.16"}
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "tests", "AiDotNet.Tests", "IntegrationTests", "DecompositionMethods", "ReferenceData", "emd.json")
KINDS = ("cubic", "akima", "pchip", "cubic_hermite", "linear", "quadratic")


def standard(x, max_imf=-1, **settings):
    method = EMD(**settings)
    method.emd(x, max_imf=max_imf)
    modes, rest = method.get_imfs_and_residue()
    return {"modes": modes.tolist(), "trend": rest.tolist()}


def ensemble(x, noise, all_copies=False, **settings):
    # EEMD normally mixes the remainder of shorter trials into an IMF row.
    # Average the actual IMFs returned by each PyEMD run, then recover the trend. PyEMD averages over the trials that have
    # the IMF; with all_copies, one without it counts as zero.
    width = 0.05 * np.ptp(x)
    trials = [standard(x + width * row, **settings)["modes"] for row in noise]
    modes = []
    for i in range(max(map(len, trials))):
        having = [trial[i] for trial in trials if i < len(trial)]
        modes.append(np.sum(having, axis=0) / len(trials) if all_copies else np.mean(having, axis=0))
    return {"modes": [mode.tolist() for mode in modes], "trend": (x - sum(modes)).tolist()}


def complete(x, noise, **settings):
    method = CEEMDAN(trials=len(noise), parallel=False, **settings)
    method.generate_noise = lambda scale, size: scale * noise
    rows = method.ceemdan(x)
    return {"modes": rows[:-1].tolist(), "trend": rows[-1].tolist()}


def main():
    found = {name: importlib.metadata.version(name) for name in PINNED}
    if found != PINNED:
        sys.exit(f"needs {PINNED}, found {found}")
    r = np.random.default_rng(20261226)
    t = np.arange(120)
    raw = {
        "waves": np.sin(2 * np.pi * t / 7) + 2 * np.sin(2 * np.pi * t / 31) + 0.02 * t,
        "noisy": np.cumsum(r.normal(size=120)) * 0.3 + np.sin(2 * np.pi * t / 12),
        "steps": np.round(2 * np.sin(2 * np.pi * t / 17) + 1.5 * np.cos(2 * np.pi * t / 5)),
        "short": np.array([1.0, 3.0, 2.0, 5.0, 4.0, 6.0, 1.0]),
    }
    cases = []
    for name, x in raw.items():
        x = x / np.std(x)
        noise = r.normal(size=(4, len(x)))
        entry = {"name": name, "series": x.tolist(), "noise": noise.tolist()}
        entry["standard"] = {kind: standard(x, spline_kind=kind) for kind in KINDS}
        entry["one"] = standard(x, max_imf=1)
        entry["strict"] = standard(x, energy_ratio_thr=0.0, std_thr=0.0, svar_thr=0.0001, range_thr=0.5, total_power_thr=0.0)
        entry["few"] = standard(x, MAX_ITERATION=3)
        entry["ensemble"] = ensemble(x, noise)
        entry["ensemble_all"] = ensemble(x, noise, all_copies=True)
        entry["complete"] = complete(x, noise)
        cases.append(entry)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"libraries": found, "cases": cases}, f, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    main()
