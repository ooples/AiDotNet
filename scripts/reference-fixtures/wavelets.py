"""Generate the reference values of the wavelets.

    python -I scripts/reference-fixtures/wavelets.py

Writes tests/AiDotNet.Tests/IntegrationTests/WaveletFunctions/ReferenceData/wavelets.json: the Mexican hat of PyWavelets at the
points x. The script refuses to run against another version.
"""

import importlib.metadata
import json
import os
import sys

import pywt

PINNED = "1.10.0"
OUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tests", "AiDotNet.Tests", "IntegrationTests",
                   "WaveletFunctions", "ReferenceData", "wavelets.json")


def main():
    found = importlib.metadata.version("pywavelets")
    if found != PINNED:
        sys.exit(f"needs PyWavelets {PINNED}, found {found}")
    values, x = pywt.ContinuousWavelet("mexh").wavefun(length=65)
    os.makedirs(os.path.dirname(OUT), exist_ok=True)
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"PyWavelets": PINNED, "x": x.tolist(), "mexicanHat": values.tolist()}, f, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    main()
