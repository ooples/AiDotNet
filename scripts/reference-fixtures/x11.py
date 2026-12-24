"""Generate the reference fixture of X-11 with the U.S. Census Bureau's X-13ARIMA-SEATS.

    X13AS=<path of x13as_ascii> python -I scripts/reference-fixtures/x11.py

Writes tests/AiDotNet.Tests/IntegrationTests/DecompositionMethods/ReferenceData/x11.json. The program is a free download from
https://www2.census.gov/software/x-13arima-seats/. The script only runs it, and refuses to run with another version. The
airline passengers are the public monthly series of 1949 to 1960 (Box and Jenkins).
"""

import json
import os
import subprocess
import sys
import tempfile

import numpy as np

PINNED = {"numpy": "2.5.5", "x13as": "1.1 build 62"}
EXE = os.environ.get("X13AS", "")
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(ROOT, "tests", "AiDotNet.Tests", "IntegrationTests", "DecompositionMethods", "ReferenceData", "x11.json")

AIRLINE = [int(v) for v in """
112 118 132 129 121 135 148 148 136 119 104 118 115 126 141 135 125 149 170 170 158 133 114 140
145 150 178 163 172 178 199 199 184 162 146 166 171 180 193 181 183 218 230 242 209 191 172 194
196 196 236 235 229 243 264 272 237 211 180 201 204 188 235 227 234 264 302 293 259 229 203 229
242 233 267 269 270 315 364 347 312 274 237 278 284 277 317 313 318 374 413 405 355 306 271 306
315 301 356 348 355 422 465 467 404 347 305 336 340 318 362 348 363 435 491 505 404 359 310 337
360 342 406 396 420 472 548 559 463 407 362 405 417 391 419 461 472 535 622 606 508 461 390 432""".split()]
MODES = {"MultiplicativeAdjustment": "mult", "AdditiveAdjustment": "add", "LogAdditiveAdjustment": "logadd"}


def run(y, period, first, transform, x11):
    with tempfile.TemporaryDirectory() as folder:
        with open(os.path.join(folder, "y.dat"), "w") as f:
            f.write("\n".join(repr(float(v)) for v in y) + "\n")
        with open(os.path.join(folder, "a.spc"), "w") as f:
            f.write(f'series{{ title="t" start=1949.{first:02d} period={period} decimals=5\n file="y.dat" format=free }}\n'
                    f"transform{{ function={transform} }}\nx11{{ {x11}\n save=(d10 d11 d12 d13) }}\n")
        subprocess.run([EXE, "a", "-s"], cwd=folder, capture_output=True, timeout=120, check=True)
        tables = {}
        for table in ("d10", "d11", "d12", "d13"):
            path = os.path.join(folder, "a." + table)
            if not os.path.exists(path):
                with open(os.path.join(folder, "a.err")) as f:
                    sys.exit(f"no table {table}: {f.read()}")
            with open(path) as f:
                tables[table] = [float(line.split("\t")[1]) for line in f.read().splitlines()[2:]]
        with open(os.path.join(folder, "a.udg")) as f:
            facts = dict(line.split(":", 1) for line in f.read().splitlines() if ":" in line)
        return tables, {k: v.strip() for k, v in facts.items()}


def case(name, y, period=12, first=1, algorithm="MultiplicativeAdjustment", window=None, season="Auto", sigma=None):
    options = f"mode={MODES[algorithm]}"
    if window:
        options += f" trendma={window}"
    if season != "Auto":
        options += f" seasonalma={season.lower()}"
    if sigma:
        options += f" sigmalim=({sigma[0]} {sigma[1]})"
    tables, facts = run(y, period, first, "none", options)
    version = f"{facts['version']} build {facts['build']}"
    if version != PINNED["x13as"]:
        sys.exit(f"needs X-13ARIMA-SEATS {PINNED['x13as']}, found {version}")
    return {"name": name, "series": [float(v) for v in y], "period": period, "first": first, "algorithm": algorithm,
            "window": window, "filter": season, "sigma": sigma or [1.5, 2.5],
            "seasonal": tables["d10"], "adjusted": tables["d11"], "trend": tables["d12"], "irregular": tables["d13"]}


def noisy(r, n, period, swing, noise, step=0.0):
    pattern = swing * r.standard_normal(period)[np.arange(n) % period]
    moving = np.cumsum(r.normal(0, step, (n // period + 1, period)), axis=0).ravel()[:n]
    outliers = 1 + 3 * (r.random(n) < 0.03)
    return np.round(400 + 0.5 * np.arange(n) + pattern + moving + r.normal(0, noise, n) * outliers, 6)


def main():
    if np.__version__ != PINNED["numpy"] or not os.path.exists(EXE):
        sys.exit(f"needs {PINNED}, and the path of x13as_ascii in X13AS")
    air = np.array(AIRLINE, float)
    quarters = air.reshape(48, 3).sum(1)
    r = np.random.default_rng(20261223)
    cases = []
    for algorithm in MODES:
        cases += [case("airline", air, algorithm=algorithm),
                  case("quarterly airline", quarters, 4, algorithm=algorithm),
                  case("three years", air[:36], algorithm=algorithm),
                  case("incomplete year, starts in October", air[:79], first=10, algorithm=algorithm),
                  case("short quarterly", quarters[:22], 4, first=3, algorithm=algorithm),
                  case("noisy", noisy(r, 160, 12, 30, 20), algorithm=algorithm),
                  case("moving season", noisy(r, 201, 12, 40, 4, 5), first=5, algorithm=algorithm),
                  case("noisy quarterly", noisy(r, 90, 4, 30, 20), 4, algorithm=algorithm),
                  case("long", noisy(r, 263, 12, 20, 25), season="S3x15", algorithm=algorithm)]
    for season in ("S3x1", "S3x3", "S3x5", "S3x9", "S3x15", "Stable"):
        cases.append(case("airline", air, season=season))
    for window in (3, 5, 7, 9, 13, 23, 31):
        cases.append(case("airline", air, window=window))
        cases.append(case("quarterly airline", quarters, 4, window=window))
    cases.append(case("airline", air, sigma=[1.2, 2.0]))
    choices = []
    straight = noisy(r, 120, 12, 60, 10)
    growing = np.round(np.exp(4 + 0.012 * np.arange(132) + 0.15 * r.standard_normal(12)[np.arange(132) % 12] + r.normal(0, 0.03, 132)), 6)
    for name, y, period in (("airline", air, 12), ("quarterly airline", quarters, 4), ("straight", straight, 12), ("growing", growing, 12)):
        _, facts = run(y, period, 1, "auto", "")
        choices.append({"name": name, "series": [float(v) for v in y], "period": period,
                        "plain": float(facts["aictest.trans.aicc.nolog"]), "log": float(facts["aictest.trans.aicc.log"]),
                        "multiplicative": facts["finmode"].startswith("mult")})
    print(len(cases), [(c["name"], c["plain"], c["log"], c["multiplicative"]) for c in choices])
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"libraries": PINNED, "cases": cases, "choices": choices}, f, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    main()
