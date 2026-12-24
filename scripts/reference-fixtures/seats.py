"""Generate the reference fixture of SEATS with the U.S. Census Bureau's X-13ARIMA-SEATS.

    X13AS=<path of x13as_ascii> python -I scripts/reference-fixtures/seats.py

Writes tests/AiDotNet.Tests/IntegrationTests/DecompositionMethods/ReferenceData/seats.json. See x11.py for the program. Most
cases give the program the coefficients of the model, so that only the split is compared; the others let it estimate them. The
signs of the moving-average coefficients are turned around, because the program writes 1 - theta B and AiDotNet 1 + theta B.
"""

import json
import os
import re
import subprocess
import sys
import tempfile

import numpy as np

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from x11 import AIRLINE, EXE, PINNED, ROOT, noisy  # noqa: E402

OUT = os.path.join(ROOT, "tests", "AiDotNet.Tests", "IntegrationTests", "DecompositionMethods", "ReferenceData", "seats.json")
AHEAD = 12


def run(y, period, log, orders, fixed, seats):
    p, d, q, sp, sd, sq = orders
    model = f"({p} {d} {q})" + (f"({sp} {sd} {sq})" if sp + sd + sq else "")
    given = "".join(f" {name}=({' '.join(repr(float(v)) + 'f' for v in values)})" for name, values in (fixed or {}).items() if values)
    with tempfile.TemporaryDirectory() as folder:
        with open(os.path.join(folder, "y.dat"), "w") as f:
            f.write("\n".join(repr(float(v)) for v in y) + "\n")
        with open(os.path.join(folder, "a.spc"), "w") as f:
            f.write(f'series{{ title="t" start=1949.01 period={period} decimals=5\n file="y.dat" format=free }}\n'
                    f"transform{{ function={log} }}\narima{{ model={model}\n{given} }}\nforecast{{ maxlead={AHEAD} }}\n"
                    f"estimate{{ tol=1e-10 maxiter=5000 save=mdl }}\n"
                    f"seats{{ qmax=99999 appendfcst=yes {seats}\n save=(s10 s12 s13 s14) }}\n")
        subprocess.run([EXE, "a", "-s"], cwd=folder, capture_output=True, timeout=120)
        with open(os.path.join(folder, "a.err")) as f:
            errors = f.read()
        if "decomposition invalid" in errors.lower():
            return None
        tables = {}
        for key, table in (("seasonal", "s10"), ("trend", "s12"), ("irregular", "s13"), ("transitory", "s14")):
            path = os.path.join(folder, "a." + table)
            if os.path.exists(path):
                with open(path) as f:
                    tables[key] = [float(line.split("\t")[1]) for line in f.read().splitlines()[2:]]
        if "trend" not in tables:
            sys.exit(errors)
        with open(os.path.join(folder, "a.mdl")) as f:
            blocks = dict(re.findall(r"(ar|ma)\s*=\s*\(([^)]*)\)", f.read()))
        found = {k: [float(v.rstrip("f")) for v in b.split()] for k, b in blocks.items()}
        with open(os.path.join(folder, "a.udg")) as f:
            facts = dict(line.split(":", 1) for line in f.read().splitlines() if ":" in line)
        version = f"{facts['version'].strip()} build {facts['build'].strip()}"
        if version != PINNED["x13as"]:
            sys.exit(f"needs X-13ARIMA-SEATS {PINNED['x13as']}, found {version}")
        return tables, found, facts


def case(name, y, period, log, orders, ar=(), sar=(), ma=(), sma=(), seats="", limit=0.5, tolerance=2.0, fixed=True):
    result = run(y, period, "log" if log else "none", orders, {"ar": [*ar, *sar], "ma": [*ma, *sma]} if fixed else None, seats)
    p, d, q, sp, sd, sq = orders
    row = {"name": name, "series": [float(v) for v in y], "period": period, "log": log, "orders": list(orders), "limit": limit,
           "tolerance": tolerance, "fixed": fixed, "split": result is not None}
    if result is not None and not fixed:
        ar, ma = result[1].get("ar", []), result[1].get("ma", [])
        ar, sar, ma, sma = ar[:p], ar[p:], ma[:q], ma[q:]
    row.update(ar=list(ar), sar=list(sar), ma=[-v for v in ma], sma=[-v for v in sma])
    if result is not None:
        row.update(result[0])
    print(name, orders, "log" if log else "", "refused" if result is None else sorted(result[0]))
    return row


def main():
    if np.__version__ != PINNED["numpy"] or not os.path.exists(EXE):
        sys.exit(f"needs {PINNED}, and the path of x13as_ascii in X13AS")
    air = np.array(AIRLINE, float)
    quarters = air.reshape(48, 3).sum(1)
    years = quarters.reshape(12, 4).sum(1)
    r = np.random.default_rng(20261224)
    walk = np.round(100 + np.cumsum(0.2 + r.normal(0, 1, 80)), 6)
    airline = (0, 1, 1, 0, 1, 1)
    cases = []
    for log in (False, True):
        for y, period, name in ((air, 12, "airline"), (air[:100], 12, "eight years and four months"), (quarters, 4, "quarterly airline"),
                                (np.round(np.abs(noisy(r, 160, 12, 30, 20)), 6), 12, "noisy")):
            cases.append(case(name, y, period, log, airline, ma=[0.4], sma=[0.56]))
        for orders, model in (((1, 1, 1, 0, 1, 1), dict(ar=[0.3], ma=[0.4], sma=[0.56])),
                              ((1, 1, 1, 0, 1, 1), dict(ar=[0.6], ma=[0.4], sma=[0.56])),
                              ((1, 1, 1, 0, 1, 1), dict(ar=[-0.2], ma=[0.4], sma=[0.56])),
                              ((1, 1, 1, 0, 1, 1), dict(ar=[-0.7], ma=[0.4], sma=[0.56])),
                              ((1, 1, 1, 0, 1, 1), dict(ar=[0.49], ma=[0.4], sma=[0.56])),
                              ((2, 1, 1, 0, 1, 1), dict(ar=[0.99, -0.49], ma=[0.4], sma=[0.56])),
                              ((2, 1, 1, 0, 1, 1), dict(ar=[0.6, -0.36], ma=[0.4], sma=[0.56])),
                              ((3, 1, 1, 0, 1, 1), dict(ar=[0.1, 0.05, -0.2], ma=[0.4], sma=[0.56])),
                              ((0, 1, 1, 1, 0, 0), dict(sar=[0.5], ma=[0.4])),
                              ((0, 1, 1, 1, 1, 1), dict(sar=[-0.3], ma=[0.4], sma=[0.56])),
                              ((0, 1, 1, 1, 1, 1), dict(sar=[0.4], ma=[0.4], sma=[0.7])),
                              ((0, 2, 1, 0, 1, 1), dict(ma=[0.9], sma=[0.6])),
                              ((0, 0, 1, 0, 1, 1), dict(ma=[0.4], sma=[0.56])),
                              ((0, 1, 2, 0, 1, 1), dict(ma=[0.4, 0.1], sma=[0.56])),
                              ((0, 1, 2, 0, 1, 1), dict(ma=[0.4, -0.2], sma=[0.56])),
                              ((1, 1, 3, 0, 1, 1), dict(ar=[0.2], ma=[0.3, 0.1, 0.1], sma=[0.56])),
                              ((0, 1, 1, 0, 1, 1), dict(ma=[0.4], sma=[0.95])),
                              ((0, 1, 1, 0, 1, 1), dict(ma=[0.4], sma=[0.98])),
                              ((0, 1, 1, 0, 1, 1), dict(ma=[0.98], sma=[0.56])),
                              ((1, 1, 1, 0, 1, 1), dict(ar=[0.98], ma=[0.9], sma=[0.56])),
                              ((0, 1, 1, 1, 0, 1), dict(sar=[0.98], ma=[0.4], sma=[0.3])),
                              ((0, 1, 1, 0, 1, 1), dict(ma=[0.4], sma=[-0.3]))):
            cases.append(case("airline", air, 12, log, orders, **model))
        cases.append(case("without a season", walk, 12, log, (0, 1, 1, 0, 0, 0), ma=[0.4]))
        cases.append(case("yearly", years, 1, log, (0, 1, 1, 0, 0, 0), ma=[0.3]))
        cases.append(case("root limit", air, 12, log, (1, 1, 1, 0, 1, 1), ar=[0.3], ma=[0.4], sma=[0.56], seats="rmod=0.2", limit=0.2))
        cases.append(case("frequency tolerance", air, 12, log, (2, 1, 1, 0, 1, 1), ar=[0.5540983358820406, -0.36], ma=[0.4], sma=[0.56],
                          seats="epsphi=3", tolerance=3.0))
        for y, period, name in ((air, 12, "airline"), (quarters, 4, "quarterly airline")):
            cases.append(case(name, y, period, log, airline, fixed=False))
    choices = []
    straight = noisy(r, 120, 12, 60, 10)
    for name, y, orders in (("airline", air, airline), ("airline", air, (1, 1, 0, 0, 1, 1)), ("straight", straight, airline)):
        tables, _, facts = run(y, 12, "auto", orders, None, "")
        choices.append({"name": name, "series": [float(v) for v in y], "orders": list(orders), "trend": tables["trend"][:len(y)],
                        "plain": float(facts["aictest.trans.aicc.nolog"]), "log": float(facts["aictest.trans.aicc.log"])})
        print(name, orders, choices[-1]["plain"], choices[-1]["log"])
    with open(OUT, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"libraries": PINNED, "cases": cases, "choices": choices}, f, separators=(",", ":"))
        f.write("\n")


if __name__ == "__main__":
    main()
