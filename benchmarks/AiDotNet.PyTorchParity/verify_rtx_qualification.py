"""Check the A-6 acceptance evidence in a completed manual run."""

import json
import math
import sys
from pathlib import Path

import run_matrix


def verify(directory, target_mhz):
    info = json.loads((directory / "protocol.json").read_text(encoding="utf-8"))
    if (set(info["models"]) != set(run_matrix.MODELS) or set(info["devices"]) != {"cpu", "cuda"}
            or info["launches"] != 9 or info.get("smoke")):
        raise ValueError("Expected the full nine-launch CPU and CUDA protocol.")
    lock = info["clockLocks"][-1]["sm"]
    if lock["exitCode"] != 0 or lock["mhz"] != target_mhz or info["clockResets"][-1]["sm"]["exitCode"] != 0:
        raise ValueError("The requested graphics clock must be acquired and reset.")

    # collect validates the scheduled report/receipt pairs, configurations, measured
    # batch sizes and timings, recording a problem for each absent or invalid launch.
    rows, problems = run_matrix.collect(directory)
    parameters = {}
    observed = set()
    for row in rows:
        if row["operation"] != "train":
            continue
        key = row["device"], row["model"]
        observed.add((*key, row["launch"], row["configuration"]))
        label = f"{row['configuration']} launch {row['launch']} {key}"
        parameters.setdefault(key, set()).add(row["parameters"])
        first, last = row["first_loss"], row["last_loss"]
        if not (math.isfinite(first) and math.isfinite(last) and last < first):
            problems.append(f"{label}: loss did not fall from {first} to {last}")
        if row["device"] == "cuda":
            flags = set(row["flags"].split(";"))
            sm = row["sm_mhz"]
            if (not sm or not math.isfinite(sm) or abs(sm / target_mhz - 1) > run_matrix.CLOCK_TOLERANCE
                    or flags.intersection({"clock-varied", "clock-unlocked"})):
                problems.append(f"{label}: missing or unstable graphics clock at {target_mhz} MHz")
    for key, counts in parameters.items():
        if len(counts) != 1 or not all(isinstance(n, int) and n > 0 for n in counts):
            problems.append(f"{key}: parameter counts {counts} do not establish parity")
    for device in info["devices"]:
        for model in info["models"]:
            sides = run_matrix.sides_for(info, device, model)
            if len(sides) < 2:
                problems.append(f"{device} {model}: missing PyTorch comparator")
            for launch in range(1, 10):
                for side in sides:
                    if (device, model, launch, side) not in observed:
                        problems.append(f"Missing measurement for {device} {model} {launch} {side}")
    if problems:
        raise ValueError("\n".join(problems))


if __name__ == "__main__":
    root = Path(sys.argv[1])
    (protocol,) = root.glob("*/protocol.json")
    verify(protocol.parent, int(sys.argv[2]))
