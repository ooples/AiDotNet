"""Compare one CPU epoch of in-process AiDotNet DDP with two PyTorch/Gloo processes on real Iris."""
import argparse
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn


WIDTHS = (4, 16, 16, 3)
CSV_SHA256 = "f13ffa8fdd56fd8e6c8d16d4081a3fbd3114bcd0aae4256c43205169cd9d1449"


def write_fixture(csv_path, out):
    with csv_path.open(encoding="ascii") as file:
        canonical = file.read()
    if hashlib.sha256(canonical.encode("ascii")).hexdigest() != CSV_SHA256:
        raise ValueError("Expected the corrected 150-row scikit-learn iris.csv (LF or CRLF).")
    rows = list(csv.reader(io.StringIO(canonical)))[1:]
    features = np.array([row[:4] for row in rows], dtype=np.float32)
    labels = np.array([int(row[4]) for row in rows])
    train, test = [], []
    rng = np.random.default_rng(1369)
    for label in range(3):
        indices = rng.permutation(np.flatnonzero(labels == label))
        train.extend(indices[:40].tolist())
        test.extend(indices[40:].tolist())
    features = (features - features[train].mean(axis=0)) / features[train].std(axis=0)
    weights = []
    for inputs, outputs in zip(WIDTHS, WIDTHS[1:]):
        weights.extend(rng.uniform(-1 / inputs**0.5, 1 / inputs**0.5, inputs * outputs))
        weights.extend([0.0] * outputs)
    fixture = dict(Features=features.tolist(), Labels=labels.tolist(), Train=train, Test=test,
                   Weights=np.asarray(weights, dtype=np.float32).tolist())
    (out / "fixture.json").write_text(json.dumps(fixture))
    return fixture


def build_model(weights):
    layers, offset = [], 0
    for index, (inputs, outputs) in enumerate(zip(WIDTHS, WIDTHS[1:])):
        layer = nn.Linear(inputs, outputs, dtype=torch.float32)
        end = offset + inputs * outputs
        with torch.no_grad():
            layer.weight.copy_(weights[offset:end].reshape(inputs, outputs).T)
            layer.bias.copy_(weights[end:end + outputs])
        offset = end + outputs
        layers.append(layer)
        if index < 2:
            layers.append(nn.ReLU())
    return nn.Sequential(*layers)


def torch_rank(rank, directory):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    dist.init_process_group("gloo", init_method=(directory / "rendezvous").as_uri(), rank=rank, world_size=2)
    try:
        fixture = json.loads((directory / "fixture.json").read_text())
        # Replay the exact per-rank rows observed by the AiDotNet streaming loader.
        rows = json.loads((directory / "schedule.json").read_text())[rank]
        features, labels = torch.tensor(fixture["Features"]), torch.tensor(fixture["Labels"])
        model = build_model(torch.tensor(fixture["Weights"]))
        opt = torch.optim.SGD(model.parameters(), lr=0.05, momentum=0.0)
        dist.barrier()
        start = time.perf_counter_ns()
        ddp = nn.parallel.DistributedDataParallel(model)
        for batch in np.asarray(rows).reshape(10, 6):
            opt.zero_grad(set_to_none=True)
            nn.functional.cross_entropy(ddp(features[batch]), labels[batch]).backward()
            opt.step()
        end = time.perf_counter_ns()
        with torch.no_grad():
            logits = model(features[fixture["Test"]]).flatten().tolist()
            weights = torch.cat([part.flatten() for layer in model if isinstance(layer, nn.Linear)
                                 for part in (layer.weight.T, layer.bias)]).tolist()
        (directory / f"torch-{rank}.json").write_text(json.dumps(dict(Weights=weights, Logits=logits,
            TrainStartTicks=start, TrainEndTicks=end, TicksPerSecond=1_000_000_000)))
    finally:
        dist.destroy_process_group()


def timed(command, environment):
    start = time.perf_counter()
    subprocess.run(command, env=environment, check=True)
    return time.perf_counter() - start


def compare(csv_path, dll, out):
    out.mkdir(parents=True, exist_ok=False)
    fixture = write_fixture(csv_path, out)
    env = dict(os.environ, AIDOTNET_DISABLE_GPU="1", AIDOTNET_CPU_THREADS="1", OMP_NUM_THREADS="1",
               MKL_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    aid_seconds = timed(["dotnet", dll, "--ddp-iris-cpu", out / "fixture.json", out / "aidotnet.json"], env)
    aid = json.loads((out / "aidotnet.json").read_text())
    schedule = [rank["Rows"] for rank in aid]
    if [len(s) for s in schedule] != [60, 60] or sorted(schedule[0] + schedule[1]) != sorted(fixture["Train"]):
        raise ValueError("The two streaming ranks did not consume exactly one complete disjoint training epoch.")
    (out / "schedule.json").write_text(json.dumps(schedule))
    torch_seconds = timed([sys.executable, Path(__file__).resolve(), "--torch-launch", out], env)
    reference = [json.loads((out / f"torch-{i}.json").read_text()) for i in range(2)]
    for field in ("Weights", "Logits"):
        for ranks in (aid, reference):
            rank0, rank1 = (np.asarray(r[field], dtype="<f4").tobytes() for r in ranks)
            if rank0 != rank1:
                raise ValueError(f"The two replicas diverged on {field}.")
        torch.testing.assert_close(torch.tensor(aid[0][field]), torch.tensor(reference[0][field]))
    target = torch.tensor(fixture["Labels"])[fixture["Test"]]
    init = build_model(torch.tensor(fixture["Weights"])).eval()
    with torch.no_grad():
        initial_loss = nn.functional.cross_entropy(init(torch.tensor(fixture["Features"])[fixture["Test"]]), target).item()
    quality = {}
    for name, rank in (("aidotnet", aid[0]), ("pytorch", reference[0])):
        logits = torch.tensor(rank["Logits"]).reshape(-1, 3)
        loss = nn.functional.cross_entropy(logits, target).item()
        if not loss < initial_loss:
            raise ValueError(f"{name} held-out loss did not improve.")
        quality[name] = dict(cross_entropy=loss, correct=int((logits.argmax(1) == target).sum()))
    predictions = [np.asarray(ranks[0]["Logits"]).reshape(-1, 3).argmax(axis=1) for ranks in (aid, reference)]
    if not np.array_equal(*predictions):
        raise ValueError("Held-out classifications differ.")
    train_seconds = {}
    for name, ranks in (("aidotnet", aid), ("pytorch", reference)):
        span = max(r["TrainEndTicks"] for r in ranks) - min(r["TrainStartTicks"] for r in ranks)
        train_seconds[name] = span / ranks[0]["TicksPerSecond"]
    result = dict(dataset_sha256=CSV_SHA256, fixture_sha256=hashlib.sha256((out / "fixture.json").read_bytes()).hexdigest(),
                  benchmark_sha256=hashlib.sha256(dll.read_bytes()).hexdigest(),
                  aidotnet_sha256=hashlib.sha256(dll.with_name("AiDotNet.dll").read_bytes()).hexdigest(),
                  schedule_sha256=hashlib.sha256((out / "schedule.json").read_bytes()).hexdigest(),
                  widths=WIDTHS, train=120, held_out=30, ranks=2, local_batch=6, updates=10, cpu_threads_per_rank=1,
                  initial_cross_entropy=initial_loss, quality=quality, torch_version=torch.__version__,
                  max_weight_error=float(np.max(np.abs(np.subtract(aid[0]["Weights"], reference[0]["Weights"])))),
                  training_seconds=train_seconds, cold_process_seconds=dict(aidotnet=aid_seconds, pytorch=torch_seconds))
    (out / "comparison.json").write_text(json.dumps(result, indent=2))
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--torch-launch":
        mp.spawn(torch_rank, args=(Path(sys.argv[2]),), nprocs=2)
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--iris-csv", type=Path, required=True)
        parser.add_argument("--aidotnet-dll", type=Path, required=True)
        parser.add_argument("--output", type=Path, required=True)
        args = parser.parse_args()
        compare(args.iris_csv, args.aidotnet_dll.resolve(), args.output.resolve())
