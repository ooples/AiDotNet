"""Run the AiDotNet four-layer MLP benchmark with two PyTorch DDP/Gloo processes.

The worker exports little-endian FP32 weights and batches before timing. Pass the
same run's fixture directory and AiDotNet JSON ledger. CPU is an explicit mode.

The ledger's float64 parity arms (both transports, both batch splits) are gated on every
step against a float64 replay of the same data-parallel update. Float32 runs of this model
can't be gated that way: Adam divides gradients near zero by eps=1e-8, so one rounding
difference flips a ReLU and the run follows a second trajectory 1e-5..7e-5 away. PyTorch's
own float32 runs do this on some seeds, and AiDotNet's do on others. The float32 runs of
both frameworks are measured for throughput; their drift from float64 is reported only.
"""
import argparse
from datetime import timedelta
import hashlib
import json
import math
import os
from pathlib import Path
import statistics
import subprocess
import tempfile
import time

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torch import nn
from torch.nn.parallel import DistributedDataParallel

WIDTHS = (1024, 2048, 2048, 2048, 1024)
PARAMETERS = 12_590_080
# Default tolerances of torch.testing.assert_close for float32.
LOSS_RTOL, LOSS_ATOL = 1.3e-6, 1e-5


def loss_close(want, got):
    return math.isfinite(want) and abs(want - got) <= LOSS_ATOL + LOSS_RTOL * abs(want)


def load_model(fixtures, seed, device):
    values = np.fromfile(fixtures / f"weights-{seed}.f32", dtype="<f4")
    if values.size != PARAMETERS:
        raise ValueError(f"Expected {PARAMETERS} weights and biases, found {values.size}")
    layers = []
    offset = 0
    with torch.no_grad():
        for index, (inputs, outputs) in enumerate(zip(WIDTHS, WIDTHS[1:])):
            linear = nn.Linear(inputs, outputs, dtype=torch.float32)
            end = offset + inputs * outputs
            # AiDotNet DenseLayer stores its weight matrix as [input, output].
            linear.weight.copy_(torch.from_numpy(values[offset:end].reshape(inputs, outputs).T))
            linear.bias.copy_(torch.from_numpy(values[end:end + outputs]))
            offset = end + outputs
            layers.append(linear)
            if index < len(WIDTHS) - 2:
                layers.append(nn.ReLU())
    return nn.Sequential(*layers).to(device)


def reference_losses(fixtures, seed, batch, steps):
    """Replay one arm in float64 on the CPU: the update DDP performs with two ranks.

    Each step minimizes the sample-weighted mean of the ranks' MSE losses, which is the
    gradient DDP averages across ranks after the 2 * batch / global_batch rescale.
    """
    model = load_model(fixtures, seed, torch.device("cpu")).to(torch.float64)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001, betas=(0.9, 0.999),
                                 eps=1e-8, weight_decay=0, foreach=False, fused=False)
    data = [load_batches(fixtures, seed, rank, size, steps, torch.device("cpu")) for rank, size in enumerate(batch)]
    losses = []
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        loss = sum(nn.functional.mse_loss(model(x.to(torch.float64)), y.to(torch.float64)) * (size / sum(batch))
                   for size, (x, y) in zip(batch, (ranks[step] for ranks in data)))
        loss.backward()
        optimizer.step()
        value = loss.item()
        if not math.isfinite(value):
            raise ValueError(f"Non-finite float64 reference loss at seed {seed}, step {step}")
        losses.append(value)
    return losses


def load_batches(fixtures, seed, rank, batch, steps, device):
    path = fixtures / f"batches-{seed}-{rank}-{batch}.f32"
    values = np.fromfile(path, dtype="<f4")
    size = batch * (WIDTHS[0] + WIDTHS[-1])
    if values.size != steps * size:
        raise ValueError(f"{path.name} contains {values.size} floats, expected {steps * size}")
    batches = []
    for row in values.reshape(steps, size):
        x, y = np.split(row, [batch * WIDTHS[0]])
        batches.append((torch.from_numpy(x.reshape(batch, WIDTHS[0])).to(device),
                        torch.from_numpy(y.reshape(batch, WIDTHS[-1])).to(device)))
    return batches


def sync_device(device):
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def average_bucket(intervals, bucket):
    # DDP communication hooks replace its default divide-by-world-size and sum.
    buffer = bucket.buffer().div_(dist.get_world_size())
    start = time.perf_counter_ns()
    # Gloo's all_reduce of a CUDA tensor access-violates on Windows (torch 2.14.1+cu126: exit 0xC0000005 in
    # every rank), so a CUDA bucket is reduced through a host copy and copied back. The interval covers the
    # device-to-host copy, the Gloo reduction and the copy back.
    reduced = buffer.to("cpu") if buffer.is_cuda else buffer
    work = dist.all_reduce(reduced, async_op=True)

    def finished(future):
        result = future.value()[0]
        if buffer.is_cuda:
            buffer.copy_(result)
            torch.cuda.current_stream(buffer.device).synchronize()
            result = buffer
        intervals.append((start, time.perf_counter_ns()))
        return result

    return work.get_future().then(finished)


def set_determinism():
    torch.use_deterministic_algorithms(True)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cudnn.benchmark = False


def benchmark_seed(config, rank, case, seed, device):
    batch = case["batch_per_rank"][rank]
    global_batch = sum(case["batch_per_rank"])
    model = load_model(config["fixtures"], seed, device)
    ddp = DistributedDataParallel(model, device_ids=[rank] if device.type == "cuda" else None,
                                  bucket_cap_mb=case["bucket_size_bytes"] / (1024 * 1024))
    optimizer = torch.optim.Adam(ddp.parameters(), lr=0.001, betas=(0.9, 0.999),
                                 eps=1e-8, weight_decay=0, foreach=False, fused=False)
    steps = config["warmup"] + config["timed"]
    batches = load_batches(config["fixtures"], seed, rank, batch, steps, device)
    intervals = []
    ddp.register_comm_hook(intervals, average_bucket)
    timings = []
    losses = []
    for index, (features, target) in enumerate(batches):
        intervals.clear()
        sync_device(device)
        dist.barrier()
        start = time.perf_counter_ns()
        optimizer.zero_grad(set_to_none=True)
        local_loss = nn.functional.mse_loss(ddp(features), target)
        # DDP averages over ranks. Undo that factor and weight this rank by samples.
        (local_loss * (2 * batch / global_batch)).backward()
        optimizer.step()
        sync_device(device)
        stop = time.perf_counter_ns()
        losses.append(local_loss.item())
        if index >= config["warmup"]:
            if not intervals:
                raise RuntimeError("No Gloo gradient bucket completed")
            step = (stop - start) / 1e6
            comm = sum(b - a for a, b in intervals) / 1e6
            # Last bucket launch marks all local gradients ready. Distinguish this
            # tail from cumulative collective duration, which can overlap backward.
            tail = (max(b for _, b in intervals) - max(a for a, _ in intervals)) / 1e6
            loss = losses[-1]
            if not math.isfinite(loss):
                raise ValueError(f"Non-finite loss at seed {seed}, rank {rank}, step {index}")
            timings.append({"start_ns": start, "stop_ns": stop, "step_ms": step,
                            "global_samples_per_sec_at_rank_time": global_batch * 1000 / step,
                            "comm_ms": comm, "comm_share": comm / step, "tail_ms": tail,
                            "loss": loss, "bucket_intervals_ns": sorted(intervals)})
    # Both ranks must have identical parameters at the end of the same updates.
    digest = hashlib.sha256()
    for parameter in model.parameters():
        digest.update(parameter.detach().cpu().contiguous().numpy())
    return {"seed": seed, "rank": rank, "local_batch": batch, "steps": timings, "losses": losses,
            "final_parameter_sha256": digest.hexdigest()}


def rank_worker(rank, config, rendezvous, output_dir):
    set_determinism()
    torch.set_num_threads(1)
    device = torch.device("cuda", rank) if config["device"] == "cuda" else torch.device("cpu")
    if device.type == "cuda":
        torch.cuda.set_device(device)
    dist.init_process_group("gloo", init_method=rendezvous, rank=rank, world_size=2,
                            timeout=timedelta(minutes=3))
    try:
        cases = []
        for case in config["cases"]:
            cases.append([benchmark_seed(config, rank, case, seed, device) for seed in config["seeds"]])
        identity = {"type": device.type}
        if device.type == "cuda":
            props = torch.cuda.get_device_properties(device)
            identity.update(name=props.name, uuid=str(props.uuid))
        (output_dir / f"rank-{rank}.json").write_text(json.dumps({"device": identity, "cases": cases}))
    finally:
        dist.destroy_process_group()


def summarize(values):
    q25, q75, p95 = np.percentile(values, [25, 75, 95])
    return {"median": statistics.median(values), "iqr": float(q75 - q25),
            "p95": float(p95), "mean": statistics.mean(values),
            "sd": statistics.stdev(values) if len(values) > 1 else 0.0}


def loss_check(rank, seed, endpoint, want, got):
    return {"rank": rank, "seed": seed, "endpoint": endpoint, "pytorch_float64": want, "aidotnet": got,
            "absolute_error": abs(want - got), "passed": loss_close(want, got)}


def ledger_losses(run, s, rank, seed, steps):
    """The AiDotNet record of one seed and rank, checked against the protocol."""
    batch = run["batch_per_rank"]
    record = run[f"raw_rank{rank}"][s]
    if (record["Seed"] != seed or record["Rank"] != rank or record["LocalBatchSize"] != batch[rank]
            or record["ParamCount"] != PARAMETERS or record["GlobalBatchSize"] != sum(batch)):
        raise ValueError(f"The AiDotNet seed, rank, batch or parameter count does not match in {run['label']}")
    losses = record.get("Losses")
    if not isinstance(losses, list) or len(losses) != steps:
        raise ValueError(f"The AiDotNet ledger must record {steps} per-step losses for "
                         f"{run['label']}, seed {seed}, rank {rank}")
    return record, losses


def check_parity_run(run, seeds, float64_losses, warmup):
    """Gate one float64 AiDotNet arm: every step, both ranks, against the float64 replay."""
    if run.get("precision") != "float64":
        raise ValueError(f"Parity arm {run['label']} is not float64")
    if len(run["raw_rank0"]) != len(seeds) or len(run["raw_rank1"]) != len(seeds):
        raise ValueError(f"Parity arm {run['label']} does not cover every seed")
    checks = []
    for s, seed in enumerate(seeds):
        want_all = float64_losses[s]
        for rank in range(2):
            record, got_all = ledger_losses(run, s, rank, seed, len(want_all))
            for endpoint, index in (("FirstLoss", warmup), ("LastLoss", -1)):
                checks.append(loss_check(rank, seed, endpoint, want_all[index], record[endpoint]))
            steps = [loss_check(rank, seed, step, want, got) for step, (want, got) in enumerate(zip(want_all, got_all))]
            failed = [check for check in steps if not check["passed"]]
            checks.append({"rank": rank, "seed": seed, "endpoint": "Losses", "steps_compared": len(steps),
                           "max_absolute_error": max(check["absolute_error"] for check in steps),
                           "first_divergent_step": failed[0] if failed else None, "passed": not failed})
    return {"label": run["label"], "backend": run["backend"], "batch_per_rank": run["batch_per_rank"],
            "loss_tolerance": {"rtol": LOSS_RTOL, "atol": LOSS_ATOL}, "paired_loss": checks}


def float32_drift(float64_losses, losses):
    return max(abs(want - got) for want, got in zip(float64_losses, losses, strict=True))


def compare_case(case, a, b, float64_losses):
    batch = case["batch_per_rank"]
    steps, throughput, reference_steps, reference_throughput, drift = [], [], [], [], []
    for s, (r0, r1) in enumerate(zip(a, b, strict=True)):
        if r0["final_parameter_sha256"] != r1["final_parameter_sha256"]:
            raise ValueError(f"DDP ranks diverged for {case['label']}, seed {r0['seed']}")
        ref0, ref1 = case["raw_rank0"][s], case["raw_rank1"][s]
        for x, y, u, v in zip(r0["steps"], r1["steps"], ref0["StepMs"], ref1["StepMs"], strict=True):
            slowest = max(x["step_ms"], y["step_ms"])
            steps.append(slowest)
            throughput.append(sum(batch) * 1000 / slowest)
            if min(u, v) <= 0 or not math.isfinite(u + v):
                raise ValueError("Invalid reference step timing")
            reference_steps.append(max(u, v))
            reference_throughput.append(sum(batch) * 1000 / max(u, v))
        _, aidotnet = ledger_losses(case, s, 0, r0["seed"], len(float64_losses[s]))
        ledger_losses(case, s, 1, r0["seed"], len(float64_losses[s]))
        # Reported, not gated: both float32 runs' global losses against the float64 replay.
        mine = [(x * batch[0] + y * batch[1]) / sum(batch) for x, y in zip(r0["losses"], r1["losses"], strict=True)]
        drift.append({"seed": r0["seed"], "aidotnet_float32": float32_drift(float64_losses[s], aidotnet),
                      "pytorch_float32": float32_drift(float64_losses[s], mine)})
    comm = [t["comm_ms"] for r in a for t in r["steps"]]
    tail = [t["tail_ms"] for r in a for t in r["steps"]]
    share = [t["comm_share"] for r in a for t in r["steps"]]
    return {"label": case["label"], "batch_per_rank": batch, "bucket_size_bytes": case["bucket_size_bytes"],
            "raw_rank0": a, "raw_rank1": b, "step_ms": summarize(steps),
            "aidotnet_step_ms": summarize(reference_steps),
            "aidotnet_throughput_samples_per_sec": summarize(reference_throughput),
            "throughput_samples_per_sec": summarize(throughput), "rank0_comm_ms": summarize(comm),
            "rank0_post_last_bucket_ms": summarize(tail), "rank0_comm_share": summarize(share),
            "float32_max_loss_drift_from_float64": drift}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--fixtures", required=True, type=Path)
    parser.add_argument("--aidotnet-ledger", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--device", choices=("cpu", "cuda"), default="cuda")
    args = parser.parse_args()
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    os.environ.setdefault("CUDA_DEVICE_ORDER", "PCI_BUS_ID")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    report = {"status": "blocked", "device": args.device, "pytorch": str(torch.__version__),
              "cuda_runtime": torch.version.cuda, "world_size": 2, "backend": "gloo",
              "tensor_device_for_all_reduce": "cpu",
              "bucket_staging": "device-to-host copy, Gloo all_reduce, host-to-device copy" if args.device == "cuda" else "none",
              "tf32": False, "deterministic_algorithms": True}
    try:
        if args.device == "cuda" and torch.cuda.device_count() < 2:
            raise RuntimeError("CUDA mode requires two visible GPUs")
        if args.device == "cuda":
            report["nvidia_devices_and_drivers"] = subprocess.check_output(
                ["nvidia-smi", "--query-gpu=uuid,driver_version,name", "--format=csv,noheader"],
                text=True).splitlines()
        reference = json.loads(args.aidotnet_ledger.read_text(encoding="utf-8-sig"))
        protocol = reference["protocol"]
        cases = [c for c in reference["runs"] if c["backend"] == "GlooTcp"]
        if not cases or any(len(c["batch_per_rank"]) != 2 or min(c["batch_per_rank"]) < 1 for c in cases):
            raise ValueError("The AiDotNet ledger must contain two-rank GlooTcp arms")
        parity = reference.get("parity_runs") or []
        covered = {(run["backend"], tuple(run["batch_per_rank"])) for run in parity}
        required = {(backend, tuple(case["batch_per_rank"])) for backend in ("SharedMemory", "GlooTcp") for case in cases}
        if not required <= covered:
            raise ValueError(f"The AiDotNet ledger lacks float64 parity arms for {sorted(required - covered)}")
        config = {"fixtures": args.fixtures.resolve(), "device": args.device, "cases": cases,
                  "warmup": protocol["warmup_steps"], "timed": protocol["timed_steps_per_seed"],
                  "seeds": protocol["seeds"]}
        if config["warmup"] < 0 or config["timed"] < 1 or not config["seeds"]:
            raise ValueError("The AiDotNet ledger has an empty or invalid timing protocol")
        with tempfile.TemporaryDirectory() as temporary:
            directory = Path(temporary).resolve()
            mp.spawn(rank_worker, args=(config, (directory / "gloo").as_uri(), directory), nprocs=2, join=True)
            ranks = [json.loads((directory / f"rank-{i}.json").read_text()) for i in range(2)]
        report["protocol"] = protocol
        report["status"] = "failed"
        report["loss_tolerance"] = {"rtol": LOSS_RTOL, "atol": LOSS_ATOL,
                                    "gated": "AiDotNet float64 parity arms against the float64 replay, every step"}
        report["devices"] = [r["device"] for r in ranks]
        if args.device == "cuda" and ranks[0]["device"]["uuid"] == ranks[1]["device"]["uuid"]:
            raise RuntimeError("Both ranks selected the same physical GPU")
        steps = config["warmup"] + config["timed"]
        replays = {}

        def replay(seed, batch):
            key = (seed, tuple(batch))
            if key not in replays:
                replays[key] = reference_losses(config["fixtures"], seed, batch, steps)
            return replays[key]

        report["runs"] = [compare_case(case, ranks[0]["cases"][i], ranks[1]["cases"][i],
                                       [replay(seed, case["batch_per_rank"]) for seed in config["seeds"]])
                          for i, case in enumerate(cases)]
        report["parity"] = [check_parity_run(run, config["seeds"],
                                             [replay(seed, run["batch_per_rank"]) for seed in config["seeds"]],
                                             config["warmup"])
                            for run in parity]
        failed = [(run["label"], check) for run in report["parity"] for check in run["paired_loss"] if not check["passed"]]
        if failed:
            raise ValueError(f"AiDotNet float64 losses differ from the float64 replay: {json.dumps(failed[:4])}. "
                             f"Inspect parity in {args.out}")
        for run in report["runs"]:
            run["throughput_ratio_pytorch_over_aidotnet"] = (
                run["throughput_samples_per_sec"]["median"] / run["aidotnet_throughput_samples_per_sec"]["median"])
        report["status"] = "measured"
    except Exception as error:
        report["error"] = str(error)
        raise
    finally:
        args.out.write_text(json.dumps(report, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
