"""Compare full-width ResNet-18 training on original CIFAR-10 binary images in two CPU DDP ranks."""
import argparse
from contextlib import closing
import hashlib
import json
import os
from pathlib import Path
import sys
import tarfile
import tempfile
import time
from urllib.request import urlopen

import numpy as np
import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from torchvision.models import resnet18

from ddp_iris import timed

SOURCE = "https://www.cs.toronto.edu/~kriz/cifar-10-binary.tar.gz"
# Toronto publishes MD5. The SHA-256 is also pinned in tensorflow/datasets@24211da0508a86f0a9efd82c69bab9d25cda0a20,
# tensorflow_datasets/url_checksums/cifar10.txt.
ARCHIVE_SHA256 = "c4a38c50a1bc5f3a1c5537f2155ab9d68f9f25eb1ed8d9ddda3db29a59bca1dd"
ARCHIVE_MD5 = "c32a1d4ab5d03f1284b67883e8d87530"
RECORD = 1 + 3 * 32 * 32


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


class ArchiveReader:
    def __init__(self, source):
        self.source = source
        self.md5 = hashlib.md5()
        self.sha = hashlib.sha256()

    def read(self, size):
        data = self.source.read(size)
        self.md5.update(data)
        self.sha.update(data)
        return data


def prepare(out, archive, local_batch, steps, held_out):
    train_count = 2 * local_batch * steps
    if not (local_batch >= 2 and steps >= 1 and train_count <= 10000 and 10 <= held_out <= 10000 and held_out % 10 == 0):
        raise ValueError("Expected a batch of at least two, at most 10,000 train records, and a balanced held-out set.")
    out.mkdir(parents=True, exist_ok=False)
    members = {"cifar-10-batches-bin/data_batch_1.bin": "train", "cifar-10-batches-bin/test_batch.bin": "test"}
    selected = {}
    images = {}
    with closing(archive.open("rb") if archive else urlopen(SOURCE, timeout=60)) as source:
        reader = ArchiveReader(source)
        with tarfile.open(fileobj=reader, mode="r|gz") as tar:
            for info in tar:
                split = members.get(info.name.removeprefix("./"))
                if split is None:
                    continue
                if split in images or info.size != 10000 * RECORD:
                    raise ValueError(f"Invalid official CIFAR-10 member {info.name}.")
                stream = tar.extractfile(info)
                indices = []
                records = bytearray()
                per_class = [0] * 10
                for row in range(10000):
                    data = stream.read(RECORD)
                    if len(data) != RECORD or data[0] >= 10:
                        raise ValueError("Invalid CIFAR-10 record.")
                    label = data[0]
                    if split == "test" and per_class[label] >= held_out // 10:
                        continue
                    per_class[label] += 1
                    indices.append(row)
                    records.extend(data)
                    if len(indices) == (train_count if split == "train" else held_out):
                        break
                selected[split] = indices
                images[split] = records
        while reader.read(1024 * 1024):
            pass
    if (reader.md5.hexdigest() != ARCHIVE_MD5 or reader.sha.hexdigest() != ARCHIVE_SHA256
            or set(images) != {"train", "test"}):
        raise ValueError("CIFAR-10 archive failed its published checksum or member checks.")
    for split, records in images.items():
        (out / f"{split}.bin").write_bytes(records)
    fixture = dict(LocalBatch=local_batch, Steps=steps, HeldOut=held_out, LearningRate=0.01, Dataset=SOURCE,
                   ArchiveMd5=ARCHIVE_MD5, ArchiveSha256=reader.sha.hexdigest(), RowIds=selected,
                   SplitSha256={split: digest(out / f"{split}.bin") for split in images})
    (out / "fixture.json").write_text(json.dumps(fixture), encoding="utf8")


def dataset(out, split):
    records = np.fromfile(out / f"{split}.bin", dtype=np.uint8).reshape(-1, RECORD)
    return (torch.tensor(records[:, 1:].copy()).float().reshape(-1, 3, 32, 32) / 255.0,
            torch.tensor(records[:, 0].copy(), dtype=torch.long))


def checkpoint_parts(model):
    # AiDotNet's layer checkpoints store each BN's running mean/variance after its affine parameters.
    for name, layer in model.named_modules():
        if isinstance(layer, torch.nn.Conv2d):
            yield name + ".weight", layer.weight, False
        elif isinstance(layer, torch.nn.BatchNorm2d):
            for field in ("weight", "bias", "running_mean", "running_var"):
                yield name + "." + field, getattr(layer, field), field.startswith("running_")
        elif isinstance(layer, torch.nn.Linear):
            yield name + ".weight", layer.weight.T, False
            yield name + ".bias", layer.bias, False


def torch_model(out):
    model = resnet18(weights=None, num_classes=10)
    flat = torch.from_numpy(np.fromfile(out / "initial.f32", dtype="<f4"))
    offset = 0
    with torch.no_grad():
        for _, part, _ in checkpoint_parts(model):
            part.copy_(flat[offset:offset + part.numel()].reshape(part.shape))
            offset += part.numel()
    if offset != flat.numel():
        raise ValueError("The torchvision and AiDotNet trainable parameter layouts differ.")
    return model


def torch_rank(rank, out):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    store = dist.FileStore(os.environ["CIFAR_DDP_RENDEZVOUS"], 2)
    dist.init_process_group("gloo", store=store, rank=rank, world_size=2)
    try:
        fixture = json.loads((out / "fixture.json").read_text())
        rows = json.loads((out / "schedule.json").read_text())[rank]
        x, y = dataset(out, "train")
        test_x, _ = dataset(out, "test")
        model = torch_model(out)
        opt = torch.optim.SGD(model.parameters(), lr=fixture["LearningRate"], momentum=0)
        dist.barrier()
        start = time.perf_counter_ns()
        # AiDotNet averages trainable gradients and preserves per-rank running buffers.
        ddp = torch.nn.parallel.DistributedDataParallel(model, broadcast_buffers=False)
        for batch in np.asarray(rows).reshape(fixture["Steps"], fixture["LocalBatch"]):
            opt.zero_grad(set_to_none=True)
            torch.nn.functional.cross_entropy(ddp(x[batch]), y[batch]).backward()
            opt.step()
        end = time.perf_counter_ns()
        model.eval()
        with torch.no_grad():
            logits = model(test_x).contiguous().numpy()
            weights = torch.cat([part.flatten() for _, part, _ in checkpoint_parts(model)]).numpy()
            buffers = torch.cat([value for layer in model.modules() if isinstance(layer, torch.nn.BatchNorm2d)
                                 for value in (layer.running_mean, layer.running_var)]).numpy()
        prefix = out / f"torch-{rank}"
        if rank == 0:
            weights.tofile(str(prefix) + "-weights.f32")
        buffers.tofile(str(prefix) + "-batchnorm.f32")
        logits.tofile(str(prefix) + "-logits.f32")
        (out / f"torch-{rank}.json").write_text(json.dumps(dict(
            TrainStartTicks=start, TrainEndTicks=end, TicksPerSecond=1e9,
            FinalSha256=hashlib.sha256(weights).hexdigest())))
    finally:
        dist.destroy_process_group()


def compare(out, dll):
    fixture_bytes = (out / "fixture.json").read_bytes()
    fixture = json.loads(fixture_bytes)
    fixture_hash = hashlib.sha256(fixture_bytes).hexdigest()
    if (fixture["ArchiveMd5"] != ARCHIVE_MD5 or fixture["ArchiveSha256"] != ARCHIVE_SHA256
            or any(digest(out / f"{s}.bin") != fixture["SplitSha256"][s] for s in ("train", "test"))):
        raise ValueError("Prepared image bytes no longer match the verified source receipt.")
    if any(out.glob("aidotnet-*.json")) or (out / "initial.f32").exists():
        raise ValueError("Use a fresh output directory to preserve preceding training evidence.")
    env = dict(os.environ, AIDOTNET_DISABLE_GPU="1", AIDOTNET_CPU_THREADS="1", OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    artifacts = (dll, dll.with_name("AiDotNet.dll"))
    pinned_hashes = tuple(digest(p) for p in artifacts)
    def verify_binaries():
        if tuple(digest(p) for p in artifacts) != pinned_hashes:
            raise ValueError("A benchmark assembly changed during the paired run.")
    cold = {"aidotnet": timed(["dotnet", dll, "--ddp-cifar-cpu", out], env)}
    verify_binaries()
    ai = rank_records(out, "aidotnet")
    schedule = [r["Rows"] for r in ai]
    total = 2 * fixture["LocalBatch"] * fixture["Steps"]
    if [len(x) for x in schedule] != [total // 2] * 2 or sorted(schedule[0] + schedule[1]) != list(range(total)):
        raise ValueError("The AiDotNet DDP schedule did not visit each training image exactly once.")
    initial_sha = digest(out / "initial.f32")
    if any(r["InitialSha256"] != initial_sha for r in ai):
        raise ValueError("Initial weights differed between AiDotNet ranks.")
    (out / "schedule.json").write_text(json.dumps(schedule))
    with tempfile.TemporaryDirectory(prefix="cifar-ddp-") as rendezvous:
        env["CIFAR_DDP_RENDEZVOUS"] = str(Path(rendezvous) / "store")
        verify_binaries()
        cold["torch"] = timed([sys.executable, Path(__file__).resolve(), "--torch-launch", out], env)
        verify_binaries()
    verify_results(out, pinned_hashes, cold, fixture, fixture_hash)


def rank_records(out, name):
    return [json.loads((out / f"{name}-{rank}.json").read_text()) for rank in range(2)]


def verify_results(out, pinned_hashes, cold, fixture, fixture_hash):
    total = 2 * fixture["LocalBatch"] * fixture["Steps"]
    initial_sha = digest(out / "initial.f32")
    names = ("aidotnet", "torch")
    failures = {}
    errors = {}

    def require_close(field, left, right):
        if left.shape != right.shape or left.numel() == 0:
            failures[field] = f"Expected matching nonempty shapes, got {tuple(left.shape)} and {tuple(right.shape)}."
            return
        maximum_error = (left - right).abs().max().item()
        errors[field] = maximum_error if np.isfinite(maximum_error) else None
        try:
            torch.testing.assert_close(left, right)
        except AssertionError as mismatch:
            failures[field] = str(mismatch)

    torch.set_num_threads(1)
    test_x, labels = dataset(out, "test")
    model = torch_model(out).eval()
    with torch.no_grad():
        initial_ce = torch.nn.functional.cross_entropy(model(test_x), labels).item()
    initial = np.fromfile(out / "initial.f32", dtype="<f4")
    parts = list(checkpoint_parts(model))
    offsets = np.cumsum([0, *[part.numel() for _, part, _ in parts]])
    fields = [(name.split(".")[0], a, b, is_buffer) for (name, _, is_buffer), a, b in zip(parts, offsets, offsets[1:])]
    train_seconds, weight_vectors, quality = {}, [], {}
    def read(name, rank, field):
        return torch.from_numpy(np.fromfile(out / f"{name}-{rank}-{field}.f32", dtype="<f4"))
    for name in names:
        ranks = rank_records(out, name)
        final_hash = digest(out / f"{name}-0-weights.f32")
        if ranks[0]["FinalSha256"] != final_hash or final_hash == initial_sha:
            raise ValueError(f"{name} final checkpoint is stale or differs from its receipt.")
        vector = read(name, 0, "weights").numpy()
        if vector.size != initial.size or not np.isfinite(vector).all():
            raise ValueError(f"{name} has an invalid final parameter vector.")
        for group in {g for g, _, _, is_buffer in fields if not is_buffer}:
            if not any(np.any(vector[a:b] != initial[a:b]) for g, a, b, buf in fields if g == group and not buf):
                raise ValueError(f"{name} did not train {group}.")
        # Reconstruct each complete checkpoint with the same trainable vector and its own BN state.
        # Its per-rank digest proves equality of all trainable values without writing a second 45 MB file.
        for rank in range(2):
            stats = read(name, rank, "batchnorm").numpy()
            cursor = 0
            sha = hashlib.sha256()
            for _, a, b, buf in fields:
                if buf:
                    sha.update(stats[cursor:cursor + b - a])
                    cursor += b - a
                else:
                    sha.update(vector[a:b])
            if cursor != len(stats) or sha.hexdigest() != ranks[rank]["FinalSha256"]:
                raise ValueError(f"{name} rank {rank} trainable weights or BN layout differ.")
        weight_vectors.append(torch.from_numpy(np.concatenate([vector[a:b] for _, a, b, buf in fields if not buf])))
        train_seconds[name] = max(r["TrainEndTicks"]/r["TicksPerSecond"] for r in ranks) - min(r["TrainStartTicks"]/r["TicksPerSecond"] for r in ranks)
        quality[name] = []
    require_close("weights", *weight_vectors)
    for rank in range(2):
        for field in ("batchnorm", "logits"):
            a, b = (read(name, rank, field) for name in names)
            require_close(f"{field}_rank{rank}", a, b)
        paired = []
        for name in names:
            flat_logits = read(name, rank, "logits")
            key = f"{name}_rank{rank}_logits"
            if flat_logits.numel() != labels.numel() * 10:
                failures[key] = f"Expected {labels.numel() * 10} logits, got {flat_logits.numel()}."
                quality[name].append(None)
                continue
            logits = flat_logits.reshape(-1, 10)
            if not torch.isfinite(logits).all() or torch.all(logits == logits[0]):
                failures[key] = "Held-out predictions are nonfinite or constant."
                quality[name].append(None)
                continue
            ce = torch.nn.functional.cross_entropy(logits, labels).item()
            if not np.isfinite(ce):
                failures[key] = "Nonfinite held-out cross-entropy."
                quality[name].append(None)
                continue
            prediction = logits.argmax(1)
            paired.append(prediction)
            quality[name].append(dict(cross_entropy=ce, correct=int((prediction == labels).sum())))
        if len(paired) == 2 and not torch.equal(*paired):
            failures[f"predictions_rank{rank}"] = f"{int((paired[0] != paired[1]).sum())} held-out classifications differ."
    if digest(out / "fixture.json") != fixture_hash:
        failures["fixture"] = "Prepared fixture changed during the paired run."
    receipt = dict(qualified=not failures, failed_gates=failures, dataset_source=SOURCE, dataset_archive_sha256=fixture["ArchiveSha256"], fixture_sha256=fixture_hash,
                   initial_sha256=initial_sha, schedule_sha256=digest(out / "schedule.json"), benchmark_sha256=pinned_hashes[0],
                   aidotnet_sha256=pinned_hashes[1], torchvision_model="resnet18", torch_version=torch.__version__,
                   ranks=2, threads_per_rank=1, train_images=total, held_out=fixture["HeldOut"], local_batch=fixture["LocalBatch"],
                   updates=fixture["Steps"], initial_cross_entropy=initial_ce, held_out_quality=quality, maximum_absolute_error=errors)
    if not failures:
        receipt.update(training_seconds=train_seconds, cold_process_seconds=cold)
    (out / "comparison.json").write_text(json.dumps(receipt, indent=2, allow_nan=False))
    print(json.dumps(receipt, indent=2))
    if failures:
        raise ValueError("CIFAR-10 parity failed; see comparison.json for each failed gate.")


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "--torch-launch":
        mp.spawn(torch_rank, args=(Path(sys.argv[2]),), nprocs=2)
    else:
        parser = argparse.ArgumentParser(description=__doc__)
        parser.add_argument("--output", type=Path, required=True)
        parser.add_argument("--aidotnet-dll", type=Path)
        parser.add_argument("--cifar-archive", type=Path, help="Official cifar-10-binary.tar.gz; defaults to the Toronto HTTPS source.")
        parser.add_argument("--local-batch", type=int)
        parser.add_argument("--steps", type=int)
        parser.add_argument("--held-out", type=int)
        actions = parser.add_mutually_exclusive_group()
        actions.add_argument("--prepare-only", action="store_true")
        actions.add_argument("--run-prepared", action="store_true")
        args = parser.parse_args()
        if args.run_prepared and any(value is not None for value in
                                     (args.cifar_archive, args.local_batch, args.steps, args.held_out)):
            parser.error("--run-prepared uses the existing fixture and takes no preparation options")
        if not args.prepare_only and args.aidotnet_dll is None:
            parser.error("--aidotnet-dll is required to run the comparison")
        out = args.output.resolve()
        if not args.run_prepared:
            prepare(out, args.cifar_archive, 4 if args.local_batch is None else args.local_batch,
                    5 if args.steps is None else args.steps, 20 if args.held_out is None else args.held_out)
        if not args.prepare_only:
            compare(out, args.aidotnet_dll.resolve())
