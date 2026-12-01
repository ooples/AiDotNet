"""Compare full-width ResNet-18 training on original CIFAR-10 binary images in two CPU DDP ranks.

Five free-running FP32 updates of this workload are chaotic: rounding differences grow about 100x per update,
so two correct FP32 implementations, including PyTorch against itself with another convolution backend, end
several hundredths apart. Each runtime is therefore measured against an FP64 PyTorch reference rather than
against the other runtime's FP32 trajectory:

- step accuracy: from each step's FP64 reference state, AiDotNet's averaged gradient must be at least as close
  to the FP64 gradient as PyTorch FP32's is (relative L2), at every step. Each runtime's FP64 reference replays
  that runtime's own discrete decisions (ReLU signs and max-pool winners), so a near-tie that FP32 rounding
  resolves the other way is not counted as arithmetic error; the receipt reports how many decisions flipped;
- trajectory envelope: after all updates, AiDotNet's weights, rank-local BN statistics and held-out logits must
  be within 2x PyTorch FP32's distance from the FP64 trajectory;
- speed: AiDotNet's two-rank training wall time must beat PyTorch DDP's by the issue #1369 target for
  medium CPU models (1.2x).

--held-out-quality trains one epoch over all 50,000 training images per seed (three seeds by default; a seed
fixes the initial weights and the data order, and both runtimes start from the same weights and see the same
order) and scores both ranks of each runtime on the 10,000 test images. AiDotNet's mean accuracy over the
seeds must be at least PyTorch's mean less PyTorch's spread over the seeds (its highest seed less its lowest).
"""
import argparse
from contextlib import closing
import hashlib
import json
import os
import shutil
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

# Held-out images per evaluation forward. Evaluation-mode outputs are per image, so this (like the C# side's
# PredictChunk) only bounds activation memory; the two need not match.
EVAL_CHUNK = 500
QUALITY_LOCAL_BATCH, QUALITY_STEPS, QUALITY_HELD_OUT = 4, 6250, 10000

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


def prepare(out, archive, local_batch, steps, held_out, seed=None):
    train_count = 2 * local_batch * steps
    if not (local_batch >= 2 and steps >= 1 and train_count <= 50000 and 10 <= held_out <= 10000 and held_out % 10 == 0):
        raise ValueError("Expected a batch of at least two, at most 50,000 train records, and a balanced held-out set.")
    out.mkdir(parents=True, exist_ok=False)
    # The training records are the first train_count of data_batch_1..5 in order; the held-out set is balanced.
    batches = (train_count + 9999) // 10000
    members = {f"cifar-10-batches-bin/data_batch_{k}.bin": f"train{k}" for k in range(1, batches + 1)}
    members["cifar-10-batches-bin/test_batch.bin"] = "test"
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
                # Every record is still read and validated (the archive checksum needs the whole stream), but a
                # training batch buffers only the records within train_count.
                keep = 10000 if split == "test" else min(10000, train_count - (int(split[5:]) - 1) * 10000)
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
                    if row >= keep:
                        continue
                    per_class[label] += 1
                    indices.append(row)
                    records.extend(data)
                    if split == "test" and len(indices) == held_out:
                        break
                selected[split] = indices
                images[split] = records
        while reader.read(1024 * 1024):
            pass
    if (reader.md5.hexdigest() != ARCHIVE_MD5 or reader.sha.hexdigest() != ARCHIVE_SHA256
            or set(images) != set(members.values())):
        raise ValueError("CIFAR-10 archive failed its published checksum or member checks.")
    train = b"".join(images.pop(f"train{k}") for k in range(1, batches + 1))[:train_count * RECORD]
    images["train"] = train
    selected = dict(train=list(range(train_count)), test=selected["test"])
    for split, records in images.items():
        (out / f"{split}.bin").write_bytes(records)
    fixture = dict(LocalBatch=local_batch, Steps=steps, HeldOut=held_out, LearningRate=0.01, Dataset=SOURCE,
                   ArchiveMd5=ARCHIVE_MD5, ArchiveSha256=reader.sha.hexdigest(), RowIds=selected,
                   SplitSha256={split: digest(out / f"{split}.bin") for split in images})
    if seed is not None:
        fixture["Seed"] = seed
    (out / "fixture.json").write_text(json.dumps(fixture), encoding="utf8")


def read_records(out, split):
    """The split's raw records: one row of RECORD bytes (label, then the CHW image) per image."""
    return np.fromfile(out / f"{split}.bin", dtype=np.uint8).reshape(-1, RECORD)


def record_labels(records):
    return torch.tensor(records[:, 0].copy(), dtype=torch.long)


def dataset(out, split):
    records = read_records(out, split)
    return (torch.tensor(records[:, 1:].copy()).float().reshape(-1, 3, 32, 32) / 255.0, record_labels(records))


def labels_only(out, split):
    """The split's labels, without decoding its images."""
    return record_labels(read_records(out, split))


TRAJECTORY_ENVELOPE = 2.0
SPEEDUP_TARGET = 1.2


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


def torch_model(out, state=None, dtype=torch.float32):
    model = resnet18(weights=None, num_classes=10)
    flat = torch.from_numpy(np.fromfile(out / "initial.f32", dtype="<f4")) if state is None else torch.as_tensor(state)
    offset = 0
    with torch.no_grad():
        for _, part, _ in checkpoint_parts(model):
            part.copy_(flat[offset:offset + part.numel()].reshape(part.shape))
            offset += part.numel()
    if offset != flat.numel():
        raise ValueError("The torchvision and AiDotNet trainable parameter layouts differ.")
    return model.to(dtype)


def full_state(model):
    return torch.cat([part.detach().double().flatten() for _, part, _ in checkpoint_parts(model)])


def trainable_mask(model):
    return np.concatenate([np.full(part.numel(), not is_buffer) for _, part, is_buffer in checkpoint_parts(model)])


def averaged_gradient(models, x, y, rank_rows):
    """Two ranks' mean-loss gradients averaged as DDP does, each rank normalizing its own batch."""
    grads = []
    for model, rows in zip(models, rank_rows):
        model.train().zero_grad(set_to_none=True)
        torch.nn.functional.cross_entropy(model(x[rows].to(next(model.parameters()).dtype)), y[rows]).backward()
        grads.append(torch.cat([grad.double().flatten() for _, grad, _ in checkpoint_grad_parts(model)]))
    return (grads[0] + grads[1]) / 2


def checkpoint_grad_parts(model):
    # Gradients in the checkpoint layout: the classifier weight is stored transposed.
    for name, layer in model.named_modules():
        if isinstance(layer, torch.nn.Conv2d):
            yield name + ".weight", layer.weight.grad, False
        elif isinstance(layer, torch.nn.BatchNorm2d):
            yield name + ".weight", layer.weight.grad, False
            yield name + ".bias", layer.bias.grad, False
        elif isinstance(layer, torch.nn.Linear):
            yield name + ".weight", layer.weight.grad.T, False
            yield name + ".bias", layer.bias.grad, False


def reference_trajectory(out, schedule, fixture):
    """FP64 PyTorch replay of the observed DDP schedule; returns each step's start state and the final ranks."""
    torch.set_num_threads(1)
    x, y = dataset(out, "train")
    models = [torch_model(out, dtype=torch.float64) for _ in range(2)]
    mask = torch.from_numpy(trainable_mask(models[0]))
    states = []
    for step in range(fixture["Steps"]):
        states.append(full_state(models[0]))
        rows = [rank[step * fixture["LocalBatch"]:(step + 1) * fixture["LocalBatch"]] for rank in schedule]
        gradient = averaged_gradient(models, x, y, rows)
        with torch.no_grad():
            for model in models:
                flat = full_state(model)
                flat[mask] -= fixture["LearningRate"] * gradient
                # Write trainable values back while keeping each rank's own running statistics.
                offset = 0
                for _, part, is_buffer in checkpoint_parts(model):
                    if not is_buffer:
                        part.copy_(flat[offset:offset + part.numel()].reshape(part.shape))
                    offset += part.numel()
    return states, models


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
            logits = torch.cat([model(chunk) for chunk in test_x.split(EVAL_CHUNK)]).contiguous().numpy()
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


def single_thread_env():
    return dict(os.environ, AIDOTNET_DISABLE_GPU="1", AIDOTNET_CPU_THREADS="1", OMP_NUM_THREADS="1",
                OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")


def load_fixture(out):
    fixture_bytes = (out / "fixture.json").read_bytes()
    fixture = json.loads(fixture_bytes)
    if (fixture["ArchiveMd5"] != ARCHIVE_MD5 or fixture["ArchiveSha256"] != ARCHIVE_SHA256
            or any(digest(out / f"{s}.bin") != fixture["SplitSha256"][s] for s in ("train", "test"))):
        raise ValueError("Prepared image bytes no longer match the verified source receipt.")
    if any(out.glob("aidotnet-*.json")) or (out / "initial.f32").exists():
        raise ValueError("Use a fresh output directory to preserve preceding training evidence.")
    return fixture, hashlib.sha256(fixture_bytes).hexdigest()


def free_runs(out, dll, fixture, env, verify_binaries):
    """Trains both runtimes from the same initial weights on AiDotNet's DDP schedule; returns cold wall times."""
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
        env = dict(env, CIFAR_DDP_RENDEZVOUS=str(Path(rendezvous) / "store"))
        verify_binaries()
        cold["torch"] = timed([sys.executable, Path(__file__).resolve(), "--torch-launch", out], env)
        verify_binaries()
    return cold, schedule


def pinned(dll):
    artifacts = (dll, dll.with_name("AiDotNet.dll"), dll.with_name("AiDotNet.Tensors.dll"))
    hashes = tuple(digest(p) for p in artifacts)
    def verify_binaries():
        if tuple(digest(p) for p in artifacts) != hashes:
            raise ValueError("A benchmark assembly changed during the paired run.")
    return hashes, verify_binaries


def compare(out, dll):
    fixture, fixture_hash = load_fixture(out)
    env = single_thread_env()
    pinned_hashes, verify_binaries = pinned(dll)
    cold, schedule = free_runs(out, dll, fixture, env, verify_binaries)
    states, reference = reference_trajectory(out, schedule, fixture)
    for step, state in enumerate(states):
        state.float().numpy().tofile(out / f"probe-state-{step}.f32")
    timed(["dotnet", dll, "--ddp-cifar-cpu-probe", out], env)
    verify_binaries()
    verify_results(out, pinned_hashes, cold, fixture, fixture_hash, states, reference)


def rank_records(out, name):
    return [json.loads((out / f"{name}-{rank}.json").read_text()) for rank in range(2)]


class Decisions:
    """ReLU signs and max-pool winners of one forward, recorded from it or replayed into another."""

    def __init__(self, relu=None, pool=None):
        self.recording = relu is None
        self.relu = [] if relu is None else relu
        self.pool = pool

    def mask(self, value, index):
        if self.recording:
            self.relu.append(value.detach() > 0)
        return self.relu[index].to(value.dtype)

    def maxpool(self, value):
        if self.pool is None:
            pooled, self.pool = torch.nn.functional.max_pool2d(value, 3, 2, 1, return_indices=True)
            return pooled
        return value.flatten(2).gather(2, self.pool.flatten(2)).view(self.pool.shape)

    def flips(self, other):
        return int((self.pool != other.pool).sum()) + sum(int((a != b).sum()) for a, b in zip(self.relu, other.relu))


def blocks(model):
    return [block for layer in (model.layer1, model.layer2, model.layer3, model.layer4) for block in layer]


def decided_logits(model, x, decisions):
    """torchvision ResNet-18 in training mode with every ReLU and the max-pool taken from ``decisions``."""
    count = 0

    def relu(value):
        nonlocal count
        mask = decisions.mask(value, count)
        count += 1
        return value * mask

    def bn(value, layer):
        return torch.nn.functional.batch_norm(value, None, None, layer.weight, layer.bias, training=True, eps=layer.eps)

    h = decisions.maxpool(relu(bn(model.conv1(x), model.bn1)))
    for block in blocks(model):
        o = bn(block.conv2(relu(bn(block.conv1(h), block.bn1))), block.bn2)
        identity = bn(block.downsample[0](h), block.downsample[1]) if block.downsample is not None else h
        h = relu(o + identity)
    return model.fc(torch.flatten(model.avgpool(h), 1))


def decided_gradient(models, x, y, rank_rows, rank_decisions):
    grads = []
    for model, rows, decisions in zip(models, rank_rows, rank_decisions):
        model.train().zero_grad(set_to_none=True)
        logits = decided_logits(model, x[rows].to(next(model.parameters()).dtype), decisions)
        torch.nn.functional.cross_entropy(logits, y[rows]).backward()
        grads.append(torch.cat([grad.double().flatten() for _, grad, _ in checkpoint_grad_parts(model)]))
    return (grads[0] + grads[1]) / 2


def aidotnet_decisions(model, outputs):
    """Rebuilds AiDotNet's ReLU signs and max-pool winners from its FP32 BatchNorm outputs, in call order."""
    sizes = iter(outputs)
    stem = next(sizes)
    relu = [stem > 0]
    pooled, pool = torch.nn.functional.max_pool2d(stem.clamp(min=0), 3, 2, 1, return_indices=True)
    h = pooled
    for block in blocks(model):
        first, second = next(sizes), next(sizes)
        identity = next(sizes) if block.downsample is not None else h
        relu.append(first > 0)
        total = second + identity   # FP32, as AiDotNet adds the branch and the skip
        relu.append(total > 0)
        h = total.clamp(min=0)
    if next(sizes, None) is not None:
        raise ValueError("AiDotNet recorded more BatchNorm outputs than ResNet-18 has.")
    return Decisions(relu, pool)


def batchnorm_outputs(out, step, rank, model, batch):
    """Splits AiDotNet's concatenated BatchNorm outputs by the torchvision layer shapes for this batch."""
    flat = torch.from_numpy(np.fromfile(out / f"aidotnet-probe-{step}-{rank}-batchnorm-outputs.f32", dtype="<f4"))
    shapes = []
    hooks = [layer.register_forward_hook(lambda m, i, o: shapes.append(o.shape))
             for layer in model.modules() if isinstance(layer, torch.nn.BatchNorm2d)]
    with torch.no_grad():
        model.train()(batch)
    for hook in hooks:
        hook.remove()
    # torchvision runs a block's downsample after its main branch, as AiDotNet does.
    tensors, offset = [], 0
    for shape in shapes:
        size = int(np.prod(shape))
        tensors.append(flat[offset:offset + size].reshape(shape))
        offset += size
    if offset != flat.numel():
        raise ValueError(f"AiDotNet probe step {step} rank {rank} recorded unexpected BatchNorm outputs.")
    return tensors


def step_accuracy(out, fixture, states, mask):
    """Relative L2 gradient error of each FP32 runtime against FP64 on its own decisions, per reference step."""
    x, y = dataset(out, "train")
    schedule = json.loads((out / "schedule.json").read_text())
    rows = []
    for step, state in enumerate(states):
        ranks = [json.loads((out / f"aidotnet-probe-{step}-{rank}.json").read_text()) for rank in range(2)]
        rank_rows = [r["Rows"] for r in ranks]
        start = state.float()
        if any(r["InitialSha256"] != hashlib.sha256(start.numpy().tobytes()).hexdigest() for r in ranks):
            raise ValueError(f"AiDotNet probe step {step} did not start from the reference state.")
        expected = sum((schedule[r][step * fixture["LocalBatch"]:(step + 1) * fixture["LocalBatch"]] for r in range(2)), [])
        if sorted(rank_rows[0] + rank_rows[1]) != sorted(expected):
            raise ValueError(f"AiDotNet probe step {step} trained on other images than the free run.")
        probe = [torch.from_numpy(np.fromfile(out / f"aidotnet-probe-{step}-{rank}-gradients.f32", dtype="<f4")) for rank in range(2)]
        if not torch.equal(probe[0], probe[1]):
            raise ValueError(f"AiDotNet ranks published different averaged gradients at step {step}.")
        exact_models = lambda: [torch_model(out, start.double(), torch.float64) for _ in range(2)]
        # PyTorch FP32 records its own decisions while computing its gradient.
        torch_decisions = [Decisions(), Decisions()]
        torch32 = decided_gradient([torch_model(out, start) for _ in range(2)], x, y, rank_rows, torch_decisions)
        torch_exact = decided_gradient(exact_models(), x, y, rank_rows, torch_decisions)
        ai_decisions = [aidotnet_decisions(torch_model(out, start), batchnorm_outputs(out, step, rank, torch_model(out, start), x[rank_rows[rank]]))
                        for rank in range(2)]
        ai_exact = decided_gradient(exact_models(), x, y, rank_rows, ai_decisions)
        own = [Decisions(), Decisions()]
        decided_gradient(exact_models(), x, y, rank_rows, own)
        ai = probe[0][mask].double()
        rows.append(dict(step=step,
                         aidotnet=(ai - ai_exact).norm().item() / ai_exact.norm().item(),
                         torch=(torch32 - torch_exact).norm().item() / torch_exact.norm().item(),
                         aidotnet_max_abs=(ai - ai_exact).abs().max().item(),
                         torch_max_abs=(torch32 - torch_exact).abs().max().item(),
                         aidotnet_flipped_decisions=sum(a.flips(b) for a, b in zip(ai_decisions, own)),
                         torch_flipped_decisions=sum(a.flips(b) for a, b in zip(torch_decisions, own))))
    return rows


def verify_results(out, pinned_hashes, cold, fixture, fixture_hash, states, reference):
    total = 2 * fixture["LocalBatch"] * fixture["Steps"]
    initial_sha = digest(out / "initial.f32")
    names = ("aidotnet", "torch")
    failures = {}
    errors = {}

    def require_envelope(field, exact, ai_value, torch_value):
        # Relative L2 distance of each FP32 runtime from the FP64 result.
        if ai_value.shape != exact.shape or torch_value.shape != exact.shape or exact.numel() == 0:
            failures[field] = (f"Expected {tuple(exact.shape)} values, got {tuple(ai_value.shape)} (AiDotNet) "
                               f"and {tuple(torch_value.shape)} (PyTorch).")
            errors[field] = None
            return
        if not (torch.isfinite(ai_value).all() and torch.isfinite(torch_value).all()):
            failures[field] = "Nonfinite values."
            errors[field] = None
            return
        scale = exact.double().norm().item() or 1.0
        ai_error = (ai_value.double() - exact.double()).norm().item() / scale
        torch_error = (torch_value.double() - exact.double()).norm().item() / scale
        errors[field] = dict(aidotnet=ai_error, torch=torch_error)
        if not ai_error <= TRAJECTORY_ENVELOPE * torch_error:
            failures[field] = f"AiDotNet is {ai_error:.3e} from FP64; PyTorch FP32 is {torch_error:.3e} (limit {TRAJECTORY_ENVELOPE}x)."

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
    mask = trainable_mask(model)
    exact_weights = [full_state(r)[torch.from_numpy(mask)] for r in reference]
    require_envelope("weights", exact_weights[0], *weight_vectors)
    for rank in range(2):
        ref = reference[rank].eval()
        with torch.no_grad():
            exact = dict(batchnorm=torch.cat([v.flatten() for layer in ref.modules() if isinstance(layer, torch.nn.BatchNorm2d)
                                              for v in (layer.running_mean, layer.running_var)]),
                         logits=ref(test_x.double()).flatten())
        for field in ("batchnorm", "logits"):
            a, b = (read(name, rank, field) for name in names)
            require_envelope(f"{field}_rank{rank}", exact[field], a, b)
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
            quality[name].append(dict(cross_entropy=ce, correct=int((prediction == labels).sum())))
        quality["fp64_reference"] = quality.get("fp64_reference", []) + [dict(
            cross_entropy=torch.nn.functional.cross_entropy(exact["logits"].reshape(-1, 10), labels).item(),
            correct=int((exact["logits"].reshape(-1, 10).argmax(1) == labels).sum()))]
    accuracy = step_accuracy(out, fixture, states, mask)
    for row in accuracy:
        if not row["aidotnet"] <= row["torch"]:
            failures[f"step_accuracy_{row['step']}"] = (f"AiDotNet gradient is {row['aidotnet']:.3e} from FP64; "
                                                         f"PyTorch FP32 is {row['torch']:.3e}.")
    speedup = train_seconds["torch"] / train_seconds["aidotnet"]
    if not speedup >= SPEEDUP_TARGET:
        failures["speed"] = f"AiDotNet trained {speedup:.2f}x PyTorch DDP's speed; the target is {SPEEDUP_TARGET}x."
    if digest(out / "fixture.json") != fixture_hash:
        failures["fixture"] = "Prepared fixture changed during the paired run."
    receipt = dict(qualified=not failures, failed_gates=failures, dataset_source=SOURCE, dataset_archive_sha256=fixture["ArchiveSha256"], fixture_sha256=fixture_hash,
                   initial_sha256=initial_sha, schedule_sha256=digest(out / "schedule.json"), benchmark_sha256=pinned_hashes[0],
                   aidotnet_sha256=pinned_hashes[1], tensors_sha256=pinned_hashes[2],
                   torchvision_model="resnet18", torch_version=torch.__version__,
                   ranks=2, threads_per_rank=1, train_images=total, held_out=fixture["HeldOut"], local_batch=fixture["LocalBatch"],
                   updates=fixture["Steps"], initial_cross_entropy=initial_ce, held_out_quality=quality,
                   relative_error_from_fp64=errors, step_accuracy=accuracy, trajectory_envelope=TRAJECTORY_ENVELOPE,
                   speedup=speedup, speedup_target=SPEEDUP_TARGET,
                   training_seconds=train_seconds, cold_process_seconds=cold)
    (out / "comparison.json").write_text(json.dumps(receipt, indent=2, allow_nan=False))
    print(json.dumps(receipt, indent=2))
    if failures:
        raise ValueError("CIFAR-10 qualification failed; see comparison.json for each failed gate.")


def share(source, target):
    """Hard link, else symbolic link, else copy (with a warning): load_fixture re-verifies the bytes either way."""
    try:
        os.link(source, target)
        return
    except OSError:
        pass
    try:
        os.symlink(source.resolve(), target)
        return
    except OSError:
        pass
    print(f"Warning: no hard or symbolic links here; copying {source.name} ({source.stat().st_size:,} bytes) "
          f"into {target.parent.name}.", file=sys.stderr)
    shutil.copyfile(source, target)


def seed_list(value):
    try:
        seeds = [int(part) for part in value.split(",")]
    except ValueError:
        raise argparse.ArgumentTypeError(f"expected comma-separated integers, got {value!r}") from None
    return seeds


def held_out_scores(out, name):
    """Per rank: cross-entropy and accuracy of the trained model (its own BN statistics) on the held-out set."""
    labels = labels_only(out, "test")
    scores = []
    for rank in range(2):
        flat = torch.from_numpy(np.fromfile(out / f"{name}-{rank}-logits.f32", dtype="<f4"))
        if flat.numel() != labels.numel() * 10 or not bool(torch.isfinite(flat).all().item()):
            raise ValueError(f"{name} rank {rank} wrote {flat.numel()} logits or nonfinite ones; expected {labels.numel() * 10}.")
        logits = flat.reshape(-1, 10)
        scores.append(dict(cross_entropy=torch.nn.functional.cross_entropy(logits, labels).item(),
                           accuracy=(logits.argmax(1) == labels).double().mean().item()))
    return scores


def quality(root, archive, dll, seeds, local_batch, steps, held_out):
    root.mkdir(parents=True, exist_ok=False)
    data = root / "data"
    prepare(data, archive, local_batch, steps, held_out)
    base = json.loads((data / "fixture.json").read_text())
    env = single_thread_env()
    pinned_hashes, verify_binaries = pinned(dll)
    runs = []
    for seed in seeds:
        out = root / f"seed-{seed}"
        out.mkdir()
        for split in ("train", "test"):
            share(data / f"{split}.bin", out / f"{split}.bin")
        (out / "fixture.json").write_text(json.dumps(dict(base, Seed=seed)), encoding="utf8")
        fixture, _ = load_fixture(out)
        cold, _ = free_runs(out, dll, fixture, env, verify_binaries)
        run = dict(seed=seed, cold_process_seconds=cold)
        for name in ("aidotnet", "torch"):
            ranks = held_out_scores(out, name)
            run[name] = dict(ranks=ranks, accuracy=float(np.mean([r["accuracy"] for r in ranks])),
                             cross_entropy=float(np.mean([r["cross_entropy"] for r in ranks])))
        runs.append(run)
        print(json.dumps(run), flush=True)
    mean = {name: float(np.mean([r[name]["accuracy"] for r in runs])) for name in ("aidotnet", "torch")}
    spread = max(r["torch"]["accuracy"] for r in runs) - min(r["torch"]["accuracy"] for r in runs)
    failures = {}
    if not mean["aidotnet"] >= mean["torch"] - spread:
        failures["held_out_accuracy"] = (f"AiDotNet's mean held-out accuracy {mean['aidotnet']:.4f} is below PyTorch's "
                                         f"{mean['torch']:.4f} minus its seed spread {spread:.4f}.")
    receipt = dict(qualified=not failures, failed_gates=failures, dataset_source=SOURCE,
                   dataset_archive_sha256=base["ArchiveSha256"], benchmark_sha256=pinned_hashes[0],
                   aidotnet_sha256=pinned_hashes[1], tensors_sha256=pinned_hashes[2], torchvision_model="resnet18", torch_version=torch.__version__,
                   ranks=2, threads_per_rank=1, train_images=2 * local_batch * steps, held_out=held_out,
                   local_batch=local_batch, updates=steps, seeds=list(seeds), mean_accuracy=mean,
                   torch_seed_spread=spread, runs=runs)
    (root / "quality.json").write_text(json.dumps(receipt, indent=2, allow_nan=False))
    print(json.dumps(receipt, indent=2))
    if failures:
        raise ValueError("CIFAR-10 held-out quality failed; see quality.json.")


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
        actions.add_argument("--held-out-quality", action="store_true",
                             help="One epoch over the 50,000 training images per seed; the held-out accuracy gate.")
        parser.add_argument("--seeds", type=seed_list, default=[1, 2, 3],
                            help="Seeds of --held-out-quality (comma-separated).")
        args = parser.parse_args()
        if args.held_out_quality:
            if args.aidotnet_dll is None:
                parser.error("--aidotnet-dll is required to run the held-out quality gate")
            if len(args.seeds) < 2 or len(set(args.seeds)) != len(args.seeds):
                parser.error("--seeds needs at least two distinct seeds to measure their spread")
            quality(args.output.resolve(), args.cifar_archive, args.aidotnet_dll.resolve(), args.seeds,
                    QUALITY_LOCAL_BATCH if args.local_batch is None else args.local_batch,
                    QUALITY_STEPS if args.steps is None else args.steps,
                    QUALITY_HELD_OUT if args.held_out is None else args.held_out)
            sys.exit(0)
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
