"""Paired CPU or two-device CUDA training on the same language-model windows."""
import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess
import sys
import time
from uuid import UUID

import numpy as np
import torch
from torch import nn
import torch.distributed as dist
import torch.multiprocessing as mp

from ddp_iris import timed


DATASETS = {
    "ptb": ("https://github.com/tomsercu/lstm/tree/3b312e3601f5af0d9eb46e99e65e1ddd587a8a05/data",
            "ptb.{}.txt", {"train": "fcea919f6cf83f35d4d00c6cbf08040d13d4155226340912e2fef9c9c4102cbf",
                           "valid": "c9fe6985fe0d4ccb578183407d7668fc6066c20700cb4cf87d8ff1cc34df1bf2"}),
    "wikitext": ("https://wikitext.smerity.com/wikitext-2-v1.zip", "wiki.{}.tokens",
                 {"train": "9e9fa1ad55b1c2c95b08e37dd8e653f638fac2c6de904b79e813611eefbc985f",
                  "valid": "f0737ed31fc1329026e95cb8b98e19c2a182c39c240ab909dc31abf2f8af58e8"}),
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def write_fixture(dataset, data, out, steps, hidden, sequence, local_batch):
    source, filename, digests = DATASETS[dataset]
    splits = {}
    for split, expected in digests.items():
        path = data / filename.format(split)
        if digest(path) != expected:
            raise ValueError(f"Expected the pinned {path.name} from {source}")
        splits[split] = path.read_text(encoding="utf-8").replace("\n", " <eos> ").split()
    counts = Counter(splits["train"])
    vocab = {token: i for i, token in enumerate(sorted(counts, key=lambda w: (-counts[w], w)))}
    def prefix(split, length):
        if len(splits[split]) < length:
            raise ValueError(f"Requested window count exceeds the {split} split.")
        return [vocab.get(word, vocab["<unk>"]) for word in splits[split][:length]]
    fixture = dict(Dataset=dataset, Vocabulary=len(vocab), Hidden=hidden, Sequence=sequence, LocalBatch=local_batch,
                   Steps=steps, LearningRate=0.05, TrainTokens=prefix("train", steps * local_batch * 2 * sequence + 1),
                   ValidationTokens=prefix("valid", 4 * sequence + 1))
    layout = model_for(fixture)
    size = sum(part.numel() for part in layout.canonical_parts())
    rng = np.random.default_rng(1369)
    weights = rng.uniform(-1 / hidden**0.5, 1 / hidden**0.5, size).astype("<f4")
    weights.tofile(out / "initial.f32")
    (out / "fixture.json").write_text(json.dumps(fixture), encoding="utf-8")
    return fixture


class LstmModel(nn.Module):
    def __init__(self, fixture):
        super().__init__()
        h, v = fixture["Hidden"], fixture["Vocabulary"]
        self.embedding = nn.Embedding(v, h)
        self.lstm = nn.LSTM(h, h, num_layers=2, batch_first=True)
        self.decoder = nn.Linear(h, v)
        # AiDotNet has one trainable gate bias. Freeze the second PyTorch bias at zero.
        for layer in range(2):
            extra = getattr(self.lstm, f"bias_hh_l{layer}")
            extra.detach().zero_()
            extra.requires_grad_(False)

    def forward(self, tokens):
        output, _ = self.lstm(self.embedding(tokens))
        return self.decoder(output)

    def canonical_parts(self):
        yield self.embedding.weight
        for layer in range(2):
            for field in ("weight_ih", "weight_hh", "bias_ih"):
                gates = getattr(self.lstm, f"{field}_l{layer}").chunk(4)
                # LSTMLayer registers forget, input, cell, output in each of its three groups.
                for index in (1, 0, 2, 3):
                    yield gates[index]
        yield self.decoder.weight.T
        yield self.decoder.bias

    def group_sizes(self):
        hidden = self.embedding.embedding_dim
        recurrent = 8 * hidden**2 + 4 * hidden
        return {"embedding": self.embedding.weight.numel(), "lstm1": recurrent, "lstm2": recurrent,
                "decoder": self.decoder.weight.numel() + self.decoder.bias.numel()}


class DecoderBlock(nn.Module):
    def __init__(self, hidden):
        super().__init__()
        self.norm1, self.norm2 = nn.RMSNorm(hidden, eps=1e-6), nn.RMSNorm(hidden, eps=1e-6)
        self.q, self.k, self.v = (nn.Linear(hidden, hidden, bias=False) for _ in range(3))
        self.o = nn.Linear(hidden, hidden)
        self.up, self.down = nn.Linear(hidden, 2 * hidden), nn.Linear(2 * hidden, hidden)

    def forward(self, x):
        normed = self.norm1(x)
        batch, time_steps, width = x.shape
        q, k, v = (layer(normed).reshape(batch, time_steps, 2, width // 2).transpose(1, 2)
                   for layer in (self.q, self.k, self.v))
        attention = nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)
        x = x + self.o(attention.transpose(1, 2).reshape(batch, time_steps, width))
        return x + self.down(nn.functional.relu(self.up(self.norm2(x))))

    def canonical_parts(self):
        yield self.norm1.weight
        for layer in (self.q, self.k, self.v, self.o):
            yield layer.weight.T
        yield self.o.bias
        yield self.norm2.weight
        for layer in (self.up, self.down):
            yield layer.weight.T
            yield layer.bias


class TransformerModel(nn.Module):
    def __init__(self, fixture):
        super().__init__()
        h, v = fixture["Hidden"], fixture["Vocabulary"]
        self.embedding = nn.Embedding(v, h)
        positions = torch.arange(fixture["Sequence"])[:, None] * torch.exp(
            torch.arange(0, h, 2) * (-np.log(10000.0) / h))
        self.register_buffer("positions", torch.stack((positions.sin(), positions.cos()), -1).flatten(1))
        self.blocks = nn.ModuleList(DecoderBlock(h) for _ in range(6))
        self.decoder = nn.Linear(h, v)

    def forward(self, tokens):
        x = self.embedding(tokens) + self.positions[:tokens.shape[1]]
        for block in self.blocks:
            x = block(x)
        return self.decoder(x)

    def canonical_parts(self):
        yield self.embedding.weight
        for block in self.blocks:
            yield from block.canonical_parts()
        yield self.decoder.weight.T
        yield self.decoder.bias

    def group_sizes(self):
        return {"embedding": self.embedding.weight.numel(),
                **{f"block{i+1}": sum(p.numel() for p in block.parameters()) for i, block in enumerate(self.blocks)},
                "decoder": self.decoder.weight.numel() + self.decoder.bias.numel()}


def model_for(fixture):
    return TransformerModel(fixture) if fixture["Dataset"] == "wikitext" else LstmModel(fixture)


def load_initial(model, directory):
    initial = torch.from_numpy(np.fromfile(directory / "initial.f32", dtype="<f4"))
    offset = 0
    with torch.no_grad():
        for part in model.canonical_parts():
            count = part.numel()
            part.copy_(initial[offset:offset + count].reshape(part.shape))
            offset += count
    if offset != initial.numel():
        raise ValueError("Initial parameter layout mismatch.")


def torch_rank(rank, directory, cuda=False):
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    device = torch.device("cuda", rank) if cuda else torch.device("cpu")
    if cuda:
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = False
        torch.backends.cudnn.allow_tf32 = False
    store = dist.FileStore(str(directory / "rendezvous"), 2)
    dist.init_process_group("nccl" if cuda else "gloo", store=store, rank=rank, world_size=2)
    try:
        fixture = json.loads((directory / "fixture.json").read_text())
        schedule = json.loads((directory / "schedule.json").read_text())[rank]
        model = model_for(fixture)
        load_initial(model, directory)
        if cuda:
            model.to(device)
        optimizer = torch.optim.SGD(model.parameters(), lr=fixture["LearningRate"])
        windows = torch.tensor(fixture["TrainTokens"]).unfold(0, fixture["Sequence"] + 1, fixture["Sequence"])
        if cuda:
            torch.cuda.synchronize(device)
        dist.barrier()
        start = time.perf_counter_ns()
        ddp = nn.parallel.DistributedDataParallel(model, device_ids=[rank] if cuda else None)
        for rows in np.array(schedule).reshape(fixture["Steps"], fixture["LocalBatch"]):
            batch = windows[rows]
            if cuda:
                batch = batch.to(device)
            optimizer.zero_grad(set_to_none=True)
            logits = ddp(batch[:, :-1])
            nn.functional.cross_entropy(logits.flatten(0, 1), batch[:, 1:].reshape(-1)).backward()
            optimizer.step()
        if cuda:
            torch.cuda.synchronize(device)
        end = time.perf_counter_ns()
        with torch.no_grad():
            held_out = torch.tensor(fixture["ValidationTokens"][:-1], device=device).reshape(-1, fixture["Sequence"])
            logits = model(held_out)
            if cuda and (logits.device != device or any(p.device != device for p in model.parameters())):
                raise ValueError("PyTorch parameters and held-out logits must reside on the assigned CUDA device.")
            if fixture["Dataset"] == "wikitext":
                altered = held_out.clone()
                altered[:, -1] = (altered[:, -1] + 1) % fixture["Vocabulary"]
                if not torch.equal(logits[:, :-1], model(altered)[:, :-1]):
                    raise ValueError("A future token changed earlier Transformer predictions.")
            logits.cpu().numpy().astype("<f4").tofile(directory / f"torch-{rank}-logits.f32")
            weights = torch.cat([p.reshape(-1) for p in model.canonical_parts()])
            weights.cpu().numpy().astype("<f4").tofile(directory / f"torch-{rank}-weights.f32")
        (directory / f"torch-{rank}.json").write_text(json.dumps(dict(Rows=schedule, TrainStartTicks=start,
            TrainEndTicks=end, TicksPerSecond=1_000_000_000, Rank=rank, ProcessId=os.getpid(),
            CudaUuid=cuda_uuid(rank) if cuda else None)))
    finally:
        dist.destroy_process_group()


def cuda_uuid(rank):
    value = str(torch.cuda.get_device_properties(rank).uuid).removeprefix("GPU-")
    return "GPU-" + str(UUID(value))


def cuda_devices():
    if sys.platform != "linux" or not dist.is_nccl_available() or torch.cuda.device_count() != 2:
        raise ValueError("CUDA DDP requires Linux, NCCL, and exactly two visible CUDA devices.")
    devices = [cuda_uuid(rank) for rank in range(2)]
    if len(set(devices)) != 2:
        raise ValueError("Two different CUDA UUIDs are required.")
    return devices


def run_rank_processes(dataset, dll, out, env, devices, port):
    workers = []
    started = time.perf_counter()
    try:
        for rank in range(2):
            device = "cuda" if devices else "cpu"
            worker_env = dict(env, CUDA_VISIBLE_DEVICES=devices[rank]) if devices else env
            command = ["dotnet", dll, f"--ddp-{dataset}-rank", out, str(rank), str(port), "--device", device]
            workers.append(subprocess.Popen(command, env=worker_env))
        while any(p.poll() is None for p in workers):
            if any(p.returncode not in (None, 0) for p in workers):
                raise RuntimeError("An AiDotNet training worker failed.")
            if time.perf_counter() - started >= 300:
                raise TimeoutError("AiDotNet training workers exceeded five minutes.")
            time.sleep(0.01)
        if any(p.returncode != 0 for p in workers):
            raise RuntimeError("An AiDotNet training worker failed.")
        return time.perf_counter() - started
    finally:
        for worker in workers:
            if worker.poll() is None:
                worker.kill()
        for worker in workers:
            worker.wait()


def compare(dataset, data, dll, out, steps, hidden, sequence, local_batch, device="cpu", master_port=29500):
    if min(steps, hidden, sequence, local_batch) < 1:
        raise ValueError("All workload dimensions must be positive.")
    cuda = device == "cuda"
    devices = cuda_devices() if cuda else []
    if cuda and not 1 <= master_port <= 65534:
        raise ValueError("The TCP base port must leave room for both ranks.")
    out.mkdir(parents=True, exist_ok=False)
    if dataset == "wikitext" and hidden % 2:
        raise ValueError("Two attention heads require an even model width.")
    if dataset == "wikitext" and sequence < 2:
        raise ValueError("The causality control requires at least two input positions.")
    fixture = write_fixture(dataset, data, out, steps, hidden, sequence, local_batch)
    env = dict(os.environ, AIDOTNET_DISABLE_GPU="1", AIDOTNET_CPU_THREADS="1", OMP_NUM_THREADS="1",
               OPENBLAS_NUM_THREADS="1", MKL_NUM_THREADS="1")
    if cuda:
        env.pop("AIDOTNET_DISABLE_GPU")
        env.update(CUDA_VISIBLE_DEVICES=",".join(devices), CUBLAS_WORKSPACE_CONFIG=":4096:8", NVIDIA_TF32_OVERRIDE="0",
                   AIDOTNET_DIRECTGPU_BACKENDS="cuda")
    binaries = [dll, dll.with_name("AiDotNet.dll")]
    if cuda:
        binaries.append(dll.with_name("AiDotNet.Tensors.dll"))
    initial_hashes = [digest(path) for path in binaries]
    def run_arm(run):
        if [digest(path) for path in binaries] != initial_hashes:
            raise ValueError("Benchmark binaries changed before the paired run.")
        elapsed = run()
        if [digest(path) for path in binaries] != initial_hashes:
            raise ValueError("Benchmark binaries changed during the paired run.")
        return elapsed
    cold = {"aidotnet": run_arm(lambda: run_rank_processes(dataset, dll, out, env, devices, master_port)
                               if cuda else timed(["dotnet", dll, f"--ddp-{dataset}-cpu", out], env))}
    def ranks(name):
        return [json.loads((out / f"{name}-{r}.json").read_text()) for r in range(2)]
    schedule = [r["Rows"] for r in ranks("aidotnet")]
    per_rank = local_batch * steps
    if [len(rows) for rows in schedule] != [per_rank] * 2 or sorted(schedule[0] + schedule[1]) != list(range(2 * per_rank)):
        raise ValueError("The two AiDotNet ranks did not consume each training window exactly once.")
    (out / "schedule.json").write_text(json.dumps(schedule))
    cold["torch"] = run_arm(lambda: timed([sys.executable, Path(__file__).resolve(),
                                          "--torch-launch-cuda" if cuda else "--torch-launch", out], env))
    if cuda:
        for name in cold:
            records = ranks(name)
            if ([r["CudaUuid"] for r in records] != devices or [r["Rank"] for r in records] != [0, 1]
                    or len({r["ProcessId"] for r in records}) != 2):
                raise ValueError(f"{name} did not train in separate processes on the assigned CUDA devices.")
        if any(r["TrainingKernelLaunches"] <= 0 or not r["DeviceOutput"] for r in ranks("aidotnet")):
            raise ValueError("An AiDotNet rank lacks training dispatch or held-out device residency evidence.")
    error, losses, training = {}, {}, {}
    initial = np.fromfile(out / "initial.f32", dtype="<f4")
    group_sizes = model_for(fixture).group_sizes()
    parameter_groups = np.cumsum([0, *group_sizes.values()])
    targets = torch.tensor(fixture["ValidationTokens"][1:])
    for field in ("weights", "logits"):
        arrays = []
        for name in ("aidotnet", "torch"):
            files = [out / f"{name}-{r}-{field}.f32" for r in range(2)]
            if digest(files[0]) != digest(files[1]):
                raise ValueError(f"{name} replicas diverged on {field}.")
            array = torch.from_numpy(np.fromfile(files[0], dtype="<f4"))
            if not torch.isfinite(array).all():
                raise ValueError(f"{name} produced non-finite {field}.")
            arrays.append(array)
            if field == "weights":
                if array.numel() != len(initial):
                    raise ValueError(f"{name} returned an incomplete parameter vector.")
                for group, begin, end in zip(group_sizes, parameter_groups, parameter_groups[1:]):
                    if np.array_equal(array[begin:end].numpy(), initial[begin:end]):
                        raise ValueError(f"{name} did not update the {group} parameters.")
            if field == "logits":
                losses[name] = nn.functional.cross_entropy(array.reshape(-1, fixture["Vocabulary"]), targets).item()
        torch.testing.assert_close(*arrays)
        error[field] = (arrays[0] - arrays[1]).abs().max().item()
    for name in cold:
        records = ranks(name)
        training[name] = max(r["TrainEndTicks"] / r["TicksPerSecond"] for r in records) - min(
            r["TrainStartTicks"] / r["TicksPerSecond"] for r in records)
    source, _, digests = DATASETS[dataset]
    receipt = dict(dataset_source=source, dataset_sha256=digests, cpu_threads_per_rank=1, ranks=2,
                   torch_version=torch.__version__, backends={"aidotnet": "InMemoryCommunicationBackend/DDP", "torch": "gloo/DDP"},
                   fixture_sha256=digest(out / "fixture.json"), initial_sha256=digest(out / "initial.f32"),
                   schedule_sha256=digest(out / "schedule.json"), benchmark_sha256=initial_hashes[0],
                   aidotnet_sha256=initial_hashes[1], hidden=hidden, sequence=sequence,
                   local_batch=local_batch, vocabulary=fixture["Vocabulary"], updates=steps, held_out_tokens=len(targets),
                   maximum_absolute_error=error, validation_cross_entropy=losses, training_seconds=training, cold_process_seconds=cold)
    if cuda:
        receipt.update(device="cuda", gpu_uuids=devices, cuda_version=torch.version.cuda,
                       nccl_version=torch.cuda.nccl.version(), torch_executable=sys.executable,
                       tensors_sha256=initial_hashes[2],
                       backends={"aidotnet": "GlooCommunicationBackend/DDP", "torch": "NCCL/DDP"},
                       processes_per_runtime=2,
                       aidotnet_training_kernel_launches=[r["TrainingKernelLaunches"] for r in ranks("aidotnet")])
    (out / "comparison.json").write_text(json.dumps(receipt, indent=2))


def run_cli(dataset):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(f"--{dataset}-dir", dest="data", type=Path, required=True,
                        help=f"Training and validation files from {DATASETS[dataset][0]}")
    parser.add_argument("--aidotnet-dll", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--steps", type=int, default=10)
    parser.add_argument("--hidden", type=int, default=32)
    parser.add_argument("--sequence", type=int, default=20)
    parser.add_argument("--local-batch", type=int, default=4)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu",
                        help="CUDA uses two Linux worker processes per runtime, one per visible GPU.")
    parser.add_argument("--master-port", type=int, default=29500, help="First of two AiDotNet TCP ports on localhost.")
    args = parser.parse_args()
    compare(dataset, args.data, args.aidotnet_dll.resolve(), args.output.resolve(), args.steps, args.hidden,
            args.sequence, args.local_batch, args.device, args.master_port)


if __name__ == "__main__" and len(sys.argv) == 3 and sys.argv[1] in ("--torch-launch", "--torch-launch-cuda"):
    mp.spawn(torch_rank, args=(Path(sys.argv[2]), sys.argv[1] == "--torch-launch-cuda"), nprocs=2)
