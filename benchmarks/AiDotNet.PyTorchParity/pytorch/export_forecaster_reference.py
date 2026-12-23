"""Writes what the PyTorch twins of the five forecasting rows compute, for ForecasterPyTorchParityTests.cs.

Each twin runs at the benchmark's size in double precision, without dropout, on weights and data from a number stream both
sides generate, so no weights are stored. The file holds, per model:

    tensor    <values> <center> <width>: a weight tensor, filled with center + width * u, u uniform in [-1, 1] from the stream.
              Tensors come in AiDotNet's parameter order and layout (a dense weight is [inputs, outputs]).
    loss      the training loss at these weights
    forecast  the forecast at these weights
    sgd       <norm> <sketch> of every tensor's change after one plain gradient step at rate 1, clipped at norm 1
    adamw     the same after one step of the row's AdamW, clipped at norm 1; every digest is one number per tensor
    trained   the forecast after the AdamW step

A sketch is the inner product with further numbers of the stream, so it changes when any single value does.

Usage: python export_forecaster_reference.py  (writes tests/AiDotNet.Tests/UnitTests/Finance/ReferenceData/forecaster_twins.txt)
"""

from __future__ import annotations

import copy
import math
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

import benchmark

OUTPUT = Path(__file__).resolve().parents[3] / "tests/AiDotNet.Tests/UnitTests/Finance/ReferenceData/forecaster_twins.txt"
MODELS = ("patchtst", "tsmixer", "wavenet", "deepstate", "tft")
BATCH = 2
SAMPLING_SEED = 7


class Stream:
    """The Lehmer generator x = 48271 x mod (2^31 - 1), as uniform numbers in [-1, 1]."""

    def __init__(self) -> None:
        self.state = 1

    def next(self, count: int) -> torch.Tensor:
        values, state = [0.0] * count, self.state
        for i in range(count):
            state = state * 48271 % 2147483647
            values[i] = 2.0 * state / 2147483647 - 1.0
        self.state = state
        return torch.tensor(values, dtype=torch.float64)


class DotNetRandom:
    """System.Random with a seed (Knuth's subtractive generator), which WaveNet's sampled paths draw from."""

    def __init__(self, seed: int) -> None:
        self.table = [0] * 56
        previous, current = 161803398 - abs(seed), 1
        self.table[55] = previous
        for i in range(1, 55):
            at = 21 * i % 55
            self.table[at] = current
            current = previous - current
            if current < 0:
                current += 2147483647
            previous = self.table[at]
        for _ in range(4):
            for i in range(1, 56):
                n = i + 30
                if n >= 55:
                    n -= 55
                self.table[i] -= self.table[1 + n]
                if self.table[i] < 0:
                    self.table[i] += 2147483647
        self.at, self.other = 0, 21

    def next_double(self) -> float:
        self.at = self.at % 55 + 1
        self.other = self.other % 55 + 1
        value = self.table[self.at] - self.table[self.other]
        if value == 2147483647:
            value -= 1
        if value < 0:
            value += 2147483647
        self.table[self.at] = value
        return value * (1.0 / 2147483647)


def build(name: str) -> nn.Module:
    return {
        "patchtst": lambda: benchmark.PatchTstForecaster(dropout=0.0),
        "tsmixer": lambda: benchmark.TSMixerForecaster(dropout=0.0),
        "wavenet": benchmark.WaveNetForecaster,
        "deepstate": lambda: benchmark.DeepStateForecaster(zoneout=0.0),
        "tft": lambda: benchmark.TftForecaster(dropout=0.0),
    }[name]()


def tensors(name: str, model: nn.Module) -> list[tuple[torch.Tensor, str]]:
    """The trainable tensors in AiDotNet's order, each a "map" (stored transposed), a "gain" or "plain"."""

    def dense(*modules: nn.Module) -> list[tuple[torch.Tensor, str]]:
        return [entry for m in modules for entry in ([(m.weight, "map")] + ([] if m.bias is None else [(m.bias, "plain")]))]

    def norm(m: nn.Module) -> list[tuple[torch.Tensor, str]]:
        return [(m.weight, "gain"), (m.bias, "plain")]

    def gate(m: nn.Module) -> list[tuple[torch.Tensor, str]]:
        return dense(m.value, m.gate) + norm(m.norm)

    def residual(m: nn.Module) -> list[tuple[torch.Tensor, str]]:
        return ([] if m.skip is None else dense(m.skip)) + dense(m.dense1, m.dense2) + gate(m.out)

    result: list[tuple[torch.Tensor, str]] = []
    if name == "patchtst":
        result += dense(model.W_P)
        for layer in model.layers:
            result += dense(layer.W_Q, layer.W_K, layer.W_V, layer.to_out) + norm(layer.norm_attn)
            result += dense(layer.ff[0], layer.ff[3]) + norm(layer.norm_ffn)
        return result + dense(model.head) + [(model.W_pos, "plain")]
    if name == "tsmixer":
        for block in model.blocks:
            result += norm(block["time_norm"]) + dense(block["time"]) + norm(block["feature_norm"])
            result += dense(block["wide"], block["narrow"])
        return result + dense(model.temporal) + [(model.gain, "gain"), (model.offset, "plain")]
    if name == "wavenet":
        result += dense(model.project)
        for block in model.blocks:
            for part in ("filter", "gate"):
                result += [(block[part].weight, "kernel"), (block[part].bias, "plain")]
            result += dense(*(block[part] for part in ("skip", "residual") if part in block))
        return result + dense(model.out1, model.out2)
    if name == "deepstate":
        for lstm in model.rnn:
            result += [(lstm.weight_ih_l0, "map"), (lstm.bias_ih_l0, "plain"), (lstm.weight_hh_l0, "map"), (lstm.bias_hh_l0, "plain")]
        return result + dense(model.innovation, model.noise, model.residual, model.prior_mean, model.prior_variance)
    result += dense(*model.embeddings) + residual(model.selection)
    for part in [*model.variables, model.future]:
        result += residual(part)
    for lstm in (model.encoder, model.decoder):
        result += [(lstm.weight_ih_l0, "map"), (lstm.bias_ih_l0, "plain"), (lstm.weight_hh_l0, "map")]
    result += gate(model.lstm_gate) + residual(model.enrichment)
    result += dense(model.query, model.key, model.value, model.attention_out)
    return result + gate(model.attention_gate) + residual(model.feed_forward) + gate(model.output_gate) + dense(model.output)


def stored(tensor: torch.Tensor, kind: str) -> torch.Tensor:
    """The tensor's values in AiDotNet's order."""
    return (tensor.detach().flatten(1).t() if kind == "map" else tensor.detach()).reshape(-1).clone()


def fill(tensor: torch.Tensor, kind: str, values: torch.Tensor) -> None:
    with torch.no_grad():
        if kind == "map":
            tensor.copy_(values.view(-1, tensor.shape[0]).t().reshape(tensor.shape))
        else:
            tensor.copy_(values.view_as(tensor))


def step(name: str, model: nn.Module, x: torch.Tensor, y: torch.Tensor, optimizer_type) -> tuple[float, list[torch.Tensor]]:
    """One training step as benchmark.py takes it. Returns the loss and every tensor's change."""
    entries = tensors(name, model)
    before = [stored(*entry) for entry in entries]
    trainable = [p for p in model.parameters() if p.requires_grad]
    optimizer = optimizer_type(trainable)
    model.train()
    loss = model(x, y) if getattr(model, "loss_from_forward", False) else F.mse_loss(model(x), y)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(trainable, 1.0)
    optimizer.step()
    return loss.item(), [stored(*entry) - old for entry, old in zip(entries, before)]


def forecast(model: nn.Module, x: torch.Tensor) -> torch.Tensor:
    if isinstance(model, benchmark.WaveNetForecaster):
        # Every series has its own generator with the same seed; each step draws one number per path.
        draws = DotNetRandom(SAMPLING_SEED)
        row = torch.tensor([[draws.next_double() for _ in range(model.samples)] for _ in range(benchmark.TS_HORIZON)])
        model.uniforms = row.repeat(1, x.shape[0] * x.shape[2])
    with torch.no_grad():
        return model.eval()(x).reshape(-1)


def reference(name: str) -> dict[str, list]:
    stream = Stream()
    model = build(name)
    entries, described = tensors(name, model), []
    assert {id(t) for t, _ in entries} == {id(p) for p in model.parameters() if p.requires_grad}, name
    for tensor, kind in entries:
        fan_in = tensor[0].numel() if kind in ("map", "kernel") else 0
        center, width = (0.0, 1 / math.sqrt(fan_in)) if fan_in else (1.0, 0.1) if kind == "gain" else (0.0, 0.1)
        fill(tensor, kind, center + width * stream.next(tensor.numel()))
        described.append((tensor.numel(), center, width))

    def series(steps: int) -> torch.Tensor:
        shape = (BATCH, steps, benchmark.TS_CHANNELS)
        return (1.0 + 0.5 * stream.next(math.prod(shape))).view(shape)

    x, y = series(benchmark.TS_LOOKBACK), series(benchmark.TS_HORIZON)
    settings = model.optimizer_settings
    plain, trained = copy.deepcopy(model), copy.deepcopy(model)
    loss, plain_change = step(name, plain, x, y, lambda p: torch.optim.SGD(p, lr=1.0))
    _, trained_change = step(name, trained, x, y, lambda p: torch.optim.AdamW(p, **settings))
    probes = [stream.next(change.numel()) for change in plain_change]

    def digest(changes: list[torch.Tensor]) -> list[tuple[float, float]]:
        return [(change.norm().item(), torch.dot(change, probe).item()) for change, probe in zip(changes, probes)]

    return {"tensor": described, "loss": [loss], "forecast": forecast(model, x).tolist(), "sgd": digest(plain_change),
            "adamw": digest(trained_change), "trained": forecast(trained, x).tolist()}


def main() -> None:
    torch.set_default_dtype(torch.float64)
    lines = []
    for name in MODELS:
        lines.append(f"model {name}")
        for key, rows in reference(name).items():
            for row in rows:
                lines.append(" ".join([key, *(repr(value) for value in (row if isinstance(row, tuple) else (row,)))]))
        print(name, flush=True)
    OUTPUT.write_text("\n".join(lines) + "\n", encoding="utf-8", newline="\n")


if __name__ == "__main__":
    main()
