"""LSTM and GRU network references: torch.nn.LSTM and torch.nn.GRU with a linear output layer, float64 on CPU.

  lstm        layers of 5 and 4 units, the last step, squared error
  lstm_both   the same in both directions, every step, cross-entropy
  lstm_gates  a cell written out here with another activation in each place (torch.nn has none), the last step
  gru, gru_both, gru_gates   the same for GRUs; gru_both keeps both final states

torch gives every gate an input and a recurrent bias that are only added together, and AiDotNet has their sum. The recurrent
ones are therefore 0 here and do not train, except the GRU candidate's, which the reset gate scales. Weights are recorded per
layer in AiDotNet's parameter order. Each case has the prediction, and the loss and weights of one SGD step (lr 0.1).
Default: verify; --write regenerates the fixture.
"""
import argparse
import json
import sys

import torch
from torch import nn

FIXTURE = "tests/AiDotNet.Tests/NeuralNetworks/ReferenceData/recurrent_network_reference.json"
LEARNING_RATE = 0.1
BATCH, STEPS, INPUTS, OUTPUTS, SIZES = 3, 6, 4, 3, (5, 4)
torch.set_default_dtype(torch.float64)


class GatedLstm(nn.LSTM):
    """nn.LSTM's cell with ReLU, tanh, sigmoid and SiLU in unusual places."""

    def forward(self, x):
        h = c = x.new_zeros(x.shape[0], self.hidden_size)
        out = []
        for step in x.unbind(1):
            i, f, g, o = (step @ self.weight_ih_l0.T + self.bias_ih_l0 + h @ self.weight_hh_l0.T).chunk(4, 1)
            c = torch.relu(f) * c + torch.tanh(i) * torch.sigmoid(g)
            h = nn.functional.silu(o) * torch.sigmoid(c)
            out.append(h)
        return torch.stack(out, 1), None


class GatedGru(nn.GRU):
    """nn.GRU's cell with a tanh in the gates and a sigmoid for the candidate."""

    def forward(self, x):
        h = x.new_zeros(x.shape[0], self.hidden_size)
        out = []
        for step in x.unbind(1):
            ir, iz, i_n = (step @ self.weight_ih_l0.T + self.bias_ih_l0).chunk(3, 1)
            hr, hz, hn = (h @ self.weight_hh_l0.T + self.bias_hh_l0).chunk(3, 1)
            r, z = torch.tanh(ir + hr), torch.tanh(iz + hz)
            h = z * h + (1 - z) * torch.sigmoid(i_n + r * hn)
            out.append(h)
        return torch.stack(out, 1), None


class Network(nn.Module):
    def __init__(self, kind, both, every):
        super().__init__()
        self.both, self.every = both, every
        widths = [INPUTS] + [size * (2 if both else 1) for size in SIZES]
        self.cells = nn.ModuleList(
            kind(width, size, batch_first=True, bidirectional=both) for width, size in zip(widths, SIZES))
        self.head = nn.Linear(widths[-1], OUTPUTS)

    def forward(self, x):
        for cell in self.cells:
            x, _ = cell(x)
        if not self.every:
            half = SIZES[-1]
            x = torch.cat([x[:, -1, :half], x[:, 0, half:]], 1) if self.both else x[:, -1]
        return self.head(x)


def trains_recurrent_bias(cell):
    """Which entries of bias_hh train: a GRU's candidate part."""
    keep = torch.zeros_like(cell.bias_hh_l0)
    if isinstance(cell, nn.GRU):
        keep[2 * cell.hidden_size:] = 1
    return keep


def recorded(model):
    result = []
    for cell in model.cells:
        flat = []
        for suffix in ("_l0", "_l0_reverse")[: 2 if model.both else 1]:
            ih, hh, bias, recurrent = (getattr(cell, name + suffix) for name in ("weight_ih", "weight_hh", "bias_ih", "bias_hh"))
            if isinstance(cell, nn.LSTM):
                order = [1, 0, 2, 3]  # torch: input, forget, cell, output
                parts = [p.chunk(4)[i] for p in (ih, hh, bias) for i in order]
            else:
                order = [1, 0, 2]  # torch: reset, update, candidate
                parts = [p.chunk(3)[i] for p in (ih, hh, bias) for i in order] + [recurrent.chunk(3)[2]]
            flat += torch.cat([p.reshape(-1) for p in parts]).tolist()
        result.append(flat)
    result.append(torch.cat([model.head.weight.T.reshape(-1), model.head.bias]).tolist())
    return result


def case(generator, kind, both, every, classes):
    model = Network(kind, both, every)
    with torch.no_grad():
        for value in model.parameters():
            value.copy_(torch.rand(value.shape, generator=generator) * 1.6 - 0.8)
        for cell in model.cells:
            for name, value in cell.named_parameters():
                if name.startswith("bias_hh"):
                    value.mul_(trains_recurrent_bias(cell))
    x = torch.randn(BATCH, STEPS, INPUTS, generator=generator)
    shape = (BATCH, STEPS) if every else (BATCH,)
    result = {"input": x.flatten().tolist(), "weights": recorded(model)}
    scores = model(x)
    if classes:
        labels = torch.randint(0, OUTPUTS, shape, generator=generator)
        target = nn.functional.one_hot(labels, OUTPUTS).double()
        loss = nn.functional.cross_entropy(scores.reshape(-1, OUTPUTS), labels.reshape(-1))
        result["prediction"] = scores.softmax(-1).flatten().tolist()
    else:
        target = torch.randn(*shape, OUTPUTS, generator=generator)
        loss = nn.functional.mse_loss(scores, target)
        result["prediction"] = scores.flatten().tolist()
    loss.backward()
    with torch.no_grad():
        for cell in model.cells:
            for name, value in cell.named_parameters():
                if name.startswith("bias_hh") and value.grad is not None:
                    value.grad.mul_(trains_recurrent_bias(cell))
        for value in (value for value in model.parameters() if value.grad is not None):
            value -= LEARNING_RATE * value.grad
    result.update(target=target.flatten().tolist(), loss=loss.item(), updated=recorded(model))
    return result


def build():
    generator = torch.Generator().manual_seed(1997)
    result = {"learning_rate": LEARNING_RATE}
    for name, plain, gated in (("lstm", nn.LSTM, GatedLstm), ("gru", nn.GRU, GatedGru)):
        result[name] = case(generator, plain, both=False, every=False, classes=False)
        result[name + "_both"] = case(generator, plain, both=True, every=name == "lstm", classes=True)
        result[name + "_gates"] = case(generator, gated, both=False, every=False, classes=False)
    return result


def same(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return abs(a - b) <= 1e-12 * max(1.0, abs(a))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    built = json.loads(json.dumps(build()))
    if parser.parse_args().write:
        with open(FIXTURE, "w", newline="\n") as f:
            json.dump(built, f, separators=(",", ":"))
            f.write("\n")
    else:
        with open(FIXTURE) as f:
            sys.exit(0 if same(json.load(f), built) else "the fixture differs")
