"""BidirectionalLayer references: torch.nn.GRU, LSTM and RNN with bidirectional=True, float64 on CPU.

  gru_final   the GRU's final state of each direction
  gru, lstm   every step
  rnn         every step, time-major as AiDotNet's RecurrentLayer reads it

Each case has both ways of merging: the sum of the two directions, and the two stacked in front. For each there are the
output, and the loss (mean squared error against the target) and the weights after one SGD step (lr 0.1).
torch's cells have no bias here; AiDotNet's are set to 0 and are not compared. Weights are recorded per direction, forward
first, in AiDotNet's parameter order. Default: verify; --write regenerates the fixture.
"""
import argparse
import json
import sys

import torch
from torch import nn

FIXTURE = "tests/AiDotNet.Tests/NeuralNetworks/ReferenceData/bidirectional_layer_reference.json"
LEARNING_RATE = 0.1
BATCH, STEPS, INPUTS, HIDDEN = 3, 4, 2, 3
# AiDotNet's gate order within torch's stacked weights: GRU update, reset, candidate; LSTM forget, input, cell, output.
GATES = {nn.GRU: (1, 0, 2), nn.LSTM: (1, 0, 2, 3), nn.RNN: (0,)}
torch.set_default_dtype(torch.float64)


def recorded(cell):
    order = GATES[type(cell)]
    return [
        torch.cat([
            getattr(cell, name + suffix).chunk(len(order))[gate].reshape(-1)
            for name in ("weight_ih_l0", "weight_hh_l0") for gate in order
        ]).tolist()
        for suffix in ("", "_reverse")
    ]


def output(cell, x, final, stacked):
    states, last = cell(x)
    forward, backward = (last[0], last[1]) if final else (states[..., :HIDDEN], states[..., HIDDEN:])
    return torch.stack([forward, backward]) if stacked else forward + backward


def case(generator, kind, final):
    batch_first = kind is not nn.RNN
    cell = kind(INPUTS, HIDDEN, batch_first=batch_first, bidirectional=True, bias=False)
    start = {name: torch.rand(value.shape, generator=generator) * 1.6 - 0.8 for name, value in cell.named_parameters()}
    x = torch.randn(*((BATCH, STEPS) if batch_first else (STEPS, BATCH)), INPUTS, generator=generator)
    result = {"input": x.flatten().tolist(), "input_shape": list(x.shape)}
    for merge in ("sum", "stack"):
        cell.load_state_dict(start)
        cell.zero_grad()
        result["weights"] = recorded(cell)
        y = output(cell, x, final, merge == "stack")
        target = torch.randn(y.shape, generator=generator)
        loss = nn.functional.mse_loss(y, target)
        loss.backward()
        with torch.no_grad():
            for value in cell.parameters():
                value -= LEARNING_RATE * value.grad
        result[merge] = {
            "shape": list(y.shape), "output": y.flatten().tolist(), "target": target.flatten().tolist(),
            "loss": loss.item(), "updated": recorded(cell),
        }
    return result


def build():
    generator = torch.Generator().manual_seed(1997)
    return {
        "learning_rate": LEARNING_RATE,
        "gru_final": case(generator, nn.GRU, True),
        "gru": case(generator, nn.GRU, False),
        "lstm": case(generator, nn.LSTM, False),
        "rnn": case(generator, nn.RNN, False),
    }


def same(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return abs(a - b) <= 1e-12 * max(1.0, abs(a))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    result = build()
    if parser.parse_args().write:
        with open(FIXTURE, "w", encoding="utf-8", newline="\n") as file:
            json.dump(result, file, allow_nan=False)
        return 0
    with open(FIXTURE, encoding="utf-8") as file:
        ok = same(json.load(file), result)
    print("ok" if ok else "the fixture differs")
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
