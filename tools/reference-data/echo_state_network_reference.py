"""Reference values for EchoStateNetworkPaperTests: Jaeger 2001 written out in numpy, with leaky units.

Row vectors: x(t) = (1 - a) x(t-1) + a tanh(u(t) W_in + b + x(t-1) W), x(0) = 0 for every sequence, and the readout
[W_out; bias] = (X'X + lambda I)^-1 X'Y over the states after the warm-up, each followed by a constant 1.
Default: verify; --write: regenerate tests/AiDotNet.Tests/UnitTests/NeuralNetworks/ReferenceData/echo_state_network_reference.json.
"""
import json
import sys

import numpy as np

FIXTURE = "tests/AiDotNet.Tests/UnitTests/NeuralNetworks/ReferenceData/echo_state_network_reference.json"
INPUTS, RESERVOIR, OUTPUTS, BATCH, STEPS, WARMUP = 2, 8, 2, 2, 30, 4
LEAK, RIDGE = 0.3, 1e-3

w_in = 0.4 * np.sin(1.3 * np.arange(INPUTS * RESERVOIR)).reshape(INPUTS, RESERVOIR)
w = np.sin(2.1 * np.arange(RESERVOIR * RESERVOIR) + 0.5).reshape(RESERVOIR, RESERVOIR)
w *= 0.9 / np.abs(np.linalg.eigvals(w)).max()
bias = 0.1 * np.cos(np.arange(RESERVOIR))
time = np.arange(BATCH * (STEPS + 1)).reshape(BATCH, STEPS + 1)
series = np.stack([np.sin(0.4 * time), np.cos(0.17 * time * (1 + 0.01 * time))], axis=2)
inputs, targets = series[:, :-1], series[:, 1:]

states = np.zeros((BATCH, STEPS, RESERVOIR))
for b in range(BATCH):
    x = np.zeros(RESERVOIR)
    for t in range(STEPS):
        x = (1 - LEAK) * x + LEAK * np.tanh(inputs[b, t] @ w_in + bias + x @ w)
        states[b, t] = x


def fit(y):
    kept = states[:, WARMUP:].reshape(-1, RESERVOIR)
    design = np.hstack([kept, np.ones((len(kept), 1))])
    return np.linalg.solve(design.T @ design + RIDGE * np.eye(RESERVOIR + 1), design.T @ y[:, WARMUP:].reshape(-1, OUTPUTS))


readout = fit(targets)
all_states = states.reshape(-1, RESERVOIR)
predictions = np.hstack([all_states, np.ones((len(all_states), 1))]) @ readout
bounded = fit(np.arctanh(0.9 * targets))
result = {
    "inputWeights": w_in.reshape(-1).tolist(),
    "reservoirWeights": w.reshape(-1).tolist(),
    "reservoirBias": bias.tolist(),
    "inputs": inputs.reshape(-1).tolist(),
    "targets": targets.reshape(-1).tolist(),
    "states": all_states.reshape(-1).tolist(),
    "outputWeights": readout[:-1].reshape(-1).tolist(),
    "outputBias": readout[-1].tolist(),
    "predictions": predictions.reshape(-1).tolist(),
    "tanhPredictions": np.tanh(np.hstack([all_states, np.ones((len(all_states), 1))]) @ bounded).reshape(-1).tolist(),
}
if "--write" in sys.argv:
    with open(FIXTURE, "w", encoding="utf-8", newline="\n") as f:
        json.dump(result, f)
else:
    with open(FIXTURE, encoding="utf-8") as f:
        saved = json.load(f)
    for key, value in result.items():
        np.testing.assert_allclose(saved[key], value, rtol=1e-9, atol=1e-10, err_msg=key)
    print("matches")
