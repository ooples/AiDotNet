"""Reference values for the neural anomaly detectors, from PyTorch and PyOD on the CPU.

network: a small network's weights, statistics and outputs before and after ten Adam steps on given batches, in double
precision and without dropout, so that every number is reproducible.
detectors: mean and standard deviation over random seeds of PyOD's scores and threshold, with its defaults and with other
options. Random numbers differ between the programs, so the tests compare these distributions.

Usage: python -I anomaly_neural.py   (torch, pyod; versions are recorded in the file)
"""
import json
import os

import numpy as np
import pyod
import torch
from pyod.models.auto_encoder import AutoEncoder
from pyod.utils.torch_utility import LinearBlock

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FIXTURE = os.path.join(ROOT, "tests", "AiDotNet.Tests", "UnitTests", "AnomalyDetection", "ReferenceData",
                       "anomaly_neural_reference.json")
SEEDS = 40


def numbers(values):
    return [float(v) for v in np.asarray(values, dtype=float).ravel()]


def weights(blocks):
    """The order of DenseNetwork: per block weights by input then output, biases, scales, shifts."""
    parts = []
    for block in blocks:
        linear = block.linear if isinstance(block, LinearBlock) else block
        parts += [linear.weight.T, linear.bias]
        if isinstance(block, LinearBlock) and block.batch_norm:
            parts += [block.bn.weight, block.bn.bias]
    return numbers(torch.cat([p.detach().reshape(-1) for p in parts]))


def statistics(blocks):
    parts = [t for b in blocks if isinstance(b, LinearBlock) and b.batch_norm for t in (b.bn.running_mean, b.bn.running_var)]
    return numbers(torch.cat(parts)) if parts else []


def network_case(activation, decay):
    torch.manual_seed(3)
    blocks = [LinearBlock(4, 6, activation_name=activation, batch_norm=True), LinearBlock(6, 3, activation_name=activation),
              torch.nn.Linear(3, 4)]
    model = torch.nn.Sequential(*blocks).double()
    x = torch.from_numpy(np.random.default_rng(5).normal(size=(16, 4)).round(6))
    case = {"activation": activation, "weightDecay": decay, "rows": numbers(x), "weights": weights(blocks)}
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=decay)
    losses = []
    for step in range(10):
        batch = x[8 * (step % 2):8 * (step % 2) + 8].clone().requires_grad_(True)
        optimizer.zero_grad()
        loss = torch.nn.functional.mse_loss(model(batch), batch.detach())
        loss.backward()
        if step == 0:
            case["inputGradient"] = numbers(batch.grad)
        optimizer.step()
        losses.append(loss.item())
    model.eval()
    case.update(losses=losses, trainedWeights=weights(blocks), statistics=statistics(blocks), output=numbers(model(x).detach()))
    return case


def dataset():
    rng = np.random.default_rng(11)
    factors = rng.normal(size=(300, 2))
    x = factors @ rng.normal(size=(2, 6)) + 0.1 * rng.normal(size=(300, 6))
    x = (x * np.array([1, 10, 0.1, 1, 5, 2]) + np.array([0, 100, 0, -3, 0, 1])).round(6)
    q = x[:4].copy()
    q[1, 1] += 30
    q[2, 2] -= 0.5
    q[3] = x.mean(0)
    return x, q.round(6)


def detector_case(name, create, x, q):
    scores, cuts = [], []
    for seed in range(SEEDS):
        model = create(seed).fit(x)
        scores.append(model.decision_function(q))
        cuts.append(model.threshold_)
    scores = np.array(scores, dtype=float)
    return {"detector": name[0], "option": name[1], "seeds": SEEDS, "means": numbers(scores.mean(0)),
            "deviations": numbers(scores.std(0, ddof=1)), "threshold": float(np.mean(cuts)),
            "thresholdDeviation": float(np.std(cuts, ddof=1))}


def build():
    x, q = dataset()
    common = {"verbose": 0, "device": "cpu"}
    return {
        "versions": {"torch": torch.__version__, "pyod": pyod.version.__version__},
        "network": [network_case(a, d) for a, d in (("relu", 0.0), ("tanh", 0.05), ("elu", 1e-5), ("leaky_relu", 0.0))],
        "columns": x.shape[1], "train": numbers(x), "query": numbers(q),
        "detectors": [
            detector_case(("AutoencoderDetector", "default"), lambda s: AutoEncoder(random_state=s, **common), x, q),
            detector_case(("AutoencoderDetector", "options"), lambda s: AutoEncoder(
                random_state=s, hidden_neuron_list=[16, 2], epoch_num=20, lr=0.005, batch_size=50, batch_norm=False,
                hidden_activation_name="tanh", dropout_rate=0.0, optimizer_params={"weight_decay": 1e-3},
                contamination=0.05, **common), x, q),
        ],
    }


if __name__ == "__main__":
    torch.set_num_threads(2)
    with open(FIXTURE, "w", encoding="utf-8", newline="\n") as file:
        json.dump(build(), file, separators=(",", ":"))
        file.write("\n")
    print("written", FIXTURE)
