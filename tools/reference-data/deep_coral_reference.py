"""Deep CORAL reference: the training objective of Sun and Saenko (2016), Eqs. 1-3 and 5, differentiated by torch autograd.

There is no runnable official code to call here (the release is a Caffe layer), so the values are derived from the
paper's formulas. The gradients come from autograd, not from the paper's closed forms that AiDotNet implements.

A one-hidden-layer ReLU network is trained on all source and target rows at once, so the row order does not matter:
cross-entropy on the source plus lambda times the CORAL loss of the logits, with weight decay on the weights and SGD with
momentum. As in AiDotNet, the network sees standardized columns: each less its mean and divided by its (population)
standard deviation over the source and target rows together. The initial weights are Glorot-uniform draws of .NET's seeded System.Random, reproduced below, because AiDotNet's
Fit draws them itself. Everything runs in float64 and is recorded in
tests/AiDotNet.Tests/TransferLearning/ReferenceData/deep_coral_reference.json. Default: verify; --write: regenerate.
"""
import math

import torch

import _fixture

FIXTURE = "tests/AiDotNet.Tests/TransferLearning/ReferenceData/deep_coral_reference.json"
SEED, FEATURES, HIDDEN, CLASSES, ROWS = 11, 3, 5, 3, 9
CONFIG = dict(seed=SEED, hidden_units=HIDDEN, learning_rate=0.05, momentum=0.9, weight_decay=0.01, adaptation_weight=0.7, steps=3)


class DotNetRandom:
    """System.Random(seed): Knuth's subtractive generator, as .NET keeps it for seeded instances."""

    BIG = 2147483647

    def __init__(self, seed):
        state = [0] * 56
        mj = 161803398 - abs(seed)
        state[55] = mj
        mk = 1
        for i in range(1, 55):
            at = 21 * i % 55
            state[at] = mk
            mk = mj - mk
            if mk < 0:
                mk += self.BIG
            mj = state[at]
        for _ in range(4):
            for i in range(1, 56):
                state[i] -= state[1 + (i + 30) % 55]
                if state[i] < 0:
                    state[i] += self.BIG
        self.state, self.first, self.second = state, 0, 21

    def next(self):
        self.first = self.first % 55 + 1
        self.second = self.second % 55 + 1
        value = self.state[self.first] - self.state[self.second]
        if value == self.BIG:
            value -= 1
        if value < 0:
            value += self.BIG
        self.state[self.first] = value
        return value

    def next_double(self):
        return self.next() * (1.0 / self.BIG)


def glorot(fan_in, fan_out, random):
    limit = math.sqrt(6.0 / (fan_in + fan_out))
    values = [(2.0 * random.next_double() - 1.0) * limit for _ in range(fan_in * fan_out)]
    return torch.tensor(values, dtype=torch.float64).reshape(fan_in, fan_out)


def covariance(activations):
    """Eqs. 2 and 3."""
    n = activations.shape[0]
    total = activations.sum(0, keepdim=True)
    return (activations.T @ activations - total.T @ total / n) / (n - 1)


def coral(source, target):
    """Eq. 1."""
    d = source.shape[1]
    return ((covariance(source) - covariance(target)) ** 2).sum() / (4 * d * d)


def forward(weights, x):
    hidden_weights, hidden_bias, output_weights, output_bias = weights
    return torch.relu(x @ hidden_weights + hidden_bias) @ output_weights + output_bias


def standardized(x, target):
    rows = torch.cat([x, target])
    mean, deviation = rows.mean(0), rows.std(0, unbiased=False)
    return (x - mean) / deviation, (target - mean) / deviation


def objective(weights, x, labels, target):
    source_logits = forward(weights, x)
    alignment = coral(source_logits, forward(weights, target))
    return torch.nn.functional.cross_entropy(source_logits, labels) + CONFIG["adaptation_weight"] * alignment, alignment


def flat(tensors):
    return [float(v) for tensor in tensors for v in tensor.detach().reshape(-1)]


def main():
    args = _fixture.parse_args(__doc__)
    assert DotNetRandom(0).next() == 1559595546, "not .NET's seeded generator"
    x = torch.tensor([[math.sin(1.3 * i + 0.7 * j) + 0.4 * (i % 3) for j in range(FEATURES)] for i in range(ROWS)], dtype=torch.float64)
    target = torch.tensor([[1.5 * math.cos(0.9 * i - 0.5 * j) - 0.3 for j in range(FEATURES)] for i in range(ROWS)], dtype=torch.float64)
    labels = torch.tensor([i % CLASSES for i in range(ROWS)])

    random = DotNetRandom(SEED)
    hidden = glorot(FEATURES, HIDDEN, random)
    weights = [hidden, torch.zeros(HIDDEN, dtype=torch.float64), glorot(HIDDEN, CLASSES, random), torch.zeros(CLASSES, dtype=torch.float64)]
    velocity = [torch.zeros_like(w) for w in weights]
    data = dict(config=CONFIG, x=x.tolist(), labels=labels.tolist(), target=target.tolist())
    x, target = standardized(x, target)
    for step in range(CONFIG["steps"]):
        weights = [w.detach().requires_grad_() for w in weights]
        loss, _ = objective(weights, x, labels, target)
        gradients = torch.autograd.grad(loss, weights)
        # The paper's weight decay, on the weights and not on the biases.
        gradients = [g + CONFIG["weight_decay"] * w if w.dim() == 2 else g for g, w in zip(gradients, weights)]
        velocity = [CONFIG["momentum"] * v - CONFIG["learning_rate"] * g for v, g in zip(velocity, gradients)]
        if step == 0:
            data["initial_weights"] = flat(weights)
            data["first_gradients"] = flat(gradients)
        weights = [w + v for w, v in zip(weights, velocity)]
        if step == 0:
            loss, alignment = objective(weights, x, labels, target)
            data["weights_after_first_step"] = flat(weights)
            data["loss_after_first_step"] = float(loss.detach())
            data["coral_after_first_step"] = float(alignment.detach())
    data["weights_after_last_step"] = flat(weights)
    data["target_probabilities"] = torch.softmax(forward(weights, target), 1).tolist()
    data["generator"] = "tools/reference-data/deep_coral_reference.py"
    data["torch"] = torch.__version__
    _fixture.write_or_verify(_fixture.fixture_path(FIXTURE), data, args.write, relative_tolerance=1e-12)


if __name__ == "__main__":
    main()
