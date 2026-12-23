"""Deep CORAL reference: the training objective of Sun and Saenko (2016), Eqs. 1-3 and 5, differentiated by torch autograd.

The authors published a Caffe loss layer and their training configuration (VisionLearningGroup/CORAL at 339844f), not code
that runs here. The training values are therefore derived from the paper's formulas and the configuration's rules, and the
gradients come from autograd, not from the paper's closed forms that AiDotNet implements.

training: a one-hidden-layer ReLU network trained in small batches on cross-entropy plus lambda times the CORAL loss of the
logits, with dropout, a learning rate per tensor, a stepped decay, weight decay on the weights and SGD with momentum. AiDotNet's
Fit makes its own random draws, so .NET's seeded System.Random and the order of its draws are reproduced below.

official: the settings read from the authors' solver and trainval files, for the model's defaults.
start: the weights as those files' fillers draw them (_weight_start.py).

Everything runs in float64 and is recorded in tests/AiDotNet.Tests/TransferLearning/ReferenceData/deep_coral_reference.json.
Default: verify; --write: regenerate. Needs CORAL cloned next to this repository (../refsrc/CORAL) or named by the environment
variable CORAL.
"""
import math
import os
import re
import zipfile

import torch

import _fixture
import _weight_start

FIXTURE = "tests/AiDotNet.Tests/TransferLearning/ReferenceData/deep_coral_reference.json"
SEED, FEATURES, HIDDEN, CLASSES, ROWS, TARGET_ROWS = 11, 3, 5, 3, 9, 7
CONFIG = dict(seed=SEED, hidden_units=HIDDEN, learning_rate=0.05, momentum=0.9, weight_decay=0.01, adaptation_weight=0.7,
              batch_size=4, max_iterations=5, hidden_dropout_rate=0.4, hidden_initial_deviation=0.6, output_initial_deviation=0.3,
              output_learning_rate_multiplier=3.0, bias_learning_rate_multiplier=2.0, learning_rate_decay_factor=0.5,
              learning_rate_decay_interval=2)
CORAL = os.environ.get("CORAL", os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "refsrc", "CORAL"))
PROTOTXT = "D-CORAL_Office31/sample_protofile/a_w_{}_coral_fc8_loss_0.8_full_source.prototxt"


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


    def normal(self, rows, columns, deviation):
        """RandomExtensions.NextGaussian: Box and Muller's sine branch."""
        values = []
        for _ in range(rows * columns):
            first, second = self.next_double(), self.next_double()
            values.append(deviation * math.sqrt(-2.0 * math.log(first)) * math.sin(2.0 * math.pi * second))
        return torch.tensor(values, dtype=torch.float64).reshape(rows, columns)

    def shuffle(self, count):
        order = list(range(count))
        for i in range(count - 1, 0, -1):
            j = int(self.next_double() * (i + 1))
            order[i], order[j] = order[j], order[i]
        return order

    def dropout(self, rows, columns, rate):
        kept = 1.0 / (1.0 - rate)
        values = [0.0 if self.next_double() < rate else kept for _ in range(rows * columns)]
        return torch.tensor(values, dtype=torch.float64).reshape(rows, columns)


def prototxt(kind):
    with zipfile.ZipFile(os.path.join(CORAL, "code", "D-CORAL_Office31.zip")) as archive:
        return re.sub(r"#.*", "", archive.read(PROTOTXT.format(kind)).decode())


def layer(text, name):
    """The body of the layer called name."""
    for match in re.finditer(r"(?m)^layer\s*\{", text):
        depth, end = 1, match.end()
        while depth:
            depth += {"{": 1, "}": -1}.get(text[end], 0)
            end += 1
        body = text[match.end():end - 1]
        if re.search(r"""name:\s*["']([^"']+)""", body).group(1) == name:
            return body
    raise KeyError(name)


def numbers(text, key):
    return [float(v) for v in re.findall(rf"\b{key}:\s*([-+.0-9e]+)", text)]


def official():
    """The authors' settings under the names of our options. fc7 is the hidden layer and fc8 the last one."""
    solver, net = prototxt("solver"), prototxt("trainval")
    fc7, fc8 = layer(net, "fc7"), layer(net, "fc8_office")
    assert 'lr_policy: "step"' in solver and numbers(fc7, "decay_mult") == numbers(fc8, "decay_mult") == [1.0, 0.0]
    weight, bias = numbers(fc7, "lr_mult")
    last_weight, last_bias = numbers(fc8, "lr_mult")
    assert weight == 1.0 and last_bias == last_weight * bias
    source = next(b for b in (numbers(part, "batch_size") for part in re.split(r"(?m)^layer", net) if "TRAIN" in part) if b)
    only = lambda text, key: numbers(text, key)[0]
    return dict(LearningRate=only(solver, "base_lr"), Momentum=only(solver, "momentum"), WeightDecay=only(solver, "weight_decay"),
                MaxIterations=only(solver, "max_iter"), LearningRateDecayFactor=only(solver, "gamma"),
                LearningRateDecayInterval=only(solver, "stepsize"), BatchSize=source[0],
                HiddenDropoutRate=only(layer(net, "drop7"), "dropout_ratio"), HiddenInitialDeviation=only(fc7, "std"),
                OutputInitialDeviation=only(fc8, "std"), OutputLearningRateMultiplier=last_weight, BiasLearningRateMultiplier=bias)


def start(hidden=32):
    net = prototxt("trainval")

    def build():
        weights = {}
        for name, body, shape in (("hidden", layer(net, "fc7"), (FEATURES, hidden)), ("output", layer(net, "fc8_office"), (hidden, CLASSES))):
            assert re.findall(r'type: "(gaussian|constant|xavier|uniform)"', body) == ["gaussian", "constant"]
            drawn = torch.zeros(shape, dtype=torch.float64).normal_(0.0, numbers(body, "std")[0])
            weights[name + ".weight"] = (drawn.numpy(), "InnerProduct.weight")
            weights[name + ".bias"] = (torch.full((shape[1],), numbers(body, "value")[0], dtype=torch.float64).numpy(), "InnerProduct.bias")
        return weights
    return {"source": "official", "code": "VisionLearningGroup/CORAL at 339844f, the fillers of " + PROTOTXT.format("trainval"),
            "weights": _weight_start.collect(build, 200)}


def covariance(activations):
    """Eqs. 2 and 3."""
    n = activations.shape[0]
    total = activations.sum(0, keepdim=True)
    return (activations.T @ activations - total.T @ total / n) / (n - 1)


def coral(source, target):
    """Eq. 1."""
    d = source.shape[1]
    return ((covariance(source) - covariance(target)) ** 2).sum() / (4 * d * d)


def forward(weights, x, dropout=1.0):
    hidden_weights, hidden_bias, output_weights, output_bias = weights
    return (torch.relu(x @ hidden_weights + hidden_bias) * dropout) @ output_weights + output_bias


def objective(weights, x, labels, target, source_dropout=1.0, target_dropout=1.0):
    source_logits = forward(weights, x, source_dropout)
    alignment = coral(source_logits, forward(weights, target, target_dropout))
    return torch.nn.functional.cross_entropy(source_logits, labels) + CONFIG["adaptation_weight"] * alignment, alignment


def flat(tensors):
    return [float(v) for tensor in tensors for v in tensor.detach().reshape(-1)]


def main():
    args = _fixture.parse_args(__doc__)
    assert DotNetRandom(0).next() == 1559595546, "not .NET's seeded generator"
    x = torch.tensor([[math.sin(1.3 * i + 0.7 * j) + 0.4 * (i % 3) for j in range(FEATURES)] for i in range(ROWS)], dtype=torch.float64)
    target = torch.tensor([[1.5 * math.cos(0.9 * i - 0.5 * j) - 0.3 for j in range(FEATURES)] for i in range(TARGET_ROWS)], dtype=torch.float64)
    labels = torch.tensor([i % CLASSES for i in range(ROWS)])

    c, random = CONFIG, DotNetRandom(SEED)
    hidden = random.normal(FEATURES, HIDDEN, c["hidden_initial_deviation"])
    output = random.normal(HIDDEN, CLASSES, c["output_initial_deviation"])
    weights = [hidden, torch.zeros(HIDDEN, dtype=torch.float64), output, torch.zeros(CLASSES, dtype=torch.float64)]
    bias = c["bias_learning_rate_multiplier"]
    last = c["output_learning_rate_multiplier"]
    velocity = [torch.zeros_like(w) for w in weights]
    data = dict(config=CONFIG, x=x.tolist(), labels=labels.tolist(), target=target.tolist(), initial_weights=flat(weights))
    targets, step = random.shuffle(TARGET_ROWS), 0
    while step < c["max_iterations"]:
        order = random.shuffle(ROWS)
        for at in range(0, ROWS, c["batch_size"]):
            if step == c["max_iterations"]:
                break
            rows = order[at:at + c["batch_size"]]
            source_dropout = random.dropout(len(rows), HIDDEN, c["hidden_dropout_rate"])
            chosen = []
            while len(chosen) < len(rows):                            # the target rows go round, shuffled anew each time
                if not targets:
                    targets = random.shuffle(TARGET_ROWS)
                chosen.append(targets.pop(0))
            target_dropout = random.dropout(len(rows), HIDDEN, c["hidden_dropout_rate"])

            weights = [w.detach().requires_grad_() for w in weights]
            loss, _ = objective(weights, x[rows], labels[rows], target[chosen], source_dropout, target_dropout)
            gradients = torch.autograd.grad(loss, weights)
            # Weight decay acts on the weights and not on the biases.
            gradients = [g + c["weight_decay"] * w if w.dim() == 2 else g for g, w in zip(gradients, weights)]
            rate = c["learning_rate"] * c["learning_rate_decay_factor"] ** (step // c["learning_rate_decay_interval"])
            velocity = [c["momentum"] * v - rate * scale * g for v, g, scale in zip(velocity, gradients, (1.0, bias, last, last * bias))]
            weights = [w + v for w, v in zip(weights, velocity)]
            if step == 0:
                data["first_gradients"] = flat(gradients)
                loss, alignment = objective(weights, x, labels, target)
                data["weights_after_first_step"] = flat(weights)
                data["loss_after_first_step"] = float(loss.detach())
                data["coral_after_first_step"] = float(alignment.detach())
            step += 1
    data["weights_after_last_step"] = flat(weights)
    data["target_probabilities"] = torch.softmax(forward(weights, target), 1).tolist()
    data["official"] = official()
    data["start"] = start()
    data["generator"] = "tools/reference-data/deep_coral_reference.py"
    data["torch"] = torch.__version__
    _fixture.write_or_verify(_fixture.fixture_path(FIXTURE), data, args.write, relative_tolerance=1e-12)


if __name__ == "__main__":
    main()
