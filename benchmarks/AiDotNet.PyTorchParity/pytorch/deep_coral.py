"""PyTorch twin of AiDotNet's full DeepCoralClassifier on a synthetic pair of domains."""
import math

import torch
from torch import nn
from torch.nn import functional as F

FEATURES, HIDDEN, CLASSES = 4096, 32, 31


# Same generator as tools/reference-data/deep_coral_reference.py, also needed by the published harness.
class DotNetRandom:
    """System.Random(seed): Knuth's subtractive generator, as .NET keeps it for seeded instances."""

    BIG = 2147483647

    @staticmethod
    def _subtract(left, right):
        # System.Random wraps each subtraction as an unchecked Int32 before testing its sign.
        return ((left - right + 0x80000000) & 0xFFFFFFFF) - 0x80000000

    def __init__(self, seed):
        state = [0] * 56
        mj = self._subtract(161803398, abs(seed))
        state[55] = mj
        mk = 1
        for i in range(1, 55):
            at = 21 * i % 55
            state[at] = mk
            mk = self._subtract(mj, mk)
            if mk < 0:
                mk += self.BIG
            mj = state[at]
        for _ in range(4):
            for i in range(1, 56):
                state[i] = self._subtract(state[i], state[1 + (i + 30) % 55])
                if state[i] < 0:
                    state[i] += self.BIG
        self.state, self.first, self.second = state, 0, 21

    def next(self):
        self.first = self.first % 55 + 1
        self.second = self.second % 55 + 1
        value = self._subtract(self.state[self.first], self.state[self.second])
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


def domain(rows, target=False):
    sample = torch.arange(rows)[:, None]
    if target:
        sample = (7 * sample + 3) % rows
    column = torch.arange(FEATURES)[None, :]
    code = 73 * column + 79 * sample + 53 * sample * column + (17 if target else 0)
    return ((code & 255) - 128).float() / 512


def covariance(logits):
    centered = logits - logits.mean(0, keepdim=True)
    return centered.T @ centered / (logits.shape[0] - 1)


class DeepCoral(nn.Module):
    """The shipped 4096 → 32 → 31 classifier with ReLU and CORAL on the output logits."""

    def __init__(self, seed):
        super().__init__()
        self.hidden = nn.Linear(FEATURES, HIDDEN)
        self.output = nn.Linear(HIDDEN, CLASSES)
        self.rng = DotNetRandom(seed)
        with torch.no_grad():
            for layer in (self.hidden, self.output):
                layer.weight.copy_(glorot(layer.in_features, layer.out_features, self.rng).T)
                layer.bias.zero_()
        # Before training there is nothing to standardize with, so an untrained model takes its input as it is.
        self.mean, self.deviation = 0.0, 1.0

    def prepare_domains(self, rows, device):
        if rows < CLASSES:
            raise ValueError("Deep CORAL needs all 31 classes in each batch")
        source, target = domain(rows).to(device), domain(rows, target=True).to(device)
        # The classifier standardizes every column over both domains and keeps the two numbers for later inputs.
        # A column with one value everywhere is only centered.
        both = torch.cat([source, target])
        self.mean = both.mean(0)
        deviation = both.std(0, unbiased=False)
        constant = (both.amax(0) == both.amin(0)) | (deviation == 0)
        self.deviation = torch.where(constant, torch.ones_like(deviation), deviation)
        self.source, self.target = self.standardize(source), self.standardize(target)
        self.labels = (torch.arange(rows) % CLASSES).to(device)

    def standardize(self, x):
        return (x - self.mean) / self.deviation

    def prepare_optimizer(self, fused):
        rows, device = len(self.labels), self.labels.device
        # Fit shuffles the target first, then the source. Thereafter it consumes the source order
        # before drawing a fresh target order as the preceding one runs out.
        self.first_target_order = self.shuffle(rows, device)
        self.optimizer = torch.optim.SGD([
            {"params": [self.hidden.weight, self.output.weight], "weight_decay": 5e-4},
            {"params": [self.hidden.bias, self.output.bias]},
        ], lr=0.01, momentum=0.9, **({"fused": True} if fused else {}))

    def shuffle(self, rows, device):
        order = list(range(rows))
        for i in range(rows - 1, 0, -1):
            j = int(self.rng.next_double() * (i + 1))
            order[i], order[j] = order[j], order[i]
        return torch.tensor(order, device=device)

    def make_batch(self, rows, device):
        if self.training:
            # Replay the same full dataset, with fresh permutations on every optimizer update.
            return self.source, self.labels
        # AiDotNet takes a host Matrix and returns a host Matrix at the inference boundary.
        return domain(rows), None

    def logits(self, x):
        return self.output(F.relu(self.hidden(x)))

    def forward(self, x):
        return self.logits(self.standardize(x.to(self.hidden.weight.device))).softmax(1).cpu()

    def training_loss(self, source, labels, target):
        source_logits, target_logits = self.logits(source), self.logits(target)
        alignment = (covariance(source_logits) - covariance(target_logits)).square().sum() / (4 * CLASSES ** 2)
        return F.cross_entropy(source_logits, labels) + alignment

    def train_step(self, source, labels):
        order = self.shuffle(len(labels), source.device)
        target_order = self.first_target_order
        if target_order is None:
            target_order = self.shuffle(len(labels), source.device)
        self.first_target_order = None
        self.optimizer.zero_grad(set_to_none=True)
        loss = self.training_loss(source.index_select(0, order), labels.index_select(0, order),
                                  self.target.index_select(0, target_order))
        loss.backward()
        self.optimizer.step()
        return loss

    @torch.no_grad()
    def fitted_loss(self):
        return self.training_loss(self.source, self.labels, self.target)
