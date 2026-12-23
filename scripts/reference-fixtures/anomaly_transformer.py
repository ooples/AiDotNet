"""Reference values for the Anomaly Transformer detector, from PyTorch and PyOD on the CPU.

steps: a small network's weights, outputs, discrepancies and scores before and after training steps on given windows, in double
precision, without dropout and with the masks of a fixed sequence of numbers. The network, losses and scores of the paper and
of the authors' program (MIT, github.com/thuml/Anomaly-Transformer) are written out below; PyOD's come from its own classes.
runs: whole runs in double precision from given starting weights, with all windows in one batch, so that nothing is random.
detectors: over 40 random seeds, the scores and thresholds of whole runs with small networks. Random numbers differ between
the programs, so the tests compare these distributions. PyOD's runs are its own detector.

Usage: python -I anomaly_transformer.py   (torch, pyod; versions are recorded in the file)
"""
import json
import math
import multiprocessing
import os

import numpy as np
import pyod
import torch
import torch.nn.functional as F
from pyod.models import ts_anomaly_transformer as pyod_transformer

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FIXTURE = os.path.join(ROOT, "tests", "AiDotNet.Tests", "UnitTests", "AnomalyDetection", "ReferenceData",
                       "anomaly_transformer_reference.json")
SEEDS = 40


def numbers(values):
    return [float(v) for v in np.asarray(values, dtype=float).ravel()]


class Layer(torch.nn.Module):
    def __init__(self, width, heads, forward, dropout):
        super().__init__()
        self.heads = heads
        self.query, self.key, self.value, self.out = (torch.nn.Linear(width, width) for _ in range(4))
        self.sigma = torch.nn.Linear(width, heads)
        self.expand, self.contract = torch.nn.Linear(width, forward), torch.nn.Linear(forward, width)
        self.norm1, self.norm2 = torch.nn.LayerNorm(width), torch.nn.LayerNorm(width)
        self.drop = torch.nn.Dropout(dropout)

    def forward(self, x):
        b, n, d = x.shape
        q, k, v = (m(x).view(b, n, self.heads, -1).transpose(1, 2) for m in (self.query, self.key, self.value))
        series = self.drop(torch.softmax(q @ k.transpose(2, 3) / math.sqrt(d // self.heads), dim=-1))
        sigma = 3 ** (torch.sigmoid(5 * self.sigma(x).transpose(1, 2)) + 1e-5) - 1
        distance = torch.arange(n, dtype=x.dtype)
        distance = (distance[:, None] - distance[None, :]).abs()
        prior = torch.exp(-distance ** 2 / 2 / sigma[..., None] ** 2) / (math.sqrt(2 * math.pi) * sigma[..., None])
        prior = prior / prior.sum(-1, keepdim=True)
        x = self.norm1(x + self.drop(self.out((series @ v).transpose(1, 2).reshape(b, n, d))))
        return self.norm2(x + self.drop(self.contract(self.drop(F.gelu(self.expand(x)))))), series, prior


class Network(torch.nn.Module):
    """The authors' network."""

    def __init__(self, columns, width, heads, layers, forward, dropout=0.0):
        super().__init__()
        self.embed = torch.nn.Conv1d(columns, width, 3, padding=1, padding_mode="circular", bias=False)
        torch.nn.init.kaiming_normal_(self.embed.weight, mode="fan_in", nonlinearity="leaky_relu")
        self.layers = torch.nn.ModuleList(Layer(width, heads, forward, dropout) for _ in range(layers))
        self.norm = torch.nn.LayerNorm(width)
        self.project = torch.nn.Linear(width, columns)
        self.drop = torch.nn.Dropout(dropout)

    def forward(self, x):
        n, d = x.shape[1], self.project.in_features
        position = torch.arange(n, dtype=x.dtype)[:, None]
        rate = torch.exp(torch.arange(0, d, 2, dtype=x.dtype) * -(math.log(10000.0) / d))
        sine = torch.zeros(n, d, dtype=x.dtype)
        sine[:, 0::2], sine[:, 1::2] = torch.sin(position * rate), torch.cos(position * rate)
        h = self.drop(self.embed(x.transpose(1, 2)).transpose(1, 2) + sine)
        associations = []
        for layer in self.layers:
            h, series, prior = layer(h)
            associations.append((series, prior))
        return self.project(self.norm(h)), associations

    def flat(self):
        parts = [embedding(self.embed)]
        for a in self.layers:
            parts += maps(a.query, a.key, a.value, a.out) + [a.norm1.weight, a.norm1.bias] + maps(a.expand, a.contract)
            parts += [a.norm2.weight, a.norm2.bias] + maps(a.sigma)
        return join(parts + [self.norm.weight, self.norm.bias] + maps(self.project))


def maps(*linears):
    return [t for m in linears for t in (m.weight.T, m.bias)]


def embedding(convolution):
    """[columns, width] for the previous, the same and the next time point, one below the other."""
    return convolution.weight.permute(2, 1, 0)


def join(parts):
    return numbers(torch.cat([p.detach().reshape(-1) for p in parts]))


def flat_pyod(model):
    parts = [embedding(model.input_embed), model.input_embed.bias, model.pos_encoding]
    for layer in model.layers:
        a = layer.attention
        parts += maps(a.W_q, a.W_k, a.W_v, a.out_proj) + [layer.norm1.weight, layer.norm1.bias] + maps(layer.ff[0], layer.ff[3])
        parts += [layer.norm2.weight, layer.norm2.bias, a.sigma]
    return join(parts + maps(model.output_proj))


def divergence(p, q):
    return torch.mean(torch.sum(p * (torch.log(p + 0.0001) - torch.log(q + 0.0001)), dim=-1), dim=1)


def discrepancy(associations, fix_prior=False, fix_series=False):
    """The sum over the layers for every window and time point."""
    total = 0.0
    for series, prior in associations:
        series, prior = series.detach() if fix_series else series, prior.detach() if fix_prior else prior
        total = total + divergence(series, prior) + divergence(prior, series)
    return total


class Method:
    """The paper's formulas, or those of the authors' program."""

    def __init__(self, code, weight=3.0, temperature=None):
        self.code, self.weight = code, weight
        self.temperature = temperature if temperature is not None else 50.0 if code else 1.0

    def error(self, x, output):
        return ((x - output) ** 2).mean(-1) if self.code else ((x - output) ** 2).sum(-1)

    def step(self, model, optimizer, x):
        optimizer.zero_grad()
        output, associations = model(x)
        error, layers = self.error(x, output).mean(), len(associations)
        (error - self.weight * discrepancy(associations, fix_prior=True).mean() / layers).backward(retain_graph=True)
        (error + self.weight * discrepancy(associations, fix_series=True).mean() / layers).backward()
        optimizer.step()

    def score(self, model, x):
        with torch.no_grad():
            output, associations = model(x)
            total = discrepancy(associations) / (1 if self.code else len(associations))
            return torch.softmax(-self.temperature * total, dim=-1) * self.error(x, output)

    def losses(self, model, x):
        with torch.no_grad():
            output, associations = model(x)
            error, total = self.error(x, output).mean(), discrepancy(associations).mean() / len(associations)
            return float(error - self.weight * total), float(error + self.weight * total)


class PyodMethod:
    """The body of PyOD's training loop, on windows given in double precision."""

    def __init__(self, weight=3.0):
        self.weight = weight

    def step(self, model, optimizer, x):
        compare = pyod_transformer._compute_association_discrepancy
        optimizer.zero_grad()
        output, associations = model(x)
        (F.mse_loss(output, x) - self.weight * compare(associations, detach_prior=True).mean()).backward()
        optimizer.step()
        optimizer.zero_grad()
        (-compare(model(x)[1], detach_series=True).mean()).backward()
        optimizer.step()

    def score(self, model, x):
        return torch.as_tensor(pyod_transformer._score_windows(model, x, torch.device("cpu"), x.shape[1]))


class Uniforms:
    """Numbers in [0, 1) that the C# test can repeat."""

    def __init__(self):
        self.state = 1

    def next(self):
        self.state = (self.state * 1103515245 + 12345) % 2 ** 31
        return self.state / 2 ** 31

    def dropout(self, x, p=0.5, training=True, inplace=False):
        if not training or p == 0.0:
            return x
        kept = [0.0 if self.next() < p else 1.0 / (1.0 - p) for _ in range(x.numel())]
        return x * torch.tensor(kept, dtype=x.dtype).view(x.shape)


def steps_case(variant, weight, layers, heads, columns=3, window=7, width=8, forward=10, dropout=0.0):
    original = F.dropout
    F.dropout = Uniforms().dropout
    try:
        return trained_steps(variant, weight, layers, heads, columns, window, width, forward, dropout)
    finally:
        F.dropout = original


def trained_steps(variant, weight, layers, heads, columns, window, width, forward, dropout):
    torch.manual_seed(5)
    if variant == "PyOD":
        method = PyodMethod(weight)
        model = pyod_transformer._AnomalyTransformerModel(columns, window, width, heads, layers, dropout=dropout).double()
        forward, flat = 4 * width, flat_pyod
    else:
        method = Method(variant == "AuthorsCode", weight)
        model, flat = Network(columns, width, heads, layers, forward, dropout).double(), Network.flat
    # A width far from its start, so that the prior is neither flat nor a single point
    with torch.no_grad():
        for i, layer in enumerate(model.layers):
            if variant == "PyOD":
                layer.attention.sigma[:] = torch.linspace(0.6, 2.5, heads, dtype=torch.float64) + 0.2 * i
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01)
    windows = torch.randn(4, window, columns, dtype=torch.float64)
    case = {"variant": variant, "weight": weight, "layers": layers, "heads": heads, "columns": columns, "window": window,
            "width": width, "forward": forward, "dropout": dropout, "windows": numbers(windows), "start": flat(model)}
    model.eval()
    with torch.no_grad():
        output = model(windows)[0]
    case["output"], case["score"] = numbers(output), numbers(method.score(model, windows))
    model.train()
    method.step(model, optimizer, windows[:2])
    case["first"] = flat(model)
    for i in range(5):
        method.step(model, optimizer, windows[2:] if i % 2 == 0 else windows[:2])
    model.eval()
    case["trained"], case["trained_score"] = flat(model), numbers(method.score(model, windows))
    return case


class Detector:
    """A whole run of the paper's or the authors' version, with early stopping on the last training rows."""

    def __init__(self, seed, code, window=20, width=16, heads=2, layers=2, forward=32, epochs=10, rate=1e-3, batch=8, weight=3.0,
                 step=None, contamination=0.01, held_out=None, patience=3, decay=0.5, dropout=0.0, temperature=None, dtype=torch.float32):
        self.__dict__.update(locals())
        self.method = Method(code, weight, temperature)
        self.step = step or (1 if code else window)
        self.held_out = held_out if held_out is not None else 0.0 if code else 0.2

    def windows(self, x, step):
        return torch.stack([x[s:s + self.window] for s in range(0, len(x) - self.window + 1, step)])

    def fit(self, x):
        torch.manual_seed(self.seed)
        x = torch.tensor(x, dtype=self.dtype)
        self.mean, self.std = x.mean(0), x.std(0, unbiased=False)
        x = (x - self.mean) / self.std
        held = int(len(x) * self.held_out)
        train, rest = self.windows(x[:len(x) - held], self.step), self.windows(x[len(x) - held:], self.window) if held else None
        self.model = Network(x.shape[1], self.width, self.heads, self.layers, self.forward, self.dropout).to(self.dtype)
        self.start = self.model.flat()
        optimizer = torch.optim.Adam(self.model.parameters(), lr=self.rate)
        best, waited, kept = None, 0, None
        for epoch in range(self.epochs):
            for group in optimizer.param_groups:
                group["lr"] = self.rate * self.decay ** max(0, epoch - 1)
            self.model.train()
            for picked in torch.randperm(len(train)).split(self.batch):
                self.method.step(self.model, optimizer, train[picked])
            self.model.eval()
            self.trained_epochs = epoch + 1
            if not held:
                continue
            losses = self.method.losses(self.model, rest)
            if best is None or losses[0] <= best[0] and losses[1] <= best[1]:
                best, waited, self.best_epoch, kept = losses, 0, epoch + 1, {k: v.clone() for k, v in self.model.state_dict().items()}
            else:
                waited += 1
                if waited >= self.patience:
                    break
        if kept:
            self.model.load_state_dict(kept)
        scores = self.scores(x)
        self.threshold_ = np.percentile(scores[len(x) - held:] if held else scores, 100 * (1 - self.contamination))
        return self

    def scores(self, x):
        scores = numbers(self.method.score(self.model, self.windows(x, self.window)))
        if len(scores) < len(x):
            scores += numbers(self.method.score(self.model, x[None, -self.window:]))[len(scores) - len(x):]
        return np.array(scores)

    def decision_function(self, x):
        return self.scores((torch.tensor(x, dtype=self.dtype) - self.mean) / self.std)


class PyodDetector(pyod_transformer.AnomalyTransformer):
    def __init__(self, seed, **options):
        super().__init__(device="cpu", **options)
        self.seed = seed

    def fit(self, x):
        torch.manual_seed(self.seed)
        return super().fit(x)


def dataset():
    random = np.random.RandomState(11)
    t = np.arange(230)
    x = np.stack([np.sin(t / 5) + 0.05 * random.randn(230), 3 * np.cos(t / 9) + 0.1 * random.randn(230)], axis=1)
    x[60], x[195] = (3.0, -4.0), (-2.5, 5.0)
    q = np.stack([np.sin((t[:50] + 230) / 5), 3 * np.cos((t[:50] + 230) / 9)], axis=1) + 0.05 * random.randn(50, 2)
    q[17] = (3.0, -4.0)
    return x, q


SMALL = {"window_size": 20, "d_model": 16, "n_heads": 2, "n_layers": 2}
DETECTORS = [
    ("paper", lambda s: Detector(s, False)),
    ("code", lambda s: Detector(s, True, epochs=3, batch=32)),
    ("pyod", lambda s: PyodDetector(s, epochs=2, lr=1e-3, **SMALL)),
    ("options", lambda s: Detector(s, False, 15, 12, 3, 1, 20, 6, 2e-3, 16, 1.0, 4, 0.05, 0.3, 1, 0.8, 0.1, 5.0)),
]


RUNS = {
    "options": dict(code=False, window=15, width=12, heads=3, layers=1, forward=20, epochs=40, rate=0.005, batch=64, weight=1.0, step=4,
                    contamination=0.05, held_out=0.3, patience=2, decay=0.95, temperature=5.0),
    "code": dict(code=True, epochs=4, batch=256, decay=0.7),
}


def run_case(name):
    x, q = dataset()
    detector = Detector(3, dtype=torch.float64, **RUNS[name]).fit(x)
    return {"option": name, "epochs": detector.trained_epochs, "best": getattr(detector, "best_epoch", None), "start": detector.start,
            "scores": numbers(detector.decision_function(q)), "threshold": float(detector.threshold_)}


def detector_case(name):
    torch.set_num_threads(1)
    create = dict(DETECTORS)[name]
    x, q = dataset()
    scores, thresholds = [], []
    for seed in range(SEEDS):
        detector = create(seed).fit(x)
        scores.append(detector.decision_function(q))
        thresholds.append(float(detector.threshold_))
    return {"option": name, "scores": [numbers(r) for r in np.array(scores).T], "thresholds": thresholds}


if __name__ == "__main__":
    torch.set_num_threads(1)
    with multiprocessing.Pool(4) as pool:
        detectors = pool.map(detector_case, [name for name, _ in DETECTORS], chunksize=1)
    x, q = dataset()
    fixture = {
        "versions": {"torch": torch.__version__, "pyod": pyod.version.__version__},
        "steps": [steps_case("Paper", 3.0, 2, 2), steps_case("AuthorsCode", 1.5, 1, 4), steps_case("PyOD", 3.0, 2, 2),
                  steps_case("Paper", 3.0, 2, 2, dropout=0.3), steps_case("PyOD", 3.0, 2, 2, dropout=0.3)],
        "runs": [run_case(name) for name in RUNS],
        "columns": x.shape[1], "train": numbers(x), "query": numbers(q), "detectors": detectors,
    }
    with open(FIXTURE + ".new", "w", encoding="utf-8", newline="\n") as file:
        json.dump(fixture, file, separators=(",", ":"))
        file.write("\n")
    os.replace(FIXTURE + ".new", FIXTURE)
    print("written", FIXTURE)
