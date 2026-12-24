"""Reference values for TabR (Gorishniy et al. 2024, "TabR: Tabular Deep Learning Meets Nearest Neighbors") from the authors' code,
https://github.com/yandex-research/tabular-dl-tabr (MIT), commit 17baa9082f.

The model is Model of bin/tabr.py, called as its training loop calls it: the rows of a batch are taken out of the candidates and
added back by the model. faiss.IndexFlatL2, which the model searches with, is replaced by the same search written out, because the
package adds nothing else. The updates are AdamW with weight decay on every weight, which is what the authors' code does.

    python tools/reference-data/tabr_reference.py --source <checkout of the repository> [--write]
"""
import argparse
import os
import subprocess
import sys
import types

import numpy as np
import torch
from torch import nn

from _fixture import REPO, write_or_verify

FIXTURE = os.path.join(REPO, "tests", "AiDotNet.Tests", "NeuralNetworks", "ReferenceData", "tabr_reference.json")
COMMIT = "17baa9082"
RATE, DECAY = 0.01, 0.1
CANDIDATES, TEST = 14, 5
BATCHES = [[0, 1, 2, 3, 4, 5], [9, 4, 13, 7, 2, 11], [6, 12, 0, 8, 10, 3]]
CASES = [
    dict(name="TabR-S, classes and categories", columns=5, categorical={1: 3, 4: 4}, binary=[], task="classes", outputs=3, width=6,
         multiplier=2.0, encoder=0, predictor=1, normalization="LayerNorm", activation="ReLU", neighbors=3),
    dict(name="encoder and predictor blocks, shared embedding, regression", columns=5, categorical={0: 3}, binary=[2],
         task="regression", outputs=1, width=4, multiplier=1.5, encoder=2, predictor=2, normalization="LayerNorm", activation="ReLU",
         neighbors=5, embedding=dict(type="PLREmbeddings", n_frequencies=3, frequency_scale=0.3, d_embedding=2, lite=True)),
    dict(name="batch norm, own embeddings, binary", columns=3, categorical={}, binary=[], task="binary", outputs=1, width=5,
         multiplier=1.0, encoder=1, predictor=0, normalization="BatchNorm1d", activation="SiLU", neighbors=4,
         embedding=dict(type="PLREmbeddings", n_frequencies=2, frequency_scale=0.5, d_embedding=3, lite=False)),
    dict(name="memory efficient, candidates in chunks", columns=4, categorical={3: 2}, binary=[], task="regression", outputs=1, width=5,
         multiplier=2.0, encoder=1, predictor=1, normalization="LayerNorm", activation="Tanh", neighbors=3, chunk=4),
]
LOSSES = {"classes": nn.functional.cross_entropy, "binary": nn.functional.binary_cross_entropy_with_logits,
          "regression": nn.functional.mse_loss}


def flat(tensors):
    return [float(v) for t in tensors for v in t.detach().reshape(-1)]


class IndexFlatL2:
    def __init__(self, width):
        self.rows = None

    def reset(self):
        self.rows = None

    def add(self, rows):
        self.rows = rows

    def search(self, queries, count):
        distances = (queries[:, None] - self.rows[None]).square().sum(-1)
        return distances.topk(count, largest=False)


def official(source):
    """lib/deep.py and bin/tabr.py as modules, without the packages that only their training loop needs."""
    def load(path):
        return subprocess.run(["git", "-C", source, "show", f"{COMMIT}:{path}"], capture_output=True, check=True).stdout.decode("utf-8")

    class Lambda(nn.Module):
        def __init__(self, function):
            super().__init__()
            self.function = function

        def forward(self, x):
            return self.function(x)

    def iter_batches(data, size):
        count = len(next(iter(data.values())))
        for start in range(0, count, size):
            yield {key: value[start:start + size] for key, value in data.items()}

    delu = types.ModuleType("delu")
    delu.nn, delu.iter_batches = types.SimpleNamespace(Lambda=Lambda), iter_batches
    faiss = types.ModuleType("faiss")
    faiss.IndexFlatL2 = IndexFlatL2
    sys.modules.update(delu=delu, faiss=faiss)
    for name in ("faiss.contrib", "faiss.contrib.torch_utils", "loguru", "rtdl", "rtdl_num_embeddings", "tqdm", "tqdm.auto", "torch.utils.tensorboard"):
        module = types.ModuleType(name)
        module.tqdm = module.logger = None
        sys.modules.setdefault(name, module)
    package = types.ModuleType("lib")
    package.__path__ = []
    sys.modules["lib"] = package
    util = types.ModuleType("lib.util")
    util.TaskType = types.SimpleNamespace(BINCLASS="binclass", MULTICLASS="multiclass", REGRESSION="regression")
    util.is_oom_exception = None
    sys.modules["lib.util"] = util
    deep = types.ModuleType("lib.deep")
    deep.__package__ = "lib"
    sys.modules["lib.deep"] = deep
    exec(compile(load("lib/deep.py"), "lib/deep.py", "exec"), deep.__dict__)
    package.__dict__.update({k: v for k, v in deep.__dict__.items() if not k.startswith("__")})
    package.KWArgs, package.JSONDict, package.Dataset, package.deep = dict, dict, dict, deep
    tabr = types.ModuleType("tabr")
    sys.modules["tabr"] = tabr
    exec(compile(load("bin/tabr.py"), "bin/tabr.py", "exec"), tabr.__dict__)
    return tabr.Model


def order(model):
    """The weights in this library's order; its linear layers store [inputs, outputs]."""
    def linear(layer):
        yield layer.weight.T
        if layer.bias is not None:
            yield layer.bias

    def block(layers):
        for layer in layers:
            if isinstance(layer, nn.Linear):
                yield from linear(layer)
            elif isinstance(layer, (nn.LayerNorm, nn.BatchNorm1d)):
                yield from (layer.weight, layer.bias)

    if isinstance(model.label_encoder, nn.Linear):
        yield from linear(model.label_encoder)
    else:
        yield model.label_encoder[0].weight
    if model.num_embeddings is not None:
        yield model.num_embeddings[0].frequencies
        second = model.num_embeddings[1]
        yield from linear(second) if isinstance(second, nn.Linear) else (second.weight, second.bias)
    yield from linear(model.linear)
    if model.normalization is not None:
        yield from block([model.normalization])
    yield from linear(model.K)
    yield from block(model.T)
    # The library lists the blocks after the encoder's other layers, and the output layer after the encoder.
    yield from block(model.head[:-1])
    for layers in (*model.blocks0, *model.blocks1):
        yield from block(layers)
    yield from block(model.head[-1:])


def run(case, model_type):
    torch.manual_seed(3)
    generator = np.random.RandomState(5)
    outputs, task, count = case["outputs"], case["task"], CANDIDATES + TEST
    table = np.round(generator.randn(count, case["columns"]), 5)
    for column, categories in case["categorical"].items():
        table[:, column] = np.arange(count) % categories
    for column in case["binary"]:
        table[:, column] = generator.randint(0, 2, count)
    table = torch.tensor(table)
    if task == "regression":
        labels = torch.tensor(np.round(generator.randn(CANDIDATES), 5))
        target = labels[:, None]
    elif task == "classes":
        labels = torch.tensor(generator.permutation(np.arange(CANDIDATES) % outputs)).long()
        target = nn.functional.one_hot(labels, outputs).double()
    else:
        labels = torch.tensor(generator.permutation(np.arange(CANDIDATES) % 2)).double()
        target = labels[:, None]

    numeric = [c for c in range(case["columns"]) if c not in case["categorical"] and c not in case["binary"]]
    model = model_type(
        n_num_features=len(numeric), n_bin_features=len(case["binary"]), cat_cardinalities=list(case["categorical"].values()),
        n_classes={"regression": None, "binary": 2, "classes": outputs}[task], num_embeddings=case.get("embedding"),
        d_main=case["width"], d_multiplier=case["multiplier"], encoder_n_blocks=case["encoder"], predictor_n_blocks=case["predictor"],
        mixer_normalization="auto", context_dropout=0.0, dropout0=0.0, dropout1=0.0, normalization=case["normalization"],
        activation=case["activation"], memory_efficient="chunk" in case, candidate_encoding_batch_size=case.get("chunk")).double()
    with torch.no_grad():
        for weight in order(model):
            weight.copy_(torch.round(weight, decimals=5))
    assert sum(w.numel() for w in order(model)) == sum(w.numel() for w in model.parameters())

    def parts(rows):
        result = {"num": rows[:, numeric]}
        if case["binary"]:
            result["bin"] = rows[:, case["binary"]]
        if case["categorical"]:
            result["cat"] = rows[:, list(case["categorical"])].long()
        return result

    # The authors pass class numbers as long for several classes and as float for two; the embedding needs long either way.
    codes = labels if task == "regression" else labels.long()

    def scores(batch):
        training = batch is not None
        index = torch.arange(CANDIDATES)
        others = index[~torch.isin(index, torch.tensor(batch))] if training else index
        rows = table[batch] if training else table[CANDIDATES:]
        return model(x_=parts(rows), y=codes[batch] if training else None, candidate_x_=parts(table[others]), candidate_y=codes[others],
                     context_size=case["neighbors"], is_train=training).squeeze(-1)

    def predict():
        model.eval()
        with torch.no_grad():
            s = scores(None)
        model.train()
        return flat([s.softmax(-1) if task == "classes" else s if task == "regression" else s.sigmoid()])

    embedding = case.get("embedding", {})
    result = {
        "name": case["name"], "columns": case["columns"], "categoricalColumns": list(case["categorical"]),
        "cardinalities": list(case["categorical"].values()), "binaryColumns": case["binary"], "task": task, "outputs": outputs,
        "width": case["width"], "multiplier": case["multiplier"], "encoder": case["encoder"], "predictor": case["predictor"],
        "normalization": case["normalization"], "activation": case["activation"], "neighbors": case["neighbors"],
        "frequencies": embedding.get("n_frequencies", 0), "embeddingDimension": embedding.get("d_embedding", 0),
        "lite": embedding.get("lite", False), "chunk": case.get("chunk", 0),
        "candidates": flat([table[:CANDIDATES]]), "targets": flat([target]), "x": flat([table[CANDIDATES:]]),
        "weights": flat(order(model)), "output": predict(),
    }
    optimizer = torch.optim.AdamW(model.parameters(), lr=RATE, weight_decay=DECAY)
    losses = []
    for batch in BATCHES:
        optimizer.zero_grad()
        loss = LOSSES[task](scores(batch), labels[batch])
        losses.append(float(loss.detach()))
        loss.backward()
        optimizer.step()
    return result | {"losses": losses, "after": flat(order(model)), "outputAfter": predict()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    model_type = official(args.source)
    write_or_verify(FIXTURE, {"rate": RATE, "decay": DECAY, "batches": BATCHES, "cases": [run(case, model_type) for case in CASES]},
                    args.write, relative_tolerance=1e-9)


if __name__ == "__main__":
    main()
