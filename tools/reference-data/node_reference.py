"""Reference values for NODE (Popov, Morozov and Babenko 2019, "Neural Oblivious Decision Ensembles for Deep Learning on Tabular
Data") from the authors' code, https://github.com/Qwicen/node (MIT), commit 3bae6a8a63f0205683270b6d566d9cfa659403e4.

The networks are those of the authors' notebooks: lib.DenseBlock, then the average of the trees' first channels. Their start
from the data runs with recorded percentiles instead of random ones. The three updates are those of qhoptim 1.1.0 (MIT), the
package the notebooks train with. Categorical columns, which the authors replace by numbers before training, go through
nn.Embedding tables here.

    python tools/reference-data/node_reference.py --source <checkout of the repository> [--write]
"""
import argparse
import importlib.util
import os
import sys
import types

import numpy as np
import torch
from torch import nn

from _fixture import REPO, write_or_verify

FIXTURE = os.path.join(REPO, "tests", "AiDotNet.Tests", "NeuralNetworks", "ReferenceData", "node_reference.json")
ROWS, STEPS, RATE = 10, 3, 0.02
CASES = [
    dict(name="one layer, regression", columns=4, categorical={}, task="regression", outputs=1, trees=5, depth=3, channels=3,
         layers=1, choice="entmax", cutoff=1.0),
    dict(name="three layers with limited features, categories, classes", columns=5, categorical={1: (3, 2), 4: (4, 2)},
         task="classes", outputs=3, trees=4, depth=2, channels=4, layers=3, max_features=17, choice="entmax", cutoff=0.5),
    dict(name="two layers, sparsemax, binary", columns=4, categorical={}, task="binary", outputs=1, trees=6, depth=3, channels=2,
         layers=2, choice="sparsemax", cutoff=2.0),
    dict(name="two layers, softmax, two targets", columns=3, categorical={}, task="regression", outputs=2, trees=3, depth=4,
         channels=2, layers=2, choice="softmax", cutoff=1.0),
]
LOSSES = {"classes": nn.CrossEntropyLoss(), "binary": nn.BCEWithLogitsLoss(), "regression": nn.MSELoss()}


def flat(tensors):
    return [float(v) for t in tensors for v in t.detach().reshape(-1)]


class Network(nn.Module):
    def __init__(self, case, arch, choice, bins):
        super().__init__()
        self.numeric = [c for c in range(case["columns"]) if c not in case["categorical"]]
        self.categorical, self.outputs = list(case["categorical"]), case["outputs"]
        self.tables = nn.ModuleList(nn.Embedding(*size) for size in case["categorical"].values())
        features = len(self.numeric) + sum(width for _, width in case["categorical"].values())
        self.block = arch.DenseBlock(features, case["trees"], case["layers"], tree_dim=case["channels"],
                                     max_features=case.get("max_features"), flatten_output=False, depth=case["depth"],
                                     choice_function=choice, bin_function=bins, threshold_init_cutoff=case["cutoff"])

    def forward(self, x):
        vectors = [table(x[:, column].long()) for column, table in zip(self.categorical, self.tables)]
        return self.block(torch.cat([x[:, self.numeric], *vectors], dim=1))[..., :self.outputs].mean(dim=-2)

    def order(self):
        """The weights in this library's order, which puts the trees first."""
        yield from (table.weight for table in self.tables)
        for layer in self.block:
            yield layer.feature_selection_logits.permute(1, 2, 0)
            yield layer.feature_thresholds
            yield layer.log_temperatures
            yield layer.response.transpose(1, 2)


def rows_of(generator, case, count):
    table = np.round(generator.randn(count, case["columns"]), 5)
    for column, (categories, _) in case["categorical"].items():
        table[:, column] = np.arange(count) % categories
    return torch.tensor(table)


def run(case, arch, functions, optimizer_type):
    torch.manual_seed(3)
    generator = np.random.RandomState(5)
    outputs, task = case["outputs"], case["task"]
    start, x = rows_of(generator, case, 15), rows_of(generator, case, ROWS)
    if task == "regression":
        target = torch.tensor(np.round(generator.randn(ROWS, outputs), 5))
    elif task == "classes":
        target = nn.functional.one_hot(torch.tensor(generator.randint(0, outputs, ROWS)).long(), outputs).double()
    else:
        target = torch.tensor(generator.randint(0, 2, (ROWS, outputs))).double()

    model = Network(case, arch, *functions[case["choice"]]).double()
    with torch.no_grad():
        for weight in model.order():
            weight.copy_(torch.where(torch.isnan(weight), 0.0, torch.round(weight, decimals=5)))
    result = {
        "name": case["name"], "columns": case["columns"], "categoricalColumns": list(case["categorical"]),
        "cardinalities": [count for count, _ in case["categorical"].values()],
        "embeddingDimensions": [width for _, width in case["categorical"].values()], "task": task, "outputs": outputs,
        "trees": case["trees"], "depth": case["depth"], "channels": case["channels"], "layers": case["layers"],
        "maxFeatures": case.get("max_features") or 0, "choice": case["choice"], "cutoff": case["cutoff"],
        "start": flat([start]), "x": flat([x]), "target": flat([target]), "weights": flat(model.order()),
    }

    shares = []

    def beta(a, b, size):
        assert a == b == 1.0
        shares.append(np.round(generator.rand(*size), 5))
        return shares[-1]

    original, np.random.beta = np.random.beta, beta
    try:
        with torch.no_grad():
            model(start)
    finally:
        np.random.beta = original

    def predict():
        with torch.no_grad():
            s = model(x)
        return flat([s.softmax(-1) if task == "classes" else s if task == "regression" else s.sigmoid()])

    result |= {"shares": [share.reshape(-1).tolist() for share in shares], "started": flat(model.order()), "output": predict()}
    optimizer = optimizer_type([w for w in model.parameters() if w.requires_grad], lr=RATE, nus=(0.7, 1.0), betas=(0.95, 0.998))
    losses = []
    for _ in range(STEPS):
        optimizer.zero_grad()
        loss = LOSSES[task](model(x), target)
        losses.append(float(loss.detach()))
        loss.backward()
        optimizer.step()
    return result | {"losses": losses, "after": flat(model.order()), "outputAfter": predict()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    # lib/__init__.py also imports the data loaders and the trainer, with packages nothing here needs.
    package = types.ModuleType("node_lib")
    package.__path__ = [os.path.join(args.source, "lib")]
    sys.modules["node_lib"] = package
    utils = types.ModuleType("node_lib.utils")
    utils.check_numpy = lambda x: x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)
    sys.modules["node_lib.utils"] = utils
    for name in ("nn_utils", "odst", "arch"):
        spec = importlib.util.spec_from_file_location(f"node_lib.{name}", os.path.join(args.source, "lib", f"{name}.py"))
        sys.modules[spec.name] = module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
    arch, units = sys.modules["node_lib.arch"], sys.modules["node_lib.nn_utils"]
    from qhoptim.pyt import QHAdam

    # The authors' sparsemax subtracts the largest score from its input in place, which would shift the weights themselves.
    functions = {
        "entmax": (units.entmax15, units.entmoid15),
        "sparsemax": (lambda scores, dim: units.sparsemax(scores.clone(), dim), units.sparsemoid),
        "softmax": (nn.functional.softmax, torch.sigmoid),
    }
    write_or_verify(FIXTURE, {
        "generator": "tools/reference-data/node_reference.py", "torch": torch.__version__, "rows": ROWS, "rate": RATE,
        "cases": [run(case, arch, functions, QHAdam) for case in CASES],
    }, args.write, relative_tolerance=1e-9)


if __name__ == "__main__":
    main()
