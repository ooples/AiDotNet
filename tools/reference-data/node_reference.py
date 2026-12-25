"""Reference values for NODENetwork from the authors' ODST layer: the start of the thresholds and temperatures from data, the
gradients of the first step, and output, losses and weights over three Adam steps. As in the authors' notebooks a tree holds
tree_dim values (3 for regression, one more than the classes for classification) and only the first ones are averaged.

The layer is the copy in pytorch_tabular 1.2.0 (MIT), taken from github.com/Qwicen/node (MIT). It runs in double precision with
1.5-entmax and 1.5-entmoid, and the answers of its trees are averaged, as in the authors' network. Two things are replaced: the
random quantiles are recorded so that the library can use the same ones, and torch.jit.script, which newer PyTorch versions no
longer have, returns the function uncompiled. The package's __init__ files aren't run, because they need PyTorch Lightning.

Usage (needs torch): pip install --no-deps --target <folder> pytorch_tabular==1.2.0
                     python node_reference.py --source <folder> [--write]
"""
import argparse
import importlib
import os
import sys
import types
import warnings

import numpy as np
import torch
from torch import nn

from _fixture import REPO, write_or_verify

FIXTURE = os.path.join(REPO, "tests", "AiDotNet.Tests", "NeuralNetworks", "ReferenceData", "node_reference.json")
ROWS, STEPS, RATE = 40, 3, 1e-2
CASES = [
    dict(name="regression", task="regression", columns=5, trees=3, depth=3, outputs=1, tree_dim=3),
    dict(name="three classes", task="multiclass", columns=4, trees=2, depth=2, outputs=3, tree_dim=4),
]


def load(source):
    torch.jit.script = lambda function: function
    layers = "pytorch_tabular.models.common.layers"
    for name in ("pytorch_tabular", "pytorch_tabular.models", "pytorch_tabular.models.common", layers):
        sys.modules[name] = types.ModuleType(name)
        sys.modules[name].__path__ = [os.path.join(source, *name.split("."))]
    utils = types.ModuleType("pytorch_tabular.utils")
    utils.check_numpy = lambda x: x.detach().cpu().numpy() if isinstance(x, torch.Tensor) else np.asarray(x)
    sys.modules["pytorch_tabular.utils"] = utils
    sys.modules[layers].ModuleWithInit = importlib.import_module(layers + ".misc").ModuleWithInit
    return importlib.import_module(layers + ".soft_trees").ODST, importlib.import_module(layers + ".activations")


def flat(tensors):
    return [float(v) for t in tensors for v in t.detach().reshape(-1)]


def weights(layer, value=lambda parameter: parameter):
    """The trained weights (or their gradients) in this library's order. It numbers a tree's leaves from left to right with the first split as the
    highest digit; ODST numbers them with the first split as the lowest digit and 1 for left."""
    depth = layer.depth
    leaves = [sum((1 - (leaf >> (depth - 1 - level) & 1)) << level for level in range(depth)) for leaf in range(2 ** depth)]
    logits, thresholds, temperatures, response = (
        value(p) for p in (layer.feature_selection_logits, layer.feature_thresholds, layer.log_temperatures, layer.response))
    return flat([logits.permute(1, 2, 0), thresholds, temperatures, response[:, :, leaves].transpose(1, 2)])


def run(case, ODST, activations):
    torch.manual_seed(3)
    generator = np.random.RandomState(5)
    outputs, regression = case["outputs"], case["task"] == "regression"
    x = torch.tensor(generator.randn(ROWS, case["columns"]) * 2 + 0.5)
    if regression:
        target = torch.sin(x[:, :1]) + 0.5 * x[:, 1:2]
    else:
        target = nn.functional.one_hot(torch.arange(ROWS) % outputs, outputs).double()
    layer = ODST(case["columns"], case["trees"], depth=case["depth"], tree_output_dim=case["tree_dim"], flatten_output=False,
                 choice_function=activations.entmax15, bin_function=activations.entmoid15).double()
    quantiles = generator.rand(case["trees"], case["depth"])
    draw, np.random.beta = np.random.beta, lambda a, b, size: quantiles
    try:
        with torch.no_grad(), warnings.catch_warnings():
            warnings.simplefilter("ignore")  # the layer warns below 1000 rows; the library starts from 32
            layer(x[:32])
    finally:
        np.random.beta = draw

    def scores():
        return layer(x)[..., :outputs].mean(-2)

    def predict():
        with torch.no_grad():
            return flat([scores() if regression else scores().softmax(-1)])

    loss_function = nn.MSELoss() if regression else nn.CrossEntropyLoss()
    before, output = weights(layer), predict()
    optimizer = torch.optim.Adam([p for p in layer.parameters() if p.requires_grad], lr=RATE)
    losses, gradients, after_one = [], None, None
    for _ in range(STEPS):
        optimizer.zero_grad()
        loss = loss_function(scores(), target)
        losses.append(float(loss.detach()))
        loss.backward()
        if gradients is None:
            gradients = weights(layer, lambda parameter: parameter.grad)
        optimizer.step()
        if after_one is None:
            after_one = weights(layer)
    return {**case, "x": flat([x]), "target": flat([target]), "quantiles": quantiles.reshape(-1).tolist(), "weights": before,
            "output": output, "losses": losses, "gradients": gradients, "afterOne": after_one, "after": weights(layer), "outputAfter": predict()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    torch.set_default_dtype(torch.float64)
    ODST, activations = load(args.source)
    data = {"generator": "tools/reference-data/node_reference.py", "torch": torch.__version__, "rows": ROWS, "rate": RATE,
            "cases": [run(case, ODST, activations) for case in CASES]}
    write_or_verify(FIXTURE, data, args.write, relative_tolerance=1e-9)


if __name__ == "__main__":
    main()
