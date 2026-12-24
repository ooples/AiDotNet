"""Reference values for TabM (Gorishniy, Kotelnikov and Babenko 2024, "TabM: Advancing Tabular Deep Learning With
Parameter-Efficient Ensembling") from the authors' packages: https://github.com/yandex-research/tabm (Apache-2.0), commit
b53fd7cf2d9be2d66b918ca6cf66e0365e4ce11c, and https://github.com/yandex-research/rtdl-num-embeddings (MIT), commit
a8fc25025c83f2321c63ff127a3bcef83bb1bfb5.

The loss and the prediction are those of the authors' example.ipynb: each member's own loss, and the average of the members'
answers. The updates are its AdamW with the gradients clipped to norm 1.

    python tools/reference-data/tabm_reference.py --tabm <checkout> --embeddings <checkout> [--write]
"""
import argparse
import os
import sys

import numpy as np
import torch
from torch import nn

from _fixture import REPO, write_or_verify

FIXTURE = os.path.join(REPO, "tests", "AiDotNet.Tests", "NeuralNetworks", "ReferenceData", "tabm_reference.json")
ROWS, STEPS, RATE, DECAY = 9, 3, 0.02, 0.1
CASES = [
    dict(name="tabm, categories, classes", columns=5, categorical={1: 3, 4: 4}, task="classes", outputs=3, arch="tabm", members=4,
         blocks=2, width=6, activation="ReLU"),
    dict(name="tabm, piecewise linear, regression", columns=3, categorical={0: 3}, task="regression", outputs=1, arch="tabm",
         members=3, blocks=1, width=5, activation="SiLU", embedding="PiecewiseLinear", dimension=3, bins=4),
    dict(name="mini, periodic, binary", columns=3, categorical={}, task="binary", outputs=1, arch="tabm-mini", members=3, blocks=2,
         width=5, activation="ReLU", embedding="Periodic", dimension=2, frequencies=3),
    dict(name="packed, linear, two targets", columns=4, categorical={2: 2}, task="regression", outputs=2, arch="tabm-packed",
         members=2, blocks=2, width=4, activation="Tanh", embedding="LinearReLU", dimension=3),
    dict(name="tabm, one member", columns=3, categorical={}, task="regression", outputs=1, arch="tabm", members=1, blocks=1, width=4,
         activation="ReLU"),
]
LOSSES = {"classes": nn.functional.cross_entropy, "binary": nn.functional.binary_cross_entropy_with_logits,
          "regression": nn.functional.mse_loss}


def flat(tensors):
    return [float(v) for t in tensors for v in t.detach().reshape(-1)]


def order(model):
    """The weights in this library's order, which puts the vectors of the numbers last unless the ensemble holds them itself."""
    import rtdl_num_embeddings as embeddings
    numbers = model.num_module
    if isinstance(numbers, embeddings.LinearReLUEmbeddings):
        yield from (numbers.linear.weight, numbers.linear.bias)
    backbone = model.backbone
    if hasattr(backbone, "affine"):
        yield backbone.affine.weight
    for block in backbone.blocks:
        layer = block[0]
        # PyTorch stores a shared matrix as [outputs, inputs].
        yield layer.weight if layer.weight.ndim == 3 else layer.weight.T
        if hasattr(layer, "r"):
            yield from (layer.r, layer.s)
        yield layer.bias
    yield from (model.output.weight, model.output.bias)
    if isinstance(numbers, embeddings.PeriodicEmbeddings):
        yield from (numbers.periodic.weight, numbers.linear.weight, numbers.linear.bias)
    if isinstance(numbers, embeddings.PiecewiseLinearEmbeddings):
        yield from (numbers.linear0.weight, numbers.linear0.bias, numbers.linear.weight)


def rows_of(generator, case, count):
    table = np.round(generator.randn(count, case["columns"]), 5)
    for column, categories in case["categorical"].items():
        table[:, column] = np.arange(count) % categories
    # Equal numbers make equal quantiles, which the bins merge.
    if case.get("embedding") == "PiecewiseLinear":
        table[: count // 2, case["columns"] - 1] = 0.25
    return torch.tensor(table)


def run(case):
    import rtdl_num_embeddings as embeddings
    import tabm
    torch.manual_seed(3)
    generator = np.random.RandomState(7)
    outputs, task, members = case["outputs"], case["task"], case["members"]
    categorical = list(case["categorical"])
    numeric = [c for c in range(case["columns"]) if c not in categorical]
    table, x = rows_of(generator, case, 20), rows_of(generator, case, ROWS)
    if task == "regression":
        target = torch.tensor(np.round(generator.randn(ROWS, outputs), 5))
    elif task == "classes":
        target = nn.functional.one_hot(torch.tensor(generator.randint(0, outputs, ROWS)).long(), outputs).double()
    else:
        target = torch.tensor(generator.randint(0, 2, (ROWS, outputs))).double()

    kind, width = case.get("embedding"), case.get("dimension")
    if kind == "LinearReLU":
        numbers = embeddings.LinearReLUEmbeddings(len(numeric), width)
    elif kind == "Periodic":
        numbers = embeddings.PeriodicEmbeddings(len(numeric), width, n_frequencies=case["frequencies"], frequency_init_scale=0.3, lite=False)
    elif kind == "PiecewiseLinear":
        bins = embeddings.compute_bins(table[:, numeric], n_bins=case["bins"])
        numbers = embeddings.PiecewiseLinearEmbeddings(bins, width, activation=False, version="B")
    else:
        numbers = None
    model = tabm.TabM.make(n_num_features=len(numeric), cat_cardinalities=list(case["categorical"].values()), d_out=outputs,
                           num_embeddings=numbers, arch_type=case["arch"], k=members, n_blocks=case["blocks"], d_block=case["width"],
                           activation=case["activation"], dropout=0.0).double()
    with torch.no_grad():
        for weight in order(model):
            weight.copy_(torch.round(weight, decimals=5))
    assert sum(w.numel() for w in order(model)) == sum(w.numel() for w in model.parameters())

    def scores():
        return model(x[:, numeric] if numeric else None, x[:, categorical].long() if categorical else None)

    def predict():
        with torch.no_grad():
            s = scores()
        s = s.softmax(-1) if task == "classes" else s if task == "regression" else s.sigmoid()
        return flat([s.mean(1)])

    result = {
        "name": case["name"], "columns": case["columns"], "categoricalColumns": categorical,
        "cardinalities": list(case["categorical"].values()), "task": task, "outputs": outputs, "arch": case["arch"], "members": members,
        "blocks": case["blocks"], "width": case["width"], "activation": case["activation"], "embedding": kind or "None",
        "dimension": width or 0, "bins": case.get("bins", 48), "frequencies": case.get("frequencies", 48), "table": flat([table]),
        "x": flat([x]), "target": flat([target]), "weights": flat(order(model)), "output": predict(),
    }
    optimizer = torch.optim.AdamW(model.parameters(), lr=RATE, weight_decay=DECAY)
    losses = []
    for _ in range(STEPS):
        optimizer.zero_grad()
        loss = LOSSES[task](scores().flatten(0, 1), target.repeat_interleave(members, dim=0))
        losses.append(float(loss.detach()))
        loss.backward()
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
    return result | {"losses": losses, "after": flat(order(model)), "outputAfter": predict()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tabm", required=True)
    parser.add_argument("--embeddings", required=True)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    sys.path[:0] = [args.tabm, os.path.join(args.embeddings, "package"), args.embeddings]
    write_or_verify(FIXTURE, {
        "generator": "tools/reference-data/tabm_reference.py", "torch": torch.__version__, "rate": RATE, "decay": DECAY,
        "cases": [run(case) for case in CASES],
    }, args.write, relative_tolerance=1e-9)


if __name__ == "__main__":
    main()
