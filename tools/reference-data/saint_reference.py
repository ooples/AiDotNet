"""Reference values for SAINTNetwork: output, loss and weights over three AdamW steps, and its pre-training loss, without dropout.

Runs the authors' code, github.com/somepago/saint (Apache-2.0) at commit e288e84c77a54cfd2ffb55a53678fb7cbbb16630, as it is.
Their training loop reads its data from OpenML, so the few lines around the model are repeated here: what train.py does with a
batch, and the loss that pretraining.py builds with its default options.

Usage (needs torch and einops): python saint_reference.py --source <checkout of saint> [--write]
"""
import argparse
import os
import sys

import numpy as np
import torch
from torch import nn

from _fixture import REPO, write_or_verify

FIXTURE = os.path.join(REPO, "tests", "AiDotNet.Tests", "NeuralNetworks", "ReferenceData", "saint_reference.json")
ROWS, STEPS, RATE, DECAY, WIDTH, HEADS = 6, 3, 1e-3, 0.01, 4, 2
MIXUP, TEMPERATURE, CONTRASTIVE, DENOISE_CATEGORIES, DENOISE_NUMBERS = 0.2, 0.7, 0.5, 1.0, 10.0
EVERY = 7  # the fixture keeps every seventh weight after training; the output after training depends on all of them

# categorical: the table's categorical columns with their number of categories; missing: (row, column) without a value.
CASES = [
    dict(name="columns and rows, three classes, missing values", attention="colrow", layers=2, columns=4, categorical={1: 3, 3: 2},
         task="classes", outputs=3, missing=[(0, 0), (2, 1), (5, 2), (5, 3)]),
    dict(name="columns, binary, numbers only", attention="col", layers=2, columns=3, categorical={}, task="binary", outputs=1),
    dict(name="rows, regression, categories only", attention="row", layers=1, columns=3, categorical={0: 2, 1: 4, 2: 3},
         task="regression", outputs=2),
]


def flat(tensors):
    return [float(v) for t in tensors for v in t.detach().reshape(-1)]


def linear(layer):
    """This library's linear layers store [inputs, outputs]."""
    return (layer.weight.T,) if layer.bias is None else (layer.weight.T, layer.bias)


def order(model):
    """The weights the predictions use, in this library's order. The entries are views of the model's weights."""
    counts, first = model.categories, 1
    yield model.embeds.weight[:1]  # the [CLS] vector: category 0 of a column of its own
    for i, count in enumerate(counts):
        yield model.embeds.weight[first:first + count]
        yield model.mask_embeds_cat.weight[2 * (i + 1)][None]
        first += count
    if model.num_continuous:
        yield model.mask_embeds_cont.weight[::2]
        for i, bias in ((0, False), (0, True), (2, False), (2, True)):
            for column in model.simple_MLP:
                yield column.layers[i].bias if bias else column.layers[i].weight.T
    for stage in model.transformer.layers:
        for part in stage:
            yield from part.norm.parameters()
            block = part.fn.fn
            if hasattr(block, "to_qkv"):
                yield from (weight.T for weight in block.to_qkv.weight.chunk(3))
                yield from linear(block.to_out)
            else:
                yield from linear(block.net[0])
                yield from linear(block.net[3])
    yield from linear(model.mlpfory.layers[0])
    yield from linear(model.mlpfory.layers[2])


def perceptron(mlp):
    yield from linear(mlp.layers[0])
    yield from linear(mlp.layers[2])


def pretraining_order(model):
    yield from perceptron(model.pt_mlp)
    yield from perceptron(model.pt_mlp2)
    for column in [*model.mlp1.layers[1:], *model.mlp2.layers]:  # the first one belongs to [CLS] and is never trained
        yield from perceptron(column)


LOSSES = {"classes": nn.CrossEntropyLoss(), "binary": nn.BCEWithLogitsLoss(), "regression": nn.MSELoss()}


def build(case, SAINT):
    categories = list(case["categorical"].values())
    model = SAINT(categories=(1, *categories), num_continuous=case["columns"] - len(categories), dim=WIDTH, dim_out=1,
                  depth=case["layers"], heads=HEADS, attn_dropout=0.0, ff_dropout=0.0, attentiontype=case["attention"],
                  final_mlp_style="sep", y_dim=case["outputs"])
    model.categories = categories
    with torch.no_grad():
        for weight in model.parameters():
            weight.copy_(torch.round(weight, decimals=5))  # keeps the fixture small
    return model


def run(case, SAINT, embed_data_mask):
    torch.manual_seed(3)
    generator = np.random.RandomState(5)
    categorical, outputs, task = case["categorical"], case["outputs"], case["task"]
    numeric = [c for c in range(case["columns"]) if c not in categorical]
    table = np.round(generator.randn(ROWS, case["columns"]), 5)
    for column, count in categorical.items():
        table[:, column] = np.arange(ROWS) % count
    present = np.ones_like(table, dtype=int)
    for row, column in case.get("missing", []):
        present[row, column] = 0
        table[row, column] = 0  # never read: the mask puts the column's vector for missing values in its place

    def parts(rows, there):
        ones = np.ones((ROWS, 1), dtype=int)
        return (torch.tensor(np.hstack([0 * ones, rows[:, list(categorical)]]).astype(int)), torch.tensor(rows[:, numeric]),
                torch.tensor(np.hstack([ones, there[:, list(categorical)]])), torch.tensor(there[:, numeric]))

    if task == "regression":
        target = torch.tensor(np.round(generator.randn(ROWS, outputs), 5))
    elif task == "classes":
        target = nn.functional.one_hot(torch.tensor(generator.randint(0, outputs, ROWS)).long(), outputs).double()
    else:
        target = torch.tensor(generator.randint(0, 2, (ROWS, outputs))).double()

    model = build(case, SAINT)

    def scores():
        _, categories, numbers = embed_data_mask(*parts(table, present), model)
        return model.mlpfory(model.transformer(categories, numbers)[:, 0, :])

    def predict():
        s = scores()
        return flat([s.softmax(-1) if task == "classes" else s if task == "regression" else s.sigmoid()])

    result = {"name": case["name"], "attention": case["attention"], "layers": case["layers"], "columns": case["columns"],
              "categoricalColumns": list(categorical), "cardinalities": list(categorical.values()), "task": task, "outputs": outputs,
              "x": table.reshape(-1).tolist(), "missing": [r * case["columns"] + c for r, c in case.get("missing", [])],
              "target": flat([target]), "weights": flat(order(model)), "output": predict()}

    # pretraining.py with its default tasks (contrastive and denoising) and two projection heads. The table has no missing
    # values here, because the authors would let the network name "missing" as a category of its own.
    generator = np.random.RandomState(7)
    there = np.ones_like(present)
    corrupted = np.where(generator.rand(*table.shape) < 0.3, table[generator.permutation(ROWS)], table)
    partners = generator.permutation(ROWS)
    categories, numbers, category_mask, number_mask = parts(table, there)
    _, *noisy = embed_data_mask(*parts(corrupted, there), model)
    _, *clean = embed_data_mask(categories, numbers, category_mask, number_mask, model)
    noisy = [MIXUP * part + (1 - MIXUP) * part[partners] for part in noisy]
    views = [model.transformer(*view) for view in (clean, noisy)]
    views = [(view / view.norm(dim=-1, keepdim=True)).flatten(1, 2) for view in views]
    first, second = model.pt_mlp(views[0]), model.pt_mlp2(views[1])
    logits, same = first @ second.T / TEMPERATURE, torch.arange(ROWS)
    cross_entropy = nn.CrossEntropyLoss()
    contrastive = CONTRASTIVE * (cross_entropy(logits, same) + cross_entropy(logits.T, same)) / 2
    category_scores, number_scores = model(*noisy)
    denoising = DENOISE_CATEGORIES * sum(cross_entropy(category_scores[j], categories[:, j]) for j in range(1, categories.shape[1]))
    if numeric:
        denoising = denoising + DENOISE_NUMBERS * nn.MSELoss()(torch.cat(number_scores, 1), numbers)
    loss = contrastive + denoising
    loss.backward()
    result["pretraining"] = {
        "corrupted": corrupted.reshape(-1).tolist(), "partners": partners.tolist(), "weights": flat(pretraining_order(model)),
        "loss": float(loss.detach()), "contrastive": float(contrastive.detach()),
        "blockGradient": flat([model.transformer.layers[0][0].fn.fn.to_out.weight.grad.T]),
    }

    model.zero_grad()
    optimizer = torch.optim.AdamW(model.parameters(), lr=RATE, weight_decay=DECAY)
    losses = []
    for _ in range(STEPS):
        optimizer.zero_grad()
        loss = LOSSES[task](scores(), target)
        losses.append(float(loss.detach()))
        loss.backward()
        optimizer.step()
    return result | {"losses": losses, "after": flat(order(model))[::EVERY], "outputAfter": predict()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    sys.path.append(args.source)
    from augmentations import embed_data_mask
    from models import SAINT

    torch.set_default_dtype(torch.float64)
    write_or_verify(FIXTURE, {
        "generator": "tools/reference-data/saint_reference.py", "torch": torch.__version__, "rows": ROWS, "rate": RATE,
        "decay": DECAY, "width": WIDTH, "heads": HEADS, "every": EVERY, "mixup": MIXUP, "temperature": TEMPERATURE,
        "contrastiveWeight": CONTRASTIVE, "categoryWeight": DENOISE_CATEGORIES, "numberWeight": DENOISE_NUMBERS,
        "cases": [run(case, SAINT, embed_data_mask) for case in CASES],
    }, args.write, relative_tolerance=1e-9)


if __name__ == "__main__":
    main()
