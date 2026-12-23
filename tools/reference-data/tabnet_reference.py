"""Reference values for TabNetNetwork: output, loss and weights over three Adam steps, attention masks, and the loss of its
pre-training.

Runs pytorch-tabnet, github.com/dreamquark-ai/tabnet (MIT) at commit 2c0c4ebd2bb1cb639ea94ab4b11823bc49265588, as it is, in
double precision. The authors' TensorFlow 1 code has the same layers, but no pre-training.

Usage (needs torch): python tabnet_reference.py --source <checkout of tabnet> [--write]
"""
import argparse
import importlib.machinery
import os
import sys
import types

import numpy as np
import torch
from torch import nn

from _fixture import REPO, write_or_verify

FIXTURE = os.path.join(REPO, "tests", "AiDotNet.Tests", "NeuralNetworks", "ReferenceData", "tabnet_reference.json")
ROWS, STEPS, RATE, SPARSITY, MOMENTUM = 10, 3, 0.02, 0.05, 0.01  # 0.01 is the package's fixed momentum of the input norm

# categorical: the table's categorical columns as (cardinality, embedding dimension); groups: columns that share a mask value.
CASES = [
    dict(name="mixed columns, three classes, ghost batches of 4", columns=5, categorical={1: (3, 2), 3: (4, 1)}, task="classes",
         outputs=3, decision=4, attention=3, steps=3, shared=2, independent=2, ghost=4),
    dict(name="entmax, grouped numbers, regression", columns=4, categorical={}, task="regression", outputs=2, decision=3,
         attention=3, steps=2, shared=1, independent=1, ghost=128, mask="entmax", groups=[[0, 2]]),
    dict(name="no shared layers, a group with a category, binary", columns=4, categorical={0: (3, 2)}, task="binary", outputs=1,
         decision=3, attention=2, steps=2, shared=0, independent=2, ghost=128, groups=[[0, 3]]),
    dict(name="the paper's layers, mixed columns", columns=4, categorical={1: (4, 1), 2: (2, 1)}, task="classes", outputs=3,
         decision=3, attention=3, steps=2, shared=2, independent=2, ghost=4),
    dict(name="shared layers only, categories only", columns=3, categorical={0: (2, 1), 1: (4, 1), 2: (3, 1)}, task="classes",
         outputs=2, decision=2, attention=4, steps=2, shared=2, independent=0, ghost=128),
]
LOSSES = {"classes": nn.CrossEntropyLoss(), "binary": nn.BCEWithLogitsLoss(), "regression": nn.MSELoss()}


def flat(tensors):
    return [float(v) for t in tensors for v in t.detach().reshape(-1)]


class Layout:
    """This library puts the numeric columns before the categories' vectors, and numbers the groups by their first feature."""

    def __init__(self, case, group_matrix):
        widths = [case["categorical"].get(column, (0, 1))[1] for column in range(case["columns"])]
        starts = np.concatenate([[0], np.cumsum(widths)])
        order = [c for c in range(case["columns"]) if c not in case["categorical"]] + list(case["categorical"])
        self.features = [int(starts[c]) + i for c in order for i in range(widths[c])]
        self.column = [c for c in range(case["columns"]) for _ in range(widths[c])]
        member = (group_matrix > 0).int().argmax(0).tolist()
        self.groups = list(dict.fromkeys(member[f] for f in self.features))
        self.group_of_column = [member[int(start)] for start in starts[:-1]]


def norm(gbn, columns=None):
    batch_norm = getattr(gbn, "bn", gbn)
    for weight in (batch_norm.weight, batch_norm.bias):
        yield weight if columns is None else weight[columns]


def transformer(block):
    """The two parts of a feature transformer; either can be missing."""
    return [list(getattr(part, "glu_layers", [])) for part in (block.shared, block.specifics)]


def encoder_order(embedder, encoder, layout):
    """The encoder's weights in this library's order. Its linear layers store [inputs, outputs]."""
    yield from (table.weight for table in getattr(embedder, "embeddings", []))
    blocks = [transformer(block) for block in (encoder.initial_splitter, *encoder.feat_transformers)]
    shared, specific = blocks[0][0], [block[1] for block in blocks]
    for i, layer in enumerate(shared):
        yield layer.fc.weight.T[layout.features] if i == 0 else layer.fc.weight.T
    for layers in specific:
        for i, layer in enumerate(layers):
            yield layer.fc.weight.T[layout.features] if i == 0 and not shared else layer.fc.weight.T
    for attention in encoder.att_transformers:
        yield attention.fc.weight.T[:, layout.groups]
    yield from norm(encoder.initial_bn, layout.features)
    for block in blocks:
        for layer in (*block[0], *block[1]):
            yield from norm(layer.bn)
    for attention in encoder.att_transformers:
        yield from norm(attention.bn, layout.groups)


def decoder_order(decoder, layout):
    blocks = [transformer(block) for block in decoder.feat_transformers]
    yield from (layer.fc.weight.T for layer in blocks[0][0])
    for block in blocks:
        yield from (layer.fc.weight.T for layer in block[1])
    yield decoder.reconstruction_layer.weight.T[:, layout.features]
    for block in blocks:
        for layer in (*block[0], *block[1]):
            yield from norm(layer.bn)


def rounded(model):
    with torch.no_grad():
        for weight in model.parameters():
            weight.copy_(torch.round(weight, decimals=5))  # keeps the fixture small
    return model


def run(case, tab_network, loss_of_pretraining, group_matrix_of):
    torch.manual_seed(3)
    generator = np.random.RandomState(5)
    categorical, outputs, task = case["categorical"], case["outputs"], case["task"]
    table = np.round(generator.randn(ROWS, case["columns"]) * 64) / 64  # the package casts to float32, which holds these exactly
    for column, (count, _) in categorical.items():
        table[:, column] = np.arange(ROWS) % count
    x = torch.tensor(table)
    if task == "regression":
        target = torch.tensor(np.round(generator.randn(ROWS, outputs), 5))
    elif task == "classes":
        target = nn.functional.one_hot(torch.tensor(generator.randint(0, outputs, ROWS)).long(), outputs).double()
    else:
        target = torch.tensor(generator.randint(0, 2, (ROWS, outputs))).double()

    groups = group_matrix_of(case.get("groups", []), case["columns"])
    settings = dict(
        n_d=case["decision"], n_a=case["attention"], n_steps=case["steps"], gamma=1.5, cat_idxs=list(categorical),
        cat_dims=[count for count, _ in categorical.values()], cat_emb_dim=[width for _, width in categorical.values()],
        n_independent=case["independent"], n_shared=case["shared"], virtual_batch_size=case["ghost"], momentum=MOMENTUM,
        mask_type=case.get("mask", "sparsemax"), group_attention_matrix=groups)

    pretraining = rounded(tab_network.TabNetPretraining(case["columns"], pretraining_ratio=0.5, **settings))
    layout = Layout(case, pretraining.embedder.embedding_group_matrix)
    hidden = torch.tensor(generator.rand(ROWS, groups.shape[0]) < 0.4).double()
    kept = pretraining.masker.group_matrix
    pretraining.masker.forward = lambda embedded: ((1 - hidden @ kept) * embedded, hidden, hidden @ kept)
    result = {"pretraining": {
        "hidden": flat([hidden[:, layout.groups]]),
        "weights": flat([*encoder_order(pretraining.embedder, pretraining.encoder, layout), *decoder_order(pretraining.decoder, layout)]),
    }}
    loss = loss_of_pretraining(*pretraining(x))
    loss.backward()
    result["pretraining"] |= {
        "loss": float(loss.detach()),
        "maskGradient": flat([pretraining.encoder.att_transformers[0].fc.weight.grad.T[:, layout.groups]]),
        "embeddingGradient": flat([table.weight.grad for table in getattr(pretraining.embedder, "embeddings", [])]),
    }

    model = rounded(tab_network.TabNet(case["columns"], outputs, **settings))

    def order():
        yield from encoder_order(model.embedder, model.tabnet.encoder, layout)
        yield model.tabnet.final_mapping.weight.T

    def predict():
        model.eval()
        with torch.no_grad():
            s = model(x)[0]
        model.train()
        return flat([s.softmax(-1) if task == "classes" else s if task == "regression" else s.sigmoid()])

    result = {
        "name": case["name"], "columns": case["columns"], "categoricalColumns": list(categorical),
        "cardinalities": settings["cat_dims"], "embeddingDimensions": settings["cat_emb_dim"], "task": task, "outputs": outputs,
        "decision": case["decision"], "attention": case["attention"], "steps": case["steps"], "shared": case["shared"],
        "independent": case["independent"], "ghost": case["ghost"], "mask": settings["mask_type"],
        "groups": layout.group_of_column if case.get("groups") else [], "x": table.reshape(-1).tolist(), "target": flat([target]),
        "weights": flat(order()), "output": predict(),
    } | result
    optimizer = torch.optim.Adam(model.parameters(), lr=RATE)
    losses = []
    for _ in range(STEPS):
        optimizer.zero_grad()
        scores, negative_entropy = model(x)
        loss = LOSSES[task](scores, target) - SPARSITY * negative_entropy
        losses.append(float(loss.detach()))
        loss.backward()
        optimizer.step()
    result |= {"losses": losses, "after": flat(order()), "outputAfter": predict()}

    model.eval()
    with torch.no_grad():
        explanation, masks = model.forward_masks(x)
    to_columns = nn.functional.one_hot(torch.tensor(layout.column), case["columns"]).double()
    return result | {"explanation": flat([explanation @ to_columns]), "masks": flat([masks[i] @ to_columns for i in range(case["steps"])])}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, args.source)
    # Only the package's scoring helpers need these, and nothing here calls them.
    for name in ("sklearn", "sklearn.metrics", "sklearn.utils", "sklearn.utils.multiclass", "scipy", "scipy.sparse", "pandas"):
        stub = types.ModuleType(name)
        stub.__getattr__ = lambda attribute: (_ for _ in ()).throw(AttributeError(attribute)) if attribute.startswith("__") else object
        stub.__spec__ = importlib.machinery.ModuleSpec(name, None)
        sys.modules[name] = stub
    from pytorch_tabnet import tab_network
    from pytorch_tabnet.metrics import UnsupervisedLoss
    from pytorch_tabnet.utils import create_group_matrix

    torch.set_default_dtype(torch.float64)
    torch.FloatTensor = torch.DoubleTensor  # the package makes the factor sqrt(0.5) with it
    write_or_verify(FIXTURE, {
        "generator": "tools/reference-data/tabnet_reference.py", "torch": torch.__version__, "rows": ROWS, "rate": RATE,
        "sparsity": SPARSITY, "momentum": MOMENTUM, "relaxation": 1.5,
        "cases": [run(case, tab_network, UnsupervisedLoss, create_group_matrix) for case in CASES],
    }, args.write, relative_tolerance=1e-9)


if __name__ == "__main__":
    main()
