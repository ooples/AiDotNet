"""Reference values for TabTransformerNetwork: output, loss and weights over three AdamW steps, without dropout.

The authors of TabTransformer (Huang et al. 2020, arXiv:2012.06678) published no code. Two sources stand in for it:
- "paper": the model written here from the paper with torch's own transformer block (nn.TransformerEncoderLayer);
- "package": github.com/lucidrains/tab-transformer-pytorch (MIT), run as it is, at commit
  a85dfa9a623d5d7ee18d8b85f2ff3eb3fc9e8b29, the last one before it replaced the plain residual connections.

Usage (needs torch and einops): python tab_transformer_reference.py --source <checkout of tab-transformer-pytorch> [--write]
"""
import argparse
import importlib.util
import os

import numpy as np
import torch
from torch import nn

from _fixture import REPO, write_or_verify

FIXTURE = os.path.join(REPO, "tests", "AiDotNet.Tests", "NeuralNetworks", "ReferenceData", "tab_transformer_reference.json")
ROWS, STEPS, RATE, DECAY = 8, 3, 1e-2, 0.1

# categorical: the table's categorical columns with their number of categories; the others are numeric.
CASES = [
    dict(name="paper, three classes", source="paper", columns=5, categorical={1: 3, 4: 5}, task="classes", outputs=3),
    dict(name="paper, binary, columns added", source="paper", columns=4, categorical={0: 4, 2: 2}, task="binary", outputs=1, embedding="Add"),
    dict(name="paper, categories only, no column part", source="paper", columns=3, categorical={0: 3, 1: 2, 2: 4}, task="regression",
         outputs=2, embedding="None"),
    dict(name="package, regression", source="package", columns=5, categorical={0: 3, 3: 4}, task="regression", outputs=1),
    dict(name="package, several labels", source="package", columns=4, categorical={2: 5, 3: 2}, task="labels", outputs=3),
]
WIDTH, HEADS, LAYERS, HEAD_WIDTH = 8, 2, 2, 3
HIDDEN = (2, 1)  # the widths of the hidden layers of the head as multiples of its input


class PaperModel(nn.Module):
    """Section 2 of the paper. Each column has one more vector, for missing values."""

    def __init__(self, cardinalities, numbers, outputs, embedding):
        super().__init__()
        shared = {"Concatenate": WIDTH // 8, "Add": WIDTH, "None": 0}[embedding]
        self.add = embedding == "Add"
        self.vectors = nn.ModuleList(nn.Embedding(count + 1, WIDTH if self.add else WIDTH - shared) for count in cardinalities)
        self.shared = nn.Parameter(torch.randn(len(cardinalities), shared) * 0.02) if shared else None
        self.blocks = nn.ModuleList(
            nn.TransformerEncoderLayer(WIDTH, HEADS, 4 * WIDTH, dropout=0.0, activation="relu", batch_first=True) for _ in range(LAYERS))
        self.norm = nn.LayerNorm(numbers) if numbers else None
        size = len(cardinalities) * WIDTH + numbers
        self.head = nn.Sequential(nn.Linear(size, HIDDEN[0] * size), nn.SELU(), nn.BatchNorm1d(HIDDEN[0] * size),
                                  nn.Linear(HIDDEN[0] * size, HIDDEN[1] * size), nn.SELU(), nn.BatchNorm1d(HIDDEN[1] * size),
                                  nn.Linear(HIDDEN[1] * size, outputs))

    def forward(self, categories, numbers):
        x = torch.stack([table(categories[:, i]) for i, table in enumerate(self.vectors)], 1)
        if self.shared is not None:
            x = x + self.shared if self.add else torch.cat([x, self.shared.expand(len(x), -1, -1)], -1)
        for block in self.blocks:
            x = block(x)
        parts = [x.flatten(1)] + ([self.norm(numbers)] if self.norm else [])
        return self.head(torch.cat(parts, 1))

    def order(self):
        yield torch.cat([table.weight for table in self.vectors])
        if self.shared is not None:
            yield self.shared
        for block in self.blocks:
            attention = block.self_attn
            yield from (block.norm1.weight, block.norm1.bias)
            for weight, bias in zip(attention.in_proj_weight.chunk(3), attention.in_proj_bias.chunk(3)):
                yield from (weight.T, bias)
            yield from linear(attention.out_proj)
            yield from (block.norm2.weight, block.norm2.bias)
            yield from linear(block.linear1)
            yield from linear(block.linear2)
        if self.norm:
            yield from (self.norm.weight, self.norm.bias)
        for layer in self.head:
            if isinstance(layer, nn.Linear):
                yield from linear(layer)
            elif isinstance(layer, nn.BatchNorm1d):
                yield from (layer.weight, layer.bias)


def linear(layer):
    """This library's linear layers store [inputs, outputs]."""
    return layer.weight.T, layer.bias


def package_order(model):
    yield model.category_embed.weight
    yield model.shared_category_embed
    for attention, feed_forward in model.transformer.layers:
        yield from (attention.norm.weight, attention.norm.bias)
        for weight in attention.fn.to_qkv.weight.chunk(3):
            yield weight.T
        yield from linear(attention.fn.to_out)
        yield from (feed_forward.norm.weight, feed_forward.norm.bias)
        yield from linear(feed_forward.fn.net[0])
        yield from linear(feed_forward.fn.net[3])
    yield from (model.norm.weight, model.norm.bias)
    for layer in model.mlp.mlp:
        if isinstance(layer, nn.Linear):
            yield from linear(layer)


def flat(tensors):
    return [float(v) for t in tensors for v in t.detach().reshape(-1)]


LOSSES = {"classes": nn.CrossEntropyLoss(), "binary": nn.BCEWithLogitsLoss(), "labels": nn.BCEWithLogitsLoss(), "regression": nn.MSELoss()}


def run(case, Package):
    torch.manual_seed(3)
    generator = np.random.RandomState(5)
    categorical, outputs, task = case["categorical"], case["outputs"], case["task"]
    numeric = [c for c in range(case["columns"]) if c not in categorical]
    paper = case["source"] == "paper"
    table = generator.randn(ROWS, case["columns"]) * 2 + 1
    for column, count in categorical.items():
        # Code `count` is the category for missing values.
        table[:, column] = np.arange(ROWS) % (count + 1 if paper else count)
    categories = torch.tensor(table[:, list(categorical)]).long()
    numbers = torch.tensor(table[:, numeric])
    if task == "regression":
        target = torch.tensor(generator.randn(ROWS, outputs))
    elif task == "classes":
        target = nn.functional.one_hot(torch.tensor(generator.randint(0, outputs, ROWS)).long(), outputs).double()
    else:
        target = torch.tensor(generator.randint(0, 2, (ROWS, outputs))).double()

    if paper:
        embedding = case.get("embedding", "Concatenate")
        model = PaperModel(list(categorical.values()), len(numeric), outputs, embedding)
        order = model.order
    else:
        embedding = "Concatenate"
        model = Package(categories=list(categorical.values()), num_continuous=len(numeric), dim=WIDTH, depth=LAYERS, heads=HEADS,
                        dim_head=HEAD_WIDTH, dim_out=outputs, mlp_hidden_mults=HIDDEN, num_special_tokens=0)
        order = lambda: package_order(model)
    if sum(p.numel() for p in model.parameters()) != sum(t.numel() for t in order()):
        raise SystemExit(f"{case['name']}: the weight order leaves something out")

    def predict():
        model.eval()
        # The gradient mode keeps torch's transformer block on its ordinary path.
        scores = model(categories, numbers)
        model.train()
        return flat([scores.softmax(-1) if task == "classes" else scores if task == "regression" else scores.sigmoid()])

    before, output = flat(order()), predict()
    optimizer = torch.optim.AdamW(model.parameters(), lr=RATE, weight_decay=DECAY)
    losses = []
    for _ in range(STEPS):
        optimizer.zero_grad()
        loss = LOSSES[task](model(categories, numbers), target)
        losses.append(float(loss.detach()))
        loss.backward()
        optimizer.step()
    return {"name": case["name"], "paper": paper, "columns": case["columns"], "categoricalColumns": list(categorical),
            "cardinalities": list(categorical.values()), "columnEmbedding": embedding, "task": task, "outputs": outputs,
            "x": table.reshape(-1).tolist(), "target": flat([target]), "weights": before, "output": output, "losses": losses,
            "after": flat(order()), "outputAfter": predict()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    torch.set_default_dtype(torch.float64)
    spec = importlib.util.spec_from_file_location(
        "tab_transformer", os.path.join(args.source, "tab_transformer_pytorch", "tab_transformer_pytorch.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    write_or_verify(FIXTURE, {
        "generator": "tools/reference-data/tab_transformer_reference.py", "torch": torch.__version__, "rows": ROWS, "rate": RATE,
        "decay": DECAY, "width": WIDTH, "heads": HEADS, "layers": LAYERS, "headWidth": HEAD_WIDTH, "hidden": list(HIDDEN),
        "cases": [run(case, module.TabTransformer) for case in CASES],
    }, args.write, relative_tolerance=1e-9)


if __name__ == "__main__":
    main()
