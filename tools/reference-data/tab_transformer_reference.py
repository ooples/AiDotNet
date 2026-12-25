"""Reference values for TabTransformerNetwork with class targets: output, losses and weights over three Adam steps.

The reference is TabTransformer of the package pytorch_widedeep 1.7.0 (MIT or Apache-2.0), with numeric columns embedded and
no dropout, followed by one linear layer. It isn't the paper authors' program. One thing is added: a trained offset, started
at zero, on the output of each attention, which this library's attention has. The package's own __init__ files aren't run,
because they import parts that this model doesn't need.

Usage (needs torch and einops): pip install --no-deps --target <folder> pytorch-widedeep==1.7.0
                                python tab_transformer_reference.py --source <folder> [--write]
"""
import argparse
import importlib
import os
import sys
import types
import typing

import numpy as np
import torch
from torch import nn

from _fixture import REPO, float64_kept, write_or_verify

FIXTURE = os.path.join(REPO, "tests", "AiDotNet.Tests", "NeuralNetworks", "ReferenceData", "tab_transformer_reference.json")
ROWS, WIDTH, HEADS, STEPS, RATE = 9, 8, 2, 3, 1e-2
CASES = [
    dict(name="three classes", task="multiclass", columns=5, blocks=1, outputs=3),
    dict(name="two classes, two blocks", task="binary", columns=4, blocks=2, outputs=1),
    dict(name="several labels", task="multilabel", columns=3, blocks=1, outputs=2),
]


def load(source):
    root = os.path.join(source, "pytorch_widedeep")
    for part in ("", "models", "models/tabular", "models/tabular/mlp", "models/tabular/transformers", "utils"):
        name = "pytorch_widedeep" + ("." + part.replace("/", ".") if part else "")
        sys.modules[name] = types.ModuleType(name)
        sys.modules[name].__path__ = [os.path.join(root, part)]
    names = types.ModuleType("pytorch_widedeep.wdtypes")
    for name in ("Any", "Callable", "Dict", "List", "Literal", "Optional", "Tuple", "Union"):
        setattr(names, name, getattr(typing, name))
    names.Tensor, names.Module = torch.Tensor, nn.Module
    sys.modules["pytorch_widedeep.wdtypes"] = names
    return importlib.import_module("pytorch_widedeep.models.tabular.transformers.tab_transformer").TabTransformer


def flat(tensors):
    return [float(v) for t in tensors for v in t.detach().reshape(-1)]


def weights(body, head):
    """The trained weights in this library's order; its linear layers store [inputs, outputs]."""
    order = [body.cont_embed.weight, body.cont_embed.bias]
    for block in body.encoder:
        key, value = block.attn.kv_proj.weight.chunk(2, 0)
        order += [block.attn.q_proj.weight.T, key.T, value.T, block.attn.out_proj.weight.T, block.attn.out_proj.bias]
        order += [block.attn_addnorm.ln.weight, block.attn_addnorm.ln.bias]
        order += [block.ff.w_1.weight.T, block.ff.w_1.bias, block.ff.w_2.weight.T, block.ff.w_2.bias]
        order += [block.ff_addnorm.ln.weight, block.ff_addnorm.ln.bias]
    hidden, = [layer for layer in body.mlp.modules() if isinstance(layer, nn.Linear)]
    return flat(order + [hidden.weight.T, hidden.bias, head.weight.T, head.bias])


def run(case, Model):
    torch.manual_seed(3)
    generator = np.random.RandomState(5)
    columns, outputs, task = case["columns"], case["outputs"], case["task"]
    x = torch.tensor(generator.randn(ROWS, columns))
    if task == "multiclass":
        target = nn.functional.one_hot(torch.arange(ROWS) % outputs, outputs).double()
    else:
        target = torch.tensor(generator.randint(0, 2, (ROWS, outputs))).double()
    names = [f"c{i}" for i in range(columns)]
    body = Model(column_idx={name: i for i, name in enumerate(names)}, continuous_cols=names, embed_continuous_method="standard",
                 cont_embed_dropout=0.0, input_dim=WIDTH, n_heads=HEADS, n_blocks=case["blocks"], attn_dropout=0.0, ff_dropout=0.0,
                 ff_factor=4, mlp_hidden_dims=[WIDTH], mlp_activation="gelu", mlp_dropout=0.0)
    for block in body.encoder:
        block.attn.out_proj.bias = nn.Parameter(torch.zeros(WIDTH))
    head = nn.Linear(WIDTH, outputs)

    def scores():
        return head(body(x))

    def predict():
        with torch.no_grad():
            return flat([scores().softmax(-1) if task == "multiclass" else scores().sigmoid()])

    loss_function = nn.CrossEntropyLoss() if task == "multiclass" else nn.BCEWithLogitsLoss()
    before, output = weights(body, head), predict()
    optimizer = torch.optim.Adam([*body.parameters(), *head.parameters()], lr=RATE)
    losses = []
    for _ in range(STEPS):
        optimizer.zero_grad()
        loss = loss_function(scores(), target)
        losses.append(float(loss.detach()))
        loss.backward()
        optimizer.step()
    return {**case, "x": flat([x]), "target": flat([target]), "weights": before, "output": output, "losses": losses,
            "after": weights(body, head), "outputAfter": predict()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    torch.set_default_dtype(torch.float64)
    Model = load(args.source)
    with float64_kept():  # the package calls float() on the table, which would round it to float32
        cases = [run(case, Model) for case in CASES]
    data = {"generator": "tools/reference-data/tab_transformer_reference.py", "torch": torch.__version__, "rows": ROWS,
            "width": WIDTH, "heads": HEADS, "rate": RATE, "cases": cases}
    write_or_verify(FIXTURE, data, args.write, relative_tolerance=1e-9)


if __name__ == "__main__":
    main()
