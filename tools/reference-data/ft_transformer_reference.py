"""Reference values for FTTransformerNetwork from the authors' package, github.com/yandex-research/rtdl-revisiting-models
(package/rtdl_revisiting_models.py, Apache-2.0): output, loss and weights over three AdamW steps with the authors'
parameter groups, without dropout, in double precision. Checked against commit e3ed46cac38568785289d8fa16b8cfa585bde27e.

Usage: python ft_transformer_reference.py --source <checkout of rtdl-revisiting-models> [--write]
"""
import argparse
import os
import sys

import torch

from _fixture import REPO, write_or_verify

FIXTURE = os.path.join(REPO, "tests", "AiDotNet.Tests", "NeuralNetworks", "ReferenceData", "ft_transformer_reference.json")
ROWS, STEPS, RATE, DECAY = 5, 3, 1e-2, 0.1

# columns: the table's categorical columns with their cardinalities; the others are numeric.
CASES = [
    dict(name="mixed columns", columns=5, categorical={1: 3, 4: 4}, outputs=3, task="multiclass", blocks=2, heads=2),
    dict(name="numbers only, one head, ReLU", columns=3, categorical={}, outputs=2, task="regression", blocks=1, heads=1,
         activation="ReLU"),
    dict(name="categories only", columns=2, categorical={0: 2, 1: 5}, outputs=1, task="binary", blocks=2, heads=4),
    dict(name="several labels", columns=4, categorical={2: 3}, outputs=3, task="multilabel", blocks=1, heads=2),
    dict(name="compressed", columns=5, categorical={0: 3}, outputs=1, task="regression", blocks=2, heads=2,
         ratio=0.5, sharing="headwise"),
    dict(name="compressed, shared", columns=5, categorical={0: 3}, outputs=1, task="regression", blocks=2, heads=2,
         ratio=0.5, sharing="key-value"),
]


def flat(values):
    return [float(v) for v in values.detach().reshape(-1).tolist()]


def layout(model):
    """The parameters in this library's order; linear weights are stored [inputs, outputs] there."""
    yield model.cls_embedding.weight, False
    if model.cont_embeddings is not None:
        yield model.cont_embeddings.weight, False
        yield model.cont_embeddings.bias, False
    if model.cat_embeddings is not None:
        for table in model.cat_embeddings.embeddings:
            yield table.weight, False
        yield model.cat_embeddings.bias, False
    for block in model.backbone.blocks:
        attention = block["attention"]
        if "attention_normalization" in block:
            yield from ((p, False) for p in block["attention_normalization"].parameters())
        for linear in (attention.W_q, attention.W_k, attention.W_v, attention.W_out):
            if linear is not None:
                yield linear.weight, True
                yield linear.bias, False
        for linear in (attention.key_compression, attention.value_compression):
            if linear is not None:
                yield linear.weight, True
        yield from ((p, False) for p in block["ffn_normalization"].parameters())
        for linear in (block["ffn"].linear1, block["ffn"].linear2):
            yield linear.weight, True
            yield linear.bias, False
    yield from ((p, False) for p in model.backbone.output.normalization.parameters())
    yield model.backbone.output.linear.weight, True
    yield model.backbone.output.linear.bias, False


def weights(model):
    parameters = list(layout(model))
    assert len({id(p) for p, _ in parameters}) == len(list(model.parameters())) == len(parameters)
    return sum((flat(p.t() if turn else p) for p, turn in parameters), [])


def run(case, FTTransformer):
    torch.manual_seed(5)
    categorical = case["categorical"]
    numeric = [c for c in range(case["columns"]) if c not in categorical]
    table = torch.randn(ROWS, case["columns"], dtype=torch.float64)
    for column, count in categorical.items():
        table[:, column] = torch.arange(ROWS) % count
    kwargs = dict(n_blocks=case["blocks"], d_block=8, attention_n_heads=case["heads"], attention_dropout=0.0,
                  ffn_d_hidden_multiplier=1.5, ffn_dropout=0.0, residual_dropout=0.0, d_out=case["outputs"],
                  ffn_activation=case.get("activation", "ReGLU"))
    if "ratio" in case:
        kwargs.update(linformer_kv_compression_ratio=case["ratio"], linformer_kv_compression_sharing=case["sharing"])
    model = FTTransformer(n_cont_features=len(numeric), cat_cardinalities=list(categorical.values()), **kwargs).double()
    x_cont = table[:, numeric] if numeric else None
    x_cat = table[:, list(categorical)].long() if categorical else None

    task, outputs = case["task"], case["outputs"]
    if task == "multiclass":
        target = torch.eye(outputs, dtype=torch.float64)[torch.arange(ROWS) % outputs]
    elif task == "regression":
        target = torch.randn(ROWS, outputs, dtype=torch.float64)
    else:
        target = (torch.randn(ROWS, outputs, dtype=torch.float64) > 0).double()

    def predict(logits):
        return {"multiclass": lambda: logits.softmax(-1), "regression": lambda: logits}.get(task, logits.sigmoid)()

    def objective(logits):
        if task == "multiclass":
            return torch.nn.functional.cross_entropy(logits, target)
        if task == "regression":
            return torch.nn.functional.mse_loss(logits, target)
        return torch.nn.functional.binary_cross_entropy_with_logits(logits, target)

    before = weights(model)
    output = flat(predict(model(x_cont, x_cat)))
    optimizer = torch.optim.AdamW(model.make_parameter_groups(), lr=RATE, weight_decay=DECAY)
    losses = []
    for _ in range(STEPS):
        optimizer.zero_grad()
        loss = objective(model(x_cont, x_cat))
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
    return {"name": case["name"], "columns": case["columns"], "categoricalColumns": list(categorical),
            "cardinalities": list(categorical.values()), "outputs": outputs, "task": task, "blocks": case["blocks"],
            "heads": case["heads"], "activation": kwargs["ffn_activation"], "ratio": case.get("ratio", 0.0),
            "shared": case.get("sharing") == "key-value", "x": flat(table), "target": flat(target), "weights": before,
            "output": output, "losses": losses, "after": weights(model)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    sys.path.insert(0, os.path.join(args.source, "package"))
    from rtdl_revisiting_models import FTTransformer
    data = {"generator": "tools/reference-data/ft_transformer_reference.py", "torch": torch.__version__,
            "rows": ROWS, "rate": RATE, "decay": DECAY, "defaults": {
                k: v for k, v in FTTransformer.get_default_kwargs().items() if isinstance(v, (int, float)) and k[0] != "_"},
            "cases": [run(case, FTTransformer) for case in CASES]}
    write_or_verify(FIXTURE, data, args.write, relative_tolerance=1e-9)


if __name__ == "__main__":
    main()
