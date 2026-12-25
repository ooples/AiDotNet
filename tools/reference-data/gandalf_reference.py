"""Reference values for GANDALFNetwork from the authors' package, github.com/manujosephv/pytorch_tabular (MIT): output, loss
and weights over three Adam steps, without dropout. Checked against commit 826a4c002b43a34a295a6ac58a170e96f396dcbe.

The authors' embedding layer, backbone, model and data-aware start of T0 run as they are, in double precision. Only their
base class, which needs PyTorch Lightning, is replaced: by the settings, one linear layer as the head and the forward pass.

Usage (needs torch and einops): python gandalf_reference.py --source <checkout of pytorch_tabular> [--write]
"""
import argparse
import importlib
import logging
import os
import random
import sys
import types

import numpy as np
import torch
from torch import nn

from _fixture import REPO, write_or_verify

FIXTURE = os.path.join(REPO, "tests", "AiDotNet.Tests", "NeuralNetworks", "ReferenceData", "gandalf_reference.json")
ROWS, STEPS, RATE = 10, 3, 1e-2

# categorical: the table's categorical columns as (cardinality, embedding dimension); the others are numeric.
CASES = [
    dict(name="mixed columns, three classes", columns=5, categorical={1: (3, 2), 4: (5, 3)}, stages=3, classes=3),
    dict(name="regression, two targets", columns=4, categorical={0: (4, 2)}, stages=2, targets=2),
    dict(name="numbers only, ghost batch norm", columns=4, categorical={}, stages=2, classes=2, virtual=4),
    dict(name="categories only", columns=2, categorical={0: (3, 2), 1: (2, 1)}, stages=2, classes=2),
    dict(name="no batch norm, denser start", columns=4, categorical={2: (3, 2)}, stages=6, classes=2, norm=False, sparsity=0.1),
]


class BaseModel(nn.Module):
    def __init__(self, config):
        super().__init__()
        self.hparams = config
        self._build_network()

    def _get_head_from_config(self):
        return nn.Linear(self.backbone.output_dim, self.hparams.output_dim)

    def forward(self, x):
        return self.head(self.backbone(self.embedding_layer(x)))


def load(source):
    root = os.path.join(source, "src", "pytorch_tabular")
    for name, folder in (("pytorch_tabular", ""), ("pytorch_tabular.models", "models"),
                         ("pytorch_tabular.models.common", "models/common"), ("pytorch_tabular.models.gandalf", "models/gandalf")):
        sys.modules[name] = types.ModuleType(name)
        sys.modules[name].__path__ = [os.path.join(root, folder)]
    utils = types.ModuleType("pytorch_tabular.utils")
    utils.get_logger = logging.getLogger
    utils.check_numpy = utils._initialize_kaiming = None  # imported by layers GANDALF doesn't use
    base = types.ModuleType("pytorch_tabular.models.base_model")
    base.BaseModel = BaseModel
    config = types.ModuleType("omegaconf")
    config.DictConfig = dict
    sys.modules.update({"pytorch_tabular.utils": utils, "pytorch_tabular.models.base_model": base, "omegaconf": config})
    return importlib.import_module("pytorch_tabular.models.gandalf.gandalf").GANDALFModel


def weights(model):
    """The trained weights in this library's order; its linear layers store [inputs, outputs]."""
    embedding, units = model.embedding_layer, model.backbone.gflus
    order = [table.weight for table in embedding.cat_embedding_layers]
    norm = getattr(embedding, "normalizing_batch_norm", None)
    if norm is not None and embedding.continuous_dim > 0:
        norm = getattr(norm.bn, "bn", norm.bn)
        order += [norm.weight, norm.bias]
    order += [units.feature_masks, units.t]
    # The generated flat layout walks the two array fields in declaration order,
    # independently of the alternating order in which sublayers are registered.
    for projections in (units.W_in, units.W_out):
        for projection in projections:
            order += [projection.weight.T, projection.bias]
    order += [model.head[0].weight.T, model.head[0].bias, model.T0]
    return flat(order)


def flat(tensors):
    return [float(v) for t in tensors for v in t.detach().reshape(-1)]


def run(case, Model):
    torch.manual_seed(3)
    random.seed(3)
    generator = np.random.RandomState(5)
    categorical = case["categorical"]
    numeric = [c for c in range(case["columns"]) if c not in categorical]
    table = generator.randn(ROWS, case["columns"]) * 2 + 1
    for column, (count, _) in categorical.items():
        table[:, column] = np.arange(ROWS) % count
    x = {"continuous": torch.tensor(table[:, numeric]), "categorical": torch.tensor(table[:, list(categorical)]).long()}
    regression = "targets" in case
    outputs = case.get("targets") or case["classes"]
    if regression:
        target = torch.tensor(generator.randn(ROWS, outputs) + 5)
        loss_function = nn.MSELoss()
    else:
        target = nn.functional.one_hot(torch.tensor(generator.randint(0, outputs, ROWS)).long(), outputs).double()
        loss_function = nn.CrossEntropyLoss()

    model = Model(types.SimpleNamespace(
        embedding_dims=list(categorical.values()), continuous_dim=len(numeric), gflu_stages=case["stages"], gflu_dropout=0.0,
        gflu_feature_init_sparsity=case.get("sparsity", 0.3), learnable_sparsity=True,
        batch_norm_continuous_input=case.get("norm", True), embedding_dropout=0.0, virtual_batch_size=case.get("virtual"),
        output_dim=outputs, task="regression" if regression else "classification", data_aware_init_batch_size=ROWS))

    def predict():
        model.eval()
        with torch.no_grad():
            scores = model(x)
        model.train()
        return flat([scores if regression else scores.softmax(-1)])

    before, output = weights(model), predict()
    model.data_aware_initialization(types.SimpleNamespace(train_dataloader=lambda batch_size: [{"target": target}]))
    optimizer = torch.optim.Adam(model.parameters(), lr=RATE)
    losses = []
    for _ in range(STEPS):
        optimizer.zero_grad()
        loss = loss_function(model(x), target)
        losses.append(float(loss.detach()))
        loss.backward()
        optimizer.step()
    return {"name": case["name"], "columns": case["columns"], "categoricalColumns": list(categorical),
            "cardinalities": [count for count, _ in categorical.values()], "widths": [width for _, width in categorical.values()],
            "regression": regression, "outputs": outputs, "stages": case["stages"], "norm": case.get("norm", True),
            "virtualBatch": case.get("virtual", 0), "sparsity": case.get("sparsity", 0.3), "x": table.reshape(-1).tolist(),
            "target": flat([target]), "weights": before, "output": output, "losses": losses, "after": weights(model),
            "outputAfter": predict()}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", required=True)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    torch.set_default_dtype(torch.float64)
    Model = load(args.source)
    data = {"generator": "tools/reference-data/gandalf_reference.py", "torch": torch.__version__, "rows": ROWS, "rate": RATE,
            "cases": [run(case, Model) for case in CASES]}
    write_or_verify(FIXTURE, data, args.write, relative_tolerance=1e-9)


if __name__ == "__main__":
    main()
