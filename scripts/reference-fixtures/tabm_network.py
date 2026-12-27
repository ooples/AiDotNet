"""TabM of the authors' package (yandex-research/tabm 0.0.3) with small layers: its weights and what every member answers.

Run: python scripts/reference-fixtures/tabm_network.py (tabm 0.0.3, torch 2.x). Also prints the package's default sizes, which are
the defaults of TabMOptions.
"""
import json
import os

import torch
from tabm import TabM

OUTPUT = os.path.join(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))), "tests", "AiDotNet.Tests",
                      "UnitTests", "NeuralNetworks", "ReferenceData", "tabm_reference.json")

torch.manual_seed(5)
torch.set_default_dtype(torch.float64)
model = TabM.make(n_num_features=3, cat_cardinalities=[], d_out=2, k=4, n_blocks=2, d_block=6, dropout=0.0).eval()
with torch.no_grad():
    # The scalings start at +1 and -1 or 1; other values show that each one is used.
    for name, value in model.named_parameters():
        if name.endswith((".r", ".s")):
            value.add_(0.1 * torch.randn_like(value))
    x = torch.randn(5, 3)
    members = model(x)
weights = {name: {"shape": list(value.shape), "values": value.detach().flatten().tolist()} for name, value in model.named_parameters()}
with open(OUTPUT, "w", encoding="utf-8", newline="\n") as handle:
    json.dump({"generator": "scripts/reference-fixtures/tabm_network.py", "package": "tabm 0.0.3", "input": x.tolist(),
               "members": members.tolist(), "weights": weights}, handle)
    handle.write("\n")

default = TabM.make(n_num_features=3, cat_cardinalities=[], d_out=1)
for name, value in default.named_parameters():
    print(name, tuple(value.shape))
print(default)
