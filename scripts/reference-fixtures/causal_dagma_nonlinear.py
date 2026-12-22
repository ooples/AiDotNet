"""Reference runs of DAGMA Nonlinear.

Writes tests/AiDotNet.Tests/IntegrationTests/CausalDiscovery/ReferenceData/dagma_nonlinear_reference.json, read by
CausalDiscoveryReferenceTests.

dagma's DagmaNonlinear starts from random output layers and its problem is not convex, so graphs from different starts
differ. Each run therefore records its start, and AiDotNet begins from the same one. The runs are short because the L1
subgradient makes rounding errors grow: two float64 implementations agree to 1e-12 here and to about 1e-5 after 6000
steps. The two runs with large learning rates leave the domain of the acyclicity function and start again with half the
rate, three times or more in total.

pip install dagma==1.1.1 torch
python scripts/reference-fixtures/causal_dagma_nonlinear.py
"""
import json
import pathlib

import numpy as np
import torch
from dagma.nonlinear import DagmaMLP, DagmaNonlinear

OUT = (pathlib.Path(__file__).resolve().parents[2] / "tests/AiDotNet.Tests/IntegrationTests/CausalDiscovery"
       / "ReferenceData/dagma_nonlinear_reference.json")


def main():
    rng = np.random.default_rng(31)
    n = 300
    x0 = rng.normal(size=n)
    x1 = 2 * np.sin(1.5 * x0) + 0.3 * rng.normal(size=n)
    x2 = 1.5 * np.tanh(2 * x1) + 0.3 * rng.normal(size=n)
    x = np.round(np.stack([x0, x1, x2], 1), 6)

    runs = []
    for seed, rate, iterations, lambda1, lambda2 in [
            (0, 2e-4, 300, 0.02, 0.005), (0, 0.005, 60, 0.05, 0.05), (1, 0.6, 12, 0.02, 0.005), (2, 1.5, 8, 0.02, 0.0)]:
        torch.manual_seed(seed)
        model = DagmaMLP([3, 10, 1])
        layer = model.fc2[0]
        start = layer.weight.detach().numpy()[:, :, 0].ravel().tolist() + layer.bias.detach().numpy().ravel().tolist()
        weights = DagmaNonlinear(model).fit(x, lambda1=lambda1, lambda2=lambda2, lr=rate, warm_iter=iterations,
                                            max_iter=iterations, w_threshold=0.0)
        runs.append(dict(learningRate=rate, iterations=iterations, lambda1=lambda1, lambda2=lambda2, start=start,
                         weights=weights.tolist()))

    OUT.write_text(json.dumps(dict(data=x.tolist(), runs=runs)) + "\n", newline="\n")


if __name__ == "__main__":
    main()
