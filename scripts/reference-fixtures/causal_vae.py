"""The loss and the gradients of CausalVAE with the authors' layers.

Writes tests/AiDotNet.Tests/IntegrationTests/CausalDiscovery/ReferenceData/causal_vae_reference.json, read by
CausalVaeReferenceTests.

The authors' program is for images of 96 x 96 pixels, so only its layers for the concepts (DagLayer, MaskLayer, Attention) and
its functions kl_normal and _h_A can run on a table. They are taken from the authors' files; the encoder and the decoders are
the same kind of network with the width of the table. The terms and their weights follow CausalVAE.negative_elbo_bound and
run_pendulum.py, with a Gaussian reconstruction error. The parameters are listed in the order of AiDotNet's CausalVaeModel.

pip install torch==2.16.0 numpy
git clone https://github.com/huawei-noah/trustworthyAI
python scripts/reference-fixtures/causal_vae.py <trustworthyAI checkout>/research/CausalVAE
"""
import json
import pathlib
import re
import sys

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

OUT = (pathlib.Path(__file__).resolve().parents[2] / "tests/AiDotNet.Tests/IntegrationTests/CausalDiscovery"
       / "ReferenceData/causal_vae_reference.json")
D, K, HIDDEN, ROWS = 3, 4, 5, 7


def take(path, names, scope):
    """Runs only the named classes and functions of a file, whose other parts need images and old packages."""
    text = pathlib.Path(path).read_text(encoding="utf-8", errors="ignore")
    for name in names:
        exec(re.search(r"^(class|def) " + name + r"\b.*?(?=^\S)", text, re.S | re.M).group(0), scope)


def main():
    root = pathlib.Path(sys.argv[1])
    torch.set_default_dtype(torch.double)
    torch.manual_seed(3)
    scope = dict(torch=torch, nn=nn, F=F, Linear=nn.Linear, Parameter=nn.Parameter, device=torch.device("cpu"))
    take(root / "codebase/models/nns/mask.py", ["MaskLayer", "Attention", "DagLayer"], scope)
    take(root / "codebase/utils.py", ["kl_normal"], scope)
    take(root / "utils.py", ["matrix_poly", "_h_A"], scope)
    kl = scope["kl_normal"]

    def network(*sizes):
        layers = [nn.Linear(sizes[0], sizes[1])]
        for a, b in zip(sizes[1:], sizes[2:]):
            layers += [nn.ELU(), nn.Linear(a, b)]
        return nn.Sequential(*layers)

    encoder = network(D, HIDDEN, HIDDEN, D * K)
    decoders = [network(K, HIDDEN, HIDDEN, D) for _ in range(D)]
    dag = scope["DagLayer"](D, D, initial=False)
    dag.A.data = torch.tensor([[0.1, 0.6, -0.3], [0.2, -0.1, 0.5], [0.05, 0.3, 0.15]])
    attention = scope["Attention"](K)
    mask_z = scope["MaskLayer"](D * K, concept=D, z2_dim=K)
    mask_u = scope["MaskLayer"](D, concept=D, z2_dim=1)
    x, noise = torch.randn(ROWS, D), torch.randn(ROWS, D, K)

    ones = torch.ones(ROWS, D, K)
    q = encoder(x).reshape(ROWS, D, K)
    decode = dag.calculate_dag(q, ones)[0].reshape(ROWS, D, K)
    f_z = mask_z.mix(dag.mask_z(decode).reshape(ROWS, D, K)).reshape(ROWS, D, K)
    f_z1 = f_z + attention.attention(decode, q)[0]
    g_u = mask_u.mix(dag.mask_u(x)).reshape(ROWS, D)
    z = f_z1 + (0.001 ** 0.5) * noise
    output = sum(decoders[i](z[:, i]) for i in range(D)) / D
    prior = x[:, :, None].expand(ROWS, D, K)
    flat = ones.reshape(ROWS, -1)
    loss = 0.5 * F.mse_loss(output, x) + torch.mean(
        0.3 * kl(q.reshape(ROWS, -1), flat, 0 * flat, flat)
        + sum(kl(decode[:, i], ones[:, i], prior[:, i], ones[:, i]) for i in range(D)))
    loss = loss + torch.mean(sum(kl(f_z1[:, i], ones[:, i], prior[:, i], ones[:, i]) for i in range(D)))
    loss = loss + F.mse_loss(g_u, x)
    h = scope["_h_A"](dag.A, D)
    loss = loss + 3 * h + 0.5 * h * h

    parameters = [[dag.A], [attention.M]]
    for copies in ([encoder], [mask_z.net1, mask_z.net2, mask_z.net3], [mask_u.net1, mask_u.net2, mask_u.net3], decoders):
        for layer in range(0, len(copies[0]), 2):
            parameters.append([c[layer].weight for c in copies])
            parameters.append([c[layer].bias for c in copies])
    used = [p for group in parameters for p in group]
    gradients = iter(torch.autograd.grad(loss, used))

    def listed(group, values):
        # A torch weight is [output, input]; AiDotNet's is [input, output]. The two matrices are the same in both.
        return [v for t in values for v in (t if group is parameters[0] or group is parameters[1] or t.dim() == 1 else t.T)
                .detach().numpy().ravel().tolist()]

    OUT.write_text(json.dumps(dict(
        concepts=D, hidden=HIDDEN, rows=x.numpy().ravel().tolist(), noise=noise.numpy().ravel().tolist(), loss=loss.item(),
        parameters=[listed(group, group) for group in parameters],
        gradients=[listed(group, [next(gradients) for _ in group]) for group in parameters])) + "\n", newline="\n")
    print("loss", loss.item(), "h", h.item(), "parameters", sum(p.numel() for p in used))


if __name__ == "__main__":
    main()
