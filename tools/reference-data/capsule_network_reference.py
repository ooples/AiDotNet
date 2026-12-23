"""Reference values for CapsuleNetworkPaperTests: Sabour et al. 2017 written out in PyTorch.

The class capsules carry a bias as in the authors' code (Sarasra/models, research/capsules, Apache-2.0), and gradients
flow through every routing iteration.
Default: verify; --write: regenerate tests/AiDotNet.Tests/UnitTests/NeuralNetworks/ReferenceData/capsule_network_reference.json.
"""
import json
import math
import sys

import torch

FIXTURE = "tests/AiDotNet.Tests/UnitTests/NeuralNetworks/ReferenceData/capsule_network_reference.json"

torch.set_default_dtype(torch.float64)
SIZE, CLASSES, FILTERS, TYPES, DIM, OUT = 9, 3, 4, 2, 4, 5
KERNEL, STRIDE, HIDDEN1, HIDDEN2, ROUTING, BATCH = 3, 2, 6, 7, 3, 2
GRID = (SIZE - KERNEL + 1 - KERNEL) // STRIDE + 1


def values(shape, seed, scale):
    n = int(torch.tensor(shape).prod())
    return (scale * torch.sin(1.7 * torch.arange(n) + seed)).reshape(shape)


shapes = [
    ((FILTERS, 1, KERNEL, KERNEL), 0.4), ((FILTERS,), 0.1),
    ((TYPES * DIM, FILTERS, KERNEL, KERNEL), 0.3), ((TYPES * DIM,), 0.1),
    ((TYPES * GRID * GRID, CLASSES, DIM, OUT), 0.5), ((CLASSES, OUT), 0.1),
    ((HIDDEN1, CLASSES * OUT), 0.6), ((HIDDEN1,), 0.1),
    ((HIDDEN2, HIDDEN1), 0.6), ((HIDDEN2,), 0.1),
    ((SIZE * SIZE, HIDDEN2), 0.6), ((SIZE * SIZE,), 0.1),
]
parameters = [values(shape, 0.3 * i, scale).requires_grad_() for i, (shape, scale) in enumerate(shapes)]
images = (0.5 + 0.5 * torch.sin(0.9 * torch.arange(BATCH * SIZE * SIZE))).reshape(BATCH, 1, SIZE, SIZE)
labels = torch.tensor([2, 0])


def squash(s):
    square = (s * s).sum(-1, keepdim=True)
    return square / (1 + square) * s / square.sqrt()


def capsules():
    conv = torch.relu(torch.nn.functional.conv2d(images, parameters[0], parameters[1]))
    primary = torch.nn.functional.conv2d(conv, parameters[2], parameters[3], stride=STRIDE)
    u = squash(primary.permute(0, 2, 3, 1).reshape(BATCH, -1, DIM))
    votes = torch.einsum("bid,icdl->bicl", u, parameters[4])
    logits = torch.zeros(BATCH, u.shape[1], CLASSES)
    for iteration in range(ROUTING):
        v = squash((logits.softmax(-1).unsqueeze(-1) * votes).sum(1) + parameters[5])
        if iteration < ROUTING - 1:
            logits = logits + (votes * v.unsqueeze(1)).sum(-1)
    return v


def decode(v, chosen):
    x = (v * torch.nn.functional.one_hot(chosen, CLASSES).unsqueeze(-1)).reshape(BATCH, -1)
    x = torch.relu(x @ parameters[6].T + parameters[7])
    x = torch.relu(x @ parameters[8].T + parameters[9])
    return torch.sigmoid(x @ parameters[10].T + parameters[11])


v = capsules()
scores = v.norm(dim=-1)
target = torch.nn.functional.one_hot(labels, CLASSES)
margin = (target * torch.relu(0.9 - scores) ** 2 + 0.5 * (1 - target) * torch.relu(scores - 0.1) ** 2).sum(1).mean()
image = decode(v, labels)
error = ((image - images.reshape(BATCH, -1)) ** 2).sum(1).mean()
loss = margin + 0.0005 * error
loss.backward()
start = [p.detach().clone() for p in parameters]
torch.optim.Adam(parameters, lr=0.001, betas=(0.9, 0.999), eps=1e-8).step()

result = {
    "parameters": torch.cat([p.reshape(-1) for p in start]).tolist(),
    "images": images.reshape(-1).tolist(),
    "labels": labels.tolist(),
    "scores": scores.reshape(-1).tolist(),
    "reconstruction": image.reshape(-1).tolist(),
    "marginLoss": margin.item(),
    "reconstructionLoss": error.item(),
    "loss": loss.item(),
    "gradient": torch.cat([p.grad.reshape(-1) for p in parameters]).tolist(),
    "afterOneStep": torch.cat([p.detach().reshape(-1) for p in parameters]).tolist(),
}
if "--write" in sys.argv:
    with open(FIXTURE, "w", encoding="utf-8", newline="\n") as f:
        json.dump(result, f)
else:
    with open(FIXTURE, encoding="utf-8") as f:
        saved = json.load(f)
    for key, value in result.items():
        if isinstance(value, list):
            assert isinstance(saved[key], list) and len(saved[key]) == len(value), key
            pairs = zip(saved[key], value)
        else:
            pairs = [(saved[key], value)]
        assert all(math.isclose(a, b, rel_tol=1e-9, abs_tol=1e-12) for a, b in pairs), key
    print("matches")
