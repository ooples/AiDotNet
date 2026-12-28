"""TS2Vec reference: models/encoder.py and models/losses.py of the authors' code (https://github.com/zhihanyue/ts2vec, MIT
licence), imported from a clone whose path is in the environment variable TS2VEC_REPO.

Recorded in float64 for a small encoder without dropout: the weights (PyTorch layout, state-dict names), the encoder's
evaluation output, and one training step on fixed crops and masks laid out as in ts2vec.py's fit: the hierarchical
contrastive loss trains the encoder, AdamW(1e-3) takes the step.

AiDotNet additions, computed here with PyTorch: each window is normalized by its own mean and deviation, sqrt(variance +
1e-5); a linear layer forecasts from the last step's representation and is trained by the mean squared error with the
representation detached.
Default: verify; --write: regenerate the fixture.
"""
import os
import sys

import numpy as np
import torch

from _fixture import fixture_path, parse_args, write_or_verify

FIXTURE = "tests/AiDotNet.Tests/UnitTests/Finance/ReferenceData/ts2vec_reference.json"
CONTEXT, HORIZON, HIDDEN, OUTPUT, DEPTH, BATCH = 14, 3, 4, 6, 2, 3
# The overlap [LEFT, RIGHT), the outer ends of the two crops, and each window's shift.
OUTER_LEFT, LEFT, RIGHT, OUTER_RIGHT, OFFSETS = 1, 3, 10, 12, (-1, 0, 2)


def load_original():
    repo = os.environ.get("TS2VEC_REPO")
    if not repo:
        sys.exit("Set TS2VEC_REPO to a clone of https://github.com/zhihanyue/ts2vec.")
    sys.path.append(repo)
    from models import losses
    from models.encoder import TSEncoder
    return TSEncoder, losses.hierarchical_contrastive_loss


def values(tensor):
    return tensor.detach().reshape(-1).tolist()


def compute():
    encoder_type, contrastive = load_original()
    torch.manual_seed(2106)
    np.random.seed(10466)
    encoder = encoder_type(1, OUTPUT, hidden_dims=HIDDEN, depth=DEPTH).double()
    encoder.repr_dropout.p = 0.0
    head = torch.nn.Linear(OUTPUT, HORIZON).double()

    def table(of):
        named = list(encoder.named_parameters()) + [("forecast_head." + n, p) for n, p in head.named_parameters()]
        return {name: of(p) for name, p in named}

    x = 2.0 + 1.5 * torch.randn(BATCH, CONTEXT, 1, dtype=torch.float64)
    y = 2.0 + torch.randn(BATCH, HORIZON, dtype=torch.float64)
    mean = x.mean(1, keepdim=True)
    std = torch.sqrt(x.var(1, keepdim=True, unbiased=False) + 1e-5)
    window = (x - mean) / std

    def crop(start, end):
        return torch.stack([window[i, OFFSETS[i] + start:OFFSETS[i] + end] for i in range(BATCH)])

    first, second = crop(OUTER_LEFT, RIGHT), crop(LEFT, OUTER_RIGHT)
    masks = [torch.from_numpy(np.random.binomial(1, 0.5, size=(BATCH, c.shape[1]))).bool() for c in (first, second)]
    encoder.eval()
    data = {"context": CONTEXT, "horizon": HORIZON, "hidden": HIDDEN, "output": OUTPUT, "depth": DEPTH, "batch": BATCH,
            "overlap": RIGHT - LEFT, "shapes": table(lambda p: list(p.shape)), "weights": table(values), "input": values(x),
            "target": values(y), "window": values(window), "representation": values(encoder(window.clone())),
            "first": values(first), "second": values(second),
            "first_mask": [float(v) for v in masks[0].reshape(-1)], "second_mask": [float(v) for v in masks[1].reshape(-1)]}

    def forecast():
        return head(encoder(window.clone())[:, -1].detach()) * std[:, 0] + mean[:, 0]

    data["forecast"] = values(forecast())
    optimizer = torch.optim.AdamW(list(encoder.parameters()) + list(head.parameters()), lr=1e-3)
    supervised = torch.nn.functional.mse_loss(forecast(), y)
    encoder.train()
    overlap = RIGHT - LEFT
    # The encoder writes into its input and its mask, so each call gets copies.
    z1 = encoder(first.clone(), masks[0].clone())[:, -overlap:]
    z2 = encoder(second.clone(), masks[1].clone())[:, :overlap]
    loss = original_dtype_loss(contrastive, z1, z2)
    data["contrastive"] = loss.item()
    data["instance_only"] = original_dtype_loss(contrastive, z1, z2, alpha=1.0).item()
    data["temporal_only"] = original_dtype_loss(contrastive, z1, z2, alpha=0.0).item()
    (loss + supervised).backward()
    data["loss"] = (loss + supervised).item()
    data["gradients"] = table(lambda p: values(p.grad))
    optimizer.step()
    data["stepped"] = table(values)
    return data


def original_dtype_loss(contrastive, z1, z2, **options):
    """The authors start the sum from a tensor of the default type, so that type is float64 during the call."""
    torch.set_default_dtype(torch.float64)
    try:
        return contrastive(z1, z2, **options)
    finally:
        torch.set_default_dtype(torch.float32)


def main():
    args = parse_args(__doc__)
    write_or_verify(fixture_path(FIXTURE), compute(), args.write, relative_tolerance=1e-10, versions=("generator", "torch"))


if __name__ == "__main__":
    main()
