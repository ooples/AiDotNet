"""Panoptic semantic loss with an ignored label: Detectron2's semantic head loss (SemSegFPNHead.losses,
F.cross_entropy(predictions, targets, reduction="mean", ignore_index=ignore_value)) with Mask2Former's ignore_value 255.

Logits [2, 5, 3, 4] and labels [2, 3, 4] in which some pixels carry 255. The fixture records both, the loss and its
gradient with respect to the logits, in float64.
Default: verify; --write: regenerate tests/AiDotNet.Tests/ComputerVision/ReferenceData/panoptic_ignore_index_reference.json.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _fixture  # noqa: E402  (beside this script)

FIXTURE = "tests/AiDotNet.Tests/ComputerVision/ReferenceData/panoptic_ignore_index_reference.json"


def compute():
    import torch
    import torch.nn.functional as F
    g = torch.Generator().manual_seed(7)
    logits = torch.randn(2, 5, 3, 4, generator=g, dtype=torch.float64).requires_grad_(True)
    labels = torch.randint(0, 5, (2, 3, 4), generator=g)
    labels[torch.rand(2, 3, 4, generator=g) < 0.3] = 255
    loss = F.cross_entropy(logits, labels, reduction="mean", ignore_index=255)
    loss.backward()
    return {"logits": logits.detach().flatten().tolist(), "labels": labels.double().flatten().tolist(),
            "loss": loss.item(), "grad": logits.grad.flatten().tolist()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = compute()
    # Verification compares every recorded field (logits, labels, loss, gradient), not only the loss.
    _fixture.write_or_verify(_fixture.fixture_path(FIXTURE), result, args.write, relative_tolerance=1e-12)


if __name__ == "__main__":
    main()
