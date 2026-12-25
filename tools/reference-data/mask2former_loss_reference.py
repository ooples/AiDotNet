"""Mask2Former's point-sampled set-prediction criterion (facebookresearch/Mask2Former), re-implemented in PyTorch.

The Mask2Former package needs detectron2 and its CUDA deformable-attention extension, so the pieces the C# loss mirrors
are re-implemented here line for line from the reference sources:
  * mask2former/modeling/matcher.py  HungarianMatcher.memory_efficient_forward (cost_class = -softmax[:, tgt_ids];
    batch_sigmoid_ce_loss and batch_dice_loss at torch.rand(1, num_points, 2) points shared by predictions and targets;
    scipy linear_sum_assignment over [queries, targets]),
  * mask2former/modeling/criterion.py  SetCriterion.loss_labels (cross-entropy with empty_weight, eos_coef 0.1) and
    loss_masks (get_uncertain_point_coords_with_randomness on the detached matched masks, calculate_uncertainty =
    -|logit|; sigmoid_ce_loss and dice_loss over the points, divided by num_masks),
  * detectron2/projects/point_rend/point_features.py  point_sample (grid_sample, align_corners=False).
Weights: mask2former/config.py and the COCO configs (CLASS 2, MASK 5, DICE 5; the same matching costs). The fixture uses
6 points (oversample 3, importance 0.75) instead of 12544 so its recorded draws stay small; every torch.rand draw is
recorded in the order the C# loss consumes them (the matcher's per image, then loss_masks' candidates and uniform points).

Fixture: two images with 4 queries over 3 classes (+ no-object) on 6 x 6 masks, each image's ground-truth masks and
classes, the point draws, the total loss and its gradient with respect to the class and mask logits, in float64.
Default: verify; --write: regenerate tests/AiDotNet.Tests/ComputerVision/ReferenceData/mask2former_loss_reference.json.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _fixture  # noqa: E402  (beside this script)

FIXTURE = "tests/AiDotNet.Tests/ComputerVision/ReferenceData/mask2former_loss_reference.json"

B, K, N, H, W = 2, 3, 4, 6, 6
POINTS, OVERSAMPLE, IMPORTANCE = 6, 3.0, 0.75
CLASS_W, MASK_W, DICE_W, EOS = 2.0, 5.0, 5.0, 0.1


class Draws:
    """torch.rand draws in float64, recorded in order."""

    def __init__(self, generator):
        self.generator = generator
        self.values = []

    def rand(self, *shape):
        import torch
        x = torch.rand(*shape, generator=self.generator, dtype=torch.float64)
        self.values.extend(x.flatten().tolist())
        return x


def point_sample(inp, coords):
    """detectron2 point_sample: inp [R, 1, H, W], coords [R, P, 2] -> [R, P]."""
    import torch.nn.functional as F
    return F.grid_sample(inp, 2.0 * coords.unsqueeze(2) - 1.0, align_corners=False).squeeze(3).squeeze(1)


def uncertain_coords(logits, draws):
    """get_uncertain_point_coords_with_randomness with calculate_uncertainty = -|logit|."""
    import torch
    num_boxes = logits.shape[0]
    num_sampled = int(POINTS * OVERSAMPLE)
    point_coords = draws.rand(num_boxes, num_sampled, 2)
    point_logits = point_sample(logits, point_coords)
    uncertainties = -torch.abs(point_logits)
    num_uncertain = int(IMPORTANCE * POINTS)
    num_random = POINTS - num_uncertain
    idx = torch.topk(uncertainties, k=num_uncertain, dim=1)[1]
    idx += num_sampled * torch.arange(num_boxes)[:, None]
    point_coords = point_coords.view(-1, 2)[idx.view(-1), :].view(num_boxes, num_uncertain, 2)
    if num_random > 0:
        point_coords = torch.cat([point_coords, draws.rand(num_boxes, num_random, 2)], dim=1)
    return point_coords


def match(logits, masks, targets, draws):
    import torch
    from scipy.optimize import linear_sum_assignment
    indices = []
    with torch.no_grad():
        for b in range(B):
            out_prob = logits[b].softmax(-1)
            tgt_ids = targets[b]["labels"]
            cost_class = -out_prob[:, tgt_ids]
            point_coords = draws.rand(1, POINTS, 2)
            tgt = point_sample(targets[b]["masks"].view(-1, 1, H, W), point_coords.repeat(len(tgt_ids), 1, 1))
            out = point_sample(masks[b].view(-1, 1, H, W), point_coords.repeat(N, 1, 1))
            hw = out.shape[1]
            pos = torch.nn.functional.binary_cross_entropy_with_logits(out, torch.ones_like(out), reduction="none")
            neg = torch.nn.functional.binary_cross_entropy_with_logits(out, torch.zeros_like(out), reduction="none")
            cost_mask = (torch.einsum("nc,mc->nm", pos, tgt) + torch.einsum("nc,mc->nm", neg, 1 - tgt)) / hw
            s = out.sigmoid()
            numerator = 2 * torch.einsum("nc,mc->nm", s, tgt)
            denominator = s.sum(-1)[:, None] + tgt.sum(-1)[None, :]
            cost_dice = 1 - (numerator + 1) / (denominator + 1)
            c = MASK_W * cost_mask + CLASS_W * cost_class + DICE_W * cost_dice
            i, j = linear_sum_assignment(c.numpy())
            indices.append((torch.as_tensor(i, dtype=torch.int64), torch.as_tensor(j, dtype=torch.int64)))
    return indices


def loss(logits, masks, targets, indices, draws):
    import torch
    batch_idx = torch.cat([torch.full_like(src, i) for i, (src, _) in enumerate(indices)])
    src_idx = torch.cat([src for (src, _) in indices])
    target_classes = torch.full((B, N), K, dtype=torch.int64)
    target_classes[batch_idx, src_idx] = torch.cat([t["labels"][j] for t, (_, j) in zip(targets, indices)])
    empty_weight = torch.ones(K + 1, dtype=torch.float64)
    empty_weight[-1] = EOS
    loss_ce = torch.nn.functional.cross_entropy(logits.transpose(1, 2), target_classes, empty_weight)

    num_masks = max(float(sum(len(t["labels"]) for t in targets)), 1.0)
    src_masks = masks[batch_idx, src_idx].view(-1, 1, H, W)
    target_masks = torch.cat([t["masks"][j] for t, (_, j) in zip(targets, indices)]).view(-1, 1, H, W)
    with torch.no_grad():
        point_coords = uncertain_coords(src_masks.detach(), draws)
        point_labels = point_sample(target_masks, point_coords)
    point_logits = point_sample(src_masks, point_coords)
    loss_mask = torch.nn.functional.binary_cross_entropy_with_logits(
        point_logits, point_labels, reduction="none").mean(1).sum() / num_masks
    s = point_logits.sigmoid()
    loss_dice = (1 - (2 * (s * point_labels).sum(-1) + 1) / (s.sum(-1) + point_labels.sum(-1) + 1)).sum() / num_masks
    return CLASS_W * loss_ce + MASK_W * loss_mask + DICE_W * loss_dice


def compute():
    import torch
    g = torch.Generator().manual_seed(3168)
    labels = torch.zeros(B, H, W, dtype=torch.int64)
    labels[0, :, 3:] = 2
    labels[0, 4:, 1:5] = 1
    labels[1, :2, :] = 1
    labels[1, 2:, :] = 0
    labels[torch.rand(B, H, W, generator=g) < 0.1] = 255
    targets = []
    for b in range(B):
        classes = sorted(int(c) for c in labels[b].unique().tolist() if c != 255)
        targets.append({"labels": torch.tensor(classes, dtype=torch.int64),
                        "masks": torch.stack([(labels[b] == c).double() for c in classes]).flatten(1)})

    logits = torch.randn(B, N, K + 1, generator=g, dtype=torch.float64).requires_grad_(True)
    masks = (torch.randn(B, N, H * W, generator=g, dtype=torch.float64) * 2.0).requires_grad_(True)
    draws = Draws(torch.Generator().manual_seed(64))
    indices = match(logits, masks, targets, draws)
    total = loss(logits, masks, targets, indices, draws)
    total.backward()
    return {
        "batch": B, "classes": K, "queries": N, "height": H, "width": W,
        "points": POINTS, "oversample_ratio": OVERSAMPLE, "importance_sample_ratio": IMPORTANCE,
        "point_draws": draws.values,
        "gt_classes": [t["labels"].tolist() for t in targets],
        "gt_masks": [t["masks"].flatten().tolist() for t in targets],
        "matches": [[i.tolist(), j.tolist()] for i, j in indices],
        "class_logits": {"value": logits.detach().flatten().tolist(), "grad": logits.grad.flatten().tolist()},
        "mask_logits": {"value": masks.detach().flatten().tolist(), "grad": masks.grad.flatten().tolist()},
        "loss": total.item(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = compute()
    _fixture.write_or_verify(_fixture.fixture_path(FIXTURE), result, args.write, relative_tolerance=1e-12)


if __name__ == "__main__":
    main()
