"""Mask DINO's training criterion and denoising-query construction (IDEA-Research/MaskDINO), re-implemented in PyTorch.

The MaskDINO package needs detectron2 and its CUDA deformable-attention extension, so the pieces the C# loss mirrors are
re-implemented here line for line from the reference sources:
  * maskdino/modeling/matcher.py  HungarianMatcher.memory_efficient_forward (focal class cost, box L1 cdist, -GIoU,
    mask BCE and Dice costs; scipy linear_sum_assignment),
  * maskdino/modeling/criterion.py  SetCriterion.forward / loss_labels (sigmoid focal, * num_queries) / loss_masks /
    loss_boxes, the denoising losses with exc_idx and num_masks * scalar, and the interm (encoder) output,
  * maskdino/modeling/transformer_decoder/maskdino_decoder.py  prepare_for_dn (label flips, box jitter, padding,
    the attention mask) with torch.rand / torch.randint replaced by recorded draws the C# test replays,
  * maskdino/data/dataset_mappers  gt_boxes = BitMasks.get_bounding_boxes() (x2 = last foreground index + 1),
    normalized cxcywh as MaskDINO.prepare_targets.
  * detectron2/projects/point_rend/point_features.py  point_sample (grid_sample, align_corners=False) and
    get_uncertain_point_coords_with_randomness (uncertainty -|logit|) for the matcher's shared uniform points and
    loss_masks' importance-sampled points.
Weights: maskdino/config.py (CLASS 4, MASK 5, DICE 5, BOX 5, GIOU 2; the same matching costs). The fixture uses 6 points
(oversample 3, importance 0.75) instead of 12544 so its recorded draws stay small; every torch.rand draw is recorded in
the order the C# loss consumes them (per prediction: the matcher's per image, then loss_masks' candidates and uniform
points; the reference evaluates the predictions in another order, which changes only which draw goes where).

Fixture: a [2, 12, 12] semantic target with ignored (255) pixels, 6 x 6 mask logits, three predictions (the encoder
output, the initial queries and one decoder layer; the last two with a denoising part), the denoising plan and its draws,
the point draws, the total loss and its gradient with respect to every prediction tensor, in float64.
Default: verify; --write: regenerate tests/AiDotNet.Tests/ComputerVision/ReferenceData/maskdino_loss_reference.json.
"""
import argparse
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _fixture  # noqa: E402  (beside this script)

FIXTURE = "tests/AiDotNet.Tests/ComputerVision/ReferenceData/maskdino_loss_reference.json"

B, K, H, W, N = 2, 3, 12, 12, 5
MH, MW = 6, 6
POINTS, OVERSAMPLE, IMPORTANCE = 6, 3.0, 0.75
DN_NUM, NOISE_SCALE = 7, 0.4
WEIGHTS = {"loss_ce": 4.0, "loss_mask": 5.0, "loss_dice": 5.0, "loss_bbox": 5.0, "loss_giou": 2.0}
COSTS = {"class": 4.0, "mask": 5.0, "dice": 5.0, "box": 5.0, "giou": 2.0}


def box_cxcywh_to_xyxy(x):
    import torch
    cx, cy, w, h = x.unbind(-1)
    return torch.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dim=-1)


def generalized_box_iou(a, b):
    import torch
    area_a = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area_b = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    lt = torch.max(a[:, None, :2], b[:, :2])
    rb = torch.min(a[:, None, 2:], b[:, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[..., 0] * wh[..., 1]
    union = area_a[:, None] + area_b - inter
    iou = inter / union
    lt2 = torch.min(a[:, None, :2], b[:, :2])
    rb2 = torch.max(a[:, None, 2:], b[:, 2:])
    wh2 = (rb2 - lt2).clamp(min=0)
    hull = wh2[..., 0] * wh2[..., 1]
    return iou - (hull - union) / hull


def inverse_sigmoid(x, eps=1e-5):
    import torch
    x = x.clamp(min=0, max=1)
    return torch.log(x.clamp(min=eps) / (1 - x).clamp(min=eps))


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


def targets_from(labels):
    """Semantic targets: each present class (ascending) is one segment; boxes = BitMasks.get_bounding_boxes()."""
    import torch
    targets = []
    for b in range(B):
        classes = sorted(int(c) for c in labels[b].unique().tolist() if c != 255)
        masks = torch.stack([(labels[b] == c).double() for c in classes])
        boxes = []
        for m in masks:
            ys, xs = torch.where(m > 0)
            x1, y1, x2, y2 = xs.min().item(), ys.min().item(), xs.max().item() + 1, ys.max().item() + 1
            boxes.append([(x1 + x2) / 2 / W, (y1 + y2) / 2 / H, (x2 - x1) / W, (y2 - y1) / H])
        targets.append({"labels": torch.tensor(classes), "masks": masks.flatten(1),
                        "boxes": torch.tensor(boxes, dtype=torch.float64)})
    return targets


def match(out, targets, draws):
    import torch
    from scipy.optimize import linear_sum_assignment
    indices = []
    with torch.no_grad():
        for b in range(B):
            out_bbox, tgt_bbox = out["pred_boxes"][b], targets[b]["boxes"]
            cost_bbox = torch.cdist(out_bbox, tgt_bbox, p=1)
            cost_giou = -generalized_box_iou(box_cxcywh_to_xyxy(out_bbox), box_cxcywh_to_xyxy(tgt_bbox))
            out_prob = out["pred_logits"][b].sigmoid()
            tgt_ids = targets[b]["labels"]
            alpha, gamma = 0.25, 2.0
            neg = (1 - alpha) * (out_prob ** gamma) * (-(1 - out_prob + 1e-8).log())
            pos = alpha * ((1 - out_prob) ** gamma) * (-(out_prob + 1e-8).log())
            cost_class = pos[:, tgt_ids] - neg[:, tgt_ids]
            point_coords = draws.rand(1, POINTS, 2)
            x = point_sample(out["pred_masks"][b].view(-1, 1, MH, MW), point_coords.repeat(N, 1, 1))
            y = point_sample(targets[b]["masks"].view(-1, 1, H, W), point_coords.repeat(len(tgt_ids), 1, 1))
            hw = POINTS
            # batch_sigmoid_ce_loss / batch_dice_loss over every pixel.
            pos_ce = torch.nn.functional.binary_cross_entropy_with_logits(x, torch.ones_like(x), reduction="none")
            neg_ce = torch.nn.functional.binary_cross_entropy_with_logits(x, torch.zeros_like(x), reduction="none")
            cost_mask = (torch.einsum("nc,mc->nm", pos_ce, y) + torch.einsum("nc,mc->nm", neg_ce, 1 - y)) / hw
            s = x.sigmoid()
            cost_dice = 1 - (2 * torch.einsum("nc,mc->nm", s, y) + 1) / (s.sum(-1)[:, None] + y.sum(-1)[None, :] + 1)
            c = (COSTS["mask"] * cost_mask + COSTS["class"] * cost_class + COSTS["dice"] * cost_dice
                 + COSTS["box"] * cost_bbox + COSTS["giou"] * cost_giou)
            i, j = linear_sum_assignment(c.numpy())
            indices.append((torch.as_tensor(i, dtype=torch.int64), torch.as_tensor(j, dtype=torch.int64)))
    return indices


def src_idx(indices):
    import torch
    return (torch.cat([torch.full_like(s, i) for i, (s, _) in enumerate(indices)]), torch.cat([s for s, _ in indices]))


def losses(out, targets, indices, num, draws):
    import torch
    import torch.nn.functional as F
    logits = out["pred_logits"]
    idx = src_idx(indices)
    target_classes = torch.full(logits.shape[:2], K, dtype=torch.int64)
    target_classes[idx] = torch.cat([t["labels"][j] for t, (_, j) in zip(targets, indices)])
    onehot = torch.zeros(logits.shape[0], logits.shape[1], K + 1, dtype=logits.dtype)
    onehot.scatter_(2, target_classes.unsqueeze(-1), 1)
    onehot = onehot[:, :, :-1]
    prob = logits.sigmoid()
    ce = F.binary_cross_entropy_with_logits(logits, onehot, reduction="none")
    p_t = prob * onehot + (1 - prob) * (1 - onehot)
    focal = (0.25 * onehot + 0.75 * (1 - onehot)) * ce * ((1 - p_t) ** 2)
    result = {"loss_ce": focal.mean(1).sum() / num * logits.shape[1]}

    src_masks = out["pred_masks"][idx].view(-1, 1, MH, MW)
    tgt_masks = torch.cat([t["masks"][j] for t, (_, j) in zip(targets, indices)]).view(-1, 1, H, W)
    with torch.no_grad():
        coords = uncertain_coords(src_masks, draws)
        tgt_masks = point_sample(tgt_masks, coords)
    src_masks = point_sample(src_masks, coords)
    result["loss_mask"] = F.binary_cross_entropy_with_logits(src_masks, tgt_masks, reduction="none").mean(1).sum() / num
    s = src_masks.sigmoid()
    result["loss_dice"] = (1 - (2 * (s * tgt_masks).sum(-1) + 1) / (s.sum(-1) + tgt_masks.sum(-1) + 1)).sum() / num

    src_boxes = out["pred_boxes"][idx]
    tgt_boxes = torch.cat([t["boxes"][j] for t, (_, j) in zip(targets, indices)])
    result["loss_bbox"] = F.l1_loss(src_boxes, tgt_boxes, reduction="none").sum() / num
    giou = torch.diag(generalized_box_iou(box_cxcywh_to_xyxy(src_boxes), box_cxcywh_to_xyxy(tgt_boxes)))
    result["loss_giou"] = (1 - giou).sum() / num
    return result


def prepare_for_dn(targets, u_label, new_labels, u_box, num_queries):
    """maskdino_decoder.prepare_for_dn (training branch), its torch.rand / randint draws replaced by the recorded ones."""
    import torch
    scalar, noise_scale = DN_NUM, NOISE_SCALE
    known = [torch.ones_like(t["labels"]) for t in targets]
    known_num = [sum(k) for k in known]
    scalar = scalar // int(max(known_num))
    labels = torch.cat([t["labels"] for t in targets])
    boxes = torch.cat([t["boxes"] for t in targets])
    batch_idx = torch.cat([torch.full_like(t["labels"].long(), i) for i, t in enumerate(targets)])
    known_labels = labels.repeat(scalar, 1).view(-1)
    known_bid = batch_idx.repeat(scalar, 1).view(-1)
    known_bboxs = boxes.repeat(scalar, 1)
    known_labels_expaned = known_labels.clone()
    known_bbox_expand = known_bboxs.clone()
    p = u_label
    chosen_indice = torch.nonzero(p < (noise_scale * 0.5)).view(-1)
    known_labels_expaned.scatter_(0, chosen_indice, new_labels)
    diff = torch.zeros_like(known_bbox_expand)
    diff[:, :2] = known_bbox_expand[:, 2:] / 2
    diff[:, 2:] = known_bbox_expand[:, 2:]
    known_bbox_expand += torch.mul((u_box * 2 - 1.0), diff) * noise_scale
    known_bbox_expand = known_bbox_expand.clamp(min=0.0, max=1.0)
    input_bbox_embed = inverse_sigmoid(known_bbox_expand)
    single_pad = int(max(known_num))
    pad_size = int(single_pad * scalar)
    # input_query_label holds label_enc(m); the fixture records m per slot (-1 where the padding query is zero).
    slot_labels = torch.full((B, pad_size), -1, dtype=torch.int64)
    input_query_bbox = torch.zeros(B, pad_size, 4, dtype=torch.float64)
    map_known_indice = torch.cat([torch.tensor(range(num)) for num in known_num])
    map_known_indice = torch.cat([map_known_indice + single_pad * i for i in range(scalar)]).long()
    slot_labels[(known_bid.long(), map_known_indice)] = known_labels_expaned
    input_query_bbox[(known_bid.long(), map_known_indice)] = input_bbox_embed
    tgt_size = pad_size + num_queries
    attn_mask = torch.ones(tgt_size, tgt_size) < 0
    attn_mask[pad_size:, :pad_size] = True
    for i in range(scalar):
        if i == 0:
            attn_mask[single_pad * i:single_pad * (i + 1), single_pad * (i + 1):pad_size] = True
        if i == scalar - 1:
            attn_mask[single_pad * i:single_pad * (i + 1), :single_pad * i] = True
        else:
            attn_mask[single_pad * i:single_pad * (i + 1), single_pad * (i + 1):pad_size] = True
            attn_mask[single_pad * i:single_pad * (i + 1), :single_pad * i] = True
    return slot_labels, input_query_bbox, attn_mask, scalar, single_pad, pad_size


def compute():
    import torch
    g = torch.Generator().manual_seed(3168)
    labels = torch.zeros(B, H, W, dtype=torch.int64)
    labels[0, :, :6] = 0
    labels[0, :, 6:] = 2
    labels[0, 8:, 2:9] = 1
    labels[1, :4, :] = 1
    labels[1, 4:, :8] = 2
    labels[1, 4:, 8:] = 1
    labels[torch.rand(B, H, W, generator=g) < 0.1] = 255
    targets = targets_from(labels)

    total_known = sum(len(t["labels"]) for t in targets)
    scalar = DN_NUM // max(len(t["labels"]) for t in targets)
    known = scalar * total_known
    u_label = torch.rand(known, generator=g, dtype=torch.float64)
    flips = int((u_label < NOISE_SCALE * 0.5).sum())
    new_labels = torch.randint(0, K, (flips,), generator=g)
    u_box = torch.rand(known, 4, generator=g, dtype=torch.float64)
    slot_labels, slot_boxes, attn_mask, scalar, single_pad, pad = prepare_for_dn(targets, u_label, new_labels, u_box, N)

    def leaf(*shape, scale=1.0):
        return (torch.randn(*shape, generator=g, dtype=torch.float64) * scale).requires_grad_(True)

    def box_leaf(n):
        return torch.rand(B, n, 4, generator=g, dtype=torch.float64).mul(0.8).add(0.1).requires_grad_(True)

    stages = []
    for has_dn in (False, True, True):  # interm_outputs, the initial prediction, one decoder layer
        stage = {"pred_logits": leaf(B, N, K), "pred_masks": leaf(B, N, MH * MW, scale=2.0), "pred_boxes": box_leaf(N)}
        if has_dn:
            stage["dn"] = {"pred_logits": leaf(B, pad, K), "pred_masks": leaf(B, pad, MH * MW, scale=2.0), "pred_boxes": box_leaf(pad)}
        stages.append(stage)

    num_masks = max(float(total_known), 1.0)
    exc_idx = []
    for t in targets:
        tt = torch.arange(0, len(t["labels"])).long().unsqueeze(0).repeat(scalar, 1)
        output_idx = (torch.tensor(range(scalar)) * single_pad).long().unsqueeze(1) + tt
        exc_idx.append((output_idx.flatten(), tt.flatten()))

    draws = Draws(torch.Generator().manual_seed(64))
    total = torch.zeros((), dtype=torch.float64)
    matches = []
    for stage in stages:
        indices = match(stage, targets, draws)
        matches.append([[i.tolist(), j.tolist()] for i, j in indices])
        for k, v in losses(stage, targets, indices, num_masks, draws).items():
            total = total + WEIGHTS[k] * v
        if "dn" in stage:
            for k, v in losses(stage["dn"], targets, exc_idx, num_masks * scalar, draws).items():
                total = total + WEIGHTS[k] * v
    total.backward()

    tensors = []
    for stage in stages:
        parts = [stage] + ([stage["dn"]] if "dn" in stage else [])
        tensors.append([{key: {"value": p[key].detach().flatten().tolist(), "grad": p[key].grad.flatten().tolist()}
                         for key in ("pred_logits", "pred_masks", "pred_boxes")} for p in parts])
    return {
        "batch": B, "classes": K, "height": H, "width": W, "mask_height": MH, "mask_width": MW, "queries": N,
        "points": POINTS, "oversample_ratio": OVERSAMPLE, "importance_sample_ratio": IMPORTANCE, "point_draws": draws.values, "dn_num": DN_NUM, "noise_scale": NOISE_SCALE,
        "labels": labels.double().flatten().tolist(),
        "gt_labels": [t["labels"].tolist() for t in targets],
        "gt_boxes": [t["boxes"].flatten().tolist() for t in targets],
        "u_label": u_label.tolist(), "new_labels": new_labels.tolist(), "u_box": u_box.flatten().tolist(),
        "groups": scalar, "single_pad": single_pad, "pad_size": pad,
        "slot_labels": slot_labels.flatten().tolist(), "slot_boxes": slot_boxes.flatten().tolist(),
        "attn_mask_blocked": attn_mask.flatten().int().tolist(),
        "matches": matches, "stages": tensors, "loss": total.item(),
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = compute()
    _fixture.write_or_verify(_fixture.fixture_path(FIXTURE), result, args.write, relative_tolerance=1e-12)


if __name__ == "__main__":
    main()
