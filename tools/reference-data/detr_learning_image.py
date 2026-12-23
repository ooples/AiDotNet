"""Which image does the authors' DETR learn with every seed? Chooses the detector overfit test's image and steps for DETR.

Same rule as for YOLOv9 and YOLOv10, fixed before the runs: the first image of CANDIDATES on which each of 8 seeds reaches
mAP 0.99 at IoU 0.5 within 150 steps, with twice the slowest seed's steps as the budget. A seed that fails rejects its image.
The model is the test's small one with random weights and trainable batch norms: ResNet-18, 3+3 layers of width 128, 50 queries.

Two recipes, each fixed before its runs:
- published: AdamW 1e-4, backbone 1e-5, weight decay 1e-4, clipping at 0.1, dropout 0.1, auxiliary losses. It is made for a
  pretrained backbone. Result: no image qualifies. original: seed 0 at step 80, seed 1 not within 150; same-size, large and
  two-each: seed 0 not within 150.
- from-scratch: the same without dropout and with the backbone at the full rate of 1e-4. Nothing else may be varied: if no
  image qualifies, there is none. Result: original, at steps 40, 50, 30, 30, 35, 35, 30, 35 for seeds 0 to 7; budget 100.

Needs DETR_SOURCE, see detr_reference.py: python tools/reference-data/detr_learning_image.py published|from-scratch
"""
import argparse
import copy
import itertools
import os
import sys

import numpy as np
import torch
import torchvision

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import detr_reference as reference  # noqa: E402  (loads the authors' modules)
from models import matcher  # noqa: E402

# Recipe: dropout, learning rate of the backbone.
RECIPES = {"published": (0.1, 1e-5), "from-scratch": (0.0, 1e-4)}
SIZE, FLOOR, LIMIT, SEEDS = 64, 0.99, 150, range(8)
# Per object: class (also its colour channel), left, top, right, bottom.
CANDIDATES = {
    "original": [(0, 6, 8, 26, 30), (1, 34, 30, 58, 58)],
    "same-size": [(0, 4, 20, 28, 44), (1, 36, 20, 60, 44)],
    "large": [(0, 2, 8, 30, 56), (1, 34, 8, 62, 56)],
    "two-each": [(0, 4, 4, 28, 28), (1, 36, 4, 60, 28), (1, 4, 36, 28, 60), (0, 36, 36, 60, 60)],
}


def assign(cost):
    """An exact assignment: with n targets, some optimum gives every target one of its n cheapest queries."""
    cost = np.asarray(cost)
    columns = range(cost.shape[1])
    cheapest = [np.argsort(cost[:, c], kind="stable")[:len(columns)] for c in columns]
    chosen = min((p for p in itertools.product(*cheapest) if len(set(p)) == len(p)), key=lambda p: sum(cost[r, c] for c, r in enumerate(p)))
    order = np.argsort(chosen)
    return np.asarray(chosen)[order], np.arange(len(columns))[order]


matcher.linear_sum_assignment = assign


def build(dropout):
    backbone = reference.Joiner(reference.BackboneBase(torchvision.models.resnet18(weights=None), True, 512, False),
                                reference.positions.PositionEmbeddingSine(64, normalize=True))
    backbone.num_channels = 512
    transformer = reference.Transformer(128, 4, 3, 3, 512, dropout=dropout, return_intermediate_dec=True)
    model = reference.DETR(backbone, transformer, num_classes=2, num_queries=50, aux_loss=True)
    for parameter in model.parameters():  # the authors fix the stem and first stage of a pretrained backbone; this one is random
        parameter.requires_grad_(True)
    return model


def average_precision(found, truth):
    truth, used, hits = torch.tensor(truth, dtype=torch.float32), set(), []
    for box in found:
        overlap = torchvision.ops.box_iou(box[None], truth)[0]
        best = int(overlap.argmax())
        hits.append(float(overlap[best]) >= 0.5 and best not in used)
        if hits[-1]:
            used.add(best)
    points = [(sum(hits[:i + 1]) / len(truth), sum(hits[:i + 1]) / (i + 1)) for i in range(len(hits))]
    area = last = 0.0
    for recall, _ in points:
        if recall > last:
            area += (recall - last) * max(p for r, p in points if r >= recall)
            last = recall
    return area


def score(model, image, objects):
    model = copy.deepcopy(model).eval()

    def recalibrate(norm, inputs):
        norm.running_mean.copy_(inputs[0].mean((0, 2, 3)))
        norm.running_var.copy_(inputs[0].var((0, 2, 3), unbiased=False))

    hooks = [m.register_forward_pre_hook(recalibrate) for m in model.modules() if isinstance(m, torch.nn.BatchNorm2d)]
    with torch.no_grad():
        model(image)
        for hook in hooks:
            hook.remove()
        result = reference.PostProcess()(model(image), torch.tensor([[SIZE, SIZE]]))[0]
    order = [int(i) for i in result["scores"].argsort(descending=True) if result["scores"][i] >= 0.05]
    classes = sorted({o[0] for o in objects})
    return sum(average_precision([result["boxes"][i] for i in order if result["labels"][i] == c], [o[1:] for o in objects if o[0] == c])
               for c in classes) / len(classes)


def steps_to_learn(seed, objects, dropout, backbone_rate):
    image = torch.zeros(1, 3, SIZE, SIZE)
    for c, left, top, right, bottom in objects:
        image[0, c, top:bottom, left:right] = 1
    image = ((image - reference.MEAN[:, None, None]) / reference.STD[:, None, None]).float()
    boxes = torch.tensor([[(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1] for _, x1, y1, x2, y2 in objects]) / SIZE
    targets = [{"labels": torch.tensor([o[0] for o in objects]), "boxes": boxes}]
    torch.manual_seed(seed)
    model = build(dropout)
    weights = {"loss_ce": 1, "loss_bbox": 5, "loss_giou": 2}
    criterion = reference.SetCriterion(2, matcher.HungarianMatcher(1, 5, 2), weights, eos_coef=0.1, losses=["labels", "boxes"])
    named = list(model.named_parameters())
    optimizer = torch.optim.AdamW([{"params": [p for n, p in named if "backbone" not in n]},
                                   {"params": [p for n, p in named if "backbone" in n], "lr": backbone_rate}], lr=1e-4, weight_decay=1e-4)
    assert score(model, image, objects) < FLOOR, "the untrained detector already finds the objects"
    for step in range(1, LIMIT + 1):
        model.train()
        optimizer.zero_grad()
        losses = criterion(model(image), targets)
        sum(value * next((w for k, w in weights.items() if name.startswith(k)), 0) for name, value in losses.items()).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
        optimizer.step()
        if step % 5 == 0 and score(model, image, objects) >= FLOOR:
            return step
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("recipe", choices=RECIPES)
    recipe = RECIPES[parser.parse_args().recipe]
    for name, objects in CANDIDATES.items():
        steps = []
        for seed in SEEDS:
            steps.append(steps_to_learn(seed, objects, *recipe))
            print(name, "seed", seed, "learned at step", steps[-1], flush=True)
            if steps[-1] is None:
                break
        if steps[-1] is not None:
            print(f"{name}: every seed learned it, the slowest in {max(steps)} steps; budget {2 * max(steps)}", flush=True)
            return
    print("no candidate qualifies", flush=True)


if __name__ == "__main__":
    main()
