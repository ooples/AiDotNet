"""Which image does the authors' RT-DETR learn with every seed? Chooses the detector overfit test's image and steps for RT-DETR.

Same rule and images as detr_learning_image.py, fixed before the runs: the first image of CANDIDATES on which each of 8 seeds
reaches mAP 0.99 at IoU 0.5 within 150 steps, with twice the slowest seed's steps as the budget. A seed that fails rejects its
image. The model is the test's: the published R18 one for 2 classes, with random weights and 64x64 images, whose 84 positions
all become queries. It is scored with the authors' moving average of the weights, as they evaluate.

Two recipes, tried in this order, each fixed before its runs:
- published: the r18 file's optimizer (AdamW 1e-4, backbone 1e-5), clipping at 0.1 and denoising queries, without its random
  image sizes, which would replace the test's image. It is made for a pretrained backbone. Result: original, at step 25 for
  each of seeds 0 to 7; budget 50.
- from-scratch: the same with the backbone at the full rate of 1e-4. Nothing else may be varied. Not needed, not run.

Needs RTDETR_SOURCE, see rtdetr_reference.py: python tools/reference-data/rtdetr_learning_image.py published|from-scratch
"""
import argparse
import copy
import os
import sys

import torch
import torchvision

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import rtdetr_reference as reference  # noqa: E402  (loads the authors' modules)

RECIPES = {"published": 1e-5, "from-scratch": 1e-4}
SIZE, FLOOR, LIMIT, SEEDS = 64, 0.99, 150, range(8)
# Per object: class (also its colour channel), left, top, right, bottom.
CANDIDATES = {
    "original": [(0, 6, 8, 26, 30), (1, 34, 30, 58, 58)],
    "same-size": [(0, 4, 20, 28, 44), (1, 36, 20, 60, 44)],
    "large": [(0, 2, 8, 30, 56), (1, 34, 8, 62, 56)],
    "two-each": [(0, 4, 4, 28, 28), (1, 36, 4, 60, 28), (1, 4, 36, 28, 60), (0, 36, 36, 60, 60)],
}
MODEL = {**reference.BASE, "encoder_width": 256, "heads": 8, "encoder_feed_forward": 1024, "width": 256, "feed_forward": 1024, "points": 4,
         "queries": 84, "denoising": 100}


def average_precision(found, truth):
    truth, used, hits = torch.tensor(truth, dtype=torch.float64), set(), []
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
        result = reference.RTDETRPostProcessor(num_classes=2, use_focal_loss=True, num_top_queries=100)(model(image), torch.tensor([[SIZE, SIZE]]))[0]
    order = [int(i) for i in result["scores"].argsort(descending=True) if result["scores"][i] >= 0.05]
    classes = sorted({o[0] for o in objects})
    return sum(average_precision([result["boxes"][i] for i in order if result["labels"][i] == c], [o[1:] for o in objects if o[0] == c])
               for c in classes) / len(classes)


def steps_to_learn(seed, objects, backbone_rate):
    image = torch.zeros(1, 3, SIZE, SIZE)
    for c, left, top, right, bottom in objects:
        image[0, c, top:bottom, left:right] = 1
    boxes = torch.tensor([[(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1] for _, x1, y1, x2, y2 in objects]) / SIZE
    targets = [{"labels": torch.tensor([o[0] for o in objects]), "boxes": boxes}]
    torch.manual_seed(seed)
    model = reference.network(18, 2, MODEL, frozen=False)
    average = reference.ModelEMA(model, decay=0.9999, warmups=2000)
    matcher = reference.HungarianMatcher({"cost_class": 2, "cost_bbox": 5, "cost_giou": 2}, use_focal_loss=True, alpha=0.25, gamma=2.0)
    criterion = reference.SetCriterion(matcher, {"loss_vfl": 1, "loss_bbox": 5, "loss_giou": 2}, ["vfl", "boxes"], alpha=0.75, gamma=2.0, num_classes=2)
    optimizer = reference.optimizer_of(model, "r18")
    for group in optimizer.param_groups[:2]:
        group["lr"] = backbone_rate
    assert score(model, image, objects) < FLOOR, "the untrained detector already finds the objects"
    for step in range(1, LIMIT + 1):
        model.train()
        optimizer.zero_grad()
        sum(criterion(model(image, targets), targets).values()).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
        optimizer.step()
        average.update(model)
        if step % 5 == 0 and score(average.module, image, objects) >= FLOOR:
            return step
    return None


def main():
    torch.set_default_dtype(torch.float64)  # as rtdetr_reference.py patches the anchors and position code
    parser = argparse.ArgumentParser()
    parser.add_argument("recipe", choices=RECIPES)
    recipe = RECIPES[parser.parse_args().recipe]
    for name, objects in CANDIDATES.items():
        steps = []
        for seed in SEEDS:
            steps.append(steps_to_learn(seed, objects, recipe))
            print(name, "seed", seed, "learned at step", steps[-1], flush=True)
            if steps[-1] is None:
                break
        if steps[-1] is not None:
            print(f"{name}: every seed learned it, the slowest in {max(steps)} steps; budget {2 * max(steps)}", flush=True)
            return
    print("no candidate qualifies", flush=True)


if __name__ == "__main__":
    main()
