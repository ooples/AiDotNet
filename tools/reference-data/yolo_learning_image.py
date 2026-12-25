"""Chooses the image of the YOLO learning tests and the step budget of YOLOv9 and YOLOv10 (ObjectDetectionTestBase).

The test trains a detector on one 64x64 image from random weights and requires mAP@0.5 of 0.99. That is only fair on an
image the reference implementation learns whatever its random start. This script trains ultralytics' YOLOv9t and YOLOv10n
on candidate images with the seeds 0 to 7, using its trainer's optimizer (Nesterov SGD at 0.01, momentum 0.937, weight
decay 0.0005 on kernels, gradient norm clipped at 10) and the loss of its criterion (YOLOv10: top-10 on the one-to-many
head plus top-1 on the one-to-one head). Every 5 steps it scores the detections as the test does: batch-norm statistics
taken from the image, confidence 0.05, NMS at IoU 0.45.

The rule was fixed before the runs: the first image of CANDIDATES on which every seed of both models reaches 0.99 within
150 steps, with twice the slowest seed's steps as the budget.

Result with ultralytics 8.4.253 (first step at 0.99, seeds 0 to 7):
  original   (an earlier form of this script) YOLOv10n never within 200 steps (seeds 0 to 3 tried); YOLOv9t 55, 95, 180, 45 (seeds 0 to 3 tried): rejected
  same-size  YOLOv10n 50, 50, 65, 55, 70, 55, 50, 50; YOLOv9t 50, 70, 60, 60, 70, 60, 70, 50: chosen, budget 140
             without the clipping (--no-clip): YOLOv10n 90, 50, then seed 2 not within 150 steps
YOLOv8n and YOLO11n, run later with --models yolov8n yolo11n --limit 200 --all-seeds ("-": not within 200 steps):
  original   YOLOv8n 105, -, -, 160, -, 65, -, -; YOLO11n -, -, 45, -, 40, 70, 75, -: rejected as well
  same-size  YOLOv8n 30, 45, 40, 50, 55, 35, 50, 55; YOLO11n 90, 45, 45, 80, 55, 55, 40, 70: every seed within their usual 100 steps
Step counts vary by a few steps with the threads and the order of the parameters. Later candidates cannot be chosen once an earlier one passes.

Needs ultralytics and its dependencies on the CPU: python tools/reference-data/yolo_learning_image.py [candidate] [--no-clip]
"""
import argparse
import copy
import math

import torch
from ultralytics.cfg import get_cfg
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.metrics import box_iou
from ultralytics.utils.nms import non_max_suppression

SIZE, FLOOR, LIMIT, SEEDS = 64, 0.99, 150, range(8)
# Per object: class (also its colour channel), left, top, right, bottom.
CANDIDATES = {
    "original": [(0, 6, 8, 26, 30), (1, 34, 30, 58, 58)],
    "same-size": [(0, 4, 20, 28, 44), (1, 36, 20, 60, 44)],
    "large": [(0, 2, 8, 30, 56), (1, 34, 8, 62, 56)],
    "two-each": [(0, 4, 4, 28, 28), (1, 36, 4, 60, 28), (1, 4, 36, 28, 60), (0, 36, 36, 60, 60)],
}


def heads(model, image):
    """Raw outputs of the one-to-one head, when there is one, and of the ordinary head."""
    head, captured = model.model[-1], {}
    hook = head.register_forward_pre_hook(lambda m, a: captured.setdefault("x", list(a[0])))
    model.predict(image)
    hook.remove()
    result = [head.forward_head(captured["x"], **head.one2many)]
    if hasattr(head, "one2one_cv2"):
        result.insert(0, head.forward_head([f.detach() for f in captured["x"]], **head.one2one))
    return result


def average_precision(found, truth):
    truth, used, hits = torch.tensor(truth, dtype=torch.float32), set(), []
    for row in found[found[:, 4].argsort(descending=True)]:
        overlap = box_iou(row[None, :4], truth)[0]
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
        model.predict(image)
        for hook in hooks:
            hook.remove()
        model.end2end = hasattr(model.model[-1], "one2one_cv2")
        found = non_max_suppression(model.predict(image), 0.05, 0.45, end2end=model.end2end)[0]
    classes = sorted({o[0] for o in objects})
    return sum(average_precision(found[found[:, 5] == c], [o[1:] for o in objects if o[0] == c]) for c in classes) / len(classes)


def optimizer_for(model):
    decayed, rest = [], []
    for parameter in model.parameters():
        if parameter.requires_grad:
            (decayed if parameter.dim() > 1 else rest).append(parameter)
    return torch.optim.SGD([{"params": decayed, "weight_decay": 0.0005}, {"params": rest, "weight_decay": 0.0}],
                           lr=0.01, momentum=0.937, nesterov=True)


def steps_to_learn(yaml, seed, objects, clip, limit=LIMIT):
    image = torch.zeros(1, 3, SIZE, SIZE)
    for c, left, top, right, bottom in objects:
        image[0, c, top:bottom, left:right] = 1
    boxes = torch.tensor([[(x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1] for _, x1, y1, x2, y2 in objects]) / SIZE
    batch = {"batch_idx": torch.zeros(len(objects)), "cls": torch.tensor([[float(o[0])] for o in objects]), "bboxes": boxes}
    torch.manual_seed(seed)
    model = DetectionModel(yaml, nc=2, verbose=False)
    model.args = get_cfg()
    optimizer = optimizer_for(model)
    assert score(model, image, objects) < FLOOR, "the untrained detector already finds the objects"
    for step in range(1, limit + 1):
        model.train()
        optimizer.zero_grad()
        outputs = heads(model, image)
        top = [1, 10] if len(outputs) == 2 else [10]
        sum(v8DetectionLoss(model, tal_topk=k)(o, batch)[0].sum() for k, o in zip(top, outputs)).backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), clip)
        optimizer.step()
        if step % 5 == 0 and score(model, image, objects) >= FLOOR:
            return step
    return None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("candidate", nargs="?", choices=CANDIDATES)
    parser.add_argument("--no-clip", action="store_true", help="leave out the gradient clipping")
    parser.add_argument("--models", nargs="+", default=["yolov10n", "yolov9t"], help="ultralytics model names")
    parser.add_argument("--limit", type=int, default=LIMIT, help="steps a seed may take")
    parser.add_argument("--all-seeds", action="store_true", help="run every seed, also after one has failed")
    args = parser.parse_args()
    for name in [args.candidate] if args.candidate else CANDIDATES:
        steps = []
        for yaml in (f"{model}.yaml" for model in args.models):
            for seed in SEEDS:
                steps.append(steps_to_learn(yaml, seed, CANDIDATES[name], math.inf if args.no_clip else 10.0, args.limit))
                print(name, yaml, "seed", seed, "learned at step", steps[-1], flush=True)
                if steps[-1] is None and not args.all_seeds:
                    break
            if None in steps and not args.all_seeds:
                break
        if None not in steps:
            print(f"{name}: every seed learned it, the slowest in {max(steps)} steps; budget {2 * max(steps)}", flush=True)
            break


if __name__ == "__main__":
    main()
