"""Reference outputs for the YOLO instance segmenters (YoloSegmentationReferenceTests).

Builds each ultralytics segmentation model from its YAML (yolov8n-seg, yolov9c-seg, yolo11n-seg, yolo12n-seg,
yolo26n-seg) with nc=4, fills every state-dict tensor from the formula below (the C# test regenerates the same
values by name), runs it in float64 eval mode on a 64x64 image and records what the Segment head returns before
post-processing: the decoded predictions [1, 4 + nc + 32, A] (Segment._inference; YOLO26 uses its one-to-one
branches) and the prototypes [1, 32, 16, 16]. yolov9e-seg (the dual CBLinear/CBFuse backbone) is recorded too.

The training loss is recorded on a fixed two-image batch (three objects, overlap index masks at the prototype size)
with the model's own criterion (v8SegmentationLoss; E2ELoss over SegmentLoss26 for YOLO26) in float64, the network
in eval mode (Proto26 alone in training mode so it returns its semantic logits). These weights use the box-branch
output bias 2.0 and class-branch output bias -4.0 (plus the hash term), like Detect.bias_init, so the untrained
predictions overlap the objects and every task-aligned ranking is free of ties; the generator checks that.

Set up the environment as tools/reference-data/README.md ("Segmentation references") describes, then run:
python tools/reference-data/yolo_seg_reference.py [--write]

With no argument it compares the result with the committed fixture and exits with code 1 on a mismatch; --write rewrites the fixture instead.
"""
import json
import math
import os
import sys

import torch
import ultralytics
from ultralytics.nn.tasks import SegmentationModel

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _fixture  # noqa: E402  (beside this script)

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(REPO, "tests", "AiDotNet.Tests", "ComputerVision", "ReferenceData", "yolo_seg_reference.json")
# Per model: the YAML and the convolution-weight gain that keeps the untrained network's signal alive without
# overflowing (deeper residual and attention stacks need a smaller gain).
MODELS = {"YOLOv8Seg": ("yolov8n-seg.yaml", 1.5), "YOLOv9Seg": ("yolov9c-seg.yaml", 1.3),
          "YOLO11Seg": ("yolo11n-seg.yaml", 1.5), "YOLOv12Seg": ("yolo12n-seg.yaml", 1.1),
          "YOLO26Seg": ("yolo26n-seg.yaml", 1.4), "YOLOv9SegE": ("yolov9e-seg.yaml", 1.2)}
LOSS_MODELS = ("YOLOv8Seg", "YOLOv9Seg", "YOLO11Seg", "YOLOv12Seg", "YOLO26Seg")
# Two images: (class, pixel x1, y1, x2, y2) per object; edges avoid every anchor centre.
OBJECTS = [[(1, 6, 10, 38, 42), (3, 30, 22, 58, 54)], [(0, 14, 6, 46, 38)]]
NC, SIZE, PRED_STRIDE, PROTO_STRIDE = 4, 64, 7, 11
MASK = SIZE // 4


def name_hash(name):
    return sum((i + 1) * ord(ch) for i, ch in enumerate(name)) % 9973


def uniform(name, count):
    """A 32-bit integer hash of (name, flat index) mapped to [-1, 1): exact in any language."""
    import numpy as np
    mask = np.uint64(0xFFFFFFFF)
    x = (np.arange(count, dtype=np.uint64) * np.uint64(0x9E3779B1) + np.uint64(name_hash(name)) * np.uint64(0x85EBCA77)) & mask
    x ^= x >> np.uint64(16)
    x = (x * np.uint64(0x85EBCA6B)) & mask
    x ^= x >> np.uint64(13)
    x = (x * np.uint64(0xC2B2AE35)) & mask
    x ^= x >> np.uint64(16)
    return torch.from_numpy(x.astype(np.float64) / 2147483648.0 - 1.0)


def head_output_bias(name):
    """2.0 for a box-branch output bias, -4.0 for a class-branch one, None otherwise (the loss weights only)."""
    import re
    if re.search(r"\.(one2one_)?cv2\.\d\.2\.bias$", name):
        return 2.0
    if re.search(r"\.(one2one_)?cv3\.\d\.2\.bias$", name):
        return -4.0
    return None


def value(name, shape, gain, loss=False):
    """The test's weight formula: a hash of the name and flat index, scaled by the tensor's role."""
    u = uniform(name, math.prod(shape))
    offset = head_output_bias(name) if loss else None
    if offset is not None:
        v = offset + 0.1 * u
    elif name.endswith("running_var"):
        v = 0.75 + 0.5 * u * u
    elif name.endswith("running_mean"):
        v = 0.1 * u
    elif name.endswith("bn.weight"):
        v = 1.0 + 0.2 * u
    elif name.endswith("gamma"):
        v = 0.5 + 0.1 * u
    elif name.endswith(".bias"):
        v = 0.1 * u
    else:
        fan_in = math.prod(shape[1:]) if len(shape) > 1 else 1
        v = gain * math.sqrt(3.0 / fan_in) * u
    return v.reshape(shape)


def image():
    i = torch.arange(3 * SIZE * SIZE, dtype=torch.float64)
    return (0.5 + 0.5 * torch.sin(0.1 * i + 0.3)).reshape(1, 3, SIZE, SIZE)


def build(yaml, gain, loss=False):
    model = SegmentationModel(yaml, nc=NC, verbose=False).double().eval()
    if model.yaml.get("end2end"):
        # YOLO26 infers with its one-to-one (NMS-free) branches, as its predictor selects; construction leaves them off.
        model.end2end = True
    state = model.state_dict()
    with torch.no_grad():
        for name, tensor in state.items():
            if name.endswith("num_batches_tracked") or name.endswith("dfl.conv.weight"):
                continue
            tensor.copy_(value(name, list(tensor.shape), gain, loss))
    return model


def run(yaml, gain):
    model = build(yaml, gain)
    head = model.model[-1]
    captured = {}
    head.register_forward_pre_hook(lambda m, args: captured.setdefault("x", [t.clone() for t in args[0]]))
    with torch.no_grad():
        model(image())
        x = captured["x"]
        branches = head.one2one if getattr(head, "end2end", False) else head.one2many
        preds = head._inference(head.forward_head(x, **branches))
        proto = head.proto(x) if type(head).__name__ == "Segment26" else head.proto(x[0])
    return preds, proto, parameter_count(model)


def parameter_count(model):
    """Learned parameters, training-only branches included; DFL's integral is a fixed (non-learned) conv."""
    return sum(p.numel() for name, p in model.named_parameters() if ".dfl." not in name)


def loss_batch():
    """The two-image batch: objects ordered by mask area (largest first) and drawn in that order, as
    polygons2masks_overlap does, each mask an ellipse inscribed in its box sampled at mask-cell centres."""
    import numpy as np
    images = []
    for objects in OBJECTS:
        drawn = []
        for cls, x1, y1, x2, y2 in objects:
            m = np.zeros((MASK, MASK), dtype=np.int64)
            cx, cy, rx, ry = (x1 + x2) / 2, (y1 + y2) / 2, (x2 - x1) / 2, (y2 - y1) / 2
            for r in range(MASK):
                for c in range(MASK):
                    px, py = (c + 0.5) * 4, (r + 0.5) * 4
                    if ((px - cx) / rx) ** 2 + ((py - cy) / ry) ** 2 <= 1:
                        m[r, c] = 1
            drawn.append((int(m.sum()), cls, (x1, y1, x2, y2), m))
        drawn.sort(key=lambda t: -t[0])
        index = np.zeros((MASK, MASK), dtype=np.int64)
        for k, (_, _, _, m) in enumerate(drawn):
            index[m == 1] = k + 1
        images.append(([d[1] for d in drawn], [d[2] for d in drawn], index))
    return images


def loss_reference(yaml, gain):
    from types import SimpleNamespace
    from ultralytics.cfg import get_cfg
    from ultralytics.utils import tal
    torch.set_default_dtype(torch.float64)
    model = build(yaml, gain, loss=True)
    model.args = get_cfg()
    head = model.model[-1]
    batch_images = torch.cat([image(), image().flip(-1)])
    images = loss_batch()
    batch_idx, cls, boxes, masks, sem = [], [], [], [], []
    for b, (classes, corners, index) in enumerate(images):
        for c, (x1, y1, x2, y2) in zip(classes, corners):
            batch_idx.append(b)
            cls.append(c)
            boxes.append([(x1 + x2) / 2 / SIZE, (y1 + y2) / 2 / SIZE, (x2 - x1) / SIZE, (y2 - y1) / SIZE])
        masks.append(torch.from_numpy(index).double())
        cls_tensor = torch.tensor(classes, dtype=torch.float64)
        idx = torch.from_numpy(index)
        sem.append(torch.where(idx > 0, cls_tensor[(idx - 1).clamp(min=0)], torch.zeros(())))
    batch = {"batch_idx": torch.tensor(batch_idx, dtype=torch.float64), "cls": torch.tensor(cls, dtype=torch.float64).view(-1, 1),
             "bboxes": torch.tensor(boxes, dtype=torch.float64), "masks": torch.stack(masks), "sem_masks": torch.stack(sem)}

    # Every top-k the assigners take must have a strict gap at k, or the selection would depend on tie order.
    original_topk = torch.topk
    ties = []

    def checked_topk(x, k, dim=-1, largest=True, *args, **kwargs):
        result = original_topk(x, k, dim=dim, largest=largest, *args, **kwargs)
        if x.dim() == 3 and k < x.shape[-1]:
            ordered = x.sort(dim=-1, descending=True).values
            for b in range(x.shape[0]):
                for g in range(x.shape[1]):
                    row = ordered[b, g]
                    if row[0] > 0 and row[k - 1] == row[k] and row[k - 1] > 0:
                        ties.append((b, g, k, float(row[k - 1])))
        return result

    if type(head).__name__ == "Segment26":
        head.proto.training = True  # Proto26 returns its semantic logits only in training mode
    with torch.no_grad():
        outputs = model(batch_images)
    criterion = model.init_criterion()
    tal.torch.topk = checked_topk
    # The loss casts a few tensors with .float() (float32); keep the whole computation in float64 instead.
    original_float = torch.Tensor.float
    torch.Tensor.float = lambda self, *args, **kwargs: self.double()
    schedule = None
    try:
        with torch.no_grad():
            loss, items = criterion(outputs, batch)
            if hasattr(criterion, "update"):
                # E2ELoss's one-to-many/one-to-one schedule: the loss after 37 of 100 epochs, and decay() samples.
                criterion.updates = 36
                criterion.update()
                later, _ = criterion(outputs, batch)
                hyp = criterion.one2one.hyp
                epochs = hyp.epochs
                samples = []
                for total in (1, 2, 10, 100, 300):
                    hyp.epochs = total
                    for done in (0, 1, 5, 37, 99, 150, 299, 400):
                        samples.append([done, total, float(criterion.decay(done))])
                hyp.epochs = epochs
                schedule = {"completed_epochs": 37, "total_epochs": epochs, "one_to_many": float(criterion.o2m),
                            "loss": float(later.sum()), "decay": samples}
    finally:
        tal.torch.topk = original_topk
        torch.Tensor.float = original_float
    assert not ties, f"{yaml}: tied top-k rankings {ties}"
    torch.set_default_dtype(torch.float32)
    return float(loss.sum()), [float(v) for v in items.values()], images, schedule


def main():
    args = _fixture.parse_args(__doc__)
    torch.set_grad_enabled(False)
    data = {"generator": "tools/reference-data/yolo_seg_reference.py", "ultralytics": ultralytics.__version__,
            "torch": torch.__version__, "num_classes": NC, "size": SIZE,
            "prediction_stride": PRED_STRIDE, "prototype_stride": PROTO_STRIDE, "models": {}}
    for cls, (yaml, gain) in MODELS.items():
        torch.set_default_dtype(torch.float32)
        preds, proto, parameters = run(yaml, gain)
        p, q = preds.reshape(-1), proto.reshape(-1)
        data["models"][cls] = {
            "yaml": yaml, "gain": gain, "parameter_count": parameters,
            "prediction_shape": list(preds.shape), "prototype_shape": list(proto.shape),
            "prediction_sum": float(p.sum()), "prediction_abs_sum": float(p.abs().sum()),
            "prototype_sum": float(q.sum()), "prototype_abs_sum": float(q.abs().sum()),
            "predictions": [float(v) for v in p[::PRED_STRIDE]],
            "prototypes": [float(v) for v in q[::PROTO_STRIDE]],
        }
        print(cls, list(preds.shape), list(proto.shape), float(p.abs().sum()), float(q.abs().sum()))
        if cls in LOSS_MODELS:
            total, items, images, schedule = loss_reference(yaml, gain)
            data["models"][cls]["loss"] = total
            data["models"][cls]["loss_items"] = items
            if schedule is not None:
                data["models"][cls]["loss_schedule"] = schedule
                print("  schedule", schedule["one_to_many"], schedule["loss"])
            print("  loss", total, items)
            data["loss_batch"] = {
                "classes": [classes for classes, _, _ in images],
                "boxes": [[float(v) for box in corners for v in box] for _, corners, _ in images],
                "masks": [[int(v) for v in index.reshape(-1)] for _, _, index in images],
                "mask_size": MASK,
            }
    _fixture.write_or_verify(OUT, data, args.write, relative_tolerance=1e-12,
                             versions=("generator", "torch", "ultralytics"))


if __name__ == "__main__":
    main()
