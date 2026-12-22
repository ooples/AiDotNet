"""Reference values for the YOLO detectors (YoloDetectionReferenceTests).

Builds each ultralytics detection model from its YAML with nc=4, fills every state-dict tensor from the hash formula of
yolo_seg_reference.py (the C# test regenerates the same values by name) and records, in float64 on the CPU:

- the head's raw class logits and box distributions on a 64x96 input (YOLOv10: both heads);
- the detections of a non-square 50x90 image, through LetterBox, the network, NMS or YOLOv10's end-to-end selection, and
  scale_boxes, with one image size; for YOLOv8/v9/v11 also with augment=True;
- the training loss of a two-image batch (network in training mode) and three sums over the gradients of all learned
  parameters that do not depend on how a parameter is split or ordered: sum |g|, sum g^2 and sum g*w. YOLOv10 uses its
  authors' criterion (THU-MIG/yolov10 v10DetectLoss): v8DetectionLoss with topk 10 on the one-to-many head plus topk 1
  on the one-to-one head.

It also records LetterBox's geometry for several image sizes, and writes a small checkpoint that pickles a whole
nn.Module, as ultralytics saves its models.

Set up the environment as tools/reference-data/README.md ("Segmentation references") describes, then run:
python tools/reference-data/yolo_detect_reference.py [--write]

With no argument it compares the result with the committed fixture and exits with code 1 on a mismatch; --write rewrites the fixture instead.
"""
import os
import sys

import numpy as np
import torch
import ultralytics
from ultralytics.cfg import get_cfg
from ultralytics.data.augment import LetterBox
from ultralytics.nn.tasks import DetectionModel
from ultralytics.utils import ops
from ultralytics.utils.loss import v8DetectionLoss
from ultralytics.utils.nms import non_max_suppression

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _fixture  # noqa: E402  (beside this script)
import yolo_seg_reference as shared  # noqa: E402

DATA = os.path.join(shared.REPO, "tests", "AiDotNet.Tests", "ComputerVision", "ReferenceData")
OUT = os.path.join(DATA, "yolo_detect_reference.json")
MODULE = os.path.join(DATA, "pickled_module.pt")
# Name: (YAML, convolution gain).
MODELS = {"YOLOv8-Nano": ("yolov8n.yaml", 1.5), "YOLOv9-Nano": ("yolov9t.yaml", 1.3), "YOLOv9-XLarge": ("yolov9e.yaml", 1.2),
          "YOLOv10-Nano": ("yolov10n.yaml", 1.4), "YOLOv10-Small": ("yolov10s.yaml", 1.4),
          "YOLOv10-Balanced": ("yolov10b.yaml", 1.3), "YOLOv10-XLarge": ("yolov10x.yaml", 1.2),
          "YOLOv11-Nano": ("yolo11n.yaml", 1.5)}
TRAINED = ("YOLOv8-Nano", "YOLOv9-Nano", "YOLOv10-Nano", "YOLOv11-Nano")
NC, STRIDE = 4, 13
HEIGHT, WIDTH = 64, 96
IMAGE_HEIGHT, IMAGE_WIDTH, INPUT_SIZE = 50, 90, 96
CONF, IOU, MAX_DET = 0.25, 0.5, 40
# Two images: (class, pixel x1, y1, x2, y2) per object; edges avoid every anchor centre.
OBJECTS = [[(1, 6, 10, 38, 42), (3, 50, 22, 88, 54)], [(0, 14, 6, 46, 38)]]


def build(yaml, gain, loss=False):
    model = DetectionModel(yaml, nc=NC, verbose=False).double()
    with torch.no_grad():
        for name, tensor in model.state_dict().items():
            if name.endswith("num_batches_tracked") or name.endswith("dfl.conv.weight"):
                continue
            tensor.copy_(shared.value(name, list(tensor.shape), gain, loss))
    model.args = get_cfg()
    return model.eval()


def wave(height, width, phase=0.3):
    i = torch.arange(3 * height * width, dtype=torch.float64)
    return (0.5 + 0.5 * torch.sin(0.1 * i + phase)).reshape(1, 3, height, width)


def branches(model, x):
    """Raw (boxes, scores) of the one-to-one head, when there is one, and of the ordinary head."""
    head, captured = model.model[-1], {}
    hook = head.register_forward_pre_hook(lambda m, a: captured.setdefault("x", list(a[0])))
    model.predict(x)
    hook.remove()
    features = captured["x"]
    result = [head.forward_head(features, **head.one2many)]
    if hasattr(head, "one2one_cv2"):
        result.insert(0, head.forward_head([f.detach() for f in features], **head.one2one))
    return result


def raw_outputs(model):
    with torch.no_grad():
        return torch.cat([torch.cat([p["scores"], p["boxes"]], 1) for p in branches(model, wave(HEIGHT, WIDTH))], 1)


def detections(model, augment=False):
    image = (wave(IMAGE_HEIGHT, IMAGE_WIDTH) * 255.0)[0].permute(1, 2, 0).contiguous().numpy()
    boxed = LetterBox((INPUT_SIZE, INPUT_SIZE), auto=True, stride=32)(image=image)
    x = torch.from_numpy(np.ascontiguousarray(boxed)).double().permute(2, 0, 1)[None] / 255
    end2end = hasattr(model.model[-1], "one2one_cv2")
    model.end2end = end2end
    model.model[-1].max_det = MAX_DET
    with torch.no_grad():
        predictions = model.predict(x, augment=augment)
        kept = non_max_suppression(predictions, CONF, IOU, max_det=MAX_DET, end2end=end2end)[0].clone()
    kept[:, :4] = ops.scale_boxes(x.shape[2:], kept[:, :4], image.shape)
    scores = kept[:, 4]
    assert len(kept) > 1, "the fixture needs several detections"
    if len(scores) > 1:
        assert float((scores[:-1] - scores[1:]).min()) > 1e-7, "tied scores"
    return kept.reshape(-1, 6)


def loss_and_gradients(yaml, gain):
    model = build(yaml, gain, loss=True).train()
    images = torch.cat([wave(HEIGHT, WIDTH), wave(HEIGHT, WIDTH, 1.1)])
    rows = [(b, c, (x1 + x2) / 2 / WIDTH, (y1 + y2) / 2 / HEIGHT, (x2 - x1) / WIDTH, (y2 - y1) / HEIGHT)
            for b, objects in enumerate(OBJECTS) for c, x1, y1, x2, y2 in objects]
    table = torch.tensor(rows, dtype=torch.float64)
    batch = {"batch_idx": table[:, 0], "cls": table[:, 1:2], "bboxes": table[:, 2:]}
    heads = branches(model, images)
    top = [1, 10] if len(heads) == 2 else [10]
    # The loss casts a few tensors with .float() (float32); keep the whole computation in float64 instead.
    torch.set_default_dtype(torch.float64)
    original_float = torch.Tensor.float
    torch.Tensor.float = lambda self, *args, **kwargs: self.double()
    try:
        total = sum(v8DetectionLoss(model, tal_topk=k)(p, batch)[0].sum() for k, p in zip(top, heads))
    finally:
        torch.Tensor.float = original_float
        torch.set_default_dtype(torch.float32)
    total.backward()
    pairs = [(p.grad, p.detach()) for n, p in model.named_parameters() if ".dfl." not in n and p.grad is not None]
    return {"loss": float(total.detach()), "gradient_abs_sum": float(sum(g.abs().sum() for g, _ in pairs)),
            "gradient_square_sum": float(sum((g * g).sum() for g, _ in pairs)),
            "gradient_weight_sum": float(sum((g * p).sum() for g, p in pairs))}


def letterbox_geometry():
    rows = []
    for height, width, size, auto in ((50, 90, 96, True), (90, 50, 96, True), (480, 640, 640, True), (1080, 810, 640, True),
                                      (333, 500, 640, True), (64, 64, 64, True), (50, 90, 96, False), (1, 200, 64, False)):
        image = np.full((height, width, 3), 200.0)
        out = LetterBox((size, size), auto=auto, stride=32)(image=image)
        inside = np.argwhere(out[:, :, 0] != 114.0)
        (top, left), (bottom, right) = inside.min(0), inside.max(0) + 1
        rows.append([height, width, size, int(auto), out.shape[0], out.shape[1], int(top), int(left), int(bottom), int(right)])
    return rows


def pickled_module():
    """{'model': None, 'ema': module}, the layout of ultralytics' checkpoints, in half precision as they are saved."""
    module = torch.nn.Sequential()
    module.model = torch.nn.Sequential(torch.nn.Conv2d(2, 3, 1, bias=False), torch.nn.BatchNorm2d(3))
    with torch.no_grad():
        for name, tensor in module.state_dict().items():
            if tensor.is_floating_point():
                tensor.copy_(torch.arange(tensor.numel()).reshape(tensor.shape) * 0.25 + len(name))
    module.half()
    return {"epoch": -1, "model": None, "ema": module, "train_args": {"lr0": 0.01}}


def main():
    args = _fixture.parse_args(__doc__)
    torch.manual_seed(0)
    data = {"generator": "tools/reference-data/yolo_detect_reference.py", "ultralytics": ultralytics.__version__,
            "torch": torch.__version__, "num_classes": NC, "input": [HEIGHT, WIDTH], "stride": STRIDE,
            "image": [IMAGE_HEIGHT, IMAGE_WIDTH], "input_size": INPUT_SIZE, "confidence": CONF, "iou": IOU, "max_detections": MAX_DET,
            "objects": [[list(o) for o in objects] for objects in OBJECTS], "letterbox": letterbox_geometry(), "models": {}}
    for name, (yaml, gain) in MODELS.items():
        model = build(yaml, gain)
        raw = raw_outputs(model)
        entry = {"yaml": yaml, "gain": gain, "parameter_count": shared.parameter_count(model),
                 "raw_shape": list(raw.shape), "raw_abs_sum": float(raw.abs().sum()),
                 "raw": [float(v) for v in raw.reshape(-1)[::STRIDE]],
                 "detections": [[float(v) for v in row] for row in detections(model)]}
        if name in TRAINED:
            if "v10" not in yaml:
                entry["multi_scale"] = [[float(v) for v in row] for row in detections(build(yaml, gain), augment=True)]
            entry.update(loss_and_gradients(yaml, gain))
        data["models"][name] = entry
        print(name, entry["parameter_count"], entry["raw_abs_sum"], len(entry["detections"]), len(entry.get("multi_scale", [])),
              entry.get("loss"), entry.get("gradient_square_sum"), flush=True)
    _fixture.write_or_verify(OUT, data, args.write, relative_tolerance=1e-9, versions=("generator", "torch", "ultralytics"))
    if args.write:
        torch.save(pickled_module(), MODULE)


if __name__ == "__main__":
    main()
