"""Reference outputs for FastSAM (FastSAMReferenceTests).

FastSAM is ultralytics' YOLOv8-seg with one class: FastSAM-s is yolov8s-seg.yaml and FastSAM-x (the paper's model)
yolov8x-seg.yaml, both with nc=1. Each network is built from its YAML, every state-dict tensor is filled from the
formula of yolo_seg_reference.py (the C# test regenerates the same values by name), and the float64 eval-mode forward
pass is recorded: the decoded predictions [1, 37, A] and the prototypes [1, 32, H/4, W/4] (FastSAM-x on 64x64, FastSAM-s
on 128x128), and the parameter count.

On FastSAM-s's output the generator then runs ultralytics' own FastSAMPredictor in float64: postprocess (NMS, masks
from the prototypes at the image size as retina_masks gives them, empty masks dropped), finalize_results (boxes near the
border moved onto it, boxes like the whole image made the whole image) and prompt (box prompts and point prompts).

Set up the environment as tools/reference-data/README.md ("Segmentation references") describes (torchvision 0.29.2+cpu
too, which ultralytics imports), then run:
python tools/reference-data/fastsam_reference.py [--write]

With no argument it compares the result with the committed fixture and exits with code 1 on a mismatch; --write rewrites the fixture instead.
"""
import os
import sys
from types import SimpleNamespace

import numpy as np
import torch
import ultralytics
from ultralytics.models.fastsam.predict import FastSAMPredictor
from ultralytics.nn.tasks import SegmentationModel

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _fixture  # noqa: E402  (beside this script)
from yolo_seg_reference import parameter_count, value  # noqa: E402  (the shared weight formula)

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(REPO, "tests", "AiDotNet.Tests", "ComputerVision", "ReferenceData", "fastsam_reference.json")
# Per checkpoint: the YAML, the convolution-weight gain and the image side.
MODELS = {"FastSAM-x": ("yolov8x-seg.yaml", 1.2, 64), "FastSAM-s": ("yolov8s-seg.yaml", 1.5, 256)}
PREDICTOR_MODEL = "FastSAM-s"
CONF, IOU, MAX_DET = 0.53, 0.7, 300
PRED_STRIDE, PROTO_STRIDE = 29, 97
BOX_PROMPTS = [[[20, 24, 140, 180]], [[0, 0, 256, 256]], [[81.4, 60.4, 201.8, 237.0], [-10, 120, 60, 280]],
               [[180, 180, 184, 184]]]
POINT_PROMPTS = [([[128, 128]], [1]), ([[40, 60], [200, 180]], [1, 1]), ([[128, 128], [40, 200]], [1, 0]),
                 ([[60, 80]], [0]), ([[-3, 400.6]], [1])]


def image(size):
    i = torch.arange(3 * size * size, dtype=torch.float64)
    return (0.5 + 0.5 * torch.sin(0.1 * i + 0.3)).reshape(1, 3, size, size)


def build(yaml, gain):
    model = SegmentationModel(yaml, nc=1, verbose=False).double().eval()
    with torch.no_grad():
        for name, tensor in model.state_dict().items():
            if name.endswith("num_batches_tracked") or name.endswith("dfl.conv.weight"):
                continue
            tensor.copy_(value(name, list(tensor.shape), gain))
    return model


def packed(mask):
    """A binary mask as base64 of its row-major bits, most significant bit first (numpy.packbits)."""
    import base64
    return base64.b64encode(np.packbits(mask.reshape(-1).astype(np.uint8)).tobytes()).decode("ascii")


def describe(result, everything):
    """A Results object as the indices of its masks among everything mode's (matched by box and confidence)."""
    keys = [(tuple(b), c) for b, c in zip(everything.boxes.xyxy.tolist(), everything.boxes.conf.tolist())]
    return [keys.index((tuple(b), c)) for b, c in zip(result.boxes.xyxy.tolist(), result.boxes.conf.tolist())]


class _Float64Torch:
    """torch for fastsam/predict.py, whose whole-image box is float32: index_put into float64 boxes needs float64 (its
    integer corners are exact in either)."""

    def __getattr__(self, name):
        return getattr(torch, name)

    @staticmethod
    def tensor(data, *args, dtype=None, **kwargs):
        return torch.tensor(data, *args, dtype=torch.float64 if dtype == torch.float32 else dtype, **kwargs)


def predictor_reference(model, size):
    import ultralytics.models.fastsam.predict as fastsam_predict
    fastsam_predict.torch = _Float64Torch()
    predictor = FastSAMPredictor(overrides={"conf": CONF, "iou": IOU, "max_det": MAX_DET, "retina_masks": True,
                                            "imgsz": size, "verbose": False, "save": False})
    predictor.model = SimpleNamespace(names={0: "object"}, end2end=False)
    predictor.batch = (["image.png"],)
    img = image(size)
    orig = np.zeros((size, size, 3), dtype=np.uint8)
    # Box-local masks (process_mask_local, used once masks x pixels pass 2^22) build their interpolation weights in
    # the default dtype; float64 keeps them at the logits' precision.
    torch.set_default_dtype(torch.float64)
    with torch.no_grad():
        preds = model(img)
        raw = predictor.postprocess(preds, img, [orig])
        before = raw[0].boxes.xyxy.clone()
        before_confidence = raw[0].boxes.conf.clone()
        before_masks = raw[0].masks.data.clone()
        everything = predictor.finalize_results(raw)[0]
        # Only the coordinates should change. Refuse to pair a box with another detection's mask.
        if not torch.equal(before_confidence, everything.boxes.conf) or not torch.equal(before_masks, everything.masks.data):
            raise AssertionError("finalize_results changed the order or contents of the detections")
        snapped = int((everything.boxes.xyxy != before).any(1).sum())
        full = int((everything.boxes.xyxy == torch.tensor([0, 0, size, size], dtype=before.dtype)).all(1).sum())
        masks = everything.masks.data.cpu().numpy() > 0.5
        cases = {"boxes": [], "points": []}
        for bboxes in BOX_PROMPTS:
            selected = describe(predictor.prompt([everything], bboxes=bboxes)[0], everything)
            cases["boxes"].append({"boxes": bboxes, "selected": selected})
        for points, labels in POINT_PROMPTS:
            selected = describe(predictor.prompt([everything], points=points, labels=labels)[0], everything)
            cases["points"].append({"points": points, "labels": labels, "selected": selected})
    torch.set_default_dtype(torch.float32)
    print(f"  everything: {len(everything)} masks, {snapped} boxes moved to the border, {full} whole-image boxes")
    print("  box prompts", [c["selected"] for c in cases["boxes"]], "point prompts", [c["selected"] for c in cases["points"]])
    assert snapped > 0 and full > 0 and 0 < len(everything) < MAX_DET, "the fixture must exercise every rule"
    return {
        "confidence_threshold": CONF, "iou_threshold": IOU, "max_detections": MAX_DET,
        "unsnapped_boxes": before.flatten().tolist(),
        "boxes": [float(v) for box in everything.boxes.xyxy.tolist() for v in box],
        "confidences": [float(v) for v in everything.boxes.conf.tolist()],
        "masks": [packed(m) for m in masks],
        "box_prompts": cases["boxes"], "point_prompts": cases["points"],
    }


def main():
    args = _fixture.parse_args(__doc__)
    torch.set_grad_enabled(False)
    data = {"generator": "tools/reference-data/fastsam_reference.py", "ultralytics": ultralytics.__version__,
            "torch": torch.__version__, "prediction_stride": PRED_STRIDE, "prototype_stride": PROTO_STRIDE, "models": {}}
    # The predictor casts the mask coefficients and prototypes with .float() (float32); keep float64 instead.
    original_float = torch.Tensor.float
    torch.Tensor.float = lambda self, *args, **kwargs: self.double()
    try:
        for name, (yaml, gain, size) in MODELS.items():
            model = build(yaml, gain)
            with torch.no_grad():
                (preds, proto), _ = model(image(size))  # Segment's eval output: (predictions, prototypes), extras
            p, q = preds.reshape(-1), proto.reshape(-1)
            entry = {
                "yaml": yaml, "gain": gain, "size": size, "parameter_count": parameter_count(model),
                "prediction_shape": list(preds.shape), "prototype_shape": list(proto.shape),
                "prediction_sum": float(p.sum()), "prediction_abs_sum": float(p.abs().sum()),
                "prototype_sum": float(q.sum()), "prototype_abs_sum": float(q.abs().sum()),
                "predictions": [float(v) for v in p[::PRED_STRIDE]],
                "prototypes": [float(v) for v in q[::PROTO_STRIDE]],
            }
            print(name, list(preds.shape), list(proto.shape), entry["parameter_count"])
            if name == PREDICTOR_MODEL:
                entry["predictor"] = predictor_reference(model, size)
            data["models"][name] = entry
    finally:
        torch.Tensor.float = original_float
    _fixture.write_or_verify(OUT, data, args.write, relative_tolerance=1e-12,
                             versions=("generator", "torch", "ultralytics"))


if __name__ == "__main__":
    main()
