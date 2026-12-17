"""Reference outputs for the YOLO instance segmenters (YoloSegmentationReferenceTests).

Builds each ultralytics segmentation model from its YAML (yolov8n-seg, yolov9c-seg, yolo11n-seg, yolo12n-seg,
yolo26n-seg) with nc=4, fills every state-dict tensor from the formula below (the C# test regenerates the same
values by name), runs it in float64 eval mode on a 64x64 image and records what the Segment head returns before
post-processing: the decoded predictions [1, 4 + nc + 32, A] (Segment._inference; YOLO26 uses its one-to-one
branches) and the prototypes [1, 32, 16, 16].

Run with the ultralytics in F:/refvenv: python tools/reference-data/yolo_seg_reference.py
"""
import json
import math
import os

import torch
import ultralytics
from ultralytics.nn.tasks import SegmentationModel

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(REPO, "tests", "AiDotNet.Tests", "ComputerVision", "ReferenceData", "yolo_seg_reference.json")
# Per model: the YAML and the convolution-weight gain that keeps the untrained network's signal alive without
# overflowing (deeper residual and attention stacks need a smaller gain).
MODELS = {"YOLOv8Seg": ("yolov8n-seg.yaml", 1.5), "YOLOv9Seg": ("yolov9c-seg.yaml", 1.3),
          "YOLO11Seg": ("yolo11n-seg.yaml", 1.5), "YOLOv12Seg": ("yolo12n-seg.yaml", 1.1),
          "YOLO26Seg": ("yolo26n-seg.yaml", 1.4)}
NC, SIZE, PRED_STRIDE, PROTO_STRIDE = 4, 64, 7, 11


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


def value(name, shape, gain):
    """The test's weight formula: a hash of the name and flat index, scaled by the tensor's role."""
    u = uniform(name, math.prod(shape))
    if name.endswith("running_var"):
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


def run(yaml, gain):
    model = SegmentationModel(yaml, nc=NC, verbose=False).double().eval()
    if model.yaml.get("end2end"):
        # YOLO26 infers with its one-to-one (NMS-free) branches, as its predictor selects; construction leaves them off.
        model.end2end = True
    state = model.state_dict()
    with torch.no_grad():
        for name, tensor in state.items():
            if name.endswith("num_batches_tracked") or name.endswith("dfl.conv.weight"):
                continue
            tensor.copy_(value(name, list(tensor.shape), gain))
    head = model.model[-1]
    captured = {}
    head.register_forward_pre_hook(lambda m, args: captured.setdefault("x", [t.clone() for t in args[0]]))
    with torch.no_grad():
        model(image())
        x = captured["x"]
        branches = head.one2one if getattr(head, "end2end", False) else head.one2many
        preds = head._inference(head.forward_head(x, **branches))
        proto = head.proto(x) if type(head).__name__ == "Segment26" else head.proto(x[0])
    return preds, proto, inference_parameters(model)


def inference_parameters(model):
    """Trainable parameters of the inference network. DFL's integral is a fixed buffer-like conv; YOLO26's
    one-to-many branches and Proto26's semantic head are training-only auxiliaries."""
    head_prefix = f"model.{len(model.model) - 1}."
    end2end = getattr(model.model[-1], "end2end", False)
    total = 0
    for name, p in model.named_parameters():
        if ".dfl." in name:
            continue
        if end2end and name.startswith(head_prefix):
            branch = name[len(head_prefix):].split(".")[0]
            if branch in ("cv2", "cv3", "cv4") or name.startswith(head_prefix + "proto.semseg."):
                continue
        total += p.numel()
    return total


def main():
    torch.set_grad_enabled(False)
    data = {"generator": "tools/reference-data/yolo_seg_reference.py", "ultralytics": ultralytics.__version__,
            "torch": torch.__version__, "num_classes": NC, "size": SIZE,
            "prediction_stride": PRED_STRIDE, "prototype_stride": PROTO_STRIDE, "models": {}}
    for cls, (yaml, gain) in MODELS.items():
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
    with open(OUT, "w", encoding="utf-8", newline="\n") as handle:
        json.dump(data, handle)


if __name__ == "__main__":
    main()
