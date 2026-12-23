"""Detections of the published YOLO checkpoints (YoloCheckpointReferenceTests).

Runs yolov8n, yolov9t, yolov10n and yolo11n as ultralytics released them on a photograph, in float64 on the CPU, through
LetterBox, the network, NMS or YOLOv10's end-to-end selection, and scale_boxes, with ultralytics' prediction defaults. The
photograph is scikit-image's astronaut.png (NASA, public domain), cropped and reduced; the fixture holds its RGB pixels.

Needs the four checkpoints, which are read with weights_only=True and a list of allowed classes, in one directory:
  https://github.com/ultralytics/assets/releases/download/v8.3.0/{yolov8n,yolov9t,yolov10n,yolo11n}.pt
and, to rebuild the photograph, https://raw.githubusercontent.com/scikit-image/scikit-image/v0.24.0/skimage/data/astronaut.png

Set up the environment as tools/reference-data/README.md ("Segmentation references") describes, then run:
YOLO_CHECKPOINTS=<directory> [ASTRONAUT=<astronaut.png>] python tools/reference-data/yolo_checkpoint_reference.py [--write]
"""
import base64
import hashlib
import importlib
import os
import sys

import cv2
import numpy as np
import torch
import ultralytics
import ultralytics.nn.tasks  # noqa: F401  (registers its classes with torch.load)
from ultralytics.data.augment import LetterBox
from ultralytics.utils import ops
from ultralytics.utils.nms import non_max_suppression

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _fixture  # noqa: E402  (beside this script)

OUT = os.path.join(_fixture.REPO, "tests", "AiDotNet.Tests", "ComputerVision", "ReferenceData", "yolo_checkpoint_reference.json")
CHECKPOINTS = {"YOLOv8": "yolov8n.pt", "YOLOv9": "yolov9t.pt", "YOLOv10": "yolov10n.pt", "YOLOv11": "yolo11n.pt"}
ALLOWED = (
    "torch.nn.modules.activation.SiLU",
    "torch.nn.modules.batchnorm.BatchNorm2d",
    "torch.nn.modules.container.ModuleList",
    "torch.nn.modules.container.Sequential",
    "torch.nn.modules.conv.Conv2d",
    "torch.nn.modules.linear.Identity",
    "torch.nn.modules.pooling.MaxPool2d",
    "torch.nn.modules.upsampling.Upsample",
    "ultralytics.nn.modules.block.AConv",
    "ultralytics.nn.modules.block.Attention",
    "ultralytics.nn.modules.block.Bottleneck",
    "ultralytics.nn.modules.block.C2PSA",
    "ultralytics.nn.modules.block.C2f",
    "ultralytics.nn.modules.block.C2fCIB",
    "ultralytics.nn.modules.block.C3k",
    "ultralytics.nn.modules.block.C3k2",
    "ultralytics.nn.modules.block.CIB",
    "ultralytics.nn.modules.block.DFL",
    "ultralytics.nn.modules.block.ELAN1",
    "ultralytics.nn.modules.block.PSA",
    "ultralytics.nn.modules.block.PSABlock",
    "ultralytics.nn.modules.block.RepBottleneck",
    "ultralytics.nn.modules.block.RepCSP",
    "ultralytics.nn.modules.block.RepNCSPELAN4",
    "ultralytics.nn.modules.block.RepVGGDW",
    "ultralytics.nn.modules.block.SCDown",
    "ultralytics.nn.modules.block.SPPELAN",
    "ultralytics.nn.modules.block.SPPF",
    "ultralytics.nn.modules.conv.Concat",
    "ultralytics.nn.modules.conv.Conv",
    "ultralytics.nn.modules.conv.DWConv",
    "ultralytics.nn.modules.conv.RepConv",
    "ultralytics.nn.modules.head.Detect",
    "ultralytics.nn.modules.head.v10Detect",
    "ultralytics.nn.tasks.DetectionModel",
)
CONF, LOW_CONF, IOU, MAX_DET, SIZE = 0.25, 0.02, 0.5, 1000, 640


def photograph():
    path = os.environ.get("ASTRONAUT")
    if not path:
        stored = _fixture.load(os.path.relpath(OUT, _fixture.REPO).replace(os.sep, "/"))["image"]
        return np.frombuffer(base64.b64decode(stored["rgb"]), np.uint8).reshape(stored["height"], stored["width"], 3)
    image = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(cv2.resize(image[:480, 40:400], (150, 200), interpolation=cv2.INTER_AREA))


def load(path):
    for name in ALLOWED:
        module, _, attribute = name.rpartition(".")
        torch.serialization.add_safe_globals([getattr(importlib.import_module(module), attribute)])
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    return (checkpoint.get("ema") or checkpoint["model"]).double().eval()


def detect(model, image, confidence):
    boxed = LetterBox((SIZE, SIZE), auto=True, stride=32)(image=image)
    x = torch.from_numpy(np.ascontiguousarray(boxed)).double().permute(2, 0, 1)[None] / 255
    end2end = hasattr(model.model[-1], "one2one_cv2")
    model.end2end = end2end
    model.model[-1].max_det = MAX_DET
    with torch.no_grad():
        kept = non_max_suppression(model.predict(x), confidence, IOU, max_det=MAX_DET, end2end=end2end)[0].clone()
    kept[:, :4] = ops.scale_boxes(x.shape[2:], kept[:, :4], image.shape)
    assert len(kept), "the photograph needs a detection"
    return [[float(v) for v in row] for row in kept]


def main():
    args = _fixture.parse_args(__doc__)
    directory = os.environ["YOLO_CHECKPOINTS"]
    image = photograph()
    data = {"generator": "tools/reference-data/yolo_checkpoint_reference.py", "ultralytics": ultralytics.__version__,
            "torch": torch.__version__,
            "image": {"height": image.shape[0], "width": image.shape[1], "rgb": base64.b64encode(image.tobytes()).decode()},
            "low_confidence": LOW_CONF, "models": {}}
    for name, file in CHECKPOINTS.items():
        path = os.path.join(directory, file)
        with open(path, "rb") as handle:
            digest = hashlib.sha256(handle.read()).hexdigest()
        data["models"][name] = {"file": file, "sha256": digest, "detections": detect(load(path), image, CONF),
                                "low_confidence_detections": detect(load(path), image, LOW_CONF)}
        print(name, digest, *(len(data["models"][name][k]) for k in ("detections", "low_confidence_detections")), flush=True)
    _fixture.write_or_verify(OUT, data, args.write, relative_tolerance=1e-7, versions=("generator", "torch", "ultralytics"))


if __name__ == "__main__":
    main()
