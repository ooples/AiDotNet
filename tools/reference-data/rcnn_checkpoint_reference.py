"""Detections of torchvision's published two-stage checkpoints (RcnnCheckpointReferenceTests).

Runs fasterrcnn_resnet50_fpn and maskrcnn_resnet50_fpn (COCO_V1) with torchvision's defaults, in float64 on the CPU, on the photograph stored in
detection_shared_reference.json, which must exist.

Needs both checkpoints in one directory. They predate PyTorch 1.6's zip format, which torch.load(weights_only=True) requires, so
they are read here with the same restricted unpickler:
  https://download.pytorch.org/models/fasterrcnn_resnet50_fpn_coco-258fb6c6.pth
  https://download.pytorch.org/models/maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth

Set up the environment as tools/reference-data/README.md ("Segmentation references") describes, then run:
RCNN_CHECKPOINTS=<directory> python tools/reference-data/rcnn_checkpoint_reference.py [--write]
"""
import base64
import hashlib
import os
import sys

import numpy as np
import torch
import torchvision
from torch import _weights_only_unpickler
from torchvision.models.detection import FasterRCNN, MaskRCNN
from torchvision.models.detection._utils import overwrite_eps
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
from torchvision.ops.misc import FrozenBatchNorm2d

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _fixture  # noqa: E402  (beside this script)

DATA = "tests/AiDotNet.Tests/ComputerVision/ReferenceData/"
OUT = _fixture.fixture_path(DATA + "rcnn_checkpoint_reference.json")
CHECKPOINTS = {"FasterRCNN": (FasterRCNN, "fasterrcnn_resnet50_fpn_coco-258fb6c6.pth"),
               "MaskRCNN": (MaskRCNN, "maskrcnn_resnet50_fpn_coco-bf2d0c1e.pth")}


def photograph():
    stored = _fixture.load(DATA + "detection_shared_reference.json")["image"]
    pixels = np.frombuffer(base64.b64decode(stored["rgb"]), np.uint8).reshape(stored["height"], stored["width"], 3)
    return torch.from_numpy(pixels.copy()).permute(2, 0, 1).double() / 255


def legacy_state(path):
    """The state dict of a checkpoint in PyTorch's old format: four pickles, the storage keys, then each storage's length
    and values. Only the unpickler's allow-listed types can be created."""
    storages = {}

    def persistent_load(saved):
        tag, _, key, _, count, view = saved
        assert tag == "storage" and view is None, saved
        if key not in storages:
            storages[key] = torch.empty(count, dtype=saved[1].dtype)
        return torch.storage.TypedStorage(wrap_storage=storages[key].untyped_storage(), dtype=saved[1].dtype, _internal=True)

    with open(path, "rb") as handle:
        _, protocol, system = (_weights_only_unpickler.load(handle) for _ in range(3))
        assert protocol == 1001 and system["little_endian"], (protocol, system)
        unpickler = _weights_only_unpickler.Unpickler(handle)
        unpickler.persistent_load = persistent_load
        state = unpickler.load()
        for key in _weights_only_unpickler.load(handle):
            values = storages[key].numpy()
            assert int(np.frombuffer(handle.read(8), "<i8")[0]) == values.size
            values[...] = np.frombuffer(handle.read(values.nbytes), values.dtype)
    return state


def load(kind, path):
    model = kind(resnet_fpn_backbone(backbone_name="resnet50", weights=None, norm_layer=FrozenBatchNorm2d), num_classes=91)
    model.load_state_dict(legacy_state(path))
    overwrite_eps(model, 0.0)  # as fasterrcnn_resnet50_fpn and maskrcnn_resnet50_fpn do for COCO_V1
    return model.double().eval()


def main():
    args = _fixture.parse_args(__doc__)
    data = {"generator": "tools/reference-data/rcnn_checkpoint_reference.py", "torchvision": torchvision.__version__,
            "torch": torch.__version__, "models": {}}
    for name, (kind, file) in CHECKPOINTS.items():
        path = os.path.join(os.environ["RCNN_CHECKPOINTS"], file)
        with open(path, "rb") as handle:
            digest = hashlib.sha256(handle.read()).hexdigest()
        with torch.no_grad():
            found = load(kind, path)([photograph()])[0]
        rows = [[*map(float, box), float(score), int(label) - 1]
                for box, score, label in zip(found["boxes"], found["scores"], found["labels"])]
        assert rows, "the photograph needs a detection"
        data["models"][name] = {"file": file, "sha256": digest, "detections": rows}
        if "masks" in found:
            data["models"][name]["mask_pixels"] = [int((mask > 0.5).sum()) for mask in found["masks"]]
        print(name, digest, len(rows), rows[:3], flush=True)
    _fixture.write_or_verify(OUT, data, args.write, relative_tolerance=1e-7, versions=("generator", "torch", "torchvision"))


if __name__ == "__main__":
    main()
