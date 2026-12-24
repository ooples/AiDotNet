"""Data the detector tests share (DetectionSharedReferenceTests and the tests of published checkpoints).

- "image": the photograph the published checkpoints are run on: scikit-image's astronaut.png (NASA, public domain), cropped
  and reduced, as RGB pixels;
- "resized": cv2.resize's 8-bit pixels for a few sizes;
- pickled_module.pt: a small checkpoint that pickles a whole nn.Module instead of its state dict.

To rebuild the photograph, download
https://raw.githubusercontent.com/scikit-image/scikit-image/v0.24.0/skimage/data/astronaut.png
Set up the environment as tools/reference-data/README.md ("Segmentation references") describes, then run:
[ASTRONAUT=<astronaut.png>] python tools/reference-data/detection_shared_reference.py [--write]

With no argument it compares the result with the committed fixture and exits with code 1 on a mismatch; --write rewrites the fixture instead.
"""
import base64
import os
import sys
import tempfile

import cv2
import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _fixture  # noqa: E402  (beside this script)

FIXTURE = "tests/AiDotNet.Tests/ComputerVision/ReferenceData/detection_shared_reference.json"
MODULE = _fixture.fixture_path("tests/AiDotNet.Tests/ComputerVision/ReferenceData/pickled_module.pt")


def photograph():
    """The photograph as an 8-bit HWC image."""
    path = os.environ.get("ASTRONAUT")
    if not path:
        stored = _fixture.load(FIXTURE)["image"]
        return np.frombuffer(base64.b64decode(stored["rgb"]), np.uint8).reshape(stored["height"], stored["width"], 3)
    image = cv2.cvtColor(cv2.imread(path), cv2.COLOR_BGR2RGB)
    return np.ascontiguousarray(cv2.resize(image[:480, 40:400], (150, 200), interpolation=cv2.INTER_AREA))


def pixels(height, width):
    """A wave as an 8-bit HWC image; the C# test builds the same one."""
    i = np.arange(3 * height * width, dtype=np.float64)
    wave = np.round((0.5 + 0.5 * np.sin(0.1 * i + 0.3)) * 255.0).reshape(3, height, width)
    return np.ascontiguousarray(wave.transpose(1, 2, 0).astype(np.uint8))


def resized_pixels():
    rows = []
    for height, width, to_height, to_width in ((20, 30, 40, 60), (20, 30, 10, 15), (31, 17, 13, 40), (9, 50, 27, 21), (1, 5, 3, 9)):
        out = cv2.resize(pixels(height, width), (to_width, to_height), interpolation=cv2.INTER_LINEAR)
        rows.append({"from": [height, width], "to": [to_height, to_width], "pixels": out.transpose(2, 0, 1).reshape(-1).tolist()})
    return rows


def pickled_module():
    """{'model': None, 'ema': module}, in half precision."""
    module = torch.nn.Sequential()
    module.model = torch.nn.Sequential(torch.nn.Conv2d(2, 3, 1, bias=False), torch.nn.BatchNorm2d(3))
    with torch.no_grad():
        for name, tensor in module.state_dict().items():
            if tensor.is_floating_point():
                tensor.copy_(torch.arange(tensor.numel()).reshape(tensor.shape) * 0.25 + len(name))
    module.half()
    return {"epoch": -1, "model": None, "ema": module, "train_args": {"lr0": 0.01}}


def write_module(path):
    """Replace the checkpoint only after torch.save and the file close both succeed."""
    temporary = tempfile.NamedTemporaryFile(dir=os.path.dirname(path), suffix=".pt", delete=False)
    try:
        with temporary:
            torch.save(pickled_module(), temporary)
        os.replace(temporary.name, path)
    finally:
        try:
            os.unlink(temporary.name)
        except FileNotFoundError:
            pass


def main():
    args = _fixture.parse_args(__doc__)
    image = photograph()
    data = {"generator": "tools/reference-data/detection_shared_reference.py", "torch": torch.__version__,
            "image": {"height": image.shape[0], "width": image.shape[1], "rgb": base64.b64encode(image.tobytes()).decode()},
            "resized": resized_pixels()}
    _fixture.write_or_verify(_fixture.fixture_path(FIXTURE), data, args.write)
    if args.write:
        write_module(MODULE)


if __name__ == "__main__":
    main()
