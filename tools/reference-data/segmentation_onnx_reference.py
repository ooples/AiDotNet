"""ONNX-mode reference (SegmentationOnnxReferenceTests): two tiny random-weight exports and their onnxruntime outputs.

The medical U-Nets run an ONNX export through MedicalUNetIO.RunOnnx, which adds the batch axis that the export's
declared input rank asks for (rank 4 for images, rank 5 for volumes) and removes it again, and SegmentationModelBase
resizes an export's coarser logits back to the input's height and width (F.interpolate, bilinear, align_corners=False).
This script writes the exports those paths are tested with:

- segmentation_onnx_image.onnx: Conv2d(1, 3, 3, stride=2, padding=1), input [B, 1, H, W] -> logits [B, 3, H/2, W/2].
- segmentation_onnx_volume.onnx: Conv3d(1, 2, 1), input [B, 1, D, H, W] -> logits [B, 2, D, H, W].

Both have a dynamic batch and spatial axes and seeded random weights, and are a few hundred bytes each. The JSON fixture
holds the inputs, onnxruntime's raw outputs, and for the image export the outputs resized to the input size by
torch.nn.functional.interpolate (in float64, from onnxruntime's float32 output).

Run with torch, numpy, onnx and onnxruntime (installed with --no-deps) available:
python tools/reference-data/segmentation_onnx_reference.py [--write]

With no argument it exports to a temporary directory, runs those exports and compares the result with the committed fixture and exits with code 1 on a mismatch; --write rewrites the fixture instead. With --write the exports
are written beside the fixture too.
"""
import math
import os
import sys
import tempfile

import numpy as np
import onnxruntime
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _fixture  # noqa: E402

DATA = "tests/AiDotNet.Tests/ComputerVision/ReferenceData/"


def sample_input(shape):
    i = np.arange(math.prod(shape), dtype=np.float64)
    return (0.5 + 0.5 * np.sin(0.1 * i + 0.3)).reshape(shape).astype(np.float32)


def export(module, example, name, axes, directory):
    path = os.path.join(directory, name)
    torch.onnx.export(module, (example,), path, input_names=["input"], output_names=["logits"], opset_version=17,
                      dynamic_axes={"input": axes, "logits": axes}, dynamo=False)
    return path


def run(path, x):
    session = onnxruntime.InferenceSession(path, providers=["CPUExecutionProvider"])
    return session.run(None, {"input": x})[0]


def main():
    args = _fixture.parse_args(__doc__)
    if args.write:
        build(_fixture.fixture_path(DATA), True)
    else:
        with tempfile.TemporaryDirectory() as directory:
            build(directory, False)


def build(directory, write):
    torch.manual_seed(20261217)
    image = torch.nn.Conv2d(1, 3, 3, stride=2, padding=1).eval()
    volume = torch.nn.Conv3d(1, 2, 1).eval()
    image_path = export(image, torch.zeros(1, 1, 8, 8), "segmentation_onnx_image.onnx", {0: "batch", 2: "height", 3: "width"},
                        directory)
    volume_path = export(volume, torch.zeros(1, 1, 4, 6, 6), "segmentation_onnx_volume.onnx",
                         {0: "batch", 2: "depth", 3: "height", 4: "width"}, directory)

    cases = {}
    for name, path, shape in (("Image", image_path, [2, 1, 8, 10]), ("Volume", volume_path, [2, 1, 4, 6, 6])):
        x = sample_input(shape)
        y = run(path, x)
        case = {"input_shape": shape, "output_shape": list(y.shape), "output": [float(v) for v in y.reshape(-1)]}
        if name == "Image":
            resized = torch.nn.functional.interpolate(torch.from_numpy(y).double(), size=shape[2:], mode="bilinear",
                                                      align_corners=False)
            case["resized_shape"] = list(resized.shape)
            case["resized"] = [float(v) for v in resized.reshape(-1)]
        cases[name] = case
        print(name, list(y.shape), os.path.getsize(path), "bytes")
    data = {"onnxruntime": onnxruntime.__version__, "cases": cases}
    data["generator"] = "tools/reference-data/" + os.path.basename(__file__)
    data["torch"] = torch.__version__
    _fixture.write_or_verify(_fixture.fixture_path(DATA + "segmentation_onnx_reference.json"), data, write,
                             relative_tolerance=1e-6, versions=("generator", "torch", "onnxruntime"))


if __name__ == "__main__":
    main()
