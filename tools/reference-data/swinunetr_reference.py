"""Swin UNETR reference (SwinUNETRReferenceTests): MONAI's SwinUNETR, the implementation Hatamizadeh et al. 2022 and
Tang et al. 2022 published (Project-MONAI/research-contributions trains monai.networks.nets.SwinUNETR).

The script builds monai.networks.nets.SwinUNETR from MONAI 1.5.1 with its defaults (patch 2, window 7, depths
2-2-2-2, heads 3-6-12-24, v0.9 patch merging, normalized hidden states, instance-norm residual UNETR blocks) at
feature size 12, for a 3D volume and for a 2D image batch. Every floating-point state-dict tensor is filled from the
formula below, which the C# test regenerates by name, and the model runs in float64 eval mode on fixed inputs. The
inputs leave the first stages larger than a window (padded to a multiple of seven, with the shifted-window mask) and
the last ones smaller (the window shrinks to the map and the relative position index is cut to it).

The training loss is checked too: monai.losses.DiceCELoss(to_onehot_y=True, softmax=True, squared_pred=True,
smooth_nr=0.0, smooth_dr=1e-6), the loss research-contributions/SwinUNETR/BTCV/main.py trains with.

Run with torch, numpy and monai==1.5.1 (installed with --no-deps) available:
python tools/reference-data/swinunetr_reference.py
"""
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _fixture  # noqa: E402  (beside this script)

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(REPO, "tests", "AiDotNet.Tests", "ComputerVision", "ReferenceData", "swinunetr_reference.json")
SAMPLE_STRIDE = 61


def name_hash(name):
    return sum((i + 1) * ord(ch) for i, ch in enumerate(name)) % 9973


def uniform(name, count):
    """A 32-bit integer hash of (name, flat index) mapped to [-1, 1): exact in any language."""
    mask = np.uint64(0xFFFFFFFF)
    x = (np.arange(count, dtype=np.uint64) * np.uint64(0x9E3779B1) + np.uint64(name_hash(name)) * np.uint64(0x85EBCA77)) & mask
    x ^= x >> np.uint64(16)
    x = (x * np.uint64(0x85EBCA6B)) & mask
    x ^= x >> np.uint64(13)
    x = (x * np.uint64(0xC2B2AE35)) & mask
    x ^= x >> np.uint64(16)
    return torch.from_numpy(x.astype(np.float64) / 2147483648.0 - 1.0)


def value(name, shape):
    """Norm scales near 1, biases and relative position biases small, other tensors uniform with variance 1 / fan_in."""
    u = uniform(name, math.prod(shape))
    if name.endswith(".weight") and len(shape) == 1:
        v = 1.0 + 0.2 * u
    elif name.endswith(".bias") or name.endswith("relative_position_bias_table"):
        v = 0.1 * u
    else:
        fan_in = math.prod(shape[1:]) if len(shape) > 1 else 1
        v = math.sqrt(3.0 / fan_in) * u
    return v.reshape(shape)


def sample_input(shape):
    i = torch.arange(math.prod(shape), dtype=torch.float64)
    return (0.5 + 0.5 * torch.sin(0.1 * i + 0.3)).reshape(shape)


def record(output):
    flat = output.reshape(-1)
    return {"shape": list(output.shape), "sum": float(flat.sum()), "abs_sum": float(flat.abs().sum()),
            "samples": [float(v) for v in flat[::SAMPLE_STRIDE]]}


def loss_cases():
    """DiceCELoss on logits 2 sin(0.37 i + 0.1) and labels floor(j * 7 / 5) mod C over the flat voxel index j."""
    from monai.losses import DiceCELoss
    from monai.networks import one_hot

    # The BTCV script's DiceCELoss(to_onehot_y=True, ...), with the one-hot target built here in float64: MONAI's own
    # to_onehot_y makes a float32 one-hot, and its squared-norm Dice terms then carry float32 rounding (~1e-8).
    loss = DiceCELoss(softmax=True, squared_pred=True, smooth_nr=0.0, smooth_dr=1e-6)
    cases = {}
    for name, shape in (("Image2Classes3", [2, 3, 4, 5]), ("Volume1Classes4", [1, 4, 3, 4, 5])):
        i = torch.arange(math.prod(shape), dtype=torch.float64)
        logits = (2.0 * torch.sin(0.37 * i + 0.1)).reshape(shape)
        spatial = shape[2:]
        j = torch.arange(shape[0] * math.prod(spatial))
        labels = ((j * 7) // 5 % shape[1]).reshape([shape[0], 1] + spatial).double()
        cases[name] = {"shape": shape, "loss": float(loss(logits, one_hot(labels, shape[1], dtype=torch.float64)))}
        print(name, cases[name]["loss"])
    return cases


def main():
    import monai
    from monai.networks.nets import SwinUNETR

    torch.set_default_dtype(torch.float64)
    data = {"generator": "tools/reference-data/swinunetr_reference.py", "monai": monai.__version__,
            "sample_stride": SAMPLE_STRIDE, "cases": {}}
    for name, dims, shape, classes in (("Volume64x32x32", 3, [1, 1, 64, 32, 32], 3), ("Image64x32Batch2", 2, [2, 2, 64, 32], 4)):
        torch.manual_seed(0)
        model = SwinUNETR(in_channels=shape[1], out_channels=classes, feature_size=12, spatial_dims=dims).double().eval()
        with torch.no_grad():
            for key, tensor in list(model.named_parameters()) + list(model.named_buffers()):
                if tensor.dtype.is_floating_point:
                    tensor.copy_(value(key, list(tensor.shape)))
            output = model(sample_input(shape))
        data["cases"][name] = {"spatial_dims": dims, "feature_size": 12, "input_shape": shape, "classes": classes,
                               "parameter_count": sum(p.numel() for p in model.parameters()), "output": record(output)}
        print(name, list(output.shape), float(output.abs().sum()))
    data["loss"] = loss_cases()
    _fixture.write_json(OUT, data)


if __name__ == "__main__":
    main()
