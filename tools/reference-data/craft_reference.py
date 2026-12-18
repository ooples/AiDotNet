"""CRAFT reference: clovaai/CRAFT-pytorch's network (craft.py and basenet/vgg16_bn.py), transcribed verbatim on top
of torchvision's vgg16_bn (Baek et al. 2019, "Character Region Awareness for Text Detection").

  * basenet: torchvision vgg16_bn().features sliced at 12, 19, 29 and 39 (slice1..slice4), so the taps are the
    batch-norm outputs of conv2_2, conv3_2, conv4_2 and conv5_2, before their ReLU; slice5 is MaxPool2d(3, 1, 1),
    Conv2d(512, 1024, 3, padding=6, dilation=6), Conv2d(1024, 1024, 1) with nothing between;
  * decoder: double_conv(1024, 512, 256), double_conv(512, 256, 128), double_conv(256, 128, 64), double_conv(128, 64,
    32), each 1x1 conv + BN + ReLU, 3x3 conv + BN + ReLU, with F.interpolate(bilinear, align_corners=False) between;
  * conv_cls: 3x3 32, 3x3 32, 3x3 16, 1x1 16 (each + ReLU), 1x1 2. The two output channels are the region and
    affinity scores, raw (no sigmoid).
Every parameter is generated from an integer hash of its state-dict name and index (synthetic(), reproduced exactly by
the C# test), and the network runs in eval mode in float64 on one 3x64x64 image generated the same way. Recorded: the
region and affinity maps, and the sum and sum of squares of each of the five basenet taps.
Default: verify; --write: regenerate tests/AiDotNet.Tests/ComputerVision/ReferenceData/craft_reference.json.
"""
import argparse
import json
import math
import sys

import numpy as np

FIXTURE = "tests/AiDotNet.Tests/ComputerVision/ReferenceData/craft_reference.json"


def uniforms(name, count):
    """u in [0, 1) from FNV-1a of the name and a xorshift of the index (as east_reference.py)."""
    h = 2166136261
    for ch in name.encode("ascii"):
        h = ((h ^ ch) * 16777619) & 0xFFFFFFFF
    mask = np.uint64(0xFFFFFFFF)
    j = np.arange(count, dtype=np.uint64)
    x = (np.uint64(h) ^ ((j * np.uint64(2654435761)) & mask)) & mask
    x ^= (x << np.uint64(13)) & mask
    x ^= x >> np.uint64(17)
    x ^= (x << np.uint64(5)) & mask
    return x.astype(np.float64) / 4294967296.0


def synthetic(name, shape):
    """Batch-norm scales and running variances in [0.5, 1.5), biases and running means in [-0.1, 0.1), and
    convolution kernels uniform with the variance of Kaiming init."""
    count = int(np.prod(shape))
    u = uniforms(name, count)
    if name.endswith("running_var") or (len(shape) == 1 and name.endswith(".weight")):
        return 0.5 + u
    if name.endswith("running_mean") or name.endswith(".bias"):
        return 0.1 * (2 * u - 1)
    fan_in = count // shape[0]
    return math.sqrt(6.0 / fan_in) * (2 * u - 1)


def build():
    import torch
    import torch.nn as nn
    import torch.nn.functional as F
    import torchvision

    class vgg16_bn(nn.Module):
        def __init__(self):
            super().__init__()
            features = torchvision.models.vgg16_bn(weights=None).features
            self.slice1, self.slice2, self.slice3, self.slice4 = (nn.Sequential() for _ in range(4))
            for x in range(12):
                self.slice1.add_module(str(x), features[x])
            for x in range(12, 19):
                self.slice2.add_module(str(x), features[x])
            for x in range(19, 29):
                self.slice3.add_module(str(x), features[x])
            for x in range(29, 39):
                self.slice4.add_module(str(x), features[x])
            self.slice5 = nn.Sequential(
                nn.MaxPool2d(kernel_size=3, stride=1, padding=1),
                nn.Conv2d(512, 1024, kernel_size=3, padding=6, dilation=6),
                nn.Conv2d(1024, 1024, kernel_size=1))

        def forward(self, x):
            h = self.slice1(x); relu2_2 = h
            h = self.slice2(h); relu3_2 = h
            h = self.slice3(h); relu4_3 = h
            h = self.slice4(h); relu5_3 = h
            h = self.slice5(h); fc7 = h
            return fc7, relu5_3, relu4_3, relu3_2, relu2_2

    class double_conv(nn.Module):
        def __init__(self, in_ch, mid_ch, out_ch):
            super().__init__()
            self.conv = nn.Sequential(
                nn.Conv2d(in_ch + mid_ch, mid_ch, kernel_size=1), nn.BatchNorm2d(mid_ch), nn.ReLU(inplace=True),
                nn.Conv2d(mid_ch, out_ch, kernel_size=3, padding=1), nn.BatchNorm2d(out_ch), nn.ReLU(inplace=True))

        def forward(self, x):
            return self.conv(x)

    class CRAFT(nn.Module):
        def __init__(self):
            super().__init__()
            self.basenet = vgg16_bn()
            self.upconv1 = double_conv(1024, 512, 256)
            self.upconv2 = double_conv(512, 256, 128)
            self.upconv3 = double_conv(256, 128, 64)
            self.upconv4 = double_conv(128, 64, 32)
            self.conv_cls = nn.Sequential(
                nn.Conv2d(32, 32, kernel_size=3, padding=1), nn.ReLU(inplace=True),
                nn.Conv2d(32, 32, kernel_size=3, padding=1), nn.ReLU(inplace=True),
                nn.Conv2d(32, 16, kernel_size=3, padding=1), nn.ReLU(inplace=True),
                nn.Conv2d(16, 16, kernel_size=1), nn.ReLU(inplace=True),
                nn.Conv2d(16, 2, kernel_size=1))

        def forward(self, x):
            sources = self.basenet(x)
            y = torch.cat([sources[0], sources[1]], dim=1)
            y = self.upconv1(y)
            y = F.interpolate(y, size=sources[2].size()[2:], mode='bilinear', align_corners=False)
            y = torch.cat([y, sources[2]], dim=1)
            y = self.upconv2(y)
            y = F.interpolate(y, size=sources[3].size()[2:], mode='bilinear', align_corners=False)
            y = torch.cat([y, sources[3]], dim=1)
            y = self.upconv3(y)
            y = F.interpolate(y, size=sources[4].size()[2:], mode='bilinear', align_corners=False)
            y = torch.cat([y, sources[4]], dim=1)
            feature = self.upconv4(y)
            y = self.conv_cls(feature)
            return y, sources

    model = CRAFT().double()
    with torch.no_grad():
        for name, tensor in model.state_dict().items():
            if name.endswith("num_batches_tracked"):
                continue
            tensor.copy_(torch.from_numpy(synthetic(name, list(tensor.shape))).reshape(tensor.shape))
    return model.eval()


def compute():
    import torch
    model = build()
    image = torch.from_numpy(uniforms("image", 3 * 64 * 64)).reshape(1, 3, 64, 64)
    with torch.no_grad():
        y, sources = model(image)
    taps = list(reversed(sources))  # finest first: conv2_2, conv3_2, conv4_2, conv5_2, fc7
    return {"region": y[0, 0].flatten().tolist(), "affinity": y[0, 1].flatten().tolist(),
            "tap_sums": [float(t.sum()) for t in taps], "tap_squares": [float((t * t).sum()) for t in taps],
            "tap_shapes": [list(t.shape) for t in taps]}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = compute()
    if args.write:
        with open(FIXTURE, "w", encoding="utf-8", newline="\n") as f:
            json.dump(result, f)
        print("wrote", result["tap_sums"], result["region"][:3])
        return
    with open(FIXTURE, encoding="utf-8") as f:
        stored = json.load(f)
    differing = first_difference(stored, result)
    print("fixture matches" if differing is None else f"fixture differs: {differing}")
    sys.exit(0 if differing is None else 1)


def first_difference(stored, result):
    """The first field the C# tests read that differs: shapes and lengths exactly, values within 1e-12."""
    if set(stored) != set(result):
        return "fields " + ", ".join(sorted(set(stored) ^ set(result)))
    if stored["tap_shapes"] != result["tap_shapes"]:
        return "tap_shapes"
    for field in ("region", "affinity", "tap_sums", "tap_squares"):
        if len(stored[field]) != len(result[field]):
            return f"{field} length {len(stored[field])} != {len(result[field])}"
        if not np.allclose(stored[field], result[field], rtol=1e-12, atol=1e-12):
            return field
    return None


if __name__ == "__main__":
    main()
