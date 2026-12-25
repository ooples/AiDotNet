"""Mask2Former forward reference (SegmentationForwardReferenceTests.Mask2Former_*): the shared Mask2Former network the
library's Mask2Former, OneFormer, OMG-Seg, DEVA, UniVS and ODISE heads are built on (Cheng et al., "Masked-attention
Mask Transformer for Universal Image Segmentation", CVPR 2022), run against HuggingFace transformers'
Mask2FormerForUniversalSegmentation modules: Mask2FormerPixelDecoder (the MSDeformAttn pixel decoder, with the
pure-PyTorch multi-scale deformable attention), Mask2FormerTransformerModule (the masked-attention transformer
decoder) and the class predictor. transformers' port is converted from (and checked against) the official
facebookresearch/Mask2Former checkpoints; its sine position encoding, attention-mask rule and decoder order are the
official ones (mask2former/modeling/transformer_decoder/position_encoding.py normalizes cumsum / (last + eps), not
(cumsum - 0.5)).

The backbone is not part of this reference (the library's Swin and ResNet backbones have their own reference tests):
the four feature maps res2..res5 are given inputs, 0.5 sin(0.07 i + 0.11 c) + 0.25 cos(0.13 i) per map.

Tiny configuration: hidden 32 (GroupNorm(32, 32), as transformers hard-codes 32 groups), 4 heads, encoder FFN 48, 2
deformable encoder layers, decoder FFN 64, decoder_layers 4 (3 masked-attention layers), 5 queries, 3 classes, backbone
channels 8-12-16-20 at 12x16, 6x8, 3x4, 2x2 (batch 2). Every parameter is filled from the formula of
dinat_reference.py's value(), which the C# test regenerates by name, and the modules run in float64 eval mode.

Run: python tools/reference-data/mask2former_forward_reference.py
"""
import math
import os
import sys

import numpy as np
import torch
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _fixture  # noqa: E402

from transformers import Mask2FormerConfig, SwinConfig  # noqa: E402
from transformers.models.mask2former.modeling_mask2former import (  # noqa: E402
    Mask2FormerPixelDecoder, Mask2FormerTransformerModule)

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(REPO, "tests", "AiDotNet.Tests", "ComputerVision", "ReferenceData", "mask2former_forward_reference.json")
SAMPLE_STRIDE = 5

CHANNELS = [8, 12, 16, 20]
SIZES = [(12, 16), (6, 8), (3, 4), (2, 2)]
BATCH = 2


def name_hash(name):
    return sum((i + 1) * ord(ch) for i, ch in enumerate(name)) % 9973


def uniform(name, count):
    mask = np.uint64(0xFFFFFFFF)
    x = (np.arange(count, dtype=np.uint64) * np.uint64(0x9E3779B1) + np.uint64(name_hash(name)) * np.uint64(0x85EBCA77)) & mask
    x ^= x >> np.uint64(16)
    x = (x * np.uint64(0x85EBCA6B)) & mask
    x ^= x >> np.uint64(13)
    x = (x * np.uint64(0xC2B2AE35)) & mask
    x ^= x >> np.uint64(16)
    return torch.from_numpy(x.astype(np.float64) / 2147483648.0 - 1.0)


def value(name, shape):
    """dinat_reference.py's value(): norm scales near 1, biases small, other tensors uniform with variance 1 / fan_in."""
    u = uniform(name, math.prod(shape))
    if name.endswith(".weight") and len(shape) == 1:
        v = 1.0 + 0.2 * u
    elif name.endswith(".bias"):
        v = 0.1 * u
    else:
        fan_in = math.prod(shape[1:]) if len(shape) > 1 else 1
        v = math.sqrt(3.0 / fan_in) * u
    return v.reshape(shape)


def fill(module, prefix):
    with torch.no_grad():
        for key, tensor in module.named_parameters():
            tensor.copy_(value(prefix + key, list(tensor.shape)))


def features(channels=None, sizes=None, batch=BATCH):
    maps = []
    for c, (h, w) in zip(channels or CHANNELS, sizes or SIZES):
        i = torch.arange(batch * c * h * w, dtype=torch.float64).reshape(batch, c, h, w)
        ch = torch.arange(c, dtype=torch.float64).reshape(1, c, 1, 1)
        maps.append(0.5 * torch.sin(0.07 * i + 0.11 * ch) + 0.25 * torch.cos(0.13 * i))
    return maps


def record(output, stride=None):
    flat = output.reshape(-1)
    return {"shape": list(output.shape), "sum": float(flat.sum()), "abs_sum": float(flat.abs().sum()),
            "samples": [float(v) for v in flat[::stride or SAMPLE_STRIDE]]}


def main():
    args = _fixture.parse_args(__doc__)
    torch.set_default_dtype(torch.float64)
    config = Mask2FormerConfig(
        backbone_config=SwinConfig(), feature_size=32, mask_feature_size=32, hidden_dim=32, encoder_feedforward_dim=48,
        dim_feedforward=64, encoder_layers=2, decoder_layers=4, num_attention_heads=4, num_queries=5, num_labels=3,
        dropout=0.0, pre_norm=False, enforce_input_projection=False, common_stride=4, feature_strides=[4, 8, 16, 32])
    pixel = Mask2FormerPixelDecoder(config, feature_channels=CHANNELS).double().eval()
    transformer = Mask2FormerTransformerModule(in_features=config.feature_size, config=config).double().eval()
    classifier = nn.Linear(config.hidden_dim, config.num_labels + 1).double().eval()
    fill(pixel, "pixel_decoder.")
    fill(transformer, "transformer_module.")
    fill(classifier, "class_predictor.")
    with torch.no_grad():
        p = pixel(features(), return_dict=True)
        out = transformer(multi_scale_features=p.multi_scale_features, mask_features=p.mask_features)
        classes = [classifier(h.transpose(0, 1)) for h in out.intermediate_hidden_states]
    count = sum(t.numel() for m in (pixel, transformer, classifier) for t in m.parameters())
    data = {"sample_stride": SAMPLE_STRIDE, "channels": CHANNELS, "sizes": [list(s) for s in SIZES], "batch": BATCH,
            "parameter_count": count,
            "mask_features": record(p.mask_features),
            "memory": [record(m) for m in p.multi_scale_features],
            "predictions": [{"class_logits": record(c), "mask_logits": record(m)}
                            for c, m in zip(classes, out.masks_queries_logits)]}
    print("parameters", count, "predictions", len(classes),
          [round(float(m.abs().sum()), 6) for m in out.masks_queries_logits])
    _fixture.save_or_verify("tests/AiDotNet.Tests/ComputerVision/ReferenceData/mask2former_forward_reference.json", data, __file__, args.write)


if __name__ == "__main__":
    main()
