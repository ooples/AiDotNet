"""Decode-head forward references (SegmentationForwardReferenceTests.UPerHead_* / SegFormerHead_*): the semantic decode
heads of InternImage, ViT-Adapter and ViT-CoMer (mmsegmentation's UPerHead, Xiao et al. 2018) and of SegFormer (the
All-MLP head, Xie et al. 2021), run against HuggingFace transformers' ports of the official heads: UperNetHead (a port
of mmseg's UPerHead: PPM with pool scales 1-2-3-6 on the coarsest map, lateral 1x1 ConvModules, the top-down path,
3x3 fpn_convs, fpn_bottleneck and the classifier) and SegformerDecodeHead (NVlabs/SegFormer's SegFormerHead).

mmseg's checkpoint names are used for the UPerHead weights (transformers' batch_norm is mmcv ConvModule's bn and its
classifier mmseg's conv_seg), so the library's mmseg loader reads them; the SegFormer head keeps transformers' names.
BatchNorm runs in eval mode with filled running statistics (mean 0.2 u, variance 1 + 0.5 u), every other tensor from
dinat_reference.py's value() formula by name, in float64. Inputs: four maps of 8, 12, 16, 20 channels at 20x28, 10x14,
5x7 and 3x4 (pool scale 6 exceeds the coarsest map), 0.5 sin(0.07 i + 0.11 c) + 0.25 cos(0.13 i), batch 2; 16-wide
heads, 5 classes.

Run: python tools/reference-data/decode_heads_forward_reference.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _fixture  # noqa: E402
from mask2former_forward_reference import features, record, uniform, value  # noqa: E402

from transformers import SegformerConfig, UperNetConfig  # noqa: E402
from transformers.models.segformer.modeling_segformer import SegformerDecodeHead  # noqa: E402
from transformers.models.upernet.modeling_upernet import UperNetHead  # noqa: E402

SAMPLE_STRIDE = 7
CHANNELS = [8, 12, 16, 20]
SIZES = [(20, 28), (10, 14), (5, 7), (3, 4)]
BATCH = 2


def tensor_value(name, shape):
    if name.endswith(".running_var"):
        return (1.0 + 0.5 * uniform(name, shape[0])).reshape(shape)
    if name.endswith(".running_mean"):
        return (0.2 * uniform(name, shape[0])).reshape(shape)
    return value(name, shape)


def fill(module, rename):
    with torch.no_grad():
        for key, tensor in list(module.named_parameters()) + list(module.named_buffers()):
            if key.endswith("num_batches_tracked"):
                continue
            tensor.copy_(tensor_value(rename(key), list(tensor.shape)))


def mmseg(name):
    return "decode_head." + name.replace(".batch_norm.", ".bn.").replace("classifier.", "conv_seg.")


def main():
    args = _fixture.parse_args(__doc__)
    torch.set_default_dtype(torch.float64)
    maps = features(CHANNELS, SIZES, BATCH)
    uper = UperNetHead(UperNetConfig(hidden_size=16, num_labels=5, pool_scales=[1, 2, 3, 6]), in_channels=CHANNELS).double().eval()
    fill(uper, mmseg)
    segformer = SegformerDecodeHead(SegformerConfig(num_encoder_blocks=4, hidden_sizes=CHANNELS, decoder_hidden_size=16,
                                                    num_labels=5, classifier_dropout_prob=0.1)).double().eval()
    fill(segformer, lambda n: n)
    with torch.no_grad():
        uper_logits = uper(maps)
        segformer_logits = segformer(maps)
    data = {"sample_stride": SAMPLE_STRIDE, "channels": CHANNELS, "sizes": [list(s) for s in SIZES], "batch": BATCH,
            "uper": {"parameter_count": sum(t.numel() for t in uper.parameters()), "logits": record(uper_logits, SAMPLE_STRIDE)},
            "segformer": {"parameter_count": sum(t.numel() for t in segformer.parameters()),
                          "logits": record(segformer_logits, SAMPLE_STRIDE)}}
    print("uper", data["uper"]["parameter_count"], list(uper_logits.shape), float(uper_logits.abs().sum()))
    print("segformer", data["segformer"]["parameter_count"], list(segformer_logits.shape), float(segformer_logits.abs().sum()))
    _fixture.save_or_verify("tests/AiDotNet.Tests/ComputerVision/ReferenceData/decode_heads_forward_reference.json", data, __file__, args.write)


if __name__ == "__main__":
    main()
