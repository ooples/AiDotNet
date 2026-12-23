"""DaViT multi-scale backbone reference (DaViTBackboneReferenceTests): the official X-Decoder DaViT.

microsoft/X-Decoder at XDECODER_COMMIT below (the v2.0 tag): modeling/vision/backbone/davit.py, the backbone of
configs/xdecoder/davitd3_unicl_lang.yaml (DaViT-d3: patch kernels 7/2/2/2, strides 4/2/2/2, paddings 3/0/0/0, pre-norm
on every patch embedding but the first, widths 128/256/512/1024, depths 1/1/9/1, heads and channel groups 4/8/16/32,
window 7, MLP ratio 4, DROP_PATH_RATE 0.3). No X-Decoder Base checkpoint was released.

detectron2 is not installed: a small shim stands in for what davit.py imports (PathManager, BACKBONE_REGISTRY, the
Backbone base class, ShapeSpec) and for the package's register_backbone. timm and einops are the real packages.

The paper case records sum(p.numel()) of the official DaViT built on CPU with davitd3_unicl_lang.yaml's settings. The
small case keeps every element of that structure (kernels 7/2/2/2, strides 4/2/2/2, paddings 3/0/0/0, pre-norm
false/true/true/true, spatial and channel blocks with their depthwise position convolutions) at widths 8/16/32/64,
depths 1/1/2/1, heads and groups 2/2/4/4, window 3 (so every stage pads its map to whole windows); every state-dict
tensor is filled from the shared formula (_segmentation_reference.py) by its official name, and the input is
sample_input([2, 3, 64, 96]); float64, eval mode, all four stage outputs (res2..res5) recorded.

Set up the environment as tools/reference-data/README.md ("Segmentation references") describes, then run:
python tools/reference-data/davit_reference.py [--write]
"""
import os
import sys
import types

import torch
import torch.nn as nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _fixture  # noqa: E402
import _segmentation_reference as ref  # noqa: E402

XDECODER_REPO = "microsoft/X-Decoder"
XDECODER_COMMIT = "165f8a6314ac84f5c36aaab7216f90dd97e38a43"
FIXTURE = "tests/AiDotNet.Tests/ComputerVision/ReferenceData/davit_reference.json"
SAMPLE_STRIDE = 7
BATCH, HEIGHT, WIDTH = 2, 64, 96

SMALL = dict(depths=(1, 1, 2, 1), embed_dims=(8, 16, 32, 64), num_heads=(2, 2, 4, 4), num_groups=(2, 2, 4, 4), window_size=3)
D3 = dict(depths=(1, 1, 9, 1), embed_dims=(128, 256, 512, 1024), num_heads=(4, 8, 16, 32), num_groups=(4, 8, 16, 32), window_size=7)


def module(name, **attributes):
    m = types.ModuleType(name)
    m.__path__ = []
    m.__dict__.update(attributes)
    sys.modules[name] = m
    return m


def load_davit():
    class Backbone(nn.Module):
        pass

    class Registry:
        def register(self, f=None):
            return f if f is not None else (lambda g: g)

    module("detectron2")
    module("detectron2.utils")
    module("detectron2.utils.file_io", PathManager=None)
    module("detectron2.modeling", BACKBONE_REGISTRY=Registry(), Backbone=Backbone, ShapeSpec=dict)
    module("xdecoder_backbone")
    module("xdecoder_backbone.build", register_backbone=lambda f: f)
    path = ref.fetch(XDECODER_REPO, XDECODER_COMMIT, "modeling/vision/backbone/davit.py", "xdecoder")
    return ref.import_file("xdecoder_backbone.davit", path)


def build(davit, spec):
    # D2DaViT's arguments from davitd3_unicl_lang.yaml (num_classes 0, the four outputs res2..res5).
    return davit.DaViT(num_classes=0, patch_size=(7, 2, 2, 2), patch_stride=(4, 2, 2, 2), patch_padding=(3, 0, 0, 0),
                       patch_prenorm=(False, True, True, True), mlp_ratio=4.0, drop_path_rate=0.3,
                       out_indices=[0, 1, 2, 3], **spec)


def main():
    args = _fixture.parse_args(__doc__)
    torch.set_default_dtype(torch.float64)
    davit = load_davit()
    d3 = build(davit, D3)
    d3_parameters = sum(p.numel() for p in d3.parameters())
    del d3

    model = build(davit, SMALL).eval()
    ref.fill(model)
    with torch.no_grad():
        outputs = model(ref.sample_input([BATCH, 3, HEIGHT, WIDTH]))
    data = {
        "generator": "tools/reference-data/davit_reference.py",
        "source": f"{XDECODER_REPO}@{XDECODER_COMMIT} modeling/vision/backbone/davit.py, configs/xdecoder/davitd3_unicl_lang.yaml",
        "sample_stride": SAMPLE_STRIDE,
        "cases": {
            "davit_d3": {"parameter_count": d3_parameters},
            "small": dict({"parameter_count": sum(p.numel() for p in model.parameters()), "input_shape": [BATCH, 3, HEIGHT, WIDTH]},
                          **{name: ref.record(outputs[name], SAMPLE_STRIDE) for name in ("res2", "res3", "res4", "res5")}),
        },
    }
    ref.finish(args, FIXTURE, data)


if __name__ == "__main__":
    main()
