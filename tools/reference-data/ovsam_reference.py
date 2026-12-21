"""Open-Vocabulary SAM reference (SeemFamilyArchitectureTests, "Open-Vocabulary SAM"): HarborYuan/ovsam's OVSAM detector.

The official modules run as ovsam_coco_rn50x16_point.py assembles them, downloaded at the commits pinned below:
HarborYuan/ovsam (seg/models/detectors/ovsam.py OVSAM, seg/models/backbones/openclip_backbone.py OpenCLIPBackbone,
seg/models/necks/transformer_neck.py MultiLayerTransformerNeck (SAM2CLIP), seg/models/necks/sam_pe.py SAMPromptEncoder,
seg/models/heads/ovsam_head.py OVSAMHead (CLIP2SAM: label token, FPN RoI features, gen_box), ext/open_clip/modified_resnet.py
ModifiedResNet, ext/sam/*.py SAM's prompt encoder, two-way transformer, mask decoder and ViT block) and
open-mmlab/mmdetection (FPN, SingleRoIExtractor, PatchEmbed with its AdaptivePadding, mask2bbox, bbox2roi). mmengine,
mmcv and the rest of mmdet are replaced by small shims: the registry builds a config dict's class, BaseModule/BaseModel
are nn.Module, ConvModule is conv (+ ReLU when act_cfg is set, mmcv's default), and mmcv's compiled RoIAlign
(aligned=True, sampling_ratio=0, average pooling) is torchvision.ops.roi_align, which implements the same Detectron2
algorithm. Checkpoint loading in the official constructors is skipped (every tensor is filled below instead), open_clip's
create_model returns just the ModifiedResNet visual tower OpenCLIPBackbone takes apart, and the class-name embeddings
the head torch.load()s are the fixture's text embeddings.

The tiny configuration keeps every element of the RN50x16 configuration and shrinks the widths: CLIP ResNet width 4
(stages 16/32/64/128 channels, blocks 2, 1, 1, 2, attention pool on a 12x12 RoI grid with 2 heads, joint embedding 8),
SAM2CLIP width 32 (16 heads, 5 blocks, 14x14 windows with the last global), prompt and mask-decoder width 32 (SAM's
two-way transformer: depth 2, 8 heads, MLP 2048), FPN width 32, a 256-pixel encoder (a 16x16 embedding grid, so the
windowed blocks pad to 28 and split into 2x2 windows), three classes. SAMPromptEncoder hard-codes a 256-wide
PromptEncoder; the shim passes the tiny width instead. The neck's pos_embed (a buffer that the SAM2CLIP checkpoint fills
with SAM ViT-H's position table, embedding_path='sam_vit_h') is filled like every other tensor.

The prompt is the whole-image box (AiDotNet's OpenVocabSAM prompts each image so), i.e. OVSAM.predict with
use_point=False, use_gt_prompt=True, use_clip_feat=True, use_head_feat=True and no base/novel split, one image at a
time (predict asserts a batch of one with the FPN). The run is float64 eval; the prompt encoder's float32 casts
(coords.to(torch.float), the float32 position grid) are promoted to float64, and logit_scale keeps the official float32
value of 4.6052. Hooks record the SAM2CLIP image embedding, the decoder's low-resolution mask logits (post-processed
with ovsam.py's postprocess_masks), the CLIP2SAM query embedding and the CLIP attention-pool embedding of the box
(the two inputs of OVSAMHead.forward_logit), the mask-covers-a-CLIP-cell flag and open_voc_inference's fused class
log scores. "scores" composes those as AiDotNet's Predict output: log(softmax(fused)[class] * sigmoid(mask) + 1e-8).

Run with F:/refvenv/Scripts/python -I tools/reference-data/ovsam_reference.py [--write]
(torch 2.x CPU, numpy, torchvision, timm).
"""
import functools
import logging
import os
import sys
import types
import typing

import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _fixture  # noqa: E402
from _segmentation_reference import fetch, finish, import_file, record, sample_input, value  # noqa: E402

OVSAM_REPO, OVSAM_COMMIT = "HarborYuan/ovsam", "b6f33a33c02f32b439c4b3b4b38c797b2aa477cb"
MMDET_REPO, MMDET_COMMIT = "open-mmlab/mmdetection", "44ebd17b145c2372c4b700bfb9cb20dbd28ab64a"  # v3.3.0
FIXTURE = "tests/AiDotNet.Tests/ComputerVision/ReferenceData/ovsam_reference.json"
SAMPLE_STRIDE = 97

IMAGE, CLIP_WIDTH, CLIP_LAYERS, EMBED, NECK, PROMPT = 256, 4, [2, 1, 1, 2], 8, 32, 32
STAGES = [4 * CLIP_WIDTH << s for s in range(4)]
CLASSES = ["cat", "dog", "sky"]
# Gains per name prefix (others 1): the SAM2CLIP and mask-decoder tensors are scaled up and the prompt encoder's Fourier
# matrix and embeddings down so that the mask logits take both signs and gen_box does not always return the whole frame.
GAINS = {"pe.": 0.1, "neck.": 2.0, "mask_decoder.mask_decoder.": 2.0}


def gain(name):
    return next((g for prefix, g in GAINS.items() if name.startswith(prefix)), 1.0)


def package(name):
    module = sys.modules.get(name)
    if module is None:
        module = types.ModuleType(name)
        module.__path__ = []
        sys.modules[name] = module
        if "." in name:
            parent, child = name.rsplit(".", 1)
            setattr(package(parent), child, module)
    return module


def stub(name, **attributes):
    module = package(name)
    for key, val in attributes.items():
        setattr(module, key, val)
    return module


class Registry:
    def register_module(self, *args, **kwargs):
        return (lambda cls: cls) if not args else args[0]

    def build(self, cfg):
        cfg = dict(cfg)
        kind = cfg.pop("type")
        return kind(**cfg)


class ConvModule(nn.Module):
    """mmcv's ConvModule as these configs use it: a convolution (bias unless a norm follows) and, by default, a ReLU."""

    def __init__(self, in_channels, out_channels, kernel_size, stride=1, padding=0, dilation=1, groups=1, bias="auto",
                 conv_cfg=None, norm_cfg=None, act_cfg=dict(type="ReLU"), inplace=True, **kwargs):
        super().__init__()
        assert conv_cfg is None and norm_cfg is None and act_cfg in (None, dict(type="ReLU"))
        self.conv = nn.Conv2d(in_channels, out_channels, kernel_size, stride, padding, dilation, groups,
                              bias=True if bias == "auto" else bias)
        self.with_activation = act_cfg is not None

    def forward(self, x):
        x = self.conv(x)
        return F.relu(x) if self.with_activation else x


class RoIAlign(nn.Module):
    """mmcv.ops.RoIAlign (aligned, average pooling) through torchvision's implementation of the same algorithm."""

    def __init__(self, output_size, spatial_scale=1.0, sampling_ratio=0, pool_mode="avg", aligned=True):
        super().__init__()
        assert pool_mode == "avg" and aligned
        self.output_size = (output_size, output_size) if isinstance(output_size, int) else tuple(output_size)
        self.spatial_scale, self.sampling_ratio = float(spatial_scale), int(sampling_ratio)

    def forward(self, x, rois):
        import torchvision
        return torchvision.ops.roi_align(x, rois, self.output_size, self.spatial_scale, self.sampling_ratio, aligned=True)


def build_conv_layer(cfg, *args, **kwargs):
    kind = cfg["type"]
    return (getattr(nn, kind) if isinstance(kind, str) else kind)(*args, **kwargs)


class InstanceData:
    def __init__(self, **fields):
        self.__dict__.update(fields)

    def __contains__(self, key):
        return key in self.__dict__

    def __len__(self):
        return next(len(v) for v in self.__dict__.values() if isinstance(v, torch.Tensor))


class Float64Torch(types.ModuleType):
    """The prompt encoder's view of torch: its float32 casts become float64 for the float64 run."""

    def __init__(self):
        super().__init__("torch")

    def __getattr__(self, name):
        return torch.float64 if name in ("float", "float32") else getattr(torch, name)


def install_shims():
    any_type = typing.Any
    stub("mmengine.model", BaseModule=type("BaseModule", (nn.Module,), {
        "__init__": lambda self, init_cfg=None: nn.Module.__init__(self)}),
        BaseModel=type("BaseModel", (nn.Module,), {
            "__init__": lambda self, data_preprocessor=None, init_cfg=None: nn.Module.__init__(self)}),
        ModuleList=nn.ModuleList, normal_init=lambda module, mean=0, std=1, bias=0: None)
    logger = types.SimpleNamespace(get_current_instance=lambda: logging.getLogger("ovsam"))
    stub("mmengine", MMLogger=logger)
    stub("mmengine.logging", MMLogger=logger)
    stub("mmengine.dist", get_dist_info=lambda: (0, 1))
    stub("mmengine.structures", InstanceData=InstanceData)
    stub("mmengine.utils", to_2tuple=lambda x: tuple(x) if isinstance(x, (tuple, list)) else (x, x), slice_list=None)
    stub("mmcv.cnn", ConvModule=ConvModule, Linear=nn.Linear, build_activation_layer=None, build_conv_layer=build_conv_layer,
         build_norm_layer=None)
    stub("mmcv.cnn.bricks.drop", Dropout=nn.Dropout)
    stub("mmcv.ops", RoIAlign=RoIAlign, point_sample=None)
    stub("pycocotools.mask")
    stub("mmdet.registry", MODELS=Registry(), TASK_UTILS=Registry())
    stub("mmdet.utils", ConfigType=any_type, OptConfigType=any_type, MultiConfig=any_type, OptMultiConfig=any_type,
         reduce_mean=lambda x: x)
    stub("mmdet.structures", SampleList=any_type, OptSampleList=any_type)
    stub("mmdet.structures.bbox", BaseBoxes=type("BaseBoxes", (), {}))
    stub("mmdet.models.detectors.base", ForwardResults=any_type)
    stub("mmdet.models.utils", get_uncertain_point_coords_with_randomness=None)
    stub("mmdet.models.roi_heads.roi_extractors")
    stub("mmdet.models.layers.transformer")

    def mmdet(path, name):
        return import_file(name, fetch(MMDET_REPO, MMDET_COMMIT, path, "mmdet"))

    bbox = mmdet("mmdet/structures/bbox/transforms.py", "mmdet.structures.bbox.transforms")
    stub("mmdet.structures.bbox", bbox2roi=bbox.bbox2roi)
    stub("mmdet.structures.mask", mask2bbox=mmdet("mmdet/structures/mask/utils.py", "mmdet.structures.mask.utils").mask2bbox)
    layers = mmdet("mmdet/models/layers/transformer/utils.py", "mmdet.models.layers.transformer.utils")
    stub("mmdet.models.layers", PatchEmbed=layers.PatchEmbed)
    mmdet("mmdet/models/roi_heads/roi_extractors/base_roi_extractor.py", "mmdet.models.roi_heads.roi_extractors.base_roi_extractor")
    roi = mmdet("mmdet/models/roi_heads/roi_extractors/single_level_roi_extractor.py",
                "mmdet.models.roi_heads.roi_extractors.single_level_roi_extractor")
    fpn = mmdet("mmdet/models/necks/fpn.py", "mmdet.models.necks.fpn")
    stub("mmdet.models", FPN=fpn.FPN, SingleRoIExtractor=roi.SingleRoIExtractor)

    def ovsam(path):
        return import_file(path[:-3].replace("/", "."), fetch(OVSAM_REPO, OVSAM_COMMIT, path, "ovsam"))

    stub("ext.open_clip.utils", freeze_batch_norm_2d=None)
    resnet = ovsam("ext/open_clip/modified_resnet.py")
    visual = functools.partial(resnet.ModifiedResNet, layers=CLIP_LAYERS, output_dim=EMBED, heads=CLIP_WIDTH * 32 // 64,
                               image_size=12 * 32, width=CLIP_WIDTH)
    stub("ext.open_clip", create_model_from_pretrained=lambda *a, **k: types.SimpleNamespace(visual=visual()),
         create_model=lambda *a, **k: types.SimpleNamespace(visual=visual()))
    stub("ext.meta.sam_meta", meta_dict={"vit_h": dict(prompt_embed_dim=PROMPT, image_embedding_size=IMAGE // 16,
                                                         image_size=IMAGE)}, checkpoint_dict={"vit_h": None})
    stub("seg.models.utils", mask_pool=None)
    stub("seg.models.utils.load_checkpoint", load_checkpoint_with_prefix=lambda *a, **k: None)
    for name in ("common", "transformer", "image_encoder", "prompt_encoder", "mask_decoder"):
        ovsam(f"ext/sam/{name}.py")
    sys.modules["ext.sam.prompt_encoder"].torch = Float64Torch()
    stub("ext.sam", ImageEncoderViT=sys.modules["ext.sam.image_encoder"].ImageEncoderViT,
         PromptEncoder=sys.modules["ext.sam.prompt_encoder"].PromptEncoder, MaskDecoder=sys.modules["ext.sam.mask_decoder"].MaskDecoder)
    modules = {name: ovsam(f"seg/models/{name}.py") for name in (
        "backbones/openclip_backbone", "necks/transformer_neck", "necks/sam_pe", "heads/ovsam_head", "detectors/ovsam")}
    pe = modules["necks/sam_pe"]
    official_prompt_encoder = pe.PromptEncoder
    pe.PromptEncoder = lambda **kwargs: official_prompt_encoder(**{**kwargs, "embed_dim": PROMPT})
    return modules


def text_embeddings():
    return F.normalize(torch.stack([value(f"text.{name}", [EMBED]) for name in CLASSES]), dim=-1)


def build(modules):
    m = modules
    config = dict(
        backbone=dict(type=m["backbones/openclip_backbone"].OpenCLIPBackbone, model_name="RN50x16", fix=True,
                      init_cfg=dict(type="clip_pretrain", checkpoint="openai")),
        neck=dict(type=m["necks/transformer_neck"].MultiLayerTransformerNeck, input_size=(IMAGE, IMAGE), in_channels=STAGES,
                  strides=[4, 8, 16, 32], layer_ids=(0, 1, 2, 3), embed_channels=NECK, out_channels=PROMPT, fix=True),
        fpn_neck=dict(type=sys.modules["mmdet.models"].FPN, in_channels=STAGES, out_channels=PROMPT, num_outs=4),
        prompt_encoder=dict(type=m["necks/sam_pe"].SAMPromptEncoder, model_name="vit_h", fix=True,
                            init_cfg=dict(type="sam_pretrain", checkpoint="vit_h")),
        mask_decoder=dict(type=m["heads/ovsam_head"].OVSAMHead, gen_box=True, model_name="vit_h", with_label_token=True,
                          fix=False, ov_classifier_name="tiny",
                          roi_extractor=dict(type=sys.modules["mmdet.models"].SingleRoIExtractor,
                                             roi_layer=dict(type=RoIAlign, output_size=12, sampling_ratio=0),
                                             out_channels=PROMPT, featmap_strides=[4, 8, 16, 32]),
                          init_cfg=dict(type="Pretrained", checkpoint=None, prefix="mask_decoder")),
        use_gt_prompt=True, use_clip_feat=True, use_head_feat=True, use_point=False)
    # The constructors' checkpoint loads (load_checkpoint_with_prefix is stubbed to None) are skipped, and the class
    # embeddings the head torch.load()s are the fixture's (float32 here; the float64 values are installed below).
    load_state_dict, torch_load = nn.Module.load_state_dict, torch.load
    nn.Module.load_state_dict = lambda self, state, *a, **k: None if state is None else load_state_dict(self, state, *a, **k)
    torch.load = lambda *a, **k: text_embeddings().float()[:, None]
    try:
        model = m["detectors/ovsam"].OVSAM(**config)
    finally:
        nn.Module.load_state_dict, torch.load = load_state_dict, torch_load
    model = model.double().eval()
    with torch.no_grad():
        for key, tensor in list(model.named_parameters()) + list(model.named_buffers()):
            if tensor.dtype.is_floating_point and key not in ("mask_decoder.cls_embed", "mask_decoder.logit_scale"):
                tensor.copy_(value(key, list(tensor.shape), gain(key)))
    head = model.mask_decoder
    cls = torch.cat([text_embeddings()[:, None], torch.zeros(1, 1, EMBED)], dim=0)
    head.cls_embed = cls.permute(2, 0, 1).contiguous()
    return model


def run(model, modules, images):
    mean = torch.tensor([123.675, 116.28, 103.53]).view(1, 3, 1, 1)
    std = torch.tensor([58.395, 57.12, 57.375]).view(1, 3, 1, 1)
    captured = {"logit_inputs": [], "masks": [], "fused": [], "embedding": []}
    head = model.mask_decoder
    forward_logit, decoder_forward, inference = head.forward_logit, head.forward, model.open_voc_inference
    neck_forward = model.neck.forward

    def logit(features):
        captured["logit_inputs"].append(features)
        return forward_logit(features)

    def decode(*args, **kwargs):
        result = decoder_forward(*args, **kwargs)
        captured["masks"].append(result[0])
        return result

    def fuse(*args, **kwargs):
        result = inference(*args, **kwargs)
        captured["fused"].append(result)
        return result

    def neck(features):
        out = neck_forward(features)
        captured["embedding"].append(out)
        return out

    head.forward_logit, head.forward, model.open_voc_inference, model.neck.forward = logit, decode, fuse, neck
    outputs = {k: [] for k in ("embedding", "masks", "query", "clip", "valid", "scores", "boxes", "levels")}
    postprocess = sys.modules["seg.models.detectors.ovsam"].postprocess_masks
    for i in range(images.shape[0]):
        for key in captured:
            captured[key].clear()
        h, w = images.shape[2:]
        sample = types.SimpleNamespace(gt_instances=InstanceData(bboxes=torch.tensor([[0.0, 0.0, w, h]])),
                                       batch_input_shape=(IMAGE, IMAGE), img_shape=(h, w), ori_shape=(h, w))
        with torch.no_grad():
            model.predict((images[i:i + 1] - mean) / std, [sample])
        low = captured["masks"][0]
        masks = postprocess(low, (IMAGE, IMAGE), (h, w), (h, w))
        query, clip = captured["logit_inputs"]
        fused = captured["fused"][0][:, 0]                                         # [1, K + 1]
        top = F.interpolate(low, size=(IMAGE // 32, IMAGE // 32), mode="bilinear", align_corners=False)
        probabilities = fused.softmax(-1)[:, :-1]
        scores = torch.log(probabilities[:, :, None, None] * masks.sigmoid() + 1e-8)
        box = sys.modules["mmdet.structures.mask"].mask2bbox(low.sigmoid()[:, 0] > 0.5) * 4
        scale = torch.sqrt((box[:, 2] - box[:, 0]) * (box[:, 3] - box[:, 1]))
        outputs["embedding"].append(captured["embedding"][0])
        outputs["masks"].append(masks)
        outputs["query"].append(query[:, 0])
        outputs["clip"].append(clip[:, 0])
        outputs["valid"].append(bool((top > 0).any()))
        outputs["scores"].append(scores)
        outputs["boxes"].append([float(v) for v in box[0]])
        outputs["levels"].append(int(torch.floor(torch.log2(scale / 56 + 1e-6)).clamp(0, 3)[0]))
    return outputs


def main():
    args = _fixture.parse_args(__doc__.splitlines()[0])
    torch.set_default_dtype(torch.float64)
    modules = install_shims()
    model = build(modules)
    images = 255.0 * sample_input([2, 3, IMAGE, IMAGE])
    out = run(model, modules, images)
    data = {"generator": "tools/reference-data/ovsam_reference.py", "ovsam_commit": OVSAM_COMMIT, "mmdet_commit": MMDET_COMMIT,
            "sample_stride": SAMPLE_STRIDE, "gains": GAINS, "image_size": IMAGE, "class_names": ",".join(CLASSES),
            "parameter_count": sum(p.numel() for p in model.parameters()),
            "valid": [int(v) for v in out["valid"]], "gen_boxes": out["boxes"], "roi_levels": out["levels"], "cases": {}}
    for key in ("embedding", "masks", "query", "clip", "scores"):
        data["cases"][key] = record(torch.cat(out[key], 0), SAMPLE_STRIDE)
    # The query and CLIP embeddings are small: every value.
    data["embeddings"] = {key: record(torch.cat(out[key], 0), 1) for key in ("query", "clip")}
    print({k: data[k] for k in ("parameter_count", "valid", "gen_boxes", "roi_levels")})
    for key, case in data["cases"].items():
        print(key, case["shape"], case["abs_sum"], len(case["samples"]))
    finish(args, FIXTURE, data)


if __name__ == "__main__":
    main()
