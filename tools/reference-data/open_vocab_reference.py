"""SAN, CAT-Seg, SED and Mask-Adapter references (OpenVocabularyArchitectureTests): the official modules, run in float64.

Each model is built from its repository's own source files at the commit pinned below, with small configurations that
keep every architectural element of the published ones, and every floating-point parameter is filled from
_segmentation_reference.value(name) under the checkpoint's own state-dict name (the C# test regenerates the same values
by name). detectron2 and fvcore are not installed: the files import them only for registries, configs and the Conv2d /
ShapeSpec / CNNBlockBase / ImageList / sem_seg_postprocess helpers, which are replaced by the small shims below
(detectron2's own semantics: Conv2d is nn.Conv2d, ImageList pads to the size divisibility, sem_seg_postprocess crops and
resizes bilinearly). The text towers are not run: every model takes the class text embeddings as a fixed table
(normalize(uniform("text.embeddings")) [K, P, D]), as the models' caches hold them.

SAN: MendelXu/SAN san/model/{san.py, layers.py, attn_helper.py, side_adapter/*.py, clip_utils/*.py} and the CLIP ViT of
open_clip 2.16.0 (src/open_clip/transformer.py, the version SAN's requirements pin), with timm's VisionTransformer for
the side adapter as SAN's timm_wrapper builds it. Tiny configuration: CLIP width 32, 4 blocks, 2 heads, patch 8,
pretraining grid 6 x 6 (resized bicubically to the 4 x 4 grid of the half-resolution input), QuickGELU;
FEATURE_LAST_LAYER_IDX 3 and FUSION_MAP 0->0, 1->1, 2->2, 3->3; a side adapter of width 24, 4 blocks, 2 heads, patch 8
at 64 x 64 (an 8 x 8 grid, so the attention biases are max-pooled to CLIP's 4 x 4), 5 queries, DEEP_SUPERVISION_IDXS
3 and 4, a 16-channel 3-layer MLP mask decoder with the rescaled bias; REC_CROSS_ATTN False, SOS_TOKEN_FORMAT
cls_token, REC_DOWNSAMPLE_METHOD max; the LearnableBgOvClassifier's cache holds the text table. The official SAN.forward
runs in eval mode (pixel mean 0 and std 1, so the images go in as given) for the semantic map; the masks and class
logits of both supervised side outputs come from the same modules in training mode, as SAN.forward computes them.

CAT-Seg: KU-CVLAB/CAT-Seg cat_seg/third_party/model_vpt.py (the CLIP ViT clip.py builds, with forward_dense) and
cat_seg/modeling/transformer/model.py (Aggregator). cat_seg_model.py / cat_seg_head.py / cat_seg_predictor.py hard-code
the 24 x 24 grid and ViT-B widths, so their few glue lines are reproduced below with the tiny grid: the dense CLIP
embeddings, the forward hooks on blocks layer_indexes, upsample1 / upsample2, the reversed guidance list, and the
Aggregator call. Tiny configuration: CLIP width 32, 4 blocks, 2 heads, patch 8, input resolution 48 (pretraining grid
6, resized to the 4 x 4 grid of the 32 x 32 CLIP input), layer_indexes 1 and 2; aggregator hidden 16, text and
appearance guidance 8, decoder dims 16, 16, decoder guidance dims 8, 8 and projections 4, 4, two layers, 2 heads,
pooling 2, window 2 (shift 1), pad_len 4. Cases: 3 classes on two images (the class sequence padded to 4), and 6
classes on two images (each image keeps its own 4 highest-cost classes, the rest -100). CLIP's LayerNorm casts to float32 for fp16; the
cast is dropped (nn.LayerNorm.forward) so the run stays in float64.

SED: xb534/SED sed/modeling/transformer/{model.py, convnext.py} (Aggregator) and its vendored
open_clip/src/open_clip/timm_model.py (TimmModel with the dense forward) over timm's ConvNeXt, built as open_clip's
convnext_base_w_320 config builds it (linear head, avg pool reset) with the trunk shrunk to dims 8, 16, 24, 32 and
depths 1, 1, 2, 1. sed_predictor.py's glue (the reversed guidance list, the repeated text) is reproduced. Decoder as
configs/convnextB_768.yaml (no text guidance, kernels 9, 9, 9, 80 prompt channels for the "imagenet" ensemble) with
hidden 16, decoder dims 16, 16, 16, decoder guidance projections 4, 4, 4 (decoder guidance dims 24, 16, 8 from the
trunk; the predictor leaves decoder_corr_guidance_dims at its default (80, 32, 16), which is (prompts, projections[0],
projections[1]) at the published sizes, so the tiny decoder passes (80, 4, 4)), 2 heads, pooling 2, at CLIP resolution 128 from 96 x 96 images (resized bilinearly, as SED.forward does).
FAST_INFERENCE False (the paper setting): the prediction and the three auxiliary maps.

Mask-Adapter: hustvl/MaskAdapter mask_adapter/modeling/meta_arch/{mask_adapter_head.py, convnext.py} (MASKAdapterHead),
mask_adapter/modeling/backbone/clip.py (the CLIP backbone's feature extraction and visual_prediction_forward) and
mask_adapter/mask_adapter.py (visual_prediction_forward_convnext_2d and get_classification_logits) over open_clip 2.16.0's
TimmModel (src/open_clip/timm_model.py), built as convnext_large_d_320 (MLP head) with the trunk shrunk to dims 8, 16,
24, 32 and depths 1, 1, 2, 1 (the joint width stays 768, which MASKAdapterHead derives from the model name). The pooling lines of MaskAdapter.forward are reproduced. Adapter: MASK_IN_CHANNELS 4,
NUM_CHANNELS 16, NUM_OUTPUT_MAPS 2 (three ConvNeXt blocks, as published); 3 soft masks per image at 32 x 32 on two
128 x 128 images, 3 classes (one synonym each) and the void embedding, logit scale exp(2.5). The head's masks.float()
cast is pointed at float64 for the run.

Default: verify the fixture; --write: regenerate tests/AiDotNet.Tests/ComputerVision/ReferenceData/open_vocab_reference.json.
"""
import math
import os
import sys
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _fixture  # noqa: E402
import _segmentation_reference as ref  # noqa: E402

RELATIVE = "tests/AiDotNet.Tests/ComputerVision/ReferenceData/open_vocab_reference.json"
SAN_REPO, SAN_COMMIT = "MendelXu/SAN", "e19262d1a23992fc2cef934d6756b89ff50fe5c3"
CATSEG_REPO, CATSEG_COMMIT = "KU-CVLAB/CAT-Seg", "6d3a188af95165147fe2f34a8237fa7d2633e784"
SED_REPO, SED_COMMIT = "xb534/SED", "db20d93c0ec8b0ce7fae267a10f826dfc7da15f5"
MASK_ADAPTER_REPO, MASK_ADAPTER_COMMIT = "hustvl/MaskAdapter", "c0516d8a548d90055c3dca7f2a9b4281a4da842f"
OPEN_CLIP_REPO, OPEN_CLIP_COMMIT = "mlfoundations/open_clip", "37b729bc69068daa7e860fb7dbcf1ef1d03a4185"  # v2.16.0
SAMPLE_STRIDE = 11


# ---------------------------------------------------------------- import shims

class _Any:
    """Any detectron2 name the reference files import for code paths these references never run (registries,
    configs, logging): a decorator applied to a class or function returns it unchanged."""

    def __init__(self, *args, **kwargs):
        pass

    def __call__(self, *args, **kwargs):
        if len(args) == 1 and not kwargs and callable(args[0]):
            return args[0]
        return _Any()

    def __getattr__(self, name):
        return _Any()


class _StubModule(types.ModuleType):
    def __getattr__(self, name):
        if name.startswith("__"):
            raise AttributeError(name)
        return _Any()


class _CNNBlockBase(nn.Module):
    def __init__(self, in_channels, out_channels, stride):
        super().__init__()
        self.in_channels, self.out_channels, self.stride = in_channels, out_channels, stride


class _Conv2d(nn.Conv2d):
    """detectron2.layers.Conv2d without norm or activation: nn.Conv2d."""

    def __init__(self, *args, norm=None, activation=None, **kwargs):
        super().__init__(*args, **kwargs)
        assert norm is None and activation is None


class _ShapeSpec:
    def __init__(self, channels=None, height=None, width=None, stride=None):
        self.channels, self.height, self.width, self.stride = channels, height, width, stride


class _ImageList:
    """detectron2's ImageList.from_tensors: zero-pads every image to the largest size rounded up to the divisibility."""

    def __init__(self, tensor, image_sizes):
        self.tensor, self.image_sizes = tensor, image_sizes

    @staticmethod
    def from_tensors(tensors, size_divisibility=0, pad_value=0.0):
        sizes = [tuple(t.shape[-2:]) for t in tensors]
        h, w = max(s[0] for s in sizes), max(s[1] for s in sizes)
        if size_divisibility > 1:
            h, w = (h + size_divisibility - 1) // size_divisibility * size_divisibility, (w + size_divisibility - 1) // size_divisibility * size_divisibility
        batch = tensors[0].new_full((len(tensors), tensors[0].shape[0], h, w), pad_value)
        for i, t in enumerate(tensors):
            batch[i, :, :t.shape[-2], :t.shape[-1]].copy_(t)
        return _ImageList(batch, sizes)


def _sem_seg_postprocess(result, img_size, output_height, output_width):
    """detectron2.modeling.postprocessing.sem_seg_postprocess."""
    result = result[:, : img_size[0], : img_size[1]].expand(1, -1, -1, -1)
    return F.interpolate(result, size=(output_height, output_width), mode="bilinear", align_corners=False)[0]


def _module(name, stub=True, **attributes):
    module = _StubModule(name) if stub else types.ModuleType(name)
    module.__path__ = []
    module.__dict__.update(attributes)
    sys.modules[name] = module
    return module


def install_shims():
    for name in ("detectron2", "detectron2.config", "detectron2.data", "detectron2.utils", "detectron2.utils.logger",
                 "detectron2.utils.registry", "detectron2.utils.comm", "detectron2.modeling.backbone", "fvcore", "fvcore.nn"):
        _module(name)
    _module("detectron2.layers", CNNBlockBase=_CNNBlockBase, Conv2d=_Conv2d, ShapeSpec=_ShapeSpec, get_norm=_Any())
    _module("detectron2.modeling", Backbone=nn.Module, ShapeSpec=_ShapeSpec)
    _module("detectron2.modeling.postprocessing", sem_seg_postprocess=_sem_seg_postprocess)
    _module("detectron2.structures", ImageList=_ImageList)
    _module("detectron2.utils.memory", retry_if_cuda_oom=lambda f: f)
    _module("fvcore.nn.weight_init", stub=False, c2_xavier_fill=lambda m: None, c2_msra_fill=lambda m: None)


def package(name, directory):
    """A package whose submodules are imported from a downloaded directory, without running its __init__.py."""
    module = types.ModuleType(name)
    module.__path__ = [directory]
    sys.modules[name] = module
    return module


def fetch_tree(repository, commit, paths, cache):
    root = None
    for path in paths:
        local = ref.fetch(repository, commit, path, cache)
        root = local[: len(local) - len(path)]
    return root.rstrip("/\\")


def import_module(name):
    import importlib
    return importlib.import_module(name)


def parameter_count(*modules):
    seen, total = set(), 0
    for module in modules:
        for p in module.parameters():
            if id(p) not in seen:
                seen.add(id(p))
                total += p.numel()
    return total


def text_table(classes, prompts, dim):
    return F.normalize(ref.uniform("text.embeddings", classes * prompts * dim).reshape(classes, prompts, dim), dim=-1)


def record(x):
    return ref.record(x, SAMPLE_STRIDE)


# ---------------------------------------------------------------- SAN

def san_case():
    root = fetch_tree(SAN_REPO, SAN_COMMIT, [
        "san/model/san.py", "san/model/layers.py", "san/model/attn_helper.py", "san/model/criterion.py",
        "san/model/matcher.py", "san/model/side_adapter/__init__.py", "san/model/side_adapter/side_adapter.py",
        "san/model/side_adapter/timm_wrapper.py", "san/model/clip_utils/__init__.py", "san/model/clip_utils/utils.py",
        "san/model/clip_utils/visual.py", "san/model/clip_utils/classifier.py"], "san")
    oc_root = fetch_tree(OPEN_CLIP_REPO, OPEN_CLIP_COMMIT, ["src/open_clip/transformer.py", "src/open_clip/utils.py",
                                                             "src/open_clip/timm_model.py"], "open-clip")
    package("open_clip", os.path.join(oc_root, "src", "open_clip"))
    _module("open_clip.model", CLIP=nn.Module)
    _module("open_clip.tokenizer")
    sys.modules["open_clip"].tokenizer = sys.modules["open_clip.tokenizer"]
    transformer = import_module("open_clip.transformer")
    package("san", os.path.join(root, "san"))
    package("san.model", os.path.join(root, "san", "model"))
    sys.modules["san.model.criterion"] = _StubModule("san.model.criterion")
    sys.modules["san.model.matcher"] = _StubModule("san.model.matcher")
    side = import_module("san.model.side_adapter.side_adapter")
    timm_wrapper = import_module("san.model.side_adapter.timm_wrapper")
    layers = import_module("san.model.layers")
    visual = import_module("san.model.clip_utils.visual")
    classifier = import_module("san.model.clip_utils.classifier")
    san = import_module("san.model.san")

    width, clip_layers, heads, patch, grid, out_dim = 32, 4, 2, 8, 6, 16
    last, side_width, side_depth, side_heads, side_patch, size, queries, decoder = 3, 24, 4, 2, 8, 64, 5, 16
    classes = 3
    clip = transformer.VisionTransformer(image_size=grid * patch, patch_size=patch, width=width, layers=clip_layers,
                                         heads=heads, mlp_ratio=4.0, output_dim=out_dim, act_layer=transformer.QuickGELU)
    extractor = visual.FeatureExtractor(clip, last_layer_idx=last, frozen_exclude=["positional_embedding"])
    rec_head = visual.RecWithAttnbiasHead(clip, first_layer_idx=last, frozen_exclude=[], sos_token_format="cls_token",
                                          sos_token_num=queries, cross_attn=False, downsample_method="max")
    vit = timm_wrapper._create_vision_transformer("vit_tiny_patch16_224_in21k", pretrained=False, patch_size=side_patch,
                                                  embed_dim=side_width, depth=side_depth, num_heads=side_heads, img_size=size,
                                                  drop_path_rate=0.0, fc_norm=False, num_classes=0,
                                                  embed_layer=timm_wrapper.PatchEmbed)
    fusion_map = {0: 0, 1: 1, 2: 2, 3: 3}  # FUSION_MAP "0->0", "1->1", "2->2", "3->3" (side block -> CLIP output)
    adapter = side.RegionwiseSideAdapterNetwork(
        vit_model=vit,
        fusion_layers=nn.ModuleDict({f"layer_{t}": layers.build_fusion_layer("add", width, side_width) for t, s in fusion_map.items()}),
        mask_decoder=side.MLPMaskDecoder(in_channels=side_width, total_heads=heads, total_layers=1, embed_channels=decoder,
                                         mlp_channels=decoder, mlp_num_layers=3, rescale_attn_bias=True),
        num_queries=queries, fusion_map=fusion_map, deep_supervision_idxs=[side_depth - 1, side_depth])
    text_model = nn.Module()
    text_model.text_projection = nn.Parameter(torch.zeros(out_dim, out_dim))  # bg_embed is [1, shape[0]]
    text_model.logit_scale = nn.Parameter(torch.tensor(0.0))
    ov = classifier.LearnableBgOvClassifier(text_model, templates=["a photo of a {}."])
    model = san.SAN(clip_visual_extractor=extractor, clip_rec_head=rec_head, side_adapter_network=adapter,
                    ov_classifier=ov, criterion=None, size_divisibility=32, asymetric_input=True, clip_resolution=0.5,
                    pixel_mean=[0.0, 0.0, 0.0], pixel_std=[1.0, 1.0, 1.0], sem_seg_postprocess_before_inference=True)
    ref.fill(model, skip=("ov_classifier.text_projection", "ov_classifier.logit_scale", "pixel_"))
    logit_scale = 2.0
    with torch.no_grad():
        ov.logit_scale.fill_(logit_scale)
    names = [f"class{k}" for k in range(classes)]
    text = text_table(classes, 1, out_dim)[:, 0]
    ov.cache.update(dict(zip(names, text)))
    model.eval()

    images = ref.sample_input([2, 3, size, size])
    with torch.no_grad():
        semseg = torch.stack([r["sem_seg"] for r in model([{"image": im, "vocabulary": names, "height": size, "width": size}
                                                           for im in images])])
        # SAN.forward's lines up to the class logits, with the side adapter in training mode for every supervised output.
        weight = ov.logit_scale.exp() * ov.get_classifier_by_vocabulary(names)
        clip_input = F.interpolate(images, scale_factor=0.5, mode="bilinear")
        features = extractor(clip_input)
        adapter.train()
        mask_preds, attn_biases = adapter(images, features)
        adapter.eval()
        logits = [torch.einsum("bqc,nc->bqn", rec_head(features, b, normalize=True), weight) for b in attn_biases]
    params = parameter_count(extractor, rec_head, adapter) + ov.bg_embed.numel()
    print("SAN", params, list(semseg.shape))
    return {
        "config": {"clip_width": width, "clip_layers": clip_layers, "clip_heads": heads, "clip_patch": patch,
                   "position_grid": grid, "output_dim": out_dim, "feature_last_layer": last, "side_width": side_width,
                   "side_depth": side_depth, "side_heads": side_heads, "side_patch": side_patch, "image_size": size,
                   "queries": queries, "decoder_channels": decoder, "classes": classes},
        "parameter_count": params,
        "logit_scale": float(math.exp(logit_scale)),
        "semantic": record(semseg),
        "masks": [record(m) for m in mask_preds],
        "class_logits": [record(l) for l in logits],
    }


# ---------------------------------------------------------------- CAT-Seg

def catseg_cases():
    root = fetch_tree(CATSEG_REPO, CATSEG_COMMIT, ["cat_seg/third_party/model_vpt.py",
                                                   "cat_seg/modeling/transformer/model.py"], "catseg")
    vpt = ref.import_file("catseg_model_vpt", os.path.join(root, "cat_seg", "third_party", "model_vpt.py"))
    vpt.LayerNorm.forward = nn.LayerNorm.forward  # the fp16 guard's float32 cast, dropped to stay in float64
    agg = ref.import_file("catseg_model", os.path.join(root, "cat_seg", "modeling", "transformer", "model.py"))

    width, layers, heads, patch, pretrain, out_dim, resolution = 32, 4, 2, 8, 48, 16, 32
    layer_indexes, hidden, text_guidance, appearance, pad_len = [1, 2], 16, 8, 8, 4
    decoder_dims, guidance_dims, guidance_proj = (16, 16), (8, 8), (4, 4)
    grid = resolution // patch

    def build():
        visual = vpt.VisualTransformer(input_resolution=pretrain, patch_size=patch, width=width, layers=layers, heads=heads,
                                       output_dim=out_dim, prompt_depth=0, prompt_length=0)
        aggregator = agg.Aggregator(text_guidance_dim=out_dim, text_guidance_proj_dim=text_guidance,
                                    appearance_guidance_dim=out_dim, appearance_guidance_proj_dim=appearance,
                                    decoder_dims=decoder_dims, decoder_guidance_dims=guidance_dims,
                                    decoder_guidance_proj_dims=guidance_proj, num_layers=2, nheads=heads, hidden_dim=hidden,
                                    pooling_size=(2, 2), feature_resolution=(grid, grid), window_size=2,
                                    attention_type="linear", prompt_channel=1, pad_len=pad_len)
        # The checkpoint's names: CATSeg.upsample1/2, sem_seg_head.predictor.{clip_model.visual, transformer}.
        model = nn.Module()
        model.upsample1 = nn.ConvTranspose2d(width, guidance_dims[0], kernel_size=2, stride=2)
        model.upsample2 = nn.ConvTranspose2d(width, guidance_dims[1], kernel_size=4, stride=4)
        model.sem_seg_head = nn.Module()
        model.sem_seg_head.predictor = nn.Module()
        model.sem_seg_head.predictor.clip_model = nn.Module()
        model.sem_seg_head.predictor.clip_model.visual = visual
        model.sem_seg_head.predictor.transformer = aggregator
        # Shifted-window masks describe the window geometry. Swin registers them as
        # floating-point buffers, but they must retain the constructor's 0 and -100.
        masks = tuple(key for key, _ in model.named_buffers() if key.endswith(".attn_mask"))
        if len(masks) != len(aggregator.layers):
            raise ValueError("Expected one shifted-window mask per CAT-Seg layer")
        ref.fill(model, skip=masks)
        return model.eval()

    def run(model, images, text):
        visual, aggregator = model.sem_seg_head.predictor.clip_model.visual, model.sem_seg_head.predictor.transformer
        hooked = []
        handles = [visual.transformer.resblocks[l].register_forward_hook(lambda m, _, o: hooked.append(o)) for l in layer_indexes]
        with torch.no_grad():
            # CATSeg.forward, with the grid in place of the hard-coded 24.
            clip_images = F.interpolate(images, size=(resolution, resolution), mode="bilinear", align_corners=False)
            clip_features = visual(clip_images, dense=True)
            res3 = clip_features[:, 1:, :].permute(0, 2, 1).reshape(images.shape[0], -1, grid, grid)
            res4 = model.upsample1(hooked[0][1:, :, :].permute(1, 2, 0).reshape(images.shape[0], -1, grid, grid))
            res5 = model.upsample2(hooked[1][1:, :, :].permute(1, 2, 0).reshape(images.shape[0], -1, grid, grid))
            features = {"res5": res5, "res4": res4, "res3": res3}
            # CATSegHead.forward and CATSegPredictor.forward.
            img_feat = res3
            vis = [features[k] for k in features.keys()][::-1]
            out = aggregator(img_feat, text.repeat(images.shape[0], 1, 1, 1), vis)
        for h in handles:
            h.remove()
        return out

    model = build()
    params = parameter_count(model)
    cases = {}
    for name, batch, classes in (("padded", 2, 3), ("truncated", 2, 6)):
        images = ref.sample_input([batch, 3, 40, 40])
        logits = run(model, images, text_table(classes, 1, out_dim))
        print("CATSeg", name, list(logits.shape))
        cases[name] = {"batch": batch, "classes": classes, "image_size": 40, "logits": record(logits)}
    return {
        "config": {"clip_width": width, "clip_layers": layers, "clip_heads": heads, "clip_patch": patch,
                   "position_grid": pretrain // patch, "output_dim": out_dim, "clip_resolution": resolution,
                   "guidance_layers": layer_indexes, "hidden": hidden, "text_guidance": text_guidance,
                   "appearance_guidance": appearance, "decoder_dims": list(decoder_dims),
                   "decoder_guidance_dims": list(guidance_dims), "decoder_guidance_proj_dims": list(guidance_proj),
                   "layers": 2, "heads": heads, "pooling": 2, "window": 2, "pad_length": pad_len},
        "parameter_count": params,
        "cases": cases,
    }


# ---------------------------------------------------------------- ConvNeXt CLIP towers (SED, Mask-Adapter)

DIMS, DEPTHS = (8, 16, 24, 32), (1, 1, 2, 1)


class _TinyTimm:
    """timm with the ConvNeXt trunk's depths and widths shrunk; everything else is timm's."""

    def __init__(self, timm):
        self._timm = timm

    def create_model(self, name, **kwargs):
        return self._timm.create_model(name, depths=DEPTHS, dims=DIMS, **kwargs)

    def __getattr__(self, name):
        return getattr(self._timm, name)


def sed_case():
    root = fetch_tree(SED_REPO, SED_COMMIT, ["sed/modeling/transformer/model.py", "sed/modeling/transformer/convnext.py",
                                             "open_clip/src/open_clip/timm_model.py", "open_clip/src/open_clip/utils.py"], "sed")
    package("sed_open_clip", os.path.join(root, "open_clip", "src", "open_clip"))
    timm_model = import_module("sed_open_clip.timm_model")
    timm_model.timm = _TinyTimm(timm_model.timm)
    package("sed_transformer", os.path.join(root, "sed", "modeling", "transformer"))
    agg = import_module("sed_transformer.model")

    out_dim, resolution, prompts, hidden, heads = 16, 128, 80, 16, 2
    decoder_dims, proj_dims, kernels, classes = (16, 16, 16), (4, 4, 4), (9, 9, 9), 3
    # open_clip's convnext_base_w_320 vision config: timm convnext_base, pool "", linear projection, drop path 0.1.
    visual = timm_model.TimmModel("convnext_base", embed_dim=out_dim, image_size=320, pool="", proj="linear",
                                  proj_bias=False, drop=0.0, drop_path=0.1, pretrained=False)
    aggregator = agg.Aggregator(text_guidance_dim=0, text_guidance_proj_dim=0, appearance_guidance_dim=DIMS[3],
                                appearance_guidance_proj_dim=128, decoder_dims=decoder_dims,
                                decoder_guidance_dims=(DIMS[2], DIMS[1], DIMS[0]), decoder_guidance_proj_dims=proj_dims,
                                # The default (80, 32, 16) is (prompts, proj_dims[0], proj_dims[1]) at the published sizes.
                                decoder_corr_guidance_dims=(prompts, proj_dims[0], proj_dims[1]),
                                num_layers=2, nheads=heads, hidden_dim=hidden, pooling_size=(2, 2),
                                feature_resolution=(resolution // 32, resolution // 32), window_size=12,
                                attention_type="linear", prompt_channel=prompts, cnext_type="V1", kernel_size=kernels,
                                fast_inference=False, topK=1)
    model = nn.Module()
    model.sem_seg_head = nn.Module()
    model.sem_seg_head.predictor = nn.Module()
    model.sem_seg_head.predictor.clip_model = nn.Module()
    model.sem_seg_head.predictor.clip_model.visual = visual
    model.sem_seg_head.predictor.transformer = aggregator
    ref.fill(model)
    model.eval()
    text = text_table(classes, prompts, out_dim)
    images = ref.sample_input([2, 3, 96, 96])
    with torch.no_grad():
        # SED.forward (pixel normalization aside) and SEDPredictor.forward.
        clip_images = F.interpolate(images, size=(resolution, resolution), mode="bilinear", align_corners=False)
        clip_features = visual(clip_images, dense=True)
        clip_vis_dense = clip_features["clip_vis_dense"]
        fusion = {k: v.clone().detach() for k, v in clip_features.items() if k in ["res2", "res3", "res4", "res5"]}
        vis = [fusion[k] for k in fusion.keys()][::-1]
        outputs = aggregator(clip_vis_dense, text.repeat(images.shape[0], 1, 1, 1), vis, torch.tensor(0.0))
    params = parameter_count(visual, aggregator)
    print("SED", params, [list(o.shape) for o in outputs])
    return {
        "config": {"dims": list(DIMS), "depths": list(DEPTHS), "output_dim": out_dim, "clip_resolution": resolution,
                   "prompts": prompts, "hidden": hidden, "decoder_dims": list(decoder_dims),
                   "decoder_guidance_proj_dims": list(proj_dims), "heads": heads, "pooling": 2, "kernel_sizes": list(kernels),
                   "classes": classes, "image_size": 96},
        "parameter_count": params,
        "decoder_parameter_count": parameter_count(aggregator),
        "outputs": [record(o) for o in outputs],
    }


def mask_adapter_case():
    root = fetch_tree(MASK_ADAPTER_REPO, MASK_ADAPTER_COMMIT, [
        "mask_adapter/mask_adapter.py", "mask_adapter/modeling/meta_arch/mask_adapter_head.py",
        "mask_adapter/modeling/meta_arch/convnext.py", "mask_adapter/modeling/backbone/clip.py",
        "mask_adapter/modeling/maft/content_dependent_transfer.py"], "mask-adapter")
    oc_root = fetch_tree(OPEN_CLIP_REPO, OPEN_CLIP_COMMIT, ["src/open_clip/timm_model.py", "src/open_clip/utils.py"], "open-clip")
    package("oc216", os.path.join(oc_root, "src", "open_clip"))
    timm_model = import_module("oc216.timm_model")
    timm_model.timm = _TinyTimm(timm_model.timm)
    if "open_clip" not in sys.modules:
        _module("open_clip")
    package("mask_adapter", os.path.join(root, "mask_adapter"))
    package("mask_adapter.modeling", os.path.join(root, "mask_adapter", "modeling"))
    head = import_module("mask_adapter.modeling.meta_arch.mask_adapter_head")
    backbone = import_module("mask_adapter.modeling.backbone.clip")
    meta = import_module("mask_adapter.mask_adapter")

    # The joint width stays ConvNeXt-L's 768: MASKAdapterHead derives its CLIP width from the model name.
    out_dim, resolution, mask_in, channels, maps, classes, masks_n = 768, 128, 4, 16, 2, 3, 3
    # open_clip's convnext_large_d_320 vision config: timm convnext_large, pool "", MLP projection, drop path 0.1.
    visual = timm_model.TimmModel("convnext_large", embed_dim=out_dim, image_size=320, pool="", proj="mlp",
                                  proj_bias=False, drop=0.0, drop_path=0.1, pretrained=False)
    adapter = head.MASKAdapterHead("convnext_large_d_320", mask_in, channels, False, maps)
    model = nn.Module()
    model.backbone = nn.Module()
    model.backbone.clip_model = nn.Module()
    model.backbone.clip_model.visual = visual
    model.mask_adapter = adapter
    model.void_embedding = nn.Embedding(1, out_dim)
    ref.fill(model)
    model.eval()
    logit_scale = torch.tensor(2.5)
    text = text_table(classes, 1, out_dim)[:, 0]
    images = ref.sample_input([2, 3, resolution, resolution])
    i = torch.arange(2 * masks_n * 32 * 32, dtype=torch.float64)
    masks = (0.5 + 0.5 * torch.cos(0.37 * i + 0.1 * (i // 32))).reshape(2, masks_n, 32, 32)
    clip_backbone = types.SimpleNamespace(clip_model=model.backbone.clip_model)
    with torch.no_grad():
        features = backbone.CLIP.extract_features_convnext(clip_backbone, images)
        clip_feature = features["clip_vis_dense"]
        text_classifier = torch.cat([text, F.normalize(model.void_embedding.weight, dim=-1)], dim=0)
        this = types.SimpleNamespace(backbone=clip_backbone)
        clip_vis_dense = meta.MASK_Adapter.visual_prediction_forward_convnext_2d(this, clip_feature)
        # MaskAdapter.forward's evaluation lines. MASKAdapterHead casts the masks with .float(); it is pointed at float64.
        float32 = torch.Tensor.float
        torch.Tensor.float = lambda self, *a, **k: self.to(torch.float64)
        try:
            outputs = adapter(clip_vis_dense, masks)
        finally:
            torch.Tensor.float = float32
        maps_for_pooling = F.interpolate(outputs, size=clip_vis_dense.shape[-2:], mode="bilinear", align_corners=False)
        B, C = clip_feature.size(0), clip_feature.size(1)
        N = maps_for_pooling.size(1)
        num_instances = N // maps
        maps_for_pooling = F.softmax(F.logsigmoid(maps_for_pooling).view(B, N, -1), dim=-1)
        pooled = torch.bmm(maps_for_pooling, clip_feature.view(B, C, -1).permute(0, 2, 1))
        pooled = backbone.CLIP.visual_prediction_forward_convnext(clip_backbone, pooled, None)
        pooled = pooled.reshape(B, num_instances, maps, -1).mean(dim=-2).contiguous()
        logits = meta.get_classification_logits(pooled, text_classifier, logit_scale, [1] * classes)
    params = parameter_count(visual, adapter)
    print("MaskAdapter", params, list(logits.shape))
    return {
        "config": {"dims": list(DIMS), "depths": list(DEPTHS), "output_dim": out_dim, "clip_resolution": resolution,
                   "mask_in_channels": mask_in, "channels": channels, "output_maps": maps, "classes": classes,
                   "masks": masks_n, "mask_size": 32},
        "parameter_count": params,
        "logit_scale": float(torch.clamp(logit_scale.exp(), max=100)),
        "dense": record(clip_vis_dense),
        "logits": record(logits),
    }


def main():
    args = _fixture.parse_args(__doc__.splitlines()[0])
    torch.set_default_dtype(torch.float64)
    install_shims()
    data = {
        "generator": "tools/reference-data/open_vocab_reference.py",
        "sample_stride": SAMPLE_STRIDE,
        "san": san_case(),
        "catseg": catseg_cases(),
        "sed": sed_case(),
        "mask_adapter": mask_adapter_case(),
    }
    ref.finish(args, RELATIVE, data)


if __name__ == "__main__":
    main()
