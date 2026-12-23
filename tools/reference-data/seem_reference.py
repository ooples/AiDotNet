"""SEEM and BiomedParse reference (SeemFamilyArchitectureTests): the official X-Decoder / SEEM modules.

SEEM: UX-Decoder/Segment-Everything-Everywhere-All-At-Once at SEEM_COMMIT below - modeling/vision/backbone/focal_dw.py
(the Focal-T backbone of focalt_unicl_lang_v1.yaml), modeling/vision/encoder/transformer_encoder_fpn.py and
transformer_blocks.py (the pixel decoder), modeling/interface/seem_v1.py with modules.py and
prototype/attention_data_struct_seemv1.py (the SEEM decoder), modeling/modules/position_encoding.py and
point_features.py, modeling/utils/interactive.py, attention.py and config.py.

BiomedParse: microsoft/BiomedParse at BIOMEDPARSE_COMMIT below (configs/biomedparse_inference.yaml) - the same files
from that repository, except modeling/vision/backbone/focal.py (Focal-L's block, no depthwise residual convolutions)
and modeling/interface/seem_demo.py with prototype/attention_data_struct_seemdemo.py (its decoder: text tokens
self-attend with the object queries themselves, ATTENTION_ARCH of biomedparse_inference.yaml).

detectron2, fvcore and omegaconf are not installed: small shims stand in for what the files import (detectron2's
Conv2d with its norm and activation, get_norm("GN") = GroupNorm(32), ShapeSpec, the backbone base class). The language
encoder (SEEM's UniCL transformer, BiomedParse's PubMedBERT) is not run: as AiDotNet's network does, the decoder's
lang_encoder holds logit_scale and the class-name embeddings (normalized, the background last), and a text prompt
enters as its token embeddings already in the encoder's output width; lang_proj maps them to the joint space as
LanguageEncoder.forward_language_token does (SEEM case; the BiomedParse case uses a class-embedding table and joint-space
tokens). The reference samples the spatial queries' source object queries at random (Variable.rand_sample); the
generator picks indices i * N // 3, as AiDotNet does. Prompt points are fewer than MAX_SPATIAL_LEN, so the reference
keeps all of them in order.

Small configurations keep every element of the paper configs (stage widths 8, 16, 32, 64; depths 1, 1, 2, 1; focal
levels 3 for SEEM's focal_dw and 4 for BiomedParse's focal; decoder width 32, 4 heads, FFN 64, 6 queries, 3 decoder
layers so every scale is attended, 2 pixel-decoder encoder layers). Every state-dict tensor is filled from the shared
formula (_segmentation_reference.py) by its checkpoint name (backbone.*, sem_seg_head.pixel_decoder.*,
sem_seg_head.predictor.*); the images are 255 * sample_input([1, 3, 64, 96]); float64, eval mode.

Set up the environment as tools/reference-data/README.md ("Segmentation references") describes, then run:
python tools/reference-data/seem_reference.py [--write]
"""
import os
import sys
import types

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _segmentation_reference as ref  # noqa: E402

SEEM_REPO = "UX-Decoder/Segment-Everything-Everywhere-All-At-Once"
SEEM_COMMIT = "7b2e76dbb17d0b7831c6813a921fe2bc8de22926"
BIOMEDPARSE_REPO = "microsoft/BiomedParse"
BIOMEDPARSE_COMMIT = "db5c10782dab2377db4f68bbc03f71c54572e51b"
FIXTURE = "tests/AiDotNet.Tests/ComputerVision/ReferenceData/seem_reference.json"
SAMPLE_STRIDE = 17
HEIGHT, WIDTH = 64, 96
TEXT_DIM = 16
CLASSES = 3
TOKENS = 3


def module(name, **attributes):
    m = types.ModuleType(name)
    m.__path__ = []
    m.__dict__.update(attributes)
    sys.modules[name] = m
    return m


def install_shims():
    """detectron2, fvcore and omegaconf, as far as the downloaded files use them."""
    if "detectron2" in sys.modules:
        return

    class ShapeSpec:
        def __init__(self, channels=None, height=None, width=None, stride=None):
            self.channels, self.height, self.width, self.stride = channels, height, width, stride

    class Conv2d(nn.Conv2d):
        """detectron2.layers.Conv2d: a convolution, then its norm, then its activation."""

        def __init__(self, *args, **kwargs):
            norm = kwargs.pop("norm", None)
            activation = kwargs.pop("activation", None)
            super().__init__(*args, **kwargs)
            self.norm = norm
            self.activation = activation

        def forward(self, x):
            x = F.conv2d(x, self.weight, self.bias, self.stride, self.padding, self.dilation, self.groups)
            if self.norm is not None:
                x = self.norm(x)
            if self.activation is not None:
                x = self.activation(x)
            return x

    def get_norm(norm, out_channels):
        assert norm == "GN"
        return nn.GroupNorm(32, out_channels)

    module("detectron2")
    module("detectron2.layers", Conv2d=Conv2d, DeformConv=None, ShapeSpec=ShapeSpec, get_norm=get_norm, cat=torch.cat,
           shapes_to_tensor=None)
    module("detectron2.modeling", BACKBONE_REGISTRY=None, Backbone=nn.Module, ShapeSpec=ShapeSpec)
    module("detectron2.utils")
    module("detectron2.utils.file_io", PathManager=None)
    module("detectron2.structures", BitMasks=None, Boxes=None)
    module("fvcore")
    module("fvcore.nn")
    module("fvcore.nn.weight_init", c2_xavier_fill=lambda m: None)
    sys.modules["fvcore.nn"].weight_init = sys.modules["fvcore.nn.weight_init"]
    module("omegaconf", DictConfig=dict)


def load_sources(root, repository, commit, backbone_file, decoder_file, struct_file):
    """The downloaded files as the package <root>.modeling, with the registries and package inits replaced."""
    install_shims()
    files = {
        "modeling.utils.config": "modeling/utils/config.py",
        "modeling.utils.interactive": "modeling/utils/interactive.py",
        "modeling.utils.attention": "modeling/utils/attention.py",
        "modeling.modules.position_encoding": "modeling/modules/position_encoding.py",
        "modeling.modules.point_features": "modeling/modules/point_features.py",
        "modeling.vision.encoder.transformer_blocks": "modeling/vision/encoder/transformer_blocks.py",
        "modeling.vision.encoder.transformer_encoder_fpn": "modeling/vision/encoder/transformer_encoder_fpn.py",
        "modeling.vision.backbone.focal": f"modeling/vision/backbone/{backbone_file}.py",
        "modeling.interface.modules": "modeling/interface/modules.py",
        "modeling.interface.prototype.attention": f"modeling/interface/prototype/{struct_file}.py",
        "modeling.interface.decoder": f"modeling/interface/{decoder_file}.py",
    }
    paths = {name: ref.fetch(repository, commit, path, root) for name, path in files.items()}
    for package in ("", ".modeling", ".modeling.vision", ".modeling.vision.backbone", ".modeling.vision.encoder",
                    ".modeling.interface", ".modeling.interface.prototype"):
        module(root + package)
    module(f"{root}.modeling.vision.backbone.build", register_backbone=lambda f: f)
    module(f"{root}.modeling.vision.encoder.build", register_encoder=lambda f: f)
    module(f"{root}.modeling.interface.build", register_decoder=lambda f: f)
    loaded = {}

    def load(name):
        loaded[name] = ref.import_file(f"{root}.{name}", paths[name])
        loaded[name].__package__ = f"{root}.{name.rsplit('.', 1)[0]}"
        return loaded[name]

    utils = module(f"{root}.modeling.utils")
    for name in ("modeling.utils.config", "modeling.utils.interactive", "modeling.utils.attention"):
        utils.__dict__.update({k: v for k, v in vars(load(name)).items() if not k.startswith("_")})
    modules = module(f"{root}.modeling.modules")
    for name in ("modeling.modules.position_encoding", "modeling.modules.point_features"):
        modules.__dict__.update({k: v for k, v in vars(load(name)).items() if not k.startswith("_")})
    sys.modules[f"{root}.modeling.modules"].point_features = loaded["modeling.modules.point_features"]
    for name in ("modeling.vision.encoder.transformer_blocks", "modeling.vision.encoder.transformer_encoder_fpn",
                 "modeling.vision.backbone.focal", "modeling.interface.modules", "modeling.interface.prototype.attention"):
        load(name)
    # The decoders import their attention structure by its file name.
    sys.modules[f"{root}.modeling.interface.prototype.{struct_file}"] = loaded["modeling.interface.prototype.attention"]
    load("modeling.interface.decoder")
    return loaded


def configuration(backbone, focal_levels, decoder, attention_arch):
    return {
        "MODEL": {
            "DIM_PROJ": 32,
            "TEXT": {"CONTEXT_LENGTH": 77},
            "BACKBONE": {"NAME": backbone, "FOCAL": {
                "PRETRAIN_IMG_SIZE": 224, "PATCH_SIZE": 4, "EMBED_DIM": 8, "DEPTHS": [1, 1, 2, 1],
                "FOCAL_LEVELS": [focal_levels] * 4, "FOCAL_WINDOWS": [3, 3, 3, 3], "DROP_PATH_RATE": 0.0, "MLP_RATIO": 4.0,
                "DROP_RATE": 0.0, "PATCH_NORM": True, "USE_CONV_EMBED": True, "SCALING_MODULATOR": True,
                "USE_CHECKPOINT": False, "USE_POSTLN": True, "USE_POSTLN_IN_MODULATION": False, "USE_LAYERSCALE": True,
                "OUT_FEATURES": ["res2", "res3", "res4", "res5"], "OUT_INDICES": [0, 1, 2, 3]}},
            "ENCODER": {"NAME": "transformer_encoder_fpn", "CONVS_DIM": 32, "MASK_DIM": 32, "NORM": "GN",
                        "IN_FEATURES": ["res2", "res3", "res4", "res5"], "TRANSFORMER_ENC_LAYERS": 2},
            "DECODER": {"NAME": decoder, "MASK": {"ENABLED": True}, "HIDDEN_DIM": 32, "NUM_OBJECT_QUERIES": 6,
                        "NHEADS": 4, "DROPOUT": 0.0, "DIM_FEEDFORWARD": 64, "MAX_SPATIAL_LEN": [512, 512, 512, 512],
                        "PRE_NORM": False, "ENFORCE_INPUT_PROJ": False, "DEC_LAYERS": 4},
        },
        "ATTENTION_ARCH": attention_arch,
    }


SEEM_ATTENTION = {  # focalt_unicl_lang_v1.yaml
    "VARIABLE": {"queries": ["object", "grounding", "spatial"], "tokens": ["grounding", "spatial"], "memories": ["spatial"]},
    "SELF_ATTENTION": {
        "queries": {"object": ["queries_object"], "grounding": ["queries_grounding", "tokens_grounding"],
                    "spatial": ["queries_spatial", "tokens_spatial", "memories_spatial"]},
        "tokens": {"grounding": ["queries_grounding", "tokens_grounding"], "spatial": ["tokens_spatial"]},
        "memories": {"spatial": ["memories_spatial"]}},
    "CROSS_ATTENTION": {"queries": {"object": True, "grounding": True, "spatial": True}, "memories": {"spatial": True},
                        "tokens": {"grounding": False, "spatial": False}},
    "MASKING": ["tokens_spatial", "tokens_grounding"],
    "DUPLICATION": {"queries": {"grounding": "queries_object", "spatial": "queries_object"}},
    "SPATIAL_MEMORIES": 32,
    "QUERY_NUMBER": 3,
}

BIOMEDPARSE_ATTENTION = {  # biomedparse_inference.yaml
    "VARIABLE": {"queries": ["object"], "tokens": ["grounding", "spatial", "visual", "audio"]},
    "SELF_ATTENTION": {
        "queries": {"object": ["queries_object", "tokens_grounding", "tokens_spatial", "tokens_visual", "tokens_audio"]},
        "tokens": {"grounding": ["queries_object", "tokens_grounding"], "spatial": ["tokens_spatial"],
                   "visual": ["tokens_visual"], "audio": ["queries_object", "tokens_audio"]}},
    "CROSS_ATTENTION": {"queries": {"object": True},
                        "tokens": {"grounding": False, "spatial": False, "visual": False, "audio": False}},
    "MASKING": ["tokens_spatial", "tokens_grounding", "tokens_visual", "tokens_audio"],
    "DUPLICATION": {"queries": {"grounding": "queries_object", "spatial": "queries_object"}},
    "SPATIAL_MEMORIES": 32,
}


class LanguageStandIn(nn.Module):
    """The parts of LanguageEncoder (modeling/language/vlpencoder.py) the decoder reads: logit_scale, lang_proj and the
    cached default_text_embeddings; compute_similarity is the file's own formula."""

    def __init__(self, text_dim, dim_proj):
        super().__init__()
        self.logit_scale = nn.Parameter(torch.ones([]))
        if text_dim is not None:
            self.lang_proj = nn.Parameter(torch.empty(text_dim, dim_proj))

    def compute_similarity(self, v_emb, name="default", fake=False):
        v_emb = v_emb / (v_emb.norm(dim=-1, keepdim=True) + 1e-7)
        t_emb = getattr(self, "{}_text_embeddings".format(name))
        return self.logit_scale.exp() * v_emb @ t_emb.unsqueeze(0).transpose(1, 2)


class Head(nn.Module):
    def __init__(self, pixel_decoder, predictor):
        super().__init__()
        self.pixel_decoder = pixel_decoder
        self.predictor = predictor


class Model(nn.Module):
    """GeneralizedSEEM's backbone and sem_seg_head, named as the checkpoints name them."""

    def __init__(self, backbone, head):
        super().__init__()
        self.backbone = backbone
        self.sem_seg_head = head


def build(sources, cfg, task_switch, text_dim):
    torch.manual_seed(0)
    backbone = sources["modeling.vision.backbone.focal"].D2FocalNet(cfg["MODEL"], 224)
    shapes = backbone.output_shape()
    pixel_decoder = sources["modeling.vision.encoder.transformer_encoder_fpn"].TransformerEncoderPixelDecoder(cfg, shapes)
    language = LanguageStandIn(text_dim, cfg["MODEL"]["DIM_PROJ"])
    decoder = sources["modeling.interface.decoder"].SEEMDecoder(cfg, 32, language, True, {"task_switch": task_switch})
    model = Model(backbone, Head(pixel_decoder, decoder)).to(torch.float64).eval()
    ref.fill(model)
    return model


def class_text(model, text_dim):
    """The class names' embeddings as the language encoder caches them: normalized, the background last."""
    language = model.sem_seg_head.predictor.lang_encoder
    if text_dim is None:
        table = ref.value("sem_seg_head.predictor.lang_encoder.default_text_embeddings", [CLASSES + 1, 32])
    else:
        table = ref.value("class_text_embeddings", [CLASSES + 1, text_dim]) @ language.lang_proj
    language.default_text_embeddings = table / table.norm(dim=-1, keepdim=True)


def encode(model, images):
    with torch.no_grad():
        pixel_mean = torch.tensor([123.675, 116.28, 103.53], dtype=torch.float64).view(1, 3, 1, 1)
        pixel_std = torch.tensor([58.395, 57.12, 57.375], dtype=torch.float64).view(1, 3, 1, 1)
        features = model.backbone((images - pixel_mean) / pixel_std)
        return features, model.sem_seg_head.pixel_decoder.forward_features(features)


def even_spatial_queries(sources):
    """Variable.rand_sample picks the spatial queries' object queries at random; pick i * N // count instead."""
    variable = sources["modeling.interface.prototype.attention"].Variable

    def pick(self, max_len):
        index = torch.tensor([i * len(self.pos) // max_len for i in range(max_len)])
        self.output, self.pos = self.output[index], self.pos[index]
        return self
    variable.rand_sample = pick


def semantic_log_scores(logits, masks):
    """seem_model_v1's semantic_inference on masks resized bilinearly to the image, as log(score + 1e-8)."""
    masks = F.interpolate(masks, size=(HEIGHT, WIDTH), mode="bilinear", align_corners=False)
    scores = torch.einsum("bqc,bqhw->bchw", F.softmax(logits, dim=-1)[..., :-1], masks.sigmoid())
    return torch.log(scores + 1e-8)


def class_grounded_masks(predictor, multi_scale, mask_features):
    """BiomedParse's per-class inference: every class name grounded on its own (its class-embedding row is the prompt's
    one token, task "grounding_eval"), the queries scored with vl_similarity. Returns the arg-max query's mask logits
    per class (the reference's grounding inference, what Predict returns) and the softmax-over-queries weighted masks
    (AiDotNet's differentiable training form of that arg-max; not a reference function), both resized to the image."""
    table = ref.value("sem_seg_head.predictor.lang_encoder.default_text_embeddings", [CLASSES + 1, 32])
    hard, soft = [], []
    for k in range(CLASSES):
        token = table[k:k + 1]
        extra = {"grounding_tokens": token[:, None], "grounding_nonzero_mask": torch.zeros(1, 1, dtype=torch.bool)}
        outputs = predictor(multi_scale, mask_features, task="grounding_eval", extra=extra)
        v_emb = outputs["pred_captions"][0]
        v_emb = v_emb / (v_emb.norm(dim=-1, keepdim=True) + 1e-7)
        t_emb = token / (token.norm(dim=-1, keepdim=True) + 1e-7)
        out_prob = predictor.lang_encoder.logit_scale.exp() * v_emb @ t_emb.t()                    # [N, 1]
        masks = F.interpolate(outputs["pred_masks"], size=(HEIGHT, WIDTH), mode="bilinear", align_corners=False)[0]
        hard.append(masks[int(out_prob.max(0)[1])])
        soft.append(torch.einsum("n,nhw->hw", F.softmax(out_prob[:, 0], dim=0), masks))
    return torch.stack(hard)[None], torch.stack(soft)[None]


def prompt_masks():
    pos = torch.zeros(1, HEIGHT, WIDTH, dtype=torch.bool)
    neg = torch.zeros(1, HEIGHT, WIDTH, dtype=torch.bool)
    for y, x in ((10, 20), (11, 21), (30, 40), (31, 70), (50, 5)):
        pos[0, y, x] = True
    for y, x in ((5, 90), (60, 60), (40, 10)):
        neg[0, y, x] = True
    return pos, neg


def run_case(model, decoder_name, text_dim, grounding_queries):
    cases = {}
    images = 255.0 * ref.sample_input([1, 3, HEIGHT, WIDTH])
    stride = SAMPLE_STRIDE
    predictor = model.sem_seg_head.predictor
    with torch.no_grad():
        features, (mask_features, _, multi_scale) = encode(model, images)
        for key in ("res2", "res3", "res4", "res5"):
            cases[f"backbone_{key}"] = ref.record(features[key], stride)
        cases["mask_features"] = ref.record(mask_features, stride)

        outputs = predictor(multi_scale, mask_features, task="seg", extra={})
        cases["object_logits"] = ref.record(outputs["pred_logits"], 1)
        cases["object_masks"] = ref.record(outputs["pred_masks"], stride)
        cases["object_logits_layer0"] = ref.record(outputs["aux_outputs"][0]["pred_logits"], 1)
        cases["semantic_log_scores"] = ref.record(semantic_log_scores(outputs["pred_logits"], outputs["pred_masks"]), stride)
        if decoder_name == "seem_demo":
            hard, soft = class_grounded_masks(predictor, multi_scale, mask_features)
            cases["class_grounded_masks"] = ref.record(hard, stride)
            cases["class_grounded_soft_masks"] = ref.record(soft, stride)

        # A text prompt: its token embeddings (in the text encoder's width when lang_proj maps them) and its
        # class embedding (the last token's), as get_text_token_embeddings(norm=False) returns them.
        width = text_dim if text_dim is not None else 32
        tokens = ref.value("grounding.tokens", [TOKENS, width])
        if text_dim is not None:
            tokens = tokens @ predictor.lang_encoder.lang_proj
        class_emb = tokens[-1:]
        extra = {"grounding_tokens": tokens[:, None], "grounding_nonzero_mask": torch.zeros(1, TOKENS, dtype=torch.bool)}
        outputs = predictor(multi_scale, mask_features, task="grounding_eval", extra=extra)
        masks = outputs["pred_gmasks"] if grounding_queries else outputs["pred_masks"]
        texts = outputs["pred_gtexts"] if grounding_queries else outputs["pred_captions"]
        v_emb = texts[0] / (texts[0].norm(dim=-1, keepdim=True) + 1e-7)
        t_emb = class_emb / (class_emb.norm(dim=-1, keepdim=True) + 1e-7)
        out_prob = predictor.lang_encoder.logit_scale.exp() * v_emb @ t_emb.t()      # vl_similarity
        matched = int(out_prob.max(0)[1])
        cases["grounding_masks"] = ref.record(masks, stride)
        cases["grounding_similarity"] = ref.record(out_prob, 1)
        cases["grounding_matched"] = matched
        cases["grounding_mask"] = ref.record(
            F.interpolate(masks[0, matched][None, None], size=(HEIGHT, WIDTH), mode="bilinear", align_corners=False), stride)

        if decoder_name == "seem_v1":
            pos, neg = prompt_masks()
            outputs = predictor(multi_scale, mask_features, task="spatial",
                                extra={"spatial_query_pos_mask": [pos], "spatial_query_neg_mask": [neg]})
            cases["spatial_mask"] = ref.record(outputs["prev_mask"], stride)
            image_logits = F.interpolate(outputs["prev_mask"], size=(HEIGHT, WIDTH), mode="bilinear", align_corners=False)
            cases["spatial_mask_every_fourth"] = ref.record(image_logits[..., ::4, ::4], stride)
            cases["positive_pixels"] = pos[0].nonzero().tolist()
            cases["negative_pixels"] = neg[0].nonzero().tolist()
        else:
            # A class name as the prompt, as BiomedParse grounds it without a text encoder: the class's row of the
            # class-embedding table is both its one token and its class embedding.
            table = ref.value("sem_seg_head.predictor.lang_encoder.default_text_embeddings", [CLASSES + 1, 32])
            token = table[1:2]
            extra = {"grounding_tokens": token[:, None], "grounding_nonzero_mask": torch.zeros(1, 1, dtype=torch.bool)}
            outputs = predictor(multi_scale, mask_features, task="grounding_eval", extra=extra)
            v_emb = outputs["pred_captions"][0]
            v_emb = v_emb / (v_emb.norm(dim=-1, keepdim=True) + 1e-7)
            matched = int((v_emb @ (token / (token.norm(dim=-1, keepdim=True) + 1e-7)).t()).max(0)[1])
            mask = F.interpolate(outputs["pred_masks"][0, matched][None, None], size=(HEIGHT, WIDTH), mode="bilinear",
                                 align_corners=False)
            cases["class_prompt_probabilities"] = ref.record(mask.sigmoid(), stride)
    return cases


def main():
    args = ref._fixture.parse_args(__doc__.splitlines()[0])
    # The decoder divides integer pixel coordinates, which torch does in the default type: without this the spatial
    # prompts would be positioned in float32 inside an otherwise float64 run.
    torch.set_default_dtype(torch.float64)
    data = {"sample_stride": SAMPLE_STRIDE, "image": [1, 3, HEIGHT, WIDTH], "seem_commit": SEEM_COMMIT,
            "biomedparse_commit": BIOMEDPARSE_COMMIT, "text_dim": TEXT_DIM, "tokens": TOKENS, "cases": {}}
    specs = (
        ("seem", SEEM_REPO, SEEM_COMMIT, "focal_dw", "seem_v1", "attention_data_struct_seemv1", 3, SEEM_ATTENTION, TEXT_DIM, True,
         {"bbox": False, "mask": True, "spatial": True, "grounding": True, "openimage": {"grounding": False, "mask": False},
          "visual": False, "audio": False}),
        ("biomedparse", BIOMEDPARSE_REPO, BIOMEDPARSE_COMMIT, "focal", "seem_demo", "attention_data_struct_seemdemo", 4,
         BIOMEDPARSE_ATTENTION, None, False,
         {"bbox": False, "mask": True, "spatial": True, "grounding": True, "openimage": {"grounding": False, "mask": False},
          "visual": False, "audio": False}),
    )
    for name, repository, commit, backbone, decoder, struct, levels, attention, text_dim, grounding_queries, switch in specs:
        sources = load_sources(f"{name}ref", repository, commit, backbone, decoder, struct)
        even_spatial_queries(sources)
        cfg = configuration(backbone, levels, decoder, dict(attention))
        model = build(sources, cfg, switch, text_dim)
        class_text(model, text_dim)
        case = run_case(model, decoder, text_dim, grounding_queries)
        case["parameter_count"] = sum(p.numel() for p in model.parameters())
        case["backbone_parameters"] = sum(p.numel() for p in model.backbone.parameters())
        case["pixel_decoder_parameters"] = sum(p.numel() for p in model.sem_seg_head.pixel_decoder.parameters())
        case["decoder_parameters"] = sum(p.numel() for n, p in model.sem_seg_head.predictor.named_parameters()
                                         if not n.startswith("lang_encoder."))
        case["focal_levels"] = levels
        data["cases"][name] = case
    ref.finish(args, FIXTURE, data)


if __name__ == "__main__":
    main()
