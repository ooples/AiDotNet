"""Reference values for DINO (DinoReferenceTests) from the authors' code.

Builds small DINO models from IDEA-Research/DINO (commit d84a491d41898b3befd8294d1cf2614661fc0953) on ResNet-18 and Swin-T, fills
every state-dict tensor from the hash formula of yolo_seg_reference.py and records, in float64 on the CPU:

- the class logits and boxes of a 64x96 input in inference mode, for the default layout and with each option changed;
- the training loss of a two-image batch, denoising queries included, with sums over the gradients of all trained parameters;
- the losses of several steps of the authors' optimizer (two learning rates, gradient clipping) and the weights after them;
- the detections of a 50x90 image through the authors' resize, normalization and PostProcess;
- what the published 4-scale ResNet-50 detects in the photograph of detection_shared_reference.json at a score above 0.3.

Set DINO_SOURCE to a checkout at that commit and DINO_CHECKPOINTS to a directory with PUBLISHED from the list of checkpoints in
the authors' README. These things in their code are replaced:
- constants are float64 instead of float32, and tensors stay on the CPU;
- the sine code of the boxes has as many features as the transformer's width asks for, instead of always 256's;
- the compiled deformable attention is their own ms_deform_attn_core_pytorch;
- the random draws of the denoising queries are constants (DRAWS), which the test's generator returns as well;
- scipy's assignment is an exact search, sufficient for the few targets;
- timm's helpers are written out, and the segmentation and ConvNeXt modules are not imported.
A denoising budget of 0 leaves the denoising queries out. The authors' code would still make one group in training.

python tools/reference-data/dino_reference.py [--write]
"""
import hashlib
import os
import sys
import types

import numpy as np
import torch
import torchvision
from PIL import Image
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _fixture  # noqa: E402  (beside this script)
import rcnn_checkpoint_reference as photo  # noqa: E402
import yolo_seg_reference as shared  # noqa: E402

SOURCE = os.environ["DINO_SOURCE"]


def assign(cost):
    """scipy.optimize.linear_sum_assignment for a few targets: some optimum gives each of n targets one of its n cheapest queries."""
    import itertools
    cost = np.asarray(cost)
    if cost.shape[1] == 0:
        return np.zeros(0, dtype=np.int64), np.zeros(0, dtype=np.int64)
    columns = range(cost.shape[1])
    cheapest = [np.argsort(cost[:, c], kind="stable")[:len(columns)] for c in columns]
    chosen = np.asarray(min((p for p in itertools.product(*cheapest) if len(set(p)) == len(p)),
                            key=lambda p: sum(cost[r, c] for c, r in enumerate(p))))
    order = np.argsort(chosen)
    return chosen[order], np.arange(len(columns))[order]


def stub(name, **members):
    module = types.ModuleType(name)
    module.__path__ = []
    module.__dict__.update(members)
    sys.modules[name] = module
    return module


def load(name, *replacements):
    """One module of the authors' code, with its replacements made in the source text."""
    with open(os.path.join(SOURCE, *name.split(".")) + ".py", encoding="utf-8") as handle:
        text = handle.read()
    for old, new in replacements:
        assert old in text, (name, old)
        text = text.replace(old, new)
    text = text.replace("torch.float32", "torch.float64").replace("dtype=torch.float,", "dtype=torch.float64,")
    text = text.replace(".cuda()", "").replace("'cuda'", "'cpu'")
    module = types.ModuleType(name)
    module.__package__ = name.rpartition(".")[0]
    sys.modules[name] = module
    exec(compile(text, name, "exec"), module.__dict__)
    parent, _, child = name.rpartition(".")
    setattr(sys.modules[parent], child, module)
    return module


class DropPath(nn.Module):
    """timm's stochastic depth, which no case here turns on."""

    def __init__(self, rate):
        super().__init__()
        raise NotImplementedError(rate)


stub("scipy")
stub("scipy.optimize", linear_sum_assignment=assign)
stub("timm")
stub("timm.models")
stub("timm.models.layers", DropPath=DropPath, trunc_normal_=nn.init.trunc_normal_, to_2tuple=lambda x: x if isinstance(x, tuple) else (x, x))
for name in ("util", "models", "models.dino", "models.dino.ops", "models.dino.ops.functions", "models.dino.ops.modules"):
    stub(name)
stub("models.dino.segmentation", **{name: None for name in ("DETRsegm", "PostProcessPanoptic", "PostProcessSegm", "dice_loss")})
stub("models.dino.convnext", build_convnext=None)
load("util.box_ops")
load("util.misc")
load("models.registry")
load("models.dino.utils", ("torch.arange(128,", "torch.arange(WIDTH // 2,"), ("(dim_t // 2) / 128)", "(dim_t // 2) / (WIDTH // 2))"))
positions = load("models.dino.position_encoding")
matching = load("models.dino.matcher")
sampling = load("models.dino.ops.functions.ms_deform_attn_func", ("import MultiScaleDeformableAttention as MSDA", ""))
sys.modules["models.dino.ops.functions"].MSDeformAttnFunction = types.SimpleNamespace(
    apply=lambda value, shapes, starts, locations, weights, step: sampling.ms_deform_attn_core_pytorch(value, shapes, locations, weights))
sys.modules["models.dino.ops.modules"].MSDeformAttn = load("models.dino.ops.modules.ms_deform_attn").MSDeformAttn
denoising = load("models.dino.dn_components")
swin = load("models.dino.swin_transformer")
backbones = load("models.dino.backbone")
transformers = load("models.dino.deformable_transformer")
dino = load("models.dino.dino")

DATA = "tests/AiDotNet.Tests/ComputerVision/ReferenceData/"
OUT = _fixture.fixture_path(DATA + "dino_reference.json")
GAIN, NC, STRIDE = 1.0, 5, 3
HEIGHT, WIDTH, IMAGE, SIDES, CONFIDENCE = 64, 96, (50, 90), (64, 100), 0.02
MEAN, STD = torch.tensor([0.485, 0.456, 0.406]), torch.tensor([0.229, 0.224, 0.225])
SPREAD = {"transformer.enc_out_class_embed.": 3.0, "class_embed.": 3.0}
# (uniform draw, label drawn by randint, sign bit) of the denoising queries: the first pair changes labels, the second does not.
DRAWS = {"Flips": (0.2, 2, 1), "Keeps": (0.6, 2, 0)}
BASE = {"backbone": "resnet18", "window": 7, "backbone_levels": 3, "levels": 4, "width": 32, "heads": 4, "feed_forward": 48,
        "encoder_layers": 2, "layers": 3, "encoder_points": 2, "points": 3, "queries": 9, "temperature": 20.0, "shared": True,
        "denoising": 4, "label_noise": 0.5, "box_noise": 0.4, "auxiliary": True, "encoder_loss": 1.0, "draws": "Flips"}
CASES = {
    "Default": {},
    "KeptLabels": {"draws": "Keeps", "box_noise": 1.0},
    "NoNoise": {"label_noise": 0.0, "box_noise": 0.0},
    "NoDenoising": {"denoising": 0},
    "ManyDenoisingQueries": {"denoising": 60},
    "FiveLevels": {"backbone_levels": 4, "levels": 5},
    # The last level is 1x1, where GroupNorm(32) needs more than 32 channels.
    "MoreLevels": {"levels": 5, "width": 64},
    "SeparateHeads": {"shared": False},
    "NoAuxiliaryLosses": {"auxiliary": False, "encoder_loss": 0.5},
    "NoEncoderLayer": {"encoder_layers": 0},
    "OtherSizes": {"backbone_levels": 1, "levels": 2, "width": 64, "heads": 8, "feed_forward": 56, "encoder_layers": 3, "layers": 2,
                   "encoder_points": 3, "points": 2, "queries": 7, "temperature": 100.0},
    "Swin": {"backbone": "swin", "window": 5},
    "SwinFiveLevels": {"backbone": "swin", "backbone_levels": 4, "levels": 5},
}
TRAINED = {"Default": 20, "SeparateHeads": 20, "Swin": 5}
# Two images with different object counts, so that the first group has a slot without an object: (class, pixel x1, y1, x2, y2).
OBJECTS = [[(1, 6, 10, 38, 42), (3, 50, 22, 88, 54)], [(0, 14, 6, 46, 38)]]
PUBLISHED = "checkpoint0011_4scale.pth"


def network(classes, s, frozen=True):
    stages = [0, 1, 2, 3][4 - s["backbone_levels"]:]
    if s["backbone"] == "swin":
        body = swin.build_swin_transformer("swin_T_224_1k", 224, out_indices=tuple(stages), window_size=s["window"], drop_path_rate=0.0)
        channels = body.num_features[4 - s["backbone_levels"]:]
    else:
        layers = getattr(torchvision.models, s["backbone"])(weights=None, norm_layer=backbones.FrozenBatchNorm2d if frozen else nn.BatchNorm2d)
        channels = ([64, 128, 256, 512] if s["backbone"] == "resnet18" else [256, 512, 1024, 2048])[4 - s["backbone_levels"]:]
        body = backbones.BackboneBase(layers, True, channels, stages)
        if not frozen:
            body.requires_grad_(True)
    joined = backbones.Joiner(body, positions.PositionEmbeddingSineHW(s["width"] // 2, s["temperature"], s["temperature"], normalize=True))
    joined.num_channels = channels
    transformer = transformers.DeformableTransformer(
        d_model=s["width"], nhead=s["heads"], num_queries=s["queries"], num_encoder_layers=s["encoder_layers"], num_decoder_layers=s["layers"],
        dim_feedforward=s["feed_forward"], dropout=0.0, activation="relu", normalize_before=False, return_intermediate_dec=True, query_dim=4,
        num_patterns=0, modulate_hw_attn=True, deformable_encoder=True, deformable_decoder=True, num_feature_levels=s["levels"],
        enc_n_points=s["encoder_points"], dec_n_points=s["points"], learnable_tgt_init=True, two_stage_type="standard", embed_init_tgt=True,
        decoder_sa_type="sa")
    sys.modules["models.dino.utils"].WIDTH = s["width"]
    return dino.DINO(joined, transformer, num_classes=classes, num_queries=s["queries"], aux_loss=s["auxiliary"], iter_update=True, query_dim=4,
                     num_feature_levels=s["levels"], nheads=s["heads"], two_stage_type="standard", dec_pred_class_embed_share=s["shared"],
                     dec_pred_bbox_embed_share=s["shared"], two_stage_class_embed_share=False, two_stage_bbox_embed_share=False,
                     dn_number=s["denoising"], dn_box_noise_scale=s["box_noise"], dn_label_noise_ratio=s["label_noise"], dn_labelbook_size=classes)


def value(name, shape):
    if name.endswith(".weight") and len(shape) == 1:  # normalization scales
        name = name[:-len("weight")] + "bn.weight"
    return shared.value(name, shape, GAIN) * next((k for prefix, k in SPREAD.items() if name.startswith(prefix)), 1.0)


def build(s):
    model = network(NC, s).double()
    state = {name: tensor for name, tensor in model.state_dict().items() if tensor.is_floating_point()}
    # A shared head has several names; the first layer's decides, so it comes last.
    heads = sorted((name for name in state if name.startswith(("class_embed.", "bbox_embed."))), reverse=True)
    with torch.no_grad():
        for name in [*(name for name in state if name not in heads), *heads]:
            state[name].copy_(value(name, list(state[name].shape)))
    draw, label, bit = DRAWS[s["draws"]]
    # dn_components.py calls torch.rand_like and torch.randint_like only.
    constants = types.SimpleNamespace(**{name: getattr(torch, name) for name in dir(torch)})
    constants.rand_like = lambda x, dtype=None: torch.full_like(x, draw, dtype=dtype or x.dtype)
    constants.randint_like = lambda x, low, high, dtype=None: torch.full_like(x, bit if high == 2 else label, dtype=dtype or x.dtype)
    denoising.torch = constants
    return model


def wave(height, width, *phases):
    i = torch.arange(3 * height * width, dtype=torch.float64)
    return torch.stack([(0.5 + 0.5 * torch.sin(0.1 * i + p)).reshape(3, height, width) for p in phases])


def loss_of(model, s):
    scale = torch.tensor([WIDTH, HEIGHT, WIDTH, HEIGHT], dtype=torch.float64)
    targets = [{"labels": torch.tensor([o[0] for o in objects]),
                "boxes": torch.tensor([[(a + c) / 2, (b + d) / 2, c - a, d - b] for _, a, b, c, d in objects], dtype=torch.float64) / scale}
               for objects in OBJECTS]
    return objective(model, s, NC, wave(HEIGHT, WIDTH, 0.3, 1.1), targets)


def objective(model, s, classes, images, targets):
    matcher = matching.HungarianMatcher(cost_class=2.0, cost_bbox=5.0, cost_giou=2.0, focal_alpha=0.25)
    criterion = dino.SetCriterion(classes, matcher=matcher, weight_dict={}, focal_alpha=0.25, losses=["labels", "boxes"]).train()
    # build_dino's weight_dict: the three losses of every output, the encoder's times interm_loss_coef.
    weights = {"loss_ce": 1.0, "loss_bbox": 5.0, "loss_giou": 2.0}
    losses = criterion(model(images, targets if s["denoising"] else None), targets)
    return sum(tensor * weight * (s["encoder_loss"] if name.endswith("_interm") else 1.0)
               for name, tensor in losses.items() for key, weight in weights.items() if name == key or name.startswith(key + "_"))


def outputs(model):
    with torch.no_grad():
        out = model.eval()(wave(HEIGHT, WIDTH, 0.3))
    return torch.cat([out["pred_logits"].reshape(-1), out["pred_boxes"].reshape(-1)])


def sums(prefix, pairs):
    return {prefix + "_abs_sum": float(sum(a.abs().sum() for a, _ in pairs)), prefix + "_square_sum": float(sum((a * a).sum() for a, _ in pairs)),
            prefix + "_weight_sum": float(sum((a * b).sum() for a, b in pairs))}


def gradients(s):
    model = build(s).train()
    total = loss_of(model, s)
    total.backward()
    return {"loss": float(total), **sums("gradient", [(p.grad, p.detach()) for p in model.parameters() if p.grad is not None])}


def train(s, steps):
    model = build(s).train()
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    before = {n: p.detach().clone() for n, p in named}
    # get_param_dict with param_dict_type "default".
    optimizer = torch.optim.AdamW([{"params": [p for n, p in named if "backbone" not in n]},
                                   {"params": [p for n, p in named if "backbone" in n], "lr": 1e-5}], lr=1e-4, weight_decay=1e-4)
    losses = []
    for _ in range(steps):
        total = loss_of(model, s)
        optimizer.zero_grad()
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
        optimizer.step()
        losses.append(float(total))
    result = {"trained_losses": losses}
    for part in ("backbone", "rest"):
        result.update(sums(part + "_update", [(p.detach() - before[n], before[n]) for n, p in named if ("backbone" in n) == (part == "backbone")]))
    return {**result, "trained_outputs": outputs(model)[::STRIDE].tolist()}


def resized_size(width, height, size, longest):
    """get_size_with_aspect_ratio of datasets/transforms.py, whose module needs packages this script does without."""
    with open(os.path.join(SOURCE, "datasets", "transforms.py"), encoding="utf-8") as handle:
        lines = handle.read().split("    def get_size_with_aspect_ratio")[1].split("    def get_size(")[0]
    scope = {}
    exec("def get_size_with_aspect_ratio" + "\n".join(line[4:] if i else line for i, line in enumerate(lines.split("\n"))), scope)
    return scope["get_size_with_aspect_ratio"]((width, height), size, longest)


def detect(model, pixels, size, longest, count, confidence):
    height, width = pixels.shape[:2]
    to_height, to_width = resized_size(width, height, size, longest)
    x = torch.from_numpy(np.array(Image.fromarray(pixels).resize((to_width, to_height), Image.BILINEAR))).permute(2, 0, 1).double() / 255
    x = (x - MEAN[:, None, None]) / STD[:, None, None]
    with torch.no_grad():
        result = dino.PostProcess(num_select=count)(model.eval()(x[None]), torch.tensor([[height, width]]))[0]
    rows = [[*box.tolist(), float(score), int(label)] for box, score, label in zip(result["boxes"], result["scores"], result["labels"]) if score > confidence]
    assert rows and all(a[4] - b[4] > 1e-9 for a, b in zip(rows, rows[1:])), "the detections need distinct scores"
    return rows


def published():
    path = os.path.join(os.environ["DINO_CHECKPOINTS"], PUBLISHED)
    model = network(91, {**BASE, "backbone": "resnet50", "width": 256, "heads": 8, "feed_forward": 2048, "encoder_layers": 6, "layers": 6,
                         "encoder_points": 4, "points": 4, "queries": 900, "denoising": 100}).double()
    # The file also holds the training arguments, an argparse.Namespace of plain values.
    import argparse
    with torch.serialization.safe_globals([argparse.Namespace]):
        model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["model"])
    with open(path, "rb") as handle:
        digest = hashlib.sha256(handle.read()).hexdigest()
    pixels = (photo.photograph() * 255).round().permute(1, 2, 0).to(torch.uint8).numpy()
    return {"file": PUBLISHED, "sha256": digest, "detections": detect(model, pixels, 800, 1333, 300, 0.3)}


def compute():
    i = np.arange(3 * IMAGE[0] * IMAGE[1], dtype=np.float64)
    pixels = np.round(255 * (0.5 + 0.5 * np.sin(0.1 * i + 0.3))).reshape(3, *IMAGE).transpose(1, 2, 0).astype(np.uint8)
    data = {"source": "IDEA-Research/DINO d84a491d41898b3befd8294d1cf2614661fc0953", "gain": GAIN, "num_classes": NC, "stride": STRIDE,
            "input": [HEIGHT, WIDTH], "image": list(IMAGE), "sides": list(SIDES), "confidence": CONFIDENCE, "spread": SPREAD,
            "draws": {k: list(v) for k, v in DRAWS.items()}, "objects": [[list(o) for o in objects] for objects in OBJECTS], "models": {}}
    for name, changes in CASES.items():
        s = {**BASE, **changes}
        case = {"settings": s, "outputs": outputs(build(s))[::STRIDE].tolist(), **gradients(s)}
        if name in TRAINED:
            case.update(train(s, TRAINED[name]))
        if name == "Default":
            case["detections"] = detect(build(s), pixels, *SIDES, s["queries"], CONFIDENCE)
        data["models"][name] = case
        print(name, "loss", case["loss"], "gradient", case["gradient_abs_sum"], "detections", len(case.get("detections", [])),
              "last", case.get("trained_losses", [0])[-1], flush=True)
    data["published"] = published()
    return data


if __name__ == "__main__":
    arguments = _fixture.parse_args(__doc__)
    torch.set_default_dtype(torch.float64)
    values = {"generator": "tools/reference-data/dino_reference.py", "torch": torch.__version__, **compute()}
    _fixture.write_or_verify(OUT, values, arguments.write, relative_tolerance=1e-9, versions=("generator", "torch"))
