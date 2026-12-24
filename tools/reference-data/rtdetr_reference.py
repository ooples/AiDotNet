"""Reference values for RT-DETR (RtdetrReferenceTests) from the authors' code.

Builds small RT-DETR models from lyuwenyu/RT-DETR (rtdetr_pytorch, commit 0e359ab8821311d31108c3956111bf261a556056) on the "vd"
ResNet-18, fills every state-dict tensor from the hash formula of yolo_seg_reference.py and records, in float64 on the CPU:

- the class logits and boxes of a 64x96 input in inference mode, for the default layout and with each option changed;
- the training loss of a two-image batch, denoising queries included, with sums over the gradients of all trained parameters;
- the losses of STEPS steps of the authors' optimizer (the parameter groups of the r18, r50 and r101 files), the weights after
  them and the moving average their ModelEMA keeps;
- the detections of a 50x90 image through the authors' resize and RTDETRPostProcessor;
- what the published checkpoints detect in the photograph of detection_shared_reference.json at a score above 0.6.

Set RTDETR_SOURCE to the rtdetr_pytorch directory of a checkout at that commit and RTDETR_CHECKPOINTS to a directory with the
files of PUBLISHED, from https://github.com/lyuwenyu/storage/releases/tag/v0.1. Four things in the authors' code are replaced:
- the anchors and the position code are computed in float64 instead of float32;
- the random draws of the denoising queries are constants (DRAWS), which the test's generator returns as well;
- scipy's assignment is an exact search, sufficient for the few targets;
- modules that only train, evaluate or read configuration files are not imported.

python tools/reference-data/rtdetr_reference.py [--write]
"""
import hashlib
import os
import re
import sys
import types

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _fixture  # noqa: E402  (beside this script)
import rcnn_checkpoint_reference as photo  # noqa: E402
import yolo_seg_reference as shared  # noqa: E402

SOURCE = os.environ["RTDETR_SOURCE"]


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


def package(name, *path):
    module = types.ModuleType(name)
    module.__path__ = [os.path.join(SOURCE, *path)] if path else []
    sys.modules[name] = module
    return module


optimize = types.ModuleType("scipy.optimize")
optimize.linear_sum_assignment = assign
sys.modules["scipy"], sys.modules["scipy.optimize"] = types.ModuleType("scipy"), optimize
# The packages without their __init__ files, which import the data loaders and the solver.
for parts in (("src",), ("src", "nn"), ("src", "nn", "backbone"), ("src", "optim"), ("src", "zoo"), ("src", "zoo", "rtdetr"), ("src", "misc")):
    package(".".join(parts), *parts)
package("src.core").register = lambda cls: cls
distributed = types.ModuleType("src.misc.dist")
distributed.is_dist_available_and_initialized = lambda: False
distributed.get_world_size = lambda: 1
distributed.de_parallel = lambda model: model
sys.modules["src.misc.dist"] = sys.modules["src.misc"].dist = distributed

from src.nn.backbone.presnet import PResNet  # noqa: E402
from src.optim.ema import ModelEMA  # noqa: E402
from src.zoo.rtdetr import denoising, hybrid_encoder, rtdetr_decoder  # noqa: E402
from src.zoo.rtdetr.matcher import HungarianMatcher  # noqa: E402
from src.zoo.rtdetr.rtdetr import RTDETR  # noqa: E402
from src.zoo.rtdetr.rtdetr_criterion import SetCriterion  # noqa: E402
from src.zoo.rtdetr.rtdetr_postprocessor import RTDETRPostProcessor  # noqa: E402


def in_float64(function):
    """The function with its float32 constants replaced."""
    import inspect
    import textwrap
    text = textwrap.dedent(inspect.getsource(function)).replace("@staticmethod\n", "")
    assert "torch.float32" in text
    scope = {}
    exec(text.replace("torch.float32", "torch.float64"), function.__globals__, scope)
    return scope[function.__name__]


rtdetr_decoder.RTDETRTransformer._generate_anchors = in_float64(rtdetr_decoder.RTDETRTransformer._generate_anchors)
hybrid_encoder.HybridEncoder.build_2d_sincos_position_embedding = staticmethod(
    in_float64(hybrid_encoder.HybridEncoder.build_2d_sincos_position_embedding))

DATA = "tests/AiDotNet.Tests/ComputerVision/ReferenceData/"
OUT = _fixture.fixture_path(DATA + "rtdetr_reference.json")
STEPS, GAIN, NC, STRIDE = 20, 1.0, 5, 3
HEIGHT, WIDTH, IMAGE, SIDES, CONFIDENCE = 64, 96, (50, 90), (64, 96), 0.02
SPREAD = {"decoder.enc_score_head.": 3.0, "decoder.dec_score_head.": 3.0}
# (uniform draw, label drawn by randint, sign bit) of the denoising queries: the first pair changes labels, the second does not.
DRAWS = {"Flips": (0.2, 2, 1), "Keeps": (0.6, 2, 0)}
BASE = {"encoder_width": 32, "heads": 4, "encoder_feed_forward": 48, "encoder_layers": 1, "expansion": 0.5, "depth": 1.0,
        "width": 24, "feed_forward": 40, "layers": 3, "evaluation": -1, "levels": 3, "points": 2, "queries": 9, "learned": False,
        "denoising": 4, "label_noise": 0.5, "box_noise": 1.0, "auxiliary": True, "draws": "Flips", "size": 0, "temperature": 10000.0,
        "groups": "r18"}
CASES = {
    "Default": {},
    "KeptLabels": {"draws": "Keeps", "box_noise": 0.4},
    "NoNoise": {"label_noise": 0.0, "box_noise": 0.0},
    "NoDenoising": {"denoising": 0},
    "MoreLevels": {"levels": 5, "points": 3},
    "LearnedQueries": {"learned": True},
    "EarlierLayer": {"evaluation": 1},
    "NoAuxiliaryLosses": {"auxiliary": False},
    "NoEncoderLayer": {"encoder_layers": 0, "depth": 0.5},
    "OtherSizes": {"encoder_width": 24, "heads": 3, "encoder_feed_forward": 32, "encoder_layers": 2, "expansion": 1.0, "depth": 0.34,
                   "feed_forward": 56, "layers": 2, "queries": 7, "temperature": 100.0},
    "TrainingSize": {"size": 96},
    "MediumOptimizer": {"groups": "r50"},
    "LargeOptimizer": {"groups": "r101"},
}
TRAINED = ("Default", "TrainingSize", "MediumOptimizer", "LargeOptimizer")
# Two images with different object counts, so that the first group has a slot without an object: (class, pixel x1, y1, x2, y2).
OBJECTS = [[(1, 6, 10, 38, 42), (3, 50, 22, 88, 54)], [(0, 14, 6, 46, 38)]]
PUBLISHED = {
    "Nano": ("rtdetr_r18vd_dec3_6x_coco_from_paddle.pth", 18, {"expansion": 0.5, "layers": 3}),
    "MediumFast": ("rtdetr_r50vd_m_6x_coco_from_paddle.pth", 50, {"expansion": 0.5, "layers": 6, "evaluation": 2}),
}


def network(depth, classes, s, frozen):
    backbone = PResNet(depth, return_idx=[1, 2, 3], freeze_at=0 if frozen else -1, freeze_norm=frozen)
    channels = [512, 1024, 2048] if depth >= 50 else [128, 256, 512]
    encoder = hybrid_encoder.HybridEncoder(
        in_channels=channels, feat_strides=[8, 16, 32], hidden_dim=s["encoder_width"], nhead=s["heads"],
        dim_feedforward=s["encoder_feed_forward"], dropout=0.0, enc_act="gelu", use_encoder_idx=[2], num_encoder_layers=s["encoder_layers"],
        pe_temperature=s["temperature"], expansion=s["expansion"], depth_mult=s["depth"], act="silu", eval_spatial_size=None)
    decoder = rtdetr_decoder.RTDETRTransformer(
        num_classes=classes, hidden_dim=s["width"], num_queries=s["queries"], position_embed_type="sine",
        feat_channels=[s["encoder_width"]] * 3, feat_strides=[8, 16, 32], num_levels=s["levels"], num_decoder_points=s["points"],
        nhead=s["heads"], num_decoder_layers=s["layers"], dim_feedforward=s["feed_forward"], dropout=0.0, activation="relu",
        num_denoising=s["denoising"], label_noise_ratio=s["label_noise"], box_noise_scale=s["box_noise"],
        learnt_init_query=s["learned"], eval_spatial_size=None, eval_idx=s["evaluation"], eps=1e-2, aux_loss=s["auxiliary"])
    return RTDETR(backbone, encoder, decoder, [s["size"]] if s["size"] else None)


def value(name, shape):
    if name.endswith(".weight") and len(shape) == 1:  # batch-norm and layer-norm scales
        name = name[:-len("weight")] + "bn.weight"
    return shared.value(name, shape, GAIN) * next((k for prefix, k in SPREAD.items() if name.startswith(prefix)), 1.0)


def build(s):
    model = network(18, NC, s, frozen=s["groups"] == "r50").double()
    with torch.no_grad():
        for name, tensor in model.state_dict().items():
            if tensor.is_floating_point():
                tensor.copy_(value(name, list(tensor.shape)))
    draw, label, bit = DRAWS[s["draws"]]
    # denoising.py calls torch.rand_like and torch.randint_like only.
    constants = types.SimpleNamespace(**{name: getattr(torch, name) for name in dir(torch)})
    constants.rand_like = lambda x, dtype=None: torch.full_like(x, draw, dtype=dtype or x.dtype)
    constants.randint_like = lambda x, low, high, dtype=None: torch.full_like(x, bit if high == 2 else label, dtype=dtype or x.dtype)
    denoising.torch = constants
    return model


def wave(height, width, *phases):
    i = torch.arange(3 * height * width, dtype=torch.float64)
    return torch.stack([(0.5 + 0.5 * torch.sin(0.1 * i + p)).reshape(3, height, width) for p in phases])


def loss_of(model):
    scale = torch.tensor([WIDTH, HEIGHT, WIDTH, HEIGHT], dtype=torch.float64)
    targets = [{"labels": torch.tensor([o[0] for o in objects]),
                "boxes": torch.tensor([[(a + c) / 2, (b + d) / 2, c - a, d - b] for _, a, b, c, d in objects], dtype=torch.float64) / scale}
               for objects in OBJECTS]
    torch.set_default_dtype(torch.float64)  # the denoising boxes start as torch.zeros without a dtype
    try:
        outputs = model(wave(HEIGHT, WIDTH, 0.3, 1.1), targets)
        matcher = HungarianMatcher({"cost_class": 2, "cost_bbox": 5, "cost_giou": 2}, use_focal_loss=True, alpha=0.25, gamma=2.0)
        criterion = SetCriterion(matcher, {"loss_vfl": 1, "loss_bbox": 5, "loss_giou": 2}, ["vfl", "boxes"], alpha=0.75, gamma=2.0, num_classes=NC)
        return sum(criterion(outputs, targets).values())
    finally:
        torch.set_default_dtype(torch.float32)


def outputs(model):
    with torch.no_grad():
        out = model.eval()(wave(HEIGHT, WIDTH, 0.3))
    return torch.cat([out["pred_logits"].reshape(-1), out["pred_boxes"].reshape(-1)])


def sums(prefix, pairs):
    return {prefix + "_abs_sum": float(sum(a.abs().sum() for a, _ in pairs)), prefix + "_square_sum": float(sum((a * a).sum() for a, _ in pairs)),
            prefix + "_weight_sum": float(sum((a * b).sum() for a, b in pairs))}


def gradients(s):
    model = build(s).train()
    total = loss_of(model)
    total.backward()
    return {"loss": float(total), **sums("gradient", [(p.grad, p.detach()) for p in model.parameters() if p.grad is not None])}


def optimizer_of(model, groups):
    """The parameter groups of configs/rtdetr/*.yml, resolved as src/core/yaml_config.py does: the first pattern that matches wins."""
    patterns = {
        "r18": [(r"^(?=.*backbone)(?=.*norm).*$", {"lr": 1e-5, "weight_decay": 0.0}), (r"^(?=.*backbone)(?!.*norm).*$", {"lr": 1e-5}),
                (r"^(?=.*(?:encoder|decoder))(?=.*(?:norm|bias)).*$", {"weight_decay": 0.0})],
        "r50": [("backbone", {"lr": 1e-5}), (r"^(?=.*encoder(?=.*bias|.*norm.*weight)).*$", {"weight_decay": 0.0}),
                (r"^(?=.*decoder(?=.*bias|.*norm.*weight)).*$", {"weight_decay": 0.0})],
        "r101": [("backbone", {"lr": 1e-6})],
    }[groups]
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    taken, result = set(), []
    for pattern, settings in patterns:
        chosen = [(n, p) for n, p in named if re.findall(pattern, n) and n not in taken]
        taken.update(n for n, _ in chosen)
        result.append({"params": [p for _, p in chosen], **settings})
    result.append({"params": [p for n, p in named if n not in taken]})
    return torch.optim.AdamW(result, lr=1e-4, betas=(0.9, 0.999), weight_decay=1e-4)


def train(s):
    model = build(s).train()
    average = ModelEMA(model, decay=0.9999, warmups=2000)
    before = {n: p.detach().clone() for n, p in model.named_parameters()}
    optimizer, losses = optimizer_of(model, s["groups"]), []
    for _ in range(STEPS):
        total = loss_of(model)
        optimizer.zero_grad()
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
        optimizer.step()
        average.update(model)
        losses.append(float(total))
    result = {"trained_losses": losses}
    for part in ("backbone", "rest"):
        after = [(p.detach() - before[n], before[n]) for n, p in model.named_parameters() if ("backbone" in n) == (part == "backbone")]
        result.update(sums(part + "_update", after))
    state, averaged = model.state_dict(), average.module.state_dict()
    # How far the average lags behind the trained weights and statistics.
    result["average_lag_abs_sum"] = float(sum((averaged[n] - state[n]).abs().sum() for n in state if state[n].is_floating_point()))
    return {**result, "trained_outputs": outputs(model)[::STRIDE].tolist(), "averaged_outputs": outputs(average.module)[::STRIDE].tolist()}


def detect(model, pixels, sides, classes, count, confidence):
    height, width = pixels.shape[:2]
    image = Image.fromarray(pixels).resize((sides[1], sides[0]), Image.BILINEAR)
    x = (torch.from_numpy(np.array(image)).permute(2, 0, 1).double() / 255)[None]
    with torch.no_grad():
        out = model.eval()(x)
    result = RTDETRPostProcessor(num_classes=classes, use_focal_loss=True, num_top_queries=count)(out, torch.tensor([[width, height]]))[0]
    return [[*map(float, box), float(score), int(label)] for box, score, label in zip(result["boxes"], result["scores"], result["labels"])
            if score >= confidence]


def published(name):
    file, depth, changes = PUBLISHED[name]
    path = os.path.join(os.environ["RTDETR_CHECKPOINTS"], file)
    s = {**BASE, "encoder_width": 256, "heads": 8, "encoder_feed_forward": 1024, "width": 256, "feed_forward": 1024, "points": 4, "queries": 300,
         "denoising": 100, **changes}
    model = network(depth, 80, s, frozen=depth >= 50).double()
    model.load_state_dict(torch.load(path, map_location="cpu", weights_only=True)["ema"]["module"])
    with open(path, "rb") as handle:
        digest = hashlib.sha256(handle.read()).hexdigest()
    return {"file": file, "sha256": digest, "detections": detect(model, (photo.photograph() * 255).round().permute(1, 2, 0).to(torch.uint8).numpy(), (640, 640), 80, 300, 0.6)}


def compute():
    i = np.arange(3 * IMAGE[0] * IMAGE[1], dtype=np.float64)
    pixels = np.round(255 * (0.5 + 0.5 * np.sin(0.1 * i + 0.3))).reshape(3, *IMAGE).transpose(1, 2, 0).astype(np.uint8)
    data = {"source": "lyuwenyu/RT-DETR rtdetr_pytorch 0e359ab8821311d31108c3956111bf261a556056", "gain": GAIN, "num_classes": NC, "stride": STRIDE,
            "input": [HEIGHT, WIDTH], "image": list(IMAGE), "sides": list(SIDES), "confidence": CONFIDENCE, "spread": SPREAD, "draws": {k: list(v) for k, v in DRAWS.items()},
            "objects": [[list(o) for o in objects] for objects in OBJECTS], "models": {}}
    for name, changes in CASES.items():
        s = {**BASE, **changes}
        case = {"settings": s, "outputs": outputs(build(s))[::STRIDE].tolist(), **gradients(s)}
        if name in TRAINED:
            case.update(train(s))
        if name == "Default":
            case["detections"] = detect(build(s), pixels, SIDES, NC, s["queries"], CONFIDENCE)
        data["models"][name] = case
        print(name, "loss", case["loss"], "gradient", case["gradient_abs_sum"], "detections", len(case.get("detections", [])), flush=True)
    data["published"] = {name: published(name) for name in PUBLISHED}
    return data


if __name__ == "__main__":
    arguments = _fixture.parse_args(__doc__)
    values = {"generator": "tools/reference-data/rtdetr_reference.py", "torch": torch.__version__, **compute()}
    _fixture.write_or_verify(OUT, values, arguments.write, relative_tolerance=1e-9, versions=("generator", "torch"))
