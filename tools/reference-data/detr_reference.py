"""Reference values for DETR (DetrReferenceTests) from the authors' code.

Builds small DETR models from facebookresearch/detr (commit 29901c51d7fe8712168b8d0d64351170bc0f83e0) on a ResNet-18, fills
every state-dict tensor from the hash formula of yolo_seg_reference.py and records, in float64 on the CPU:

- the class logits and boxes of every decoder layer for a 64x96 input, for the default layout and with each option changed;
- the training loss of a two-image batch with sums over the gradients of all trained parameters;
- the losses of 20 steps of the authors' optimizer and the state after them (AdamW at 1e-4, the backbone at 1e-5, weight decay 1e-4, gradient norm
  clipped at 0.1), with dropout off because random draws differ between libraries;
- the detections of a 50x90 image through the authors' resize, normalization and PostProcess;
- the sizes their resize gives a few images;
- what the published detr-r50 detects in the photograph of detection_shared_reference.json at a score above 0.7.

It also writes detr_r50_layout.pth and detr_r101_layout.pth: the names, order and shapes of the tensors in the two published
files, in their old torch.save format. They hold none of the published values: every element of tensor i is i + 1, stored once.

Set DETR_SOURCE to a checkout of the repository at that commit and DETR_CHECKPOINTS to a directory with
detr-r50-e632da11.pth and detr-r101-2c7b67e5.pth. Two things in the authors' code are replaced: the position code is computed in float64 instead of
float32, and scipy's assignment by an exhaustive search over the few targets, which is just as exact.

python tools/reference-data/detr_reference.py [--write]
"""
import hashlib
import itertools
import os
import sys
import types

import numpy as np
import torch
import torchvision
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _fixture  # noqa: E402  (beside this script)
import rcnn_checkpoint_reference as photo  # noqa: E402
import yolo_seg_reference as shared  # noqa: E402

SOURCE = os.environ["DETR_SOURCE"]


def assign(cost):
    """scipy.optimize.linear_sum_assignment for a (queries, targets) matrix with few targets."""
    cost = np.asarray(cost)
    rows, columns = cost.shape
    best = min(itertools.permutations(range(rows), columns), key=lambda chosen: sum(cost[r, c] for c, r in enumerate(chosen)))
    order = np.argsort(best)
    return np.asarray(best)[order], np.arange(columns)[order]


optimize = types.ModuleType("scipy.optimize")
optimize.linear_sum_assignment = assign
sys.modules["scipy"], sys.modules["scipy.optimize"] = types.ModuleType("scipy"), optimize
sys.path.insert(0, SOURCE)
sys.modules["models"] = types.ModuleType("models")  # without models/__init__.py, which builds from command-line arguments
sys.modules["models"].__path__ = [os.path.join(SOURCE, "models")]
import util.misc  # noqa: E402,F401

positions = types.ModuleType("models.position_encoding")
positions.__package__ = "models"
sys.modules["models.position_encoding"] = positions
with open(os.path.join(SOURCE, "models", "position_encoding.py"), encoding="utf-8") as handle:
    text = handle.read()
assert text.count("dtype=torch.float32") == 3
exec(compile(text.replace("dtype=torch.float32", "dtype=torch.float64"), "position_encoding.py", "exec"), positions.__dict__)
from models.backbone import BackboneBase, FrozenBatchNorm2d, Joiner  # noqa: E402
from models.detr import DETR, PostProcess, SetCriterion  # noqa: E402
from models.matcher import HungarianMatcher  # noqa: E402
from models.transformer import Transformer  # noqa: E402

DATA = "tests/AiDotNet.Tests/ComputerVision/ReferenceData/"
OUT = _fixture.fixture_path(DATA + "detr_reference.json")
STEPS = 20
GAIN, NC, STRIDE, CHECKPOINT = 1.0, 5, 3, "detr-r50-e632da11.pth"
HEIGHT, WIDTH, IMAGE, SIDES, CONFIDENCE = 64, 96, (50, 90), (64, 96), 0.0155
SPREAD = {"query_embed.": 6.0, "class_embed.": 4.0, "bbox_embed.": 1.5}
BASE = {"hidden": 32, "heads": 4, "encoder": 2, "decoder": 3, "feed_forward": 48, "queries": 7,
        "pre_norm": False, "learned": False, "auxiliary": True}
CASES = {"Default": {}, "PreNorm": {"pre_norm": True}, "LearnedPositions": {"learned": True}, "NoAuxiliaryLosses": {"auxiliary": False},
         "NoEncoder": {"encoder": 0}, "OtherSizes": {"hidden": 24, "heads": 3, "encoder": 1, "decoder": 1, "feed_forward": 40, "queries": 9}}
# Two images: (class, pixel x1, y1, x2, y2) per object.
OBJECTS = [[(1, 6, 10, 38, 42), (3, 50, 22, 88, 54)], [(0, 14, 6, 46, 38)]]
MEAN = torch.tensor([0.485, 0.456, 0.406], dtype=torch.float64)
STD = torch.tensor([0.229, 0.224, 0.225], dtype=torch.float64)


def network(name, classes, s):
    channels = 512 if name == "resnet18" else 2048
    body = BackboneBase(getattr(torchvision.models, name)(weights=None, norm_layer=FrozenBatchNorm2d), True, channels, False)
    code = positions.PositionEmbeddingLearned(s["hidden"] // 2) if s["learned"] else positions.PositionEmbeddingSine(s["hidden"] // 2, normalize=True)
    backbone = Joiner(body, code)
    backbone.num_channels = channels
    transformer = Transformer(s["hidden"], s["heads"], s["encoder"], s["decoder"], s["feed_forward"], dropout=0.0,
                              normalize_before=s["pre_norm"], return_intermediate_dec=True)
    return DETR(backbone, transformer, num_classes=classes, num_queries=s["queries"], aux_loss=True)


def value(name, shape):
    if name.endswith(".weight") and len(shape) == 1:  # batch-norm and layer-norm scales
        name = name[:-len("weight")] + "bn.weight"
    # Queries as wide as nn.Embedding's own N(0, 1), and heads that separate them; otherwise all queries answer alike.
    return shared.value(name, shape, GAIN) * next((k for prefix, k in SPREAD.items() if name.startswith(prefix)), 1.0)


def build(s):
    model = network("resnet18", NC, s).double()
    with torch.no_grad():
        for name, tensor in model.state_dict().items():
            tensor.copy_(value(name, list(tensor.shape)))
    return model


def wave(height, width, *phases):
    i = torch.arange(3 * height * width, dtype=torch.float64)
    return torch.stack([(0.5 + 0.5 * torch.sin(0.1 * i + p)).reshape(3, height, width) for p in phases])


def loss_of(model, s):
    out = model(wave(HEIGHT, WIDTH, 0.3, 1.1))
    if not s["auxiliary"]:
        out.pop("aux_outputs")
    scale = torch.tensor([WIDTH, HEIGHT, WIDTH, HEIGHT], dtype=torch.float64)
    targets = [{"labels": torch.tensor([o[0] for o in objects]),
                "boxes": torch.tensor([[(a + c) / 2, (b + d) / 2, c - a, d - b] for _, a, b, c, d in objects], dtype=torch.float64) / scale}
               for objects in OBJECTS]
    weights = {"loss_ce": 1, "loss_bbox": 5, "loss_giou": 2}
    criterion = SetCriterion(NC, HungarianMatcher(1, 5, 2), weights, eos_coef=0.1, losses=["labels", "boxes"]).double()
    return sum(value * next((w for k, w in weights.items() if name.startswith(k)), 0) for name, value in criterion(out, targets).items())


def outputs(model):
    with torch.no_grad():
        out = model(wave(HEIGHT, WIDTH, 0.3))
    return torch.cat([torch.cat([o["pred_logits"].reshape(-1), o["pred_boxes"].reshape(-1)]) for o in [out] + out["aux_outputs"]])


def trained_parameters(model):
    return [(n, p) for n, p in model.named_parameters() if p.requires_grad]


def gradients(model, s):
    total = loss_of(model, s)
    total.backward()
    pairs = [(p.grad, p.detach()) for _, p in trained_parameters(model) if p.grad is not None]
    return {"loss": float(total), "gradient_abs_sum": float(sum(g.abs().sum() for g, _ in pairs)),
            "gradient_square_sum": float(sum((g * g).sum() for g, _ in pairs)),
            "gradient_weight_sum": float(sum((g * p).sum() for g, p in pairs))}


def train(s):
    model = build(s).train()
    named = trained_parameters(model)
    before = {n: p.detach().clone() for n, p in named}
    optimizer = torch.optim.AdamW([{"params": [p for n, p in named if "backbone" not in n]},
                                   {"params": [p for n, p in named if "backbone" in n], "lr": 1e-5}], lr=1e-4, weight_decay=1e-4)
    losses = []
    for _ in range(STEPS):
        optimizer.zero_grad()
        total = loss_of(model, s)
        total.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 0.1)
        optimizer.step()
        losses.append(float(total))
    updates = {n: p.detach() - before[n] for n, p in named}
    squares = {part: float(sum((u * u).sum() for n, u in updates.items() if ("backbone" in n) == (part == "backbone")))
               for part in ("backbone", "transformer")}
    return {"trained_losses": losses, "backbone_update_square_sum": squares["backbone"], "transformer_update_square_sum": squares["transformer"], "backbone_update_abs_sum": float(sum(u.abs().sum() for n, u in updates.items() if "backbone" in n)),
            "transformer_update_abs_sum": float(sum(u.abs().sum() for n, u in updates.items() if "backbone" not in n)),
            "trained_outputs": outputs(model.eval())[::STRIDE].tolist()}


def resized_size(width, height, size, longest):
    """get_size_with_aspect_ratio of datasets/transforms.py, whose module needs the COCO tools to import."""
    with open(os.path.join(SOURCE, "datasets", "transforms.py"), encoding="utf-8") as handle:
        lines = handle.read().split("    def get_size_with_aspect_ratio")[1].split("    def get_size(")[0]
    scope = {}
    exec("def get_size_with_aspect_ratio" + "\n".join(line[4:] if i else line for i, line in enumerate(lines.split("\n"))), scope)
    return scope["get_size_with_aspect_ratio"]((width, height), size, longest)


def detect(model, pixels, size, longest, confidence):
    height, width = pixels.shape[:2]
    to_height, to_width = resized_size(width, height, size, longest)
    image = Image.fromarray(pixels).resize((to_width, to_height), Image.BILINEAR)
    x = torch.from_numpy(np.array(image)).permute(2, 0, 1).double() / 255
    x = (x - MEAN[:, None, None]) / STD[:, None, None]
    with torch.no_grad():
        result = PostProcess()(model(x[None]), torch.tensor([[height, width]]))[0]
    rows = [[*box.tolist(), float(score), int(label)] for box, score, label in zip(result["boxes"], result["scores"], result["labels"]) if score > confidence]
    rows.sort(key=lambda row: -row[4])
    assert rows and all(a[4] - b[4] > 1e-9 for a, b in zip(rows, rows[1:])), "the detections need distinct scores"
    return rows


def published():
    path = os.path.join(os.environ["DETR_CHECKPOINTS"], CHECKPOINT)
    with open(path, "rb") as handle:
        digest = hashlib.sha256(handle.read()).hexdigest()
    assert digest.startswith("e632da11"), digest
    model = network("resnet50", 91, {**BASE, "hidden": 256, "heads": 8, "encoder": 6, "decoder": 6, "feed_forward": 2048, "queries": 100})
    model.load_state_dict(photo.legacy_state(path)["model"])
    pixels = (photo.photograph() * 255).round().permute(1, 2, 0).to(torch.uint8).numpy()
    return {"file": CHECKPOINT, "sha256": digest, "detections": detect(model.double().eval(), pixels, 800, 1333, 0.7)}


def layout(file, write):
    path = os.path.join(os.environ["DETR_CHECKPOINTS"], file)
    with open(path, "rb") as handle:
        digest = hashlib.sha256(handle.read()).hexdigest()
    assert digest.startswith(file[:-4].split("-")[-1]), digest
    tensors = photo.legacy_state(path)["model"]
    assert all(t.dtype == torch.float32 for t in tensors.values())
    values = torch.arange(1, len(tensors) + 1, dtype=torch.float32)
    state = {"model": {name: values[i].expand(t.shape) for i, (name, t) in enumerate(tensors.items())}}
    out = _fixture.fixture_path(f"{DATA}detr_{file.split('-')[1]}_layout.pth")
    if write:
        torch.save(state, out, _use_new_zipfile_serialization=False)
    stored = photo.legacy_state(out)["model"]
    assert list(stored) == list(tensors), out
    assert all(torch.equal(stored[name], expected) for name, expected in state["model"].items()), out
    print(os.path.basename(out), len(stored), "tensors", os.path.getsize(out), "bytes", flush=True)


def main():
    args = _fixture.parse_args(__doc__)
    for file in (CHECKPOINT, "detr-r101-2c7b67e5.pth"):
        layout(file, args.write)
    data = {"generator": "tools/reference-data/detr_reference.py", "torch": torch.__version__, "torchvision": torchvision.__version__,
            "gain": GAIN, "spread": SPREAD, "num_classes": NC, "input": [HEIGHT, WIDTH], "image": list(IMAGE), "sides": list(SIDES), "confidence": CONFIDENCE,
            "stride": STRIDE, "objects": [[list(o) for o in objects] for objects in OBJECTS], "models": {},
            "resized": [[h, w, *resized_size(w, h, 800, 1333)] for h, w in ((480, 640), (640, 480), (427, 640), (500, 1500), (1500, 501), (800, 900), (333, 333))]}
    pixels = (wave(*IMAGE, 0.3)[0] * 255).round().permute(1, 2, 0).to(torch.uint8).numpy()
    for name, changes in CASES.items():
        s = {**BASE, **changes}
        entry = {"settings": s, "outputs": outputs(build(s).eval())[::STRIDE].tolist(), **gradients(build(s).train(), s)}
        if name in ("Default", "PreNorm"):
            entry.update(train(s))
            entry["detections"] = detect(build(s).eval(), pixels, *SIDES, CONFIDENCE)
        data["models"][name] = entry
        print(name, len(entry["outputs"]), entry["loss"], entry["gradient_abs_sum"], len(entry.get("detections", [])), flush=True)
    data["published"] = published()
    print("published", len(data["published"]["detections"]), flush=True)
    _fixture.write_or_verify(OUT, data, args.write, relative_tolerance=1e-9, versions=("generator", "torch", "torchvision"))


if __name__ == "__main__":
    main()
