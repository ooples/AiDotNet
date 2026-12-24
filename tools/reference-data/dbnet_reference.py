"""Reference values for DBNet (DbnetReferenceTests) from MMOCR's implementation.

The authors' own repository has no licence, so the network, the targets, the losses and the decoding come from open-mmlab/mmocr
(Apache-2.0, commit 966296f26ac34cf0e96d40ab4a0a94c9a697909a) with torchvision's ResNet as the backbone, whose layers and tensor
names equal MMDetection's. MMOCR's modules run unchanged; the few names they import from mmcv, mmdet and mmengine are defined
here. Every state-dict tensor is filled from the hash formula of yolo_seg_reference.py, and in float64 on the CPU this records:

- the probability, threshold and binary maps of a 64x96 input in inference mode;
- the training loss of two images for two sets of settings, with sums over the gradients of all parameters;
- the losses of STEPS steps of SGD with weight decay and the polynomial schedule, and the maps after them;
- the detections of a 110x170 image, resized and padded as the test pipeline does it, as rectangles and as polygons;
- cases of the integer geometry (contours, simplified polygons, filled polygons, outlines) from OpenCV and Clipper;
- what the published checkpoints detect in the drawn image of east_reference.json.

Set MMOCR_SOURCE to a checkout at that commit, DBNET_CHECKPOINTS to a directory with the checkpoints named in PUBLISHED, and
DBNET_PACKAGES to a directory with pyclipper and shapely.

python tools/reference-data/dbnet_reference.py [--write]
"""
import base64
import hashlib
import importlib.util
import os
import sys
import types

import cv2
import numpy as np
import torch
import torch.nn as nn
import torchvision

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.environ["DBNET_PACKAGES"])
import _fixture  # noqa: E402  (beside this script)
import pyclipper  # noqa: E402
import rcnn_checkpoint_reference as checkpoints  # noqa: E402
import yolo_seg_reference as shared  # noqa: E402

SOURCE = os.environ["MMOCR_SOURCE"]


class Registry:
    """Builds a registered module from its configuration."""
    def __init__(self):
        self.kinds = {}

    def register_module(self):
        return lambda kind: self.kinds.setdefault(kind.__name__, kind)

    def build(self, config):
        config = dict(config)
        return self.kinds[config.pop("type")](**config)


class ConvModule(nn.Module):
    """mmcv's block without normalization and activation, which is all DBNet's neck uses."""
    def __init__(self, inputs, outputs, kernel, bias, conv_cfg, norm_cfg, act_cfg, inplace, padding=0):
        super().__init__()
        assert conv_cfg is None and norm_cfg is None and act_cfg is None
        self.conv = nn.Conv2d(inputs, outputs, kernel, padding=padding, bias=bias)

    def forward(self, x):
        return self.conv(x)


class Head(nn.Module):
    def __init__(self, module_loss, postprocessor, init_cfg):
        super().__init__()
        self.module_loss, self.postprocessor = REGISTRY.build(module_loss), REGISTRY.build(postprocessor)


class Post:
    def __init__(self, text_repr_type="poly", rescale_fields=None):
        self.text_repr_type = text_repr_type


class Module(nn.Module):
    def __init__(self, init_cfg=None):
        super().__init__()


class Anything:
    """Stands for a type that only annotations name."""


REGISTRY = Registry()


def stub(name, **members):
    module = sys.modules.setdefault(name, types.ModuleType(name))
    module.__path__ = []
    for key, member in members.items():
        setattr(module, key, member)


def load(name, path):
    spec = importlib.util.spec_from_file_location(name, os.path.join(SOURCE, "mmocr", path))
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def multi_apply(function, *arguments):
    return tuple(map(list, zip(*map(function, *arguments))))


for package in ("mmocr", "mmocr.models", "mmocr.models.textdet", "mmocr.models.textdet.module_losses", "mmocr.models.textdet.postprocessors",
                "mmocr.models.common", "mmocr.models.common.losses", "mmengine", "mmcv", "mmdet", "mmdet.models"):
    stub(package)
stub("mmengine.model", Sequential=nn.Sequential, BaseModule=Module, ModuleList=nn.ModuleList)
stub("mmengine.structures", InstanceData=types.SimpleNamespace)
stub("mmengine.logging", MMLogger=types.SimpleNamespace(get_current_instance=lambda: None))
stub("mmengine.utils", is_list_of=lambda items, kind: isinstance(items, list) and all(isinstance(item, kind) for item in items))
# Since torch 1.13 MMOCR turns its L1 loss into a smooth one with a bend of 1e-6; for an earlier version it is the paper's.
stub("mmocr", digit_version=lambda text: [1, 12, 0] if text == torch.__version__ else [int(part) for part in text.split(".")])
stub("mmcv.cnn", ConvModule=ConvModule)
stub("mmdet.models.utils", multi_apply=multi_apply)
stub("mmocr.registry", MODELS=REGISTRY)
stub("mmocr.structures", TextDetDataSample=Anything)
stub("mmocr.utils.typing_utils", DetSampleList=Anything, ArrayLike=Anything)
stub("mmocr.models.textdet.heads", BaseTextDetHead=Head)
stub("mmocr.models.textdet.module_losses.base", BaseTextDetModuleLoss=Module)
stub("mmocr.models.textdet.postprocessors.base", BaseTextDetPostProcessor=Post)
stub("mmocr.utils", bbox2poly=None, valid_boundary=None)
stub("mmocr.utils.check_argument", is_2dlist=None)
polygons = load("mmocr.utils.polygon_utils", "utils/polygon_utils.py")
stub("mmocr.utils", offset_polygon=polygons.offset_polygon)
for part in ("bce_loss", "dice_loss", "l1_loss"):
    load("mmocr.models.common.losses." + part, f"models/common/losses/{part}.py")
load("mmocr.models.textdet.module_losses.seg_based_module_loss", "models/textdet/module_losses/seg_based_module_loss.py")
load("mmocr.models.textdet.module_losses.db_module_loss", "models/textdet/module_losses/db_module_loss.py")
load("mmocr.models.textdet.postprocessors.db_postprocessor", "models/textdet/postprocessors/db_postprocessor.py")
load("mmocr.models.textdet.necks.fpn_cat", "models/textdet/necks/fpn_cat.py")
load("mmocr.models.textdet.heads.db_head", "models/textdet/heads/db_head.py")

DATA = "tests/AiDotNet.Tests/ComputerVision/ReferenceData/"
OUT = _fixture.fixture_path(DATA + "dbnet_reference.json")
STEPS, TOTAL_STEPS, GAIN, STRIDE = 10, 15, 1.0, 11
HEIGHT, WIDTH, IMAGE, SHORT, LONG = 64, 96, (110, 170), 80, 120
MEAN, DEVIATION = [123.675, 116.28, 103.53], [58.395, 57.12, 57.375]
# Two words, one too small to train on; a bent word with eight corners and a word that shrinks to nothing is ignored too.
TEXTS = [[[[8, 10], [60, 14], [58, 40], [6, 34]], [[70, 48], [80, 48], [80, 53], [70, 53]]],
         [[[10, 30], [30, 16], [55, 14], [80, 26], [72, 44], [52, 34], [34, 36], [20, 46]]]]
# The probability varies more over the map and is above the threshold in a few regions; the binary map is not saturated.
SPREAD = {"det_head.binarize.6.weight": 6.0}
SHIFT = {"det_head.binarize.6.bias": -0.8}
LOSSES = {
    "Default": {},
    "Weights": {"probability": 1.0, "threshold": 3.0, "binary": 2.0, "shrink": 0.6, "minimum": 0.2, "maximum": 0.8, "side": 4.0, "ratio": 2.0, "k": 20.0},
}
PUBLISHED = {
    "Resnet18Icdar": ("dbnet_resnet18_fpnc_1200e_icdar2015_20220825_221614-7c0e94f2.pth", 18, "quad"),
    "Resnet50Icdar": ("dbnet_resnet50_1200e_icdar2015_20221102_115917-54f50589.pth", 50, "quad"),
    "Resnet18Totaltext": ("dbnet_resnet18_fpnc_1200e_totaltext-3ed3233c.pth", 18, "poly"),
}


class Network(nn.Module):
    def __init__(self, depth, form="quad", settings=None):
        super().__init__()
        s = settings or {}
        self.k, self.binary = s.get("k", 50.0), s.get("binary", 1.0)
        self.backbone = {18: torchvision.models.resnet18, 50: torchvision.models.resnet50}[depth](weights=None)
        self.backbone.fc = nn.Identity()
        self.neck = REGISTRY.build(dict(type="FPNC", in_channels=[64, 128, 256, 512] if depth == 18 else [256, 512, 1024, 2048], lateral_channels=256))
        loss = dict(type="DBModuleLoss", loss_prob=dict(type="MaskedBalancedBCEWithLogitsLoss", negative_ratio=s.get("ratio", 3)),
                    weight_prob=s.get("probability", 5.0), weight_thr=s.get("threshold", 10.0), shrink_ratio=s.get("shrink", 0.4),
                    thr_min=s.get("minimum", 0.3), thr_max=s.get("maximum", 0.7), min_sidelength=s.get("side", 8))
        self.det_head = REGISTRY.build(dict(type="DBHead", in_channels=256, module_loss=loss, postprocessor=dict(type="DBPostprocessor", text_repr_type=form)))

    def forward(self, x):
        b = self.backbone
        x, stages = b.maxpool(b.relu(b.bn1(b.conv1(x)))), []
        for stage in (b.layer1, b.layer2, b.layer3, b.layer4):
            x = stage(x)
            stages.append(x)
        logits, threshold, _, probability = self.det_head(self.neck(stages), mode="both")
        # The head's own binarization has the factor 50 written into it.
        return logits, threshold, self.det_head._diff_binarize(probability, threshold, self.k), probability

    def loss(self, x):
        parts = self.det_head.module_loss(self(x)[:3], samples())
        return parts["loss_prob"] + parts["loss_thr"] + (self.binary * parts["loss_db"])


class Instances:
    def __init__(self, items, ignored):
        self.polygons, self.ignored = items, ignored

    def __getitem__(self, chosen):
        return Instances([item for item, keep in zip(self.polygons, chosen.tolist()) if keep], self.ignored[chosen])


def samples():
    return [types.SimpleNamespace(img_shape=(HEIGHT, WIDTH), gt_instances=Instances(
        [np.array(text, np.float32).reshape(-1) for text in texts], torch.zeros(len(texts), dtype=torch.bool))) for texts in TEXTS]


def value(name, shape):
    if name.endswith(".weight") and len(shape) == 1:  # batch-norm scales
        name = name[:-len("weight")] + "bn.weight"
    return (shared.value(name, shape, GAIN) * SPREAD.get(name, 1.0)) + SHIFT.get(name, 0.0)


def build(form="quad", settings=None):
    model = Network(18, form, settings).double()
    with torch.no_grad():
        for name, tensor in model.state_dict().items():
            if tensor.is_floating_point():
                tensor.copy_(value(name, list(tensor.shape)))
    return model


def wave(height, width, *phases):
    """Images from 0 to 255, normalized."""
    i = torch.arange(3 * height * width, dtype=torch.float64)
    x = torch.stack([255 * (0.5 + 0.5 * torch.sin(0.1 * i + p)).reshape(3, height, width) for p in phases])
    return (x - torch.tensor(MEAN).double().view(3, 1, 1)) / torch.tensor(DEVIATION).double().view(3, 1, 1)


def maps(model):
    with torch.no_grad():
        _, threshold, binary, probability = model.eval()(wave(HEIGHT, WIDTH, 0.3))
    return torch.cat([probability.reshape(-1), threshold.reshape(-1), binary.reshape(-1)])[::STRIDE].tolist()


def gradients(settings):
    model = build(settings=settings).train()
    total = model.loss(wave(HEIGHT, WIDTH, 0.3, 1.1))
    total.backward()
    pairs = [(p.grad, p.detach()) for p in model.parameters() if p.grad is not None]
    return {"settings": settings, "loss": float(total), "gradient_abs_sum": float(sum(g.abs().sum() for g, _ in pairs)),
            "gradient_square_sum": float(sum((g * g).sum() for g, _ in pairs)),
            "gradient_weight_sum": float(sum((g * p).sum() for g, p in pairs))}


def train():
    model = build().train()
    optimizer, steps = torch.optim.SGD(model.parameters(), lr=0.007, momentum=0.9, weight_decay=0.0001), []
    # PolyLR of configs/textdet/_base_/schedules/schedule_sgd_100k.py, with TOTAL_STEPS steps.
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda n: (((0.007 - 1e-7) * ((1 - (n / TOTAL_STEPS)) ** 0.9)) + 1e-7) / 0.007)
    for _ in range(STEPS):
        total = model.loss(wave(HEIGHT, WIDTH, 0.3, 1.1))
        optimizer.zero_grad()
        total.backward()
        optimizer.step()
        schedule.step()
        steps.append(float(total))
    return {"losses": steps, "maps": maps(model)}


def detections(model, pixels, short, long):
    """The corners in the image and the score of each region, resized as mmcv and padded as TextDetDataPreprocessor do it."""
    height, width = pixels.shape[:2]
    scale = min(long / max(height, width), short / min(height, width))
    size = (int((width * scale) + 0.5), int((height * scale) + 0.5))
    resized = cv2.resize(pixels, size, interpolation=cv2.INTER_LINEAR).astype(np.float64)
    x = torch.from_numpy((resized - np.array(MEAN)) / np.array(DEVIATION)).permute(2, 0, 1)[None]
    x = nn.functional.pad(x, (0, -size[0] % 32, 0, -size[1] % 32))
    with torch.no_grad():
        probability = model.eval()(x)[3][0]
    found = model.det_head.postprocessor.get_text_instances(probability, types.SimpleNamespace()).pred_instances
    ratios = np.array([size[0] / width, size[1] / height])
    rows = [[float(score), *(np.asarray(polygon, np.float64).reshape(-1, 2) / ratios).reshape(-1).tolist()]
            for polygon, score in zip(found.polygons, found.scores)]
    return sorted(rows, reverse=True)


def geometry():
    """Masks with their contours, and for each contour its simplification, filling and outline."""
    random, cases = np.random.default_rng(5), []
    for size, blur, level in [((24, 32), 1.5, 0.6), ((30, 22), 2.5, 0.5), ((26, 26), 0.8, 0.7)]:
        noise = cv2.GaussianBlur(random.random(size).astype(np.float32), (0, 0), blur)
        mask = (noise > np.quantile(noise, level)).astype(np.uint8)
        found, _ = cv2.findContours(mask * 255, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        borders = []
        for contour in sorted(found, key=lambda c: c.reshape(-1).tolist()):
            simple = cv2.approxPolyDP(contour, 0.03 * cv2.arcLength(contour, True), True).reshape(-1, 2)
            filled = np.zeros(size, np.uint8)
            cv2.fillPoly(filled, [simple.astype(np.int32)], 1)
            borders.append({"contour": contour.reshape(-1).tolist(), "simple": simple.reshape(-1).tolist(), "filled": int(filled.sum()),
                            "filled_moment": int((filled * np.arange(filled.size).reshape(size)).sum())})
        cases.append({"size": list(size), "mask": "".join(map(str, mask.reshape(-1))), "borders": borders})
    outlines = []
    for text in [t for texts in TEXTS for t in texts]:
        for distance in (-3.0, 2.4, 6.7):
            clipper = pyclipper.PyclipperOffset()
            clipper.AddPath(text, pyclipper.JT_ROUND, pyclipper.ET_CLOSEDPOLYGON)
            filled = np.zeros((HEIGHT, WIDTH), np.uint8)
            paths = clipper.Execute(distance)
            for path in paths:
                cv2.fillPoly(filled, [np.array(path, np.int32)], 1)
            outlines.append({"polygon": np.array(text).reshape(-1).tolist(), "distance": distance, "paths": len(paths), "filled": int(filled.sum()),
                             "filled_moment": int((filled * np.arange(filled.size).reshape(HEIGHT, WIDTH)).sum())})
    return {"masks": cases, "outlines": outlines}


class Ignored:
    """Takes the place of the training log a checkpoint contains."""
    def __setstate__(self, state):
        pass


def published():
    """What the published weights find in the drawn image, which east_reference.py made."""
    Ignored.__module__, Ignored.__name__, Ignored.__qualname__ = "mmengine.logging.history_buffer", "HistoryBuffer", "HistoryBuffer"
    arrays = np._core.multiarray
    torch.serialization.add_safe_globals([Ignored, np.ndarray, np.dtype, np.dtypes.Float64DType, np.dtypes.Int64DType,
                                          (arrays._reconstruct, "numpy.core.multiarray._reconstruct"), (arrays.scalar, "numpy.core.multiarray.scalar")])
    image, cases = _fixture.load(DATA + "east_reference.json")["published"], {}
    gray = np.frombuffer(base64.b64decode(image["gray"]), np.uint8).reshape(image["image"])
    for name, (file, depth, form) in PUBLISHED.items():
        path = os.path.join(os.environ["DBNET_CHECKPOINTS"], file)
        model = Network(depth, form).double()
        state = {key: tensor for key, tensor in checkpoints.legacy_state(path)["state_dict"].items() if not key.startswith("data_preprocessor.")}
        model.load_state_dict(state)
        with open(path, "rb") as handle:
            digest = hashlib.sha256(handle.read()).hexdigest()
        cases[name] = {"file": file, "sha256": digest, "depth": depth, "form": form, "detections": detections(model, np.repeat(gray[:, :, None], 3, 2), 736, 1333)}
        print(name, np.round(np.array([row[:9] for row in cases[name]["detections"]]), 2).tolist(), flush=True)
    return cases


def compute():
    i = np.arange(3 * IMAGE[0] * IMAGE[1], dtype=np.float64)
    pixels = np.round(255 * (0.5 + 0.5 * np.sin(0.1 * i + 0.3))).reshape(3, *IMAGE).transpose(1, 2, 0).astype(np.uint8)
    found = {}
    for form in ("quad", "poly"):  # the polygons of a random network's map are many: the first ones are enough
        rows = detections(build(form), pixels, SHORT, LONG)
        found[form] = {"count": len(rows), "first": rows[:60]}
    data = {"source": "open-mmlab/mmocr 966296f26ac34cf0e96d40ab4a0a94c9a697909a", "gain": GAIN, "spread": SPREAD, "shift": SHIFT, "stride": STRIDE,
            "input": [HEIGHT, WIDTH], "image": list(IMAGE), "short": SHORT, "long": LONG, "texts": TEXTS, "total_steps": TOTAL_STEPS, "maps": maps(build()),
            "losses": {name: gradients(s) for name, s in LOSSES.items()}, "training": train(),
            "detections": found, "geometry": geometry(), "published": published()}
    third = len(data["maps"]) // 3
    print([(round(min(m), 3), round(max(m), 3)) for m in (data["maps"][:third], data["maps"][third:2 * third], data["maps"][2 * third:])])
    print({name: (c["loss"], c["gradient_abs_sum"]) for name, c in data["losses"].items()}, data["training"]["losses"])
    print([(form, c["count"], [(round(r[0], 3), len(r) // 2) for r in c["first"][:20]]) for form, c in found.items()], flush=True)
    return data


if __name__ == "__main__":
    arguments = _fixture.parse_args(__doc__)
    values = {"generator": "tools/reference-data/dbnet_reference.py", "torch": torch.__version__, "opencv": cv2.__version__, **compute()}
    _fixture.write_or_verify(OUT, values, arguments.write, relative_tolerance=1e-9, versions=("generator", "torch", "opencv"))
