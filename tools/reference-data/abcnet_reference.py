"""Reference values for ABCNet (AbcNetReferenceTests).

ABCNet's own code may not be used commercially, so nothing here comes from it and this is not a comparison with it. The network is put
together from the paper (arXiv 2002.10200) and torchvision (BSD licence), whose FCOS computes the detector's losses and detections
unchanged:

- torchvision's ResNet-18, feature pyramid with P6 and P7, FCOS heads, compute_loss, postprocess_detections and image transform;
- from the paper: the convolution for the 16 coordinates, the least-squares fit of the control points, BezierAlign and the recognizer of
  Table 1 with CTC;
- decided by AiDotNet, where the paper is silent: the list in the remarks of ABCNet<T>.

Every state-dict tensor is filled from the hash formula of yolo_seg_reference.py, and in float64 on the CPU this records the outputs, the
targets, the loss of two images with sums over its gradients for several sets of settings, the losses of STEPS steps of SGD with
momentum, weight decay and a learning rate that falls at MILESTONES, and the texts found in a resized image. The part "learning" gives the
weights the sizes the network starts from, and trains on the image of the shared overfit test until both of its words are found.

python tools/reference-data/abcnet_reference.py [--write]
"""
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F
import torchvision
from torch import nn
from torchvision.models.detection.backbone_utils import BackboneWithFPN
from torchvision.models.detection.fcos import FCOS, FCOSHead
from torchvision.ops.feature_pyramid_network import LastLevelP6P7

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _fixture  # noqa: E402  (beside this script)
import yolo_seg_reference as shared  # noqa: E402

OUT = _fixture.fixture_path("tests/AiDotNet.Tests/ComputerVision/ReferenceData/abcnet_reference.json")
CHANNELS, HIDDEN, CHARACTERS, SAMPLE = 32, 16, "HELOTX", (6, 14)
HEIGHT, WIDTH, IMAGE, SIDES = 128, 192, (110, 170), (128, 192)
STEPS, MILESTONES, GAIN, STRIDE = 6, [2, 4], 1.6, 7
STRIDES = [8, 16, 32, 64, 128]
# Boxes of a few cells, scores on either side of the threshold and curves that enclose an area.
SPREAD = {"head.regression_head.bbox_reg.weight": 0.3, "head.classification_head.cls_logits.weight": 0.5, "head.regression_head.bezier.weight": 0.15}
SHIFT = {"head.regression_head.bbox_reg.bias": 2.0}
CURVE_SHIFT = [0.2, 0.3, 1.4, 0.1, 2.6, 0.2, 3.8, 0.4, 0.3, 3.6, 1.5, 3.9, 2.5, 3.8, 3.7, 3.5]

# A bent text of seven points a side, a straight one, one that nobody could read; then a tiny one inside a big one.
ARCH = [[100 - 62 * np.cos(np.pi * i / 6), 70 - 44 * np.sin(np.pi * i / 6)] for i in range(7)]
ARCH += [[100 + 38 * np.cos(np.pi * i / 6), 72 - 22 * np.sin(np.pi * i / 6)] for i in range(7)]
TEXTS = [[{"points": ARCH, "text": "HELLO"}, {"points": [[20, 90], [84, 96], [82, 118], [18, 112]], "text": "TOTE"},
          {"points": [[120, 90], [180, 90], [180, 120], [120, 120]], "text": None}],
         [{"points": [[10, 8], [182, 8], [182, 118], [10, 118]], "text": "XxL"}, {"points": [[80, 52], [100, 52], [120, 56], [118, 74], [100, 70], [80, 70]], "text": "LEET"}]]
LOSSES = {
    "Default": {},
    "Settings": {"radius": 2.5, "alpha": 0.4, "gamma": 1.5, "curve_weight": 2.0, "beta": 0.25, "recognition_weight": 0.5},
    "DetectorAlone": {"recognition_weight": 0.0},
    "NoText": {"no_text": True},
}

# The common start of the learning test: the first one tried, which finds both words and nothing else within these steps. Its reading changes from step to step.
# None of the starts tried read a word correctly: eight with a recognizer of 16 units in 160 steps, two with 64 units in 300.
LEARNING = {"salt": "0:", "channels": 64, "hidden": 64, "characters": "HITEL", "side": 64, "steps": 50, "gain": 2 ** 0.5}
GLYPHS = {"H": [17, 17, 17, 31, 17, 17, 17], "I": [31, 4, 4, 4, 4, 4, 31], "T": [31, 4, 4, 4, 4, 4, 4],
          "E": [31, 16, 16, 30, 16, 16, 31], "L": [16, 16, 16, 16, 16, 16, 31]}


class Recognizer(nn.Module):
    def __init__(self, channels, hidden, classes):
        super().__init__()
        self.conv = nn.ModuleList(nn.Conv2d(channels, channels, 3, (1 if i < 4 else 2, 1), 1) for i in range(6))
        self.lstm = nn.LSTM(channels, hidden, bidirectional=True)
        self.fc = nn.Linear(2 * hidden, classes)

    def forward(self, x):
        for conv in self.conv:
            x = F.relu(conv(x))
        return self.fc(self.lstm(x.mean(2).permute(2, 0, 1))[0])  # [columns, texts, classes]


class ABCNet(nn.Module):
    def __init__(self, resnet="resnet18", channels=CHANNELS, hidden=HIDDEN, characters=CHARACTERS, sample=SAMPLE, sides=SIDES):
        super().__init__()
        body = getattr(torchvision.models, resnet)(weights=None)
        inputs = [64, 128, 256, 512] if resnet in ("resnet18", "resnet34") else [256, 512, 1024, 2048]
        self.backbone = BackboneWithFPN(body, {f"layer{i + 1}": str(i) for i in range(4)}, inputs, channels, LastLevelP6P7(channels, channels))
        self.head = FCOSHead(channels, 1, 1)
        self.head.regression_head.bezier = nn.Conv2d(channels, 16, 3, padding=1)
        nn.init.normal_(self.head.regression_head.bezier.weight, std=0.01)
        nn.init.zeros_(self.head.regression_head.bezier.bias)
        self.recognition = Recognizer(channels, hidden, len(characters) + 2)
        for conv in self.recognition.conv:
            nn.init.kaiming_uniform_(conv.weight, nonlinearity="relu")
            nn.init.zeros_(conv.bias)
        # FCOS's own methods, without a second set of parameters.
        self.rules = [FCOS(self.backbone, 1, head=self.head, min_size=sides[0], max_size=sides[1])]
        self.characters, self.sample = characters, sample

    def forward(self, x):
        levels = list(self.backbone(x).values())
        out = self.head(levels[1:])
        curves = [self.head.regression_head.bezier(self.head.regression_head.conv(level)) for level in levels[1:]]
        out["curves"] = torch.cat([c.permute(0, 2, 3, 1).reshape(len(x), -1, 16) for c in curves], 1)
        return out, levels[:3], [c.shape[-2] * c.shape[-1] for c in curves]

    def read(self, maps, images, boxes, curves):
        """The class scores of texts, [columns, texts, classes], in the order they came."""
        rows = []
        for image, box, points in zip(images, boxes, curves):
            size = np.sqrt(max(box[2] - box[0], 0) * max(box[3] - box[1], 0))
            level = min(max(int(np.floor(4 + np.log2(size / 224 + 1e-8))), 2), 4) - 2
            feature, stride = maps[level][image:image + 1], 4 << level
            rows.append(F.grid_sample(feature, grid(points, feature.shape[-2:], stride, self.sample).to(feature.dtype), align_corners=False))
        return self.recognition(torch.cat(rows))


def bernstein(t):
    return np.stack([(1 - t) ** 3, 3 * t * (1 - t) ** 2, 3 * t ** 2 * (1 - t), t ** 3], -1)


def grid(points, size, stride, sample):
    """BezierAlign (Sec. 2.2): between the points of both curves at t, at the centres of the output's cells."""
    points, (height, width) = np.asarray(points, np.float64).reshape(8, 2), sample
    basis = bernstein((np.arange(width) + 0.5) / width)
    top, bottom = basis @ points[:4], basis @ points[4:]
    down = ((np.arange(height) + 0.5) / height)[:, None, None]
    at = bottom * down + top * (1 - down)
    return torch.from_numpy(at / stride / np.array([size[1], size[0]]) * 2 - 1)[None]


def fit(points):
    """The control points of one side (Sec. 2.1.1): the ends as they are, least squares for the two others."""
    points = np.asarray(points, np.float64)
    if len(points) == 2:  # "we interpolate additional two control points in the tripartite points of each long side"
        return np.stack([points[0] + (points[1] - points[0]) * k / 3 for k in range(4)])
    lengths = np.concatenate([[0], np.cumsum(np.linalg.norm(np.diff(points, axis=0), axis=1))])
    basis = bernstein(lengths / lengths[-1])
    # The two inner points as offsets from the straight line's thirds, of which lstsq finds the shortest where three points leave them open.
    line = np.stack([points[0] + (points[-1] - points[0]) * k / 3 for k in range(4)])
    inner = np.linalg.lstsq(basis[:, 1:3], points - basis @ line, rcond=1e-6)[0]
    return np.concatenate([line[:1], line[1:3] + inner, line[3:]])


def control_points(polygon):
    half = len(polygon) // 2
    return np.concatenate([fit(polygon[:half]), fit(polygon[half:][::-1])])


def box_of(polygon):
    polygon = np.asarray(polygon, np.float64)
    return [*polygon.min(0).tolist(), *polygon.max(0).tolist()]


def anchors(height, width):
    """FCOS's locations as torchvision wants them, squares of a stride's size around the cells' centres."""
    rows = []
    for stride in STRIDES:
        y, x = np.mgrid[0:-(-height // stride), 0:-(-width // stride)] * stride
        rows.append(np.stack([x, y, x + stride, y + stride], -1).reshape(-1, 4))
    return torch.from_numpy(np.concatenate(rows)).double()


def loss_of(model, x, texts, settings):
    out, maps, counts = model(x)
    rules, places = model.rules[0], anchors(*x.shape[-2:]).to(x.dtype)
    rules.center_sampling_radius = settings.get("radius", 1.5)
    goals = [{"boxes": torch.tensor([box_of(t["points"]) for t in image], dtype=x.dtype).reshape(-1, 4), "labels": torch.zeros(len(image), dtype=torch.int64)} for image in texts]
    # torchvision fixes the focal loss's alpha and gamma, so its function gets them bound here.
    fcos = sys.modules[FCOS.__module__]
    focal = torchvision.ops.sigmoid_focal_loss
    fcos.sigmoid_focal_loss = lambda a, b, reduction: focal(a, b, settings.get("alpha", 0.25), settings.get("gamma", 2), reduction)
    matches = []
    compute = model.head.compute_loss
    model.head.compute_loss = lambda t, h, a, m: (matches.extend(m), compute(t, h, a, m))[1]
    try:
        parts = rules.compute_loss(goals, out, [places] * len(texts), counts)
    finally:
        fcos.sigmoid_focal_loss = focal
        del model.head.compute_loss
    sizes, wanted, found = (places[:, 2] - places[:, 0]).numpy(), [], []
    for b, image in enumerate(texts):
        for place, match in enumerate(matches[b].tolist()):
            if match >= 0:
                corner = np.array(box_of(image[match]["points"])[:2])
                wanted.append((control_points(image[match]["points"]) - corner).reshape(-1) / sizes[place])
                found.append(out["curves"][b, place])
    if found:
        curves = F.smooth_l1_loss(torch.stack(found), torch.from_numpy(np.stack(wanted)).to(x.dtype), beta=settings.get("beta", 1.0))
        parts["curves"] = settings.get("curve_weight", 1.0) * curves
    known = [(b, t) for b, image in enumerate(texts) for t in image if t["text"]]
    weight = settings.get("recognition_weight", 1.0)
    if known and weight:
        scores = model.read(maps, [b for b, _ in known], [box_of(t["points"]) for _, t in known], [control_points(t["points"]) for _, t in known])
        classes = [[model.characters.find(c) if c in model.characters else len(model.characters) for c in t["text"]] for _, t in known]
        parts["reading"] = weight * F.ctc_loss(scores.log_softmax(-1), torch.tensor(sum(classes, [])), [scores.shape[0]] * len(known),
                                               [len(c) for c in classes], blank=len(model.characters) + 1)
    return sum(parts.values()), parts, matches


def detect(model, picture, threshold=0.2, overlap=0.6, candidates=1000, limit=1000):
    """The texts of an image [3, H, W] from 0 to 255: the score, the eight control points in the image's pixels and what was read."""
    rules = model.rules[0]
    rules.score_thresh, rules.nms_thresh, rules.topk_candidates, rules.detections_per_img = threshold, overlap, candidates, limit
    batch, _ = rules.transform([picture / 255])
    height, width = batch.image_sizes[0]
    with torch.no_grad():
        out, maps, counts = model(batch.tensors)
        places = anchors(*batch.tensors.shape[-2:]).to(picture.dtype)
        split = {name: list(value.split(counts, 1)) for name, value in out.items()}
        found = rules.postprocess_detections(split, [list(places.split(counts))], [(height, width)])[0]
        if not len(found["boxes"]):
            return []
        boxes = rules.box_coder.decode(out["bbox_regression"][0], places)
        clipped = torchvision.ops.clip_boxes_to_image(boxes, (height, width))
        scores = torch.sqrt(out["cls_logits"][0].sigmoid() * out["bbox_ctrness"][0].sigmoid())[:, 0]
        rows = [int(((clipped - box).abs().sum(1) + (scores - score).abs()).argmin()) for box, score in zip(found["boxes"], found["scores"])]
        sizes = places[:, 2] - places[:, 0]
        curves = [(boxes[i, None, :2] + out["curves"][0, i].reshape(8, 2) * sizes[i]).numpy() for i in rows]
        reading = model.read(maps, [0] * len(rows), boxes[rows].tolist(), curves).argmax(-1).T.tolist()
    scale, texts = np.array([picture.shape[2] / width, picture.shape[1] / height]), []
    for i, points, classes in zip(rows, curves, reading):
        kept = [c for previous, c in zip([None] + classes, classes) if c != previous and c != len(model.characters) + 1]
        texts.append({"score": float(scores[i]), "points": (points * scale).reshape(-1).tolist(), "text": "".join((model.characters + "\ufffd")[c] for c in kept)})
    return texts


def fill(model, gain, spread, shift, salt=""):
    with torch.no_grad():
        for name, tensor in model.state_dict().items():
            if tensor.is_floating_point():
                # One-dimensional weights are the scales of a normalization.
                role = name[:-len("weight")] + "bn.weight" if name.endswith(".weight") and tensor.dim() == 1 else name
                tensor.copy_((shared.value(salt + role, list(tensor.shape), gain) * spread.get(name, 1.0)) + shift.get(name, 0.0))
        # PyTorch's LSTM adds two biases where the equations have one, and so learns their sum twice as fast. One of them holds the sum here.
        for name, bias in model.recognition.lstm.named_parameters():
            if name.startswith("bias_hh"):
                getattr(model.recognition.lstm, name.replace("bias_hh", "bias_ih")).add_(bias)
                bias.zero_()
                bias.requires_grad_(False)
    return model


def build():
    model = fill(ABCNet().double(), GAIN, SPREAD, SHIFT)
    with torch.no_grad():
        model.head.regression_head.bezier.bias.add_(torch.tensor(CURVE_SHIFT, dtype=torch.float64))
    return model


def picture(height, width, phase):
    i = torch.arange(3 * height * width, dtype=torch.float64)
    return (255 * (0.5 + 0.5 * torch.sin(0.1 * i + phase))).reshape(3, height, width)


def batch(model, *phases):
    return model.rules[0].transform([picture(HEIGHT, WIDTH, phase) / 255 for phase in phases])[0].tensors


def predict(model):
    with torch.no_grad():
        out, _, _ = model.eval()(batch(model, 0.3))
    names = ("cls_logits", "bbox_regression", "bbox_ctrness", "curves")
    return {"sizes": [out[name].numel() for name in names], "values": torch.cat([out[name].reshape(-1) for name in names])[::STRIDE].tolist()}


def gradients(settings):
    model = build().train()
    texts = [[], []] if settings.get("no_text") else TEXTS
    total, parts, matches = loss_of(model, batch(model, 0.3, 1.1), texts, settings)
    total.backward()
    pairs = [(p.grad, p.detach()) for p in model.parameters() if p.grad is not None]
    return {"settings": settings, "matches": [m.tolist() for m in matches], "loss": float(total), "parts": {k: float(v) for k, v in parts.items()},
            "gradient_abs_sum": float(sum(g.abs().sum() for g, _ in pairs)), "gradient_square_sum": float(sum((g * g).sum() for g, _ in pairs)),
            "gradient_weight_sum": float(sum((g * p).sum() for g, p in pairs))}


def train():
    model, losses = build().train(), []
    optimizer = torch.optim.SGD(model.parameters(), lr=0.01, momentum=0.9, weight_decay=0.0001)
    schedule = torch.optim.lr_scheduler.MultiStepLR(optimizer, MILESTONES, 0.1)
    for _ in range(STEPS):
        total, _, _ = loss_of(model, batch(model, 0.3, 1.1), TEXTS, {})
        optimizer.zero_grad()
        total.backward()
        optimizer.step()
        schedule.step()
        losses.append(float(total))
    return {"losses": losses, "values": predict(model)["values"]}


def words():
    """The image of TextDetectionTestBase's overfit test: HI and TEL in white on black, each letter's dots three pixels wide."""
    side = LEARNING["side"]
    image, texts = torch.zeros(side, side, dtype=torch.float64), []
    for text, left, top in (("HI", 6, 6), ("TEL", 8, 38)):
        for position, letter in enumerate(text):
            for row in range(7):
                for column in range(5):
                    if GLYPHS[letter][row] >> (4 - column) & 1:
                        x, y = left + 18 * position + 3 * column, top + 3 * row
                        image[y:y + 3, x:x + 3] = 255
        right, bottom = left + 18 * (len(text) - 1) + 15, top + 21
        texts.append({"points": [[left, top], [right, top], [right, bottom], [left, bottom]], "text": text})
    return image.expand(3, side, side).contiguous(), texts


def learn(change=0.0):
    """The losses of every step and the words found after the last. change multiplies every weight by up to 1 +- change."""
    side = LEARNING["side"]
    model = ABCNet("resnet18", LEARNING["channels"], LEARNING["hidden"], LEARNING["characters"], (8, 32), (side, side)).double()
    # FCOS starts its head's convolutions with a deviation of 0.01 and its text scores at 1 in 100, the rest starts at He's sizes.
    spread = {name: 0.01 * math.sqrt(tensor[0].numel()) / LEARNING["gain"] for name, tensor in model.state_dict().items()
              if name.startswith("head.") and tensor.dim() == 4}
    shift = {"head.classification_head.cls_logits.bias": -math.log(99)}
    fill(model, LEARNING["gain"], spread, shift, LEARNING["salt"]).train()
    if change:
        noise = torch.Generator().manual_seed(1)
        with torch.no_grad():
            for tensor in model.state_dict().values():
                if tensor.is_floating_point():
                    tensor.mul_(1 + change * (2 * torch.rand(tensor.shape, generator=noise, dtype=tensor.dtype) - 1))
    image, texts = words()
    x = model.rules[0].transform([image / 255])[0].tensors
    optimizer = torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=0.01, momentum=0.9, weight_decay=0.0001)
    losses = []
    for _ in range(LEARNING["steps"]):
        total, _, _ = loss_of(model, x, [texts], {})
        optimizer.zero_grad()
        total.backward()
        optimizer.step()
        losses.append(float(total))
    return {**LEARNING, "spread": spread, "shift": shift, "losses": losses, "found": detect(model.eval(), image)}


def compute():
    model, image = build().eval(), picture(*IMAGE, 0.3)
    cases = {"Default": {}, "Threshold": {"threshold": 0.45}, "Overlap": {"overlap": 0.3}, "Candidates": {"candidates": 3}, "Limit": {"limit": 5}}
    found = {name: detect(model, image, **settings) for name, settings in cases.items()}
    curves = [[[t["points"], control_points(t["points"]).reshape(-1).tolist()] for t in texts] for texts in TEXTS]
    curves.append([[[[0, 0], [30, 12], [60, 2], [58, 22], [31, 33], [2, 20]], control_points([[0, 0], [30, 12], [60, 2], [58, 22], [31, 33], [2, 20]]).reshape(-1).tolist()]])
    data = {"sources": [f"torchvision {torchvision.__version__.split('+')[0]} (BSD-3-Clause)", "arXiv 2002.10200"], "gain": GAIN, "spread": SPREAD,
            "shift": SHIFT, "curve_shift": CURVE_SHIFT, "stride": STRIDE, "input": [HEIGHT, WIDTH], "image": list(IMAGE), "channels": CHANNELS,
            "hidden": HIDDEN, "characters": CHARACTERS, "sample": list(SAMPLE), "milestones": MILESTONES,
            "texts": [[{**t, "points": np.asarray(t["points"], float).tolist()} for t in image] for image in TEXTS],
            "curves": [[np.asarray(p, float).tolist(), c] for image in curves for p, c in image], "network": predict(model),
            "losses": {name: gradients(settings) for name, settings in LOSSES.items()}, "training": train(), "learning": learn(),
            "detections": {name: {"settings": cases[name], "count": len(found[name]), "first": found[name][:25]} for name in cases}}
    for name in LOSSES:
        print(name, data["losses"][name]["loss"], data["losses"][name]["parts"], [sum(m >= 0 for m in ms) for ms in data["losses"][name]["matches"]])
    print("training", data["training"]["losses"])
    print("learning", data["learning"]["losses"][::10], [(round(t["score"], 3), t["text"]) for t in data["learning"]["found"]])
    for name in cases:
        print(name, len(found[name]), [(round(t["score"], 3), t["text"]) for t in found[name][:6]])
    return data


if __name__ == "__main__":
    arguments = _fixture.parse_args(__doc__)
    values = {"generator": "tools/reference-data/abcnet_reference.py", "torch": torch.__version__, "torchvision": torchvision.__version__, **compute()}
    _fixture.write_or_verify(OUT, values, arguments.write, relative_tolerance=1e-9, versions=("generator", "torch", "torchvision"))
