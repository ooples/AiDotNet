"""Reference values for EAST (EastReferenceTests) from an MIT-licensed implementation of the paper.

The authors published no code. The network, the losses and the decoding come from SakuraRiven/EAST (MIT, commit
cec7ae98f9c21a475b935f74f4c3969f3a989bd4); what it leaves to the paper (arXiv 1704.03155) is written here from the paper. Every
state-dict tensor is filled from the hash formula of yolo_seg_reference.py, and in float64 on the CPU this records:

- the score and geometry maps of a 64x96 input in inference mode;
- the training loss of two images for each setting of the loss, with sums over the gradients of all parameters. The balanced
  cross-entropy is the paper's equation 4 and 5; the implementation has only the dice loss;
- the losses of STEPS steps of Adam and the maps after them;
- the detections of a 110x170 image: sides rounded down to a multiple of 32, locality-aware NMS as in the paper's Algorithm 1;
- what the published checkpoint detects in a drawn image with text, which is stored in the fixture.

The training targets are exact: a rectangle moved in by 0.3 of its shorter side, sampled at the pixels (4x, 4y). The implementation
rounds the moved corners to whole cells first.

Set EAST_SOURCE to a checkout at that commit and EAST_CHECKPOINTS to a directory with its published east_vgg16.pth.

python tools/reference-data/east_reference.py [--write]
"""
import base64
import contextlib
import hashlib
import io
import math
import os
import sys
import types

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _fixture  # noqa: E402  (beside this script)
import rcnn_checkpoint_reference as checkpoints  # noqa: E402
import yolo_seg_reference as shared  # noqa: E402

SOURCE = os.environ["EAST_SOURCE"]


def overlap(a, b):
    """The IoU of two convex quadrilaterals."""
    def area(p):
        return 0.5 * sum((p[i - 1][0] * p[i][1]) - (p[i][0] * p[i - 1][1]) for i in range(len(p)))
    a, b = ([tuple(v) for v in np.reshape(q[:8], (4, 2))] for q in (a, b))
    a, b = (q if area(q) > 0 else q[::-1] for q in (a, b))
    inside = a
    for i in range(4):
        (px, py), (qx, qy), kept = b[i - 1], b[i], []
        side = [((qx - px) * (y - py)) - ((qy - py) * (x - px)) for x, y in inside]
        for j in range(len(inside)):
            if (side[j - 1] >= 0) != (side[j] >= 0):
                t = side[j - 1] / (side[j - 1] - side[j])
                kept.append(tuple(u + (t * (v - u)) for u, v in zip(inside[j - 1], inside[j])))
            if side[j] >= 0:
                kept.append(inside[j])
        inside = kept
    common = area(inside) if len(inside) > 2 else 0.0
    return common / (area(a) + area(b) - common)


def locality_aware_nms(boxes, threshold):
    """Algorithm 1: neighbours in row order merge by score, then standard NMS runs on the sums of the scores."""
    merged = []
    for box in boxes:
        box = np.append(box, 1.0)
        if merged and overlap(merged[-1], box) > threshold:
            last, total = merged[-1], merged[-1][8] + box[8]
            merged[-1] = np.concatenate([((last[:8] * last[8]) + (box[:8] * box[8])) / total, [total, last[9] + 1]])
        else:
            merged.append(box)
    kept = []
    for box in sorted(merged, key=lambda b: -b[8]):
        if all(overlap(other, box) <= threshold for other in kept):
            kept.append(box)
    return np.array(kept)


# dataset.py and detect.py import packages this script does not need; shapely only crops training images.
for name in ("shapely", "shapely.geometry", "lanms", "cv2"):
    sys.modules[name] = types.ModuleType(name)
sys.modules["shapely.geometry"].Polygon = None
sys.modules["lanms"].merge_quadrangle_n9 = locality_aware_nms
sys.path.insert(1, SOURCE)
import detect as decoding  # noqa: E402
import loss as losses  # noqa: E402
import model as networks  # noqa: E402

# get_boxes stores the corners in float32.
DOUBLE = types.SimpleNamespace(**{name: getattr(np, name) for name in ("argwhere", "argsort", "zeros", "array", "concatenate", "dot", "around")})
DOUBLE.zeros, DOUBLE.float32 = (lambda shape, dtype: np.zeros(shape)), None
decoding.np = DOUBLE


class Corners(np.ndarray):
    """Keeps float64 where get_boxes asks for float32."""
    def astype(self, dtype, *args, **kwargs):
        return np.asarray(self)


DOUBLE.zeros = lambda shape, dtype=None: np.zeros(shape).view(Corners)

DATA = "tests/AiDotNet.Tests/ComputerVision/ReferenceData/"
OUT = _fixture.fixture_path(DATA + "east_reference.json")
STEPS, GAIN, STRIDE = 10, 1.0, 5
HEIGHT, WIDTH, IMAGE, CONFIDENCE = 64, 96, (110, 170), 0.45
# Per image: center x, y, width, height and angle (degrees, clockwise in the image) of the text, in pixels.
TEXTS = [[(40, 30, 60, 34, 12)], [(50, 32, 80, 42, 0)]]
# The score varies more over the map, and the distances are about 20 pixels instead of 256.
SPREAD, SHIFT = {"output.conv1.weight": 4.0}, {"output.conv2.bias": -3.2}
LOSSES = {
    "Default": {"score": "BalancedCrossEntropy", "angle_weight": 10.0, "geometry_weight": 1.0},
    "Dice": {"score": "Dice", "angle_weight": 10.0, "geometry_weight": 1.0},
    "Weights": {"score": "BalancedCrossEntropy", "angle_weight": 3.0, "geometry_weight": 0.5},
}


def value(name, shape):
    if name.endswith(".weight") and len(shape) == 1:  # batch-norm scales
        name = name[:-len("weight")] + "bn.weight"
    return (shared.value(name, shape, GAIN) * SPREAD.get(name, 1.0)) + SHIFT.get(name, 0.0)


def build():
    model = networks.EAST(pretrained=False).double()
    with torch.no_grad():
        for name, tensor in model.state_dict().items():
            if tensor.is_floating_point():
                tensor.copy_(value(name, list(tensor.shape)))
    return model


def wave(height, width, *phases):
    i = torch.arange(3 * height * width, dtype=torch.float64)
    return torch.stack([(0.5 + 0.5 * torch.sin(0.1 * i + p)).reshape(3, height, width) for p in phases])


def targets():
    """The score map and the distances to the top, bottom, left and right edge with the angle as model.py orders and turns them."""
    y, x = torch.meshgrid(torch.arange(0, HEIGHT, 4, dtype=torch.float64), torch.arange(0, WIDTH, 4, dtype=torch.float64), indexing="ij")
    scores, geometries = [], []
    for ((cx, cy, w, h, degrees),) in TEXTS:
        angle = math.radians(degrees)
        u = ((x - cx) * math.cos(angle)) + ((y - cy) * math.sin(angle))
        v = ((y - cy) * math.cos(angle)) - ((x - cx) * math.sin(angle))
        margin = 0.3 * min(w, h)
        inside = ((u.abs() < (w / 2) - margin) & (v.abs() < (h / 2) - margin)).double()
        geometry = torch.stack([(h / 2) + v, (h / 2) - v, (w / 2) + u, (w / 2) - u, torch.full_like(u, -angle)])
        scores.append(inside[None])
        geometries.append(geometry * inside)
    return torch.stack(scores), torch.stack(geometries)


def loss_of(model, s):
    score, geometry = model((wave(HEIGHT, WIDTH, 0.3, 1.1) - 0.5) / 0.5)
    gt_score, gt_geometry = targets()
    with contextlib.redirect_stdout(io.StringIO()):
        dice = losses.get_dice_loss(gt_score, score)
        total = losses.Loss(s["angle_weight"])(gt_score, score, gt_geometry, geometry, torch.zeros_like(gt_score))
    geometry_loss = total - dice
    if s["score"] == "Dice":
        return dice + (s["geometry_weight"] * geometry_loss)
    beta = 1 - gt_score.mean()
    entropy = -(beta * gt_score * score.log()) - ((1 - beta) * (1 - gt_score) * (1 - score).log())
    return entropy.mean() + (s["geometry_weight"] * geometry_loss)


def maps(model):
    with torch.no_grad():
        score, geometry = model.eval()((wave(HEIGHT, WIDTH, 0.3) - 0.5) / 0.5)
    return torch.cat([score.reshape(-1), geometry.reshape(-1)])[::STRIDE].tolist()


def gradients(s):
    model = build().train()
    total = loss_of(model, s)
    total.backward()
    pairs = [(p.grad, p.detach()) for p in model.parameters()]
    return {"settings": s, "loss": float(total), "gradient_abs_sum": float(sum(g.abs().sum() for g, _ in pairs)),
            "gradient_square_sum": float(sum((g * g).sum() for g, _ in pairs)),
            "gradient_weight_sum": float(sum((g * p).sum() for g, p in pairs))}


def train():
    model = build().train()
    optimizer, steps = torch.optim.Adam(model.parameters(), lr=1e-3), []
    for _ in range(STEPS):
        total = loss_of(model, LOSSES["Default"])
        optimizer.zero_grad()
        total.backward()
        optimizer.step()
        steps.append(float(total))
    return {"losses": steps, "maps": maps(model)}


def detections(model, pixels, threshold):
    """x1, y1 to x4, y4 in the image and the mean score of the merged pixels."""
    image, ratio_height, ratio_width = decoding.resize_img(Image.fromarray(pixels))
    x = (torch.from_numpy(np.array(image)).permute(2, 0, 1).double()[None] / 255 - 0.5) / 0.5
    with torch.no_grad():
        score, geometry = model.eval()(x)
    boxes = decoding.get_boxes(score[0].numpy(), geometry[0].numpy(), score_thresh=threshold)
    if boxes is None:
        return []
    ratios = np.array([ratio_width, ratio_height] * 4)
    return [[*(box[:8] / ratios).tolist(), float(box[8] / box[9])] for box in boxes]


def drawing():
    """Dark words on a light sign, one of them turned."""
    canvas = Image.new("L", (330, 200), 225)
    draw = ImageDraw.Draw(canvas)
    draw.text((20, 22), "STATION", font=ImageFont.load_default(36), fill=20)
    draw.text((196, 30), "Exit 24", font=ImageFont.load_default(28), fill=60)
    turned = Image.new("L", (200, 50), 0)
    ImageDraw.Draw(turned).text((10, 4), "Platform", font=ImageFont.load_default(34), fill=255)
    turned = turned.rotate(14, resample=Image.BILINEAR, expand=True)
    canvas.paste(30, (70, 90), turned)
    return np.array(canvas)


def published():
    path = os.path.join(os.environ["EAST_CHECKPOINTS"], "east_vgg16.pth")
    model = networks.EAST(pretrained=False).double()
    model.load_state_dict(checkpoints.legacy_state(path))
    with open(path, "rb") as handle:
        digest = hashlib.sha256(handle.read()).hexdigest()
    gray = drawing() if not os.path.exists(OUT) or "published" not in (stored := _fixture.load(DATA + "east_reference.json")) else \
        np.frombuffer(base64.b64decode(stored["published"]["gray"]), np.uint8).reshape(stored["published"]["image"])
    return {"file": "east_vgg16.pth", "sha256": digest, "image": list(gray.shape), "gray": base64.b64encode(gray.tobytes()).decode(),
            "detections": detections(model, np.repeat(gray[:, :, None], 3, 2), 0.9)}


def compute():
    i = np.arange(3 * IMAGE[0] * IMAGE[1], dtype=np.float64)
    pixels = np.round(255 * (0.5 + 0.5 * np.sin(0.1 * i + 0.3))).reshape(3, *IMAGE).transpose(1, 2, 0).astype(np.uint8)
    data = {"source": "SakuraRiven/EAST cec7ae98f9c21a475b935f74f4c3969f3a989bd4", "gain": GAIN, "spread": SPREAD, "shift": SHIFT, "stride": STRIDE, "input": [HEIGHT, WIDTH],
            "image": list(IMAGE), "confidence": CONFIDENCE, "texts": TEXTS, "maps": maps(build()),
            "losses": {name: gradients(s) for name, s in LOSSES.items()}, "training": train(),
            "detections": detections(build(), pixels, CONFIDENCE), "published": published()}
    print({name: (c["loss"], c["gradient_abs_sum"]) for name, c in data["losses"].items()}, data["training"]["losses"])
    print("score", min(data["maps"][:77]), max(data["maps"][:77]), "positives", targets()[0].sum(dim=(1, 2, 3)).tolist())
    print(len(data["detections"]), data["detections"][:4])
    print(np.round(np.array(data["published"]["detections"]), 2).tolist(), flush=True)
    return data


if __name__ == "__main__":
    arguments = _fixture.parse_args(__doc__)
    values = {"generator": "tools/reference-data/east_reference.py", "torch": torch.__version__, **compute()}
    _fixture.write_or_verify(OUT, values, arguments.write, relative_tolerance=1e-9, versions=("generator", "torch"))
