"""Reference values for CRAFT (CraftReferenceTests) from the authors' own code.

The network, the link refiner, the resize and the decoding are clovaai/CRAFT-pytorch (MIT licence), and the targets, the search for
characters and the loss are the CRAFT training code in JaidedAI/EasyOCR, trainer/craft (Apache-2.0). All of it runs unchanged except
for what the text below names. Every state-dict tensor is filled from the hash formula of yolo_seg_reference.py, and in float64 on the
CPU this records:

- the score maps of a 64x96 input and the refined link scores, and sums over the five feature maps of the VGG16;
- the target maps, the loss of two images and sums over its gradients for several sets of settings;
- the losses of STEPS steps of Adam with weight decay and a learning rate that falls in steps, and the maps after them;
- the detections of a 110x170 image, as rectangles, as polygons and with the link refiner;
- texts decoded from drawn score maps, bent, turned and cut ones among them;
- the characters found in drawn words with a stand-in for the network;
- what the published checkpoints find in the drawn image of east_reference.json.

Set CRAFT_SOURCE to a checkout of clovaai/CRAFT-pytorch, CRAFT_TRAINER to EasyOCR's trainer/craft, CRAFT_CHECKPOINTS to a directory with
the files named in CHECKPOINTS and CRAFT_PACKAGES to a directory with scikit-image, scipy and lazy_loader.

python tools/reference-data/craft_reference.py [--write]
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
import torchvision

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.append(os.environ["CRAFT_PACKAGES"])
import _fixture  # noqa: E402  (beside this script)
import rcnn_checkpoint_reference as checkpoints  # noqa: E402
import yolo_seg_reference as shared  # noqa: E402

SOURCE, TRAINER = os.environ["CRAFT_SOURCE"], os.environ["CRAFT_TRAINER"]


def load(name, path, edit=None):
    """Runs one of the authors' files as the module of the name its neighbours import it by."""
    if edit is None:
        spec = importlib.util.spec_from_file_location(name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module
    module = types.ModuleType(name)
    with open(path, encoding="utf-8") as handle:
        exec(compile(edit(handle.read()), path, "exec"), module.__dict__)
    return module


# Both projects import scikit-image's file reader, which nothing here calls, and this torchvision has no model_urls any more.
sys.modules["skimage.io"] = types.ModuleType("skimage.io")
torchvision.models.vgg.model_urls = {"vgg16_bn": ""}
for package in ("basenet", "data", "data.pseudo_label"):
    sys.modules[package] = types.ModuleType(package)
    sys.modules[package].__path__ = []
import skimage  # noqa: E402
skimage.io = sys.modules["skimage.io"]
load("basenet.vgg16_bn", SOURCE + "/basenet/vgg16_bn.py")
craft = load("craft", SOURCE + "/craft.py")
refinenet = load("refinenet", SOURCE + "/refinenet.py")
craft_utils = load("craft_utils", SOURCE + "/craft_utils.py")
imgproc = load("imgproc", SOURCE + "/imgproc.py")
sys.modules["data"].imgproc = load("data.imgproc", TRAINER + "/data/imgproc.py")
load("data.boxEnlarge", TRAINER + "/data/boxEnlarge.py")
gaussian = load("data.gaussian", TRAINER + "/data/gaussian.py")
load("data.pseudo_label.watershed", TRAINER + "/data/pseudo_label/watershed.py")
charbox = load("data.pseudo_label.make_charbox", TRAINER + "/data/pseudo_label/make_charbox.py")

DATA = "tests/AiDotNet.Tests/ComputerVision/ReferenceData/"
OUT = _fixture.fixture_path(DATA + "craft_reference.json")
STEPS, DECAY_STEPS, GAIN, STRIDE = 8, 5, 1.6, 7
HEIGHT, WIDTH, IMAGE = 64, 96, (110, 170)
MEAN, DEVIATION = np.array([0.485, 0.456, 0.406]) * 255, np.array([0.229, 0.224, 0.225]) * 255
# The scores of the random network lie around 0 to 1, on either side of every threshold.
SPREAD = {"conv_cls.8.weight": 0.02, **{f"aspp{i}.6.weight": 0.02 for i in range(1, 5)}}
SHIFT = {"conv_cls.8.bias": 0.2}
CHECKPOINTS = {"detector": "craft_mlt_25k.pth", "refiner": "craft_refiner_CTW1500.pth"}


def quad(x, y, width, height, slant=0.0):
    return [[x, y], [x + width, y + slant], [x + width, y + height + slant], [x, y + height]]


# A turned word, a single letter and a word to ignore; then a word whose last letter reaches out of the image, and a small one.
TEXTS = [[{"points": [[6, 8], [62, 16], [62, 38], [6, 30]], "characters": [quad(6 + 14 * i, 8 + 2 * i, 14, 22, 2) for i in range(4)]},
          {"points": quad(70, 6, 16, 20), "characters": [quad(70.5, 6.5, 15, 19)]},
          {"points": quad(64, 44, 26, 12), "ignore": True}],
         [{"points": quad(50, 30, 46, 28), "characters": [quad(50, 30, 17, 28), quad(67, 30, 15, 28), quad(82, 30, 14, 28)]},
          {"points": quad(8, 10, 18, 9), "characters": [quad(8, 10, 9, 9), quad(17, 10, 9, 9)]}]]
LOSSES = {
    "Default": {"confidence": [[1.0, 0.75], [0.5, 1.0]]},
    "Settings": {"confidence": [[1.0, 1.0], [1.0, 1.0]], "ratio": 3.0, "minimum": 60, "deviation": 0.3, "characters": 0.3, "links": 0.7, "positive": 0.2},
    "AllNegatives": {"confidence": [[1.0, 1.0], [1.0, 1.0]], "ratio": 60.0, "minimum": 5},
    "NoText": {"confidence": [], "minimum": 200},
}


def fill(model):
    with torch.no_grad():
        for name, tensor in model.state_dict().items():
            if tensor.is_floating_point():
                # One-dimensional weights are batch-norm scales.
                role = name[:-len("weight")] + "bn.weight" if name.endswith(".weight") and tensor.dim() == 1 else name
                tensor.copy_((shared.value(role, list(tensor.shape), GAIN) * SPREAD.get(name, 1.0)) + SHIFT.get(name, 0.0))
    return model


def build():
    return fill(craft.CRAFT(pretrained=False, freeze=False).double())


def refiner():
    return fill(refinenet.RefineNet().double()).eval()


def pixels(height, width, phase):
    """An image from 0 to 255."""
    i = np.arange(3 * height * width, dtype=np.float64)
    return (255 * (0.5 + 0.5 * np.sin(0.1 * i + phase))).reshape(3, height, width).transpose(1, 2, 0)


def tensor(*images):
    return torch.from_numpy(np.stack([((image - MEAN) / DEVIATION).transpose(2, 0, 1) for image in images]))


def wave(*phases):
    return tensor(*[pixels(HEIGHT, WIDTH, phase) for phase in phases])


def maps(model):
    with torch.no_grad():
        return model.eval()(wave(0.3))[0].permute(0, 3, 1, 2).reshape(-1)[::STRIDE].tolist()


def network():
    model = build().eval()
    x = wave(0.3)
    with torch.no_grad():
        scores, feature = model(x)
        refined = refiner()(scores, feature)
        taps = list(reversed(model.basenet(x)))  # the finest first
    return {"scores": scores.permute(0, 3, 1, 2).reshape(-1)[::STRIDE].tolist(), "refined": refined.reshape(-1)[::STRIDE].tolist(),
            "taps": [{"shape": list(t.shape), "sum": float(t.sum()), "square_sum": float((t * t).sum())} for t in taps]}


def targets(settings):
    """The maps of both images, drawn and halved as data/dataset.py does it."""
    builder = gaussian.GaussianBuilder(200, 200 * settings.get("deviation", 0.2), [settings.get("characters", 0.5)] * 2, [settings.get("links", 0.5)] * 2)
    images = []
    for texts, trust in zip(TEXTS if settings["confidence"] else [[], []], settings["confidence"] or [[], []]):
        words = [np.array(text["characters"], np.float32) for text in texts if "characters" in text]
        mask, trust = np.ones((HEIGHT, WIDTH), np.float32), iter(trust)
        for text in texts:
            cv2.fillPoly(mask, [np.int32(text["points"])], 0 if text.get("ignore") else next(trust))
        region = builder.generate_region(HEIGHT, WIDTH, words, [True] * len(words))
        affinity, _ = builder.generate_affinity(HEIGHT, WIDTH, words, [True] * len(words))
        half = (WIDTH // 2, HEIGHT // 2)
        images.append([cv2.resize(region, half, interpolation=cv2.INTER_CUBIC), cv2.resize(affinity, half, interpolation=cv2.INTER_CUBIC),
                       cv2.resize(mask, half, interpolation=cv2.INTER_NEAREST)])
    return torch.from_numpy(np.array(images)).double()


def criterion(settings):
    # The score from which a pixel is text is written into the loss.
    threshold = settings.get("positive", 0.1)
    module = load("mseloss", TRAINER + "/loss/mseloss.py", lambda text: text.replace("single_label >= 0.1", f"single_label >= {threshold}")
                  .replace("single_label < 0.1", f"single_label < {threshold}"))
    loss = module.Maploss_v3()
    return lambda scores, wanted: loss(wanted[:, 0], wanted[:, 1], scores[..., 0], scores[..., 1], wanted[:, 2],
                                       settings.get("ratio", 1), settings.get("minimum", 1000))


def gradients(settings):
    model, wanted = build().train(), targets(settings)
    total = criterion(settings)(model(wave(0.3, 1.1))[0], wanted)
    total.backward()
    pairs = [(p.grad, p.detach()) for p in model.parameters() if p.grad is not None]
    return {"settings": settings, "targets": wanted.reshape(-1)[::STRIDE].tolist(), "loss": float(total),
            "gradient_abs_sum": float(sum(g.abs().sum() for g, _ in pairs)), "gradient_square_sum": float(sum((g * g).sum() for g, _ in pairs)),
            "gradient_weight_sum": float(sum((g * p).sum() for g, p in pairs))}


def train():
    settings = LOSSES["Default"]
    model, wanted, loss, losses = build().train(), targets(settings), criterion(settings), []
    optimizer = torch.optim.Adam(model.parameters(), lr=0.0001, weight_decay=0.00001)
    for step in range(STEPS):
        for group in optimizer.param_groups:  # train.py's adjust_learning_rate
            group["lr"] = 0.0001 * (0.2 ** (step // DECAY_STEPS))
        total = loss(model(wave(0.3, 1.1))[0], wanted)
        optimizer.zero_grad()
        total.backward()
        optimizer.step()
        losses.append(float(total))
    return {"losses": losses, "scores": maps(model)}


def rows(text, links, ratio, polygons, threshold=0.7, link_threshold=0.4, low=0.4):
    """The corners of every text, as test.py scales them, and its highest score."""
    boxes, polys = craft_utils.getDetBoxes(text, links, threshold, link_threshold, low, polygons)
    peaks = []
    # getDetBoxes_core does not return the score it compares with the threshold, so its components are found once more.
    count, labels, stats, _ = cv2.connectedComponentsWithStats(np.uint8((text > low) | (links > link_threshold)), connectivity=4)
    for label in range(1, count):
        if stats[label, cv2.CC_STAT_AREA] >= 10 and text[labels == label].max() >= threshold:
            peaks.append(float(text[labels == label].max()))
    assert len(peaks) == len(boxes)
    found = []
    for peak, box, poly in zip(peaks, boxes, polys):
        corners = np.array(box if poly is None else poly, np.float64) * (ratio * 2)
        found.append([peak, *corners.reshape(-1).tolist()])
    return [[min(row[0], 1.0), *row[1:]] for row in sorted(found, reverse=True)]


def detections(model, refine, image, polygons, longest=1280, magnification=1.5):
    resized, ratio, _ = imgproc.resize_aspect_ratio(image, longest, interpolation=cv2.INTER_LINEAR, mag_ratio=magnification)
    with torch.no_grad():
        scores, feature = model(tensor(resized.astype(np.float64)))
        links = scores[0, :, :, 1] if refine is None else refine(scores, feature)[0, :, :, 0]
    return rows(scores[0, :, :, 0].numpy(), links.numpy(), 1 / ratio, polygons)


def drawn(spots, height, width):
    """A map of round spots (x, y, deviation, height)."""
    y, x = np.mgrid[0:height, 0:width]
    values = np.zeros((height, width))
    for column, row, deviation, peak in spots:
        values = np.maximum(values, peak * np.exp(-((x - column) ** 2 + (y - row) ** 2) / (2 * deviation ** 2)))
    return values


def along(curve, count, deviation, peak=0.9):
    """Characters at equal steps of a curve over 0..1, and the links between them."""
    points = [curve(i / (count - 1)) for i in range(count)]
    letters = [[x, y, deviation, peak] for x, y in points]
    links = [[(a[0] + b[0]) / 2, (a[1] + b[1]) / 2, deviation * 0.9, peak] for a, b in zip(points, points[1:])]
    return letters, links


def decoding():
    cases = {
        "Straight": ((40, 150), [along(lambda t: (15 + 110 * t, 20), 9, 5)]),
        "Turned": ((90, 120), [along(lambda t: (15 + 80 * t, 20 + 45 * t), 8, 4.5)]),
        "Arch": ((90, 180), [along(lambda t: (90 - 70 * np.cos(np.pi * t), 80 - 60 * np.sin(np.pi * t)), 14, 6)]),
        "Wave": ((80, 190), [along(lambda t: (15 + 155 * t, 40 + 16 * np.sin(6.2 * t)), 15, 5)]),
        "Bowl": ((90, 170), [along(lambda t: (85 - 65 * np.cos(np.pi * t), 12 + 50 * np.sin(np.pi * t)), 13, 5.5)]),
        "Steep": ((170, 70), [along(lambda t: (20 + 25 * np.sin(np.pi * t), 15 + 135 * t), 13, 5)]),
        "AtTheEdge": ((50, 130), [along(lambda t: (2 + 126 * t, 46 - 40 * np.sin(np.pi * t)), 11, 6)]),
        "Several": ((80, 140), [along(lambda t: (12 + 45 * t, 14 + 4 * t), 4, 4), along(lambda t: (82 + 45 * t, 22 - 6 * t), 4, 4, 0.75),
                                along(lambda t: (30 + 70 * t, 60), 5, 4, 0.6), ([[125, 62, 6, 1.2]], []), ([[8, 70, 1.2, 0.95]], [])]),
    }
    found = {}
    for name, ((height, width), words) in cases.items():
        letters, links = [spot for word in words for spot in word[0]], [spot for word in words for spot in word[1]]
        text, link = drawn(letters, height, width), drawn(links, height, width)
        found[name] = {"size": [height, width], "characters": letters, "links": links, "boxes": rows(text, link, 0.5, False), "polygons": rows(text, link, 0.5, True)}
    return found


class Finder(charbox.PseudoCharBoxBuilder):
    """Scores a word with a function of its pixels, in float64 and without a graphics card."""
    def __init__(self, score):
        super().__init__(types.SimpleNamespace(version="skimage"), None, False, None)
        self.score = score

    def inference_word_box(self, net, gpu, word_image):
        return torch.from_numpy(self.score(word_image.astype(np.float64)))[None, :, :, None]


def characters():
    """Words drawn as spots on an image, which are at the same time what the stand-in for the network returns."""
    size = (100, 200)
    letters, _ = along(lambda t: (30 + 90 * t, 25 + 12 * t), 5, 6, 1.0)
    close, _ = along(lambda t: (150, 20 + 56 * t), 5, 5, 0.97)
    image = np.repeat(np.round(255 * drawn(letters + close, *size)).astype(np.uint8)[:, :, None], 3, 2)
    word = [[18, 12], [134, 27.5], [132, 52], [16, 36.5]]
    upright = [[140, 10], [160, 10], [160, 86], [140, 86]]
    cases = {"Found": (word, "HELLO"), "OneMissing": (word, "HELLOS"), "TooFew": (word, "HELLO WORLDS"), "Vertical": (upright, "EIGHT"),
             "Empty": ([[20, 60], [100, 60], [100, 80], [20, 80]], "NOTHING"), "Outside": ([[-8, 10], [120, 26], [118, 50], [-10, 34]], "HELLO")}
    found = {}
    for name, (box, text) in cases.items():
        boxes, confidence, _ = Finder(lambda crop: crop[::2, ::2, 0] / 255).build_char_box(None, None, image, np.array(box, np.float32), text)
        found[name] = {"word": box, "text": text, "confidence": float(confidence), "boxes": np.array(boxes, np.float64).reshape(-1).tolist()}
    return {"size": list(size), "spots": letters + close, "cases": found}


def published():
    """What the published weights find in the drawn image, which east_reference.py made."""
    image, states, files = _fixture.load(DATA + "east_reference.json")["published"], {}, {}
    gray = np.frombuffer(base64.b64decode(image["gray"]), np.uint8).reshape(image["image"])
    picture = np.repeat(gray[:, :, None], 3, 2)
    for name, file in CHECKPOINTS.items():
        path = os.path.join(os.environ["CRAFT_CHECKPOINTS"], file)
        # Both were saved from a model that DataParallel had wrapped.
        states[name] = {key[len("module."):]: value for key, value in checkpoints.legacy_state(path).items()}
        with open(path, "rb") as handle:
            files[name] = {"file": file, "sha256": hashlib.sha256(handle.read()).hexdigest()}
    model, refine = craft.CRAFT(pretrained=False, freeze=False), refinenet.RefineNet()
    model.load_state_dict(states["detector"])
    refine.load_state_dict(states["refiner"])
    model, refine = model.double().eval(), refine.double().eval()
    cases = {"Boxes": detections(model, None, picture, False), "Polygons": detections(model, None, picture, True),
             "Lines": detections(model, refine, picture, True)}

    def score(crop):
        with torch.no_grad():
            return model(tensor(crop))[0][0, :, :, 0].numpy()

    words = []
    for text, corners in (("STATION", [[18, 26], [172, 26], [172, 60], [18, 60]]), ("Exit", [[194, 32], [246, 32], [246, 62], [194, 62]])):
        boxes, confidence, _ = Finder(score).build_char_box(None, None, picture, np.array(corners, np.float32), text)
        words.append({"word": corners, "text": text, "confidence": float(confidence), "boxes": np.array(boxes, np.float64).reshape(-1).tolist()})
    return {**files, "detections": cases, "words": words}


def compute():
    model, image = build().eval(), np.round(pixels(*IMAGE, 0.3)).astype(np.uint8)
    found = {"Boxes": detections(model, None, image, False), "Polygons": detections(model, None, image, True), "Refined": detections(model, refiner(), image, False),
             "Smaller": detections(model, None, image, False, longest=150), "Larger": detections(model, None, image, False, magnification=2.0)}
    data = {"sources": ["clovaai/CRAFT-pytorch (MIT)", "JaidedAI/EasyOCR trainer/craft (Apache-2.0)"], "gain": GAIN, "spread": SPREAD, "shift": SHIFT,
            "stride": STRIDE, "input": [HEIGHT, WIDTH], "image": list(IMAGE), "texts": TEXTS, "decay_steps": DECAY_STEPS, "network": network(),
            "losses": {name: gradients(settings) for name, settings in LOSSES.items()}, "training": train(),
            "detections": {name: {"count": len(found[name]), "first": found[name][:40]} for name in found},
            "decoding": decoding(), "characters": characters(), "published": published()}
    n = data["network"]
    print("scores", [round(f(n[k]), 3) for k in ("scores", "refined") for f in (min, max)])
    print("losses", {name: (round(c["loss"], 5), round(c["gradient_abs_sum"], 3)) for name, c in data["losses"].items()}, data["training"]["losses"])
    print("detections", {name: (c["count"], [(round(r[0], 3), len(r) // 2) for r in c["first"][:6]]) for name, c in data["detections"].items()})
    print("decoding", {name: ([len(r) // 2 for r in c["boxes"]], [len(r) // 2 for r in c["polygons"]]) for name, c in data["decoding"].items()})
    print("characters", {name: (c["confidence"], len(c["boxes"]) // 8) for name, c in data["characters"]["cases"].items()})
    print("published", {name: np.round(np.array([r[:9] for r in c]), 1).tolist() for name, c in data["published"]["detections"].items()})
    print("words", [(w["text"], w["confidence"], np.round(np.array(w["boxes"]).reshape(-1, 8)[:, [0, 1, 4, 5]]).tolist()) for w in data["published"]["words"]], flush=True)
    return data


if __name__ == "__main__":
    arguments = _fixture.parse_args(__doc__)
    values = {"generator": "tools/reference-data/craft_reference.py", "torch": torch.__version__, "opencv": cv2.__version__, "skimage": skimage.__version__, **compute()}
    _fixture.write_or_verify(OUT, values, arguments.write, relative_tolerance=1e-9, versions=("generator", "torch", "opencv", "skimage"))
