"""Reference values for Faster R-CNN (FasterRcnnReferenceTests).

Builds torchvision's FasterRCNN on a ResNet-18 pyramid with 4 classes, fills every state-dict tensor from the hash formula
of yolo_seg_reference.py (the C# test regenerates the same values by name) and records, in float64 on the CPU, for the
published settings and for a second set in which every setting of the C# options differs:

- the raw class logits, box deltas, proposals and proposal-network outputs of a 64x96 input;
- the detections of a non-square 50x90 image, through the resize, normalisation, padding and post-processing;
- the training loss of a two-image batch and three sums over the gradients of the trained parameters that do not depend on
  how a parameter is split or ordered: sum |g|, sum g^2 and sum g*w. The sampling limits are raised so that every anchor
  and region is used and no random draw is involved;
- the losses of two steps of the reference recipe (references/detection/train.py: SGD, momentum 0.9, weight decay 1e-4,
  learning rate 0.02 / 16 per image), sums over the updates, and the raw outputs of the trained network.

As after loading published weights, the backbone has FrozenBatchNorm2d and trains its last three layers; "fresh" repeats the
loss with ordinary batch norms and every layer trained, as from random weights.

Set up the environment as tools/reference-data/README.md ("Segmentation references") describes, then run:
python tools/reference-data/faster_rcnn_reference.py [--write]

With no argument it compares the result with the committed fixture and exits with code 1 on a mismatch; --write rewrites the
fixture instead.
"""
import os
import sys
from unittest import mock

import torch
import torchvision
from torch.nn import functional
from torchvision.models.detection import FasterRCNN
from torchvision.models.detection.anchor_utils import AnchorGenerator
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
from torchvision.models.detection.image_list import ImageList
from torchvision.ops.misc import FrozenBatchNorm2d

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _fixture  # noqa: E402  (beside this script)
import yolo_seg_reference as shared  # noqa: E402

OUT = os.path.join(shared.REPO, "tests", "AiDotNet.Tests", "ComputerVision", "ReferenceData", "faster_rcnn_reference.json")
NC, GAIN, STRIDE = 4, 1.0, 101
HEIGHT, WIDTH = 64, 96
IMAGE_HEIGHT, IMAGE_WIDTH, MIN_SIZE, MAX_SIZE = 50, 90, 64, 96
EVERYTHING = 100000
# Two images: (class, pixel x1, y1, x2, y2) per object.
OBJECTS = [[(1, 6, 10, 38, 42), (3, 50, 22, 88, 54)], [(0, 14, 6, 46, 38)]]
PUBLISHED = {}
CUSTOM = {"anchor_sizes": [16.0, 40.0, 72.0, 100.0, 200.0], "aspect_ratios": [0.6, 1.5], "training_proposals": 150,
          "inference_proposals": 60, "proposal_nms": 0.6, "beta": 0.25, "box_weights": [8.0, 9.0, 4.0, 3.0],
          "trainable_layers": 4, "score": 0.1, "nms": 0.4, "max_detections": 25, "rpn_foreground": 0.6, "rpn_background": 0.25,
          "roi_foreground": 0.6}


def value(name, shape):
    if name.endswith(".weight") and len(shape) == 1:  # batch-norm scales
        name = name[:-len("weight")] + "bn.weight"
    return shared.value(name, shape, GAIN)


def build(settings, fresh=False):
    trainable = 5 if fresh else settings.get("trainable_layers", 3)
    backbone = resnet_fpn_backbone(backbone_name="resnet18", weights=None, trainable_layers=trainable,
                                   norm_layer=torch.nn.BatchNorm2d if fresh else FrozenBatchNorm2d)
    options = {}
    if "anchor_sizes" in settings:
        sizes = settings["anchor_sizes"]
        options["rpn_anchor_generator"] = AnchorGenerator(tuple((s,) for s in sizes), (tuple(settings["aspect_ratios"]),) * len(sizes))
    names = {"proposal_nms": "rpn_nms_thresh", "box_weights": "bbox_reg_weights", "score": "box_score_thresh", "nms": "box_nms_thresh",
             "max_detections": "box_detections_per_img", "rpn_foreground": "rpn_fg_iou_thresh", "rpn_background": "rpn_bg_iou_thresh"}
    options.update({theirs: settings[ours] for ours, theirs in names.items() if ours in settings})
    for phase, name in (("train", "training_proposals"), ("test", "inference_proposals")):
        if name in settings:
            options[f"rpn_pre_nms_top_n_{phase}"] = options[f"rpn_post_nms_top_n_{phase}"] = settings[name]
    if "roi_foreground" in settings:
        options["box_fg_iou_thresh"] = options["box_bg_iou_thresh"] = settings["roi_foreground"]
    model = FasterRCNN(backbone, num_classes=NC + 1, min_size=MIN_SIZE, max_size=MAX_SIZE, rpn_batch_size_per_image=EVERYTHING,
                       box_batch_size_per_image=EVERYTHING, **options).double()
    with torch.no_grad():
        for name, tensor in model.state_dict().items():
            if not name.endswith("num_batches_tracked"):
                tensor.copy_(value(name, list(tensor.shape)))
    return model


def wave(height, width, phase=0.3):
    i = torch.arange(3 * height * width, dtype=torch.float64)
    return (0.5 + 0.5 * torch.sin(0.1 * i + phase)).reshape(1, 3, height, width)


def raw_outputs(model):
    """[logits, deltas, proposals, objectness, proposal deltas], anchors ordered by level, row, column and ratio."""
    model.eval()
    with torch.no_grad():
        x = wave(HEIGHT, WIDTH)
        features = model.backbone(x)
        proposals, _ = model.rpn(ImageList(x, [(HEIGHT, WIDTH)]), features)
        logits, deltas = model.roi_heads.box_predictor(model.roi_heads.box_head(
            model.roi_heads.box_roi_pool(features, proposals, [(HEIGHT, WIDTH)])))
        objectness, box = model.rpn.head(list(features.values()))
        flat = [torch.cat([m.reshape(1, -1, c, *m.shape[2:]).permute(0, 3, 4, 1, 2).reshape(-1, c) for m in maps])
                for maps, c in ((objectness, 1), (box, 4))]
    return [logits, deltas, proposals[0], *flat]


def record(outputs, stride):
    return [{"rows": len(o), "abs_sum": float(o.abs().sum()), "values": [float(v) for v in o.reshape(-1)[::stride]]} for o in outputs]


def detections(model):
    image = (wave(IMAGE_HEIGHT, IMAGE_WIDTH) * 255.0).round()[0] / 255.0
    with torch.no_grad():
        found = model.eval()([image])[0]
    assert len(found["scores"]) > 1, "the fixture needs several detections"
    assert float((found["scores"][:-1] - found["scores"][1:]).min()) > 1e-9, "tied scores"
    return [[*map(float, box), float(score), int(label) - 1]
            for box, score, label in zip(found["boxes"], found["scores"], found["labels"])]


def training_proposals(model, images, features, targets):
    """Run torchvision's proposal network with the objectness loss in the model's precision.

    RegionProposalNetwork.assign_targets_to_anchors always constructs float32 labels. PyTorch's
    binary_cross_entropy_with_logits reduces in the target dtype, even for a float64 model. Promote
    the sampled 0/1 labels only, keeping the original logits, sampler, loss and reduction. Compare
    against the unmodified native loss on that very sample before using the float64 result.
    """
    bce = functional.binary_cross_entropy_with_logits

    def objectness(input, target, *args, **kwargs):
        loss = bce(input, target.to(input), *args, **kwargs)
        with torch.no_grad():
            native = bce(input, target, *args, **kwargs)
            torch.testing.assert_close(loss.to(native), native, rtol=2 * torch.finfo(native.dtype).eps, atol=0)
        return loss

    with mock.patch.object(functional, "binary_cross_entropy_with_logits", objectness):
        proposals, losses = model.rpn(images, features, targets)
    assert losses["loss_objectness"].dtype == torch.float64
    return proposals, losses


def training_loss(model, beta=None):
    images = torch.cat([wave(HEIGHT, WIDTH), wave(HEIGHT, WIDTH, 1.1)])
    targets = [{"boxes": torch.tensor([o[1:] for o in objects], dtype=torch.float64),
                "labels": torch.tensor([o[0] + 1 for o in objects])} for objects in OBJECTS]
    smooth = functional.smooth_l1_loss

    def with_beta(*args, **kwargs):
        kwargs["beta"] = beta
        return smooth(*args, **kwargs)

    # torchvision fixes beta at 1/9 inside its two loss functions.
    with mock.patch.object(functional, "smooth_l1_loss", with_beta if beta is not None else smooth):
        features = model.backbone(images)
        sizes = [(HEIGHT, WIDTH)] * 2
        proposals, rpn = training_proposals(model, ImageList(images, sizes), features, targets)
        _, roi = model.roi_heads(features, proposals, sizes, targets)
    parts = [rpn["loss_objectness"], rpn["loss_rpn_box_reg"], roi["loss_classifier"], roi["loss_box_reg"]]
    assert all(float(p.detach()) > 1e-6 for p in parts), parts
    return sum(parts)


def trained_parameters(model):
    return [p for p in model.parameters() if p.requires_grad]


def loss_and_gradients(model, settings):
    model.train()
    total = training_loss(model, settings.get("beta"))
    total.backward()
    pairs = [(p.grad, p.detach()) for p in trained_parameters(model) if p.grad is not None]
    return {"loss": float(total.detach()), "gradient_abs_sum": float(sum(g.abs().sum() for g, _ in pairs)),
            "gradient_square_sum": float(sum((g * g).sum() for g, _ in pairs)),
            "gradient_weight_sum": float(sum((g * p).sum() for g, p in pairs))}


def trained(model, settings):
    model.train()
    learned = trained_parameters(model)
    before = [p.detach().clone() for p in learned]
    optimizer = torch.optim.SGD(learned, lr=0.02 / 16, momentum=0.9, weight_decay=1e-4)
    losses = []
    for _ in range(2):
        optimizer.zero_grad()
        total = training_loss(model, settings.get("beta"))
        total.backward()
        optimizer.step()
        losses.append(float(total.detach()))
    updates = [p.detach() - b for p, b in zip(learned, before)]
    return {"trained_losses": losses, "update_abs_sum": float(sum(u.abs().sum() for u in updates)),
            "update_square_sum": float(sum((u * u).sum() for u in updates)), "trained_raw": record(raw_outputs(model), STRIDE)}


def main():
    args = _fixture.parse_args(__doc__)
    torch.manual_seed(0)
    data = {"generator": "tools/reference-data/faster_rcnn_reference.py", "torchvision": torchvision.__version__,
            "torch": torch.__version__, "num_classes": NC, "gain": GAIN, "stride": STRIDE, "input": [HEIGHT, WIDTH],
            "image": [IMAGE_HEIGHT, IMAGE_WIDTH], "input_size": [MIN_SIZE, MAX_SIZE], "sample": EVERYTHING,
            "objects": [[list(o) for o in objects] for objects in OBJECTS],
            "fresh": loss_and_gradients(build(PUBLISHED, fresh=True), PUBLISHED), "configurations": {}}
    for name, settings in (("published", PUBLISHED), ("custom", CUSTOM)):
        model = build(settings)
        entry = {"settings": settings, "parameter_count": sum(p.numel() for p in build(settings, fresh=True).parameters()),
                 "trained_parameter_count": sum(p.numel() for p in trained_parameters(model)),
                 "raw": record(raw_outputs(model), STRIDE), "detections": detections(model)}
        entry.update(loss_and_gradients(build(settings), settings))
        entry.update(trained(build(settings), settings))
        data["configurations"][name] = entry
        print(name, [r["rows"] for r in entry["raw"]], len(entry["detections"]), entry["loss"], entry["trained_losses"],
              entry["gradient_square_sum"], flush=True)
    _fixture.write_or_verify(OUT, data, args.write, relative_tolerance=1e-9, versions=("generator", "torch", "torchvision"))


if __name__ == "__main__":
    main()
