"""Reference values for Mask R-CNN (MaskRcnnReferenceTests).

Builds torchvision's MaskRCNN on a ResNet-50 pyramid with 4 classes, fills it as faster_rcnn_reference.py does, and records in
float64 on the CPU:

- the detections of a non-square 50x90 image and, per detection, the pasted soft mask before thresholding (its sum, its
  pixels above 0.5 and samples of its values);
- the training loss of a two-image batch with ellipse masks, including the mask loss, and the same three sums over the
  gradients; the sampling limits are raised so that no random draw is involved;
- the losses of two steps of the reference recipe, the detections after the first and the weight updates after both.

Set up the environment as tools/reference-data/README.md ("Segmentation references") describes, then run:
python tools/reference-data/mask_rcnn_reference.py [--write]

With no argument it compares the result with the committed fixture and exits with code 1 on a mismatch; --write rewrites the
fixture instead.
"""
import os
import sys

import torch
import torchvision
from torchvision.models.detection import MaskRCNN
from torchvision.models.detection.backbone_utils import resnet_fpn_backbone
from torchvision.models.detection.image_list import ImageList
from torchvision.ops.misc import FrozenBatchNorm2d

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _fixture  # noqa: E402  (beside this script)
import faster_rcnn_reference as boxes  # noqa: E402

OUT = os.path.join(_fixture.REPO, "tests", "AiDotNet.Tests", "ComputerVision", "ReferenceData", "mask_rcnn_reference.json")
MASK_STRIDE, MAX_DETECTIONS = 97, 12


def build():
    backbone = resnet_fpn_backbone(backbone_name="resnet50", weights=None, trainable_layers=3, norm_layer=FrozenBatchNorm2d)
    model = MaskRCNN(backbone, num_classes=boxes.NC + 1, min_size=boxes.MIN_SIZE, max_size=boxes.MAX_SIZE,
                     box_detections_per_img=MAX_DETECTIONS, rpn_batch_size_per_image=boxes.EVERYTHING,
                     box_batch_size_per_image=boxes.EVERYTHING).double()
    with torch.no_grad():
        for name, tensor in model.state_dict().items():
            tensor.copy_(boxes.value(name, list(tensor.shape)))
    return model


def ellipse(x1, y1, x2, y2):
    """The ellipse inscribed in a box, on pixel centres."""
    y, x = torch.meshgrid(torch.arange(boxes.HEIGHT) + 0.5, torch.arange(boxes.WIDTH) + 0.5, indexing="ij")
    inside = ((x - (x1 + x2) / 2) / ((x2 - x1) / 2)) ** 2 + ((y - (y1 + y2) / 2) / ((y2 - y1) / 2)) ** 2 <= 1
    return inside.to(torch.uint8)


def training_losses(model):
    images = torch.cat([boxes.wave(boxes.HEIGHT, boxes.WIDTH), boxes.wave(boxes.HEIGHT, boxes.WIDTH, 1.1)])
    targets = [{"boxes": torch.tensor([o[1:] for o in objects], dtype=torch.float64),
                "labels": torch.tensor([o[0] + 1 for o in objects]),
                "masks": torch.stack([ellipse(*o[1:]) for o in objects])} for objects in boxes.OBJECTS]
    sizes = [(boxes.HEIGHT, boxes.WIDTH)] * 2
    features = model.backbone(images)
    # Use the same float64 objectness labels and native-precision cross-check as Faster R-CNN.
    proposals, rpn = boxes.training_proposals(model, ImageList(images, sizes), features, targets)
    # torchvision resamples the target masks through .to(rois) (float64 here), as the rest of the step.
    _, roi = model.roi_heads(features, proposals, sizes, targets)
    return {**rpn, **roi}


def detections(model):
    image = (boxes.wave(boxes.IMAGE_HEIGHT, boxes.IMAGE_WIDTH) * 255.0).round()[0] / 255.0
    with torch.no_grad():
        found = model.eval()([image])[0]
    assert len(found["scores"]) > 1, "the fixture needs several detections"
    rows = []
    for box, score, label, mask in zip(found["boxes"], found["scores"], found["labels"], found["masks"]):
        assert float((mask - 0.5).abs().min()) > 1e-9, "a mask value on the threshold"
        rows.append({"detection": [*map(float, box), float(score), int(label) - 1], "mask_sum": float(mask.sum()),
                     "mask_pixels": int((mask > 0.5).sum()), "mask": [float(v) for v in mask.reshape(-1)[::MASK_STRIDE]]})
    return rows


def loss_and_gradients(model):
    parts = training_losses(model.train())
    total = sum(parts.values())
    total.backward()
    pairs = [(p.grad, p.detach()) for p in boxes.trained_parameters(model) if p.grad is not None]
    return {"losses": {name: float(value.detach()) for name, value in parts.items()}, "loss": float(total.detach()),
            "gradient_abs_sum": float(sum(g.abs().sum() for g, _ in pairs)),
            "gradient_square_sum": float(sum((g * g).sum() for g, _ in pairs)),
            "gradient_weight_sum": float(sum((g * p).sum() for g, p in pairs))}


def trained(model):
    learned = boxes.trained_parameters(model.train())
    before = [p.detach().clone() for p in learned]
    optimizer = torch.optim.SGD(learned, lr=0.02 / 16, momentum=0.9, weight_decay=1e-4)
    losses = []
    after_first = []
    for step in range(2):
        optimizer.zero_grad()
        total = sum(training_losses(model).values())
        total.backward()
        optimizer.step()
        losses.append(float(total.detach()))
        if step == 0:
            after_first = detections(model)
            model.train()
    updates = [p.detach() - b for p, b in zip(learned, before)]
    return {"trained_losses": losses, "update_abs_sum": float(sum(u.abs().sum() for u in updates)),
            "update_square_sum": float(sum((u * u).sum() for u in updates)), "trained_detections": after_first}


def main():
    args = _fixture.parse_args(__doc__)
    torch.manual_seed(0)
    model = build()
    data = {"generator": "tools/reference-data/mask_rcnn_reference.py", "torchvision": torchvision.__version__,
            "torch": torch.__version__, "num_classes": boxes.NC, "gain": boxes.GAIN, "input": [boxes.HEIGHT, boxes.WIDTH],
            "image": [boxes.IMAGE_HEIGHT, boxes.IMAGE_WIDTH], "input_size": [boxes.MIN_SIZE, boxes.MAX_SIZE],
            "sample": boxes.EVERYTHING, "max_detections": MAX_DETECTIONS, "mask_stride": MASK_STRIDE,
            "objects": [[list(o) for o in objects] for objects in boxes.OBJECTS],
            "parameter_count": sum(p.numel() for p in model.parameters()),
            "trained_parameter_count": sum(p.numel() for p in boxes.trained_parameters(model)),
            "detections": detections(model), **loss_and_gradients(build()), **trained(build())}
    print(len(data["detections"]), [r["mask_pixels"] for r in data["detections"]], data["losses"], data["trained_losses"],
          data["parameter_count"], flush=True)
    _fixture.write_or_verify(OUT, data, args.write, relative_tolerance=1e-9, versions=("generator", "torch", "torchvision"))


if __name__ == "__main__":
    main()
