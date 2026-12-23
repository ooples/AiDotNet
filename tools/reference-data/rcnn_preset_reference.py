"""Reference values for Faster and Mask R-CNN with the MMDetection and Detectron2 presets (RcnnPresetReferenceTests).

Runs both projects' own code from source (see _rcnn_projects.py for the set-up) in float64 on the CPU.

"generated" builds faster_rcnn_r50_fpn and mask_rcnn_r50_fpn of each project with 4 classes, fills every tensor from the formula
of faster_rcnn_reference.py by the project's own tensor names, and records the detections of a 53x90 image (whose resized side
the projects round and torchvision does not), the masks, the losses of a two-image batch, sums over the gradients, and the
losses and updates of two SGD steps. "custom" is MMDetection's Faster R-CNN with every setting of the C# options that a preset
fills in changed. Detectron2 does not scale its pixels, so its first convolution is divided and its training batch multiplied by
"pixel_scale", which keeps the activations of generated weights in a useful range. The sampling limits are raised so that no random draw is involved.

"checkpoints" records what the published COCO checkpoints detect in the photograph of detection_shared_reference.json. They must
be in the directory RCNN_CHECKPOINTS names. MMDetection's predate PyTorch's zip format and Detectron2's are pickles, so both are
read with unpicklers that create tensors, arrays and basic types only:
  https://download.openmmlab.com/mmdetection/v2.0/faster_rcnn/faster_rcnn_r50_fpn_1x_coco/faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth
  https://download.openmmlab.com/mmdetection/v2.0/mask_rcnn/mask_rcnn_r50_fpn_1x_coco/mask_rcnn_r50_fpn_1x_coco_20200205-d4b0c5d6.pth
  https://dl.fbaipublicfiles.com/detectron2/COCO-Detection/faster_rcnn_R_50_FPN_1x/137257794/model_final_b275ba.pkl
  https://dl.fbaipublicfiles.com/detectron2/COCO-InstanceSegmentation/mask_rcnn_R_50_FPN_1x/137260431/model_final_a54504.pkl

RCNN_PROJECTS=<directory> RCNN_CHECKPOINTS=<directory> python tools/reference-data/rcnn_preset_reference.py [--write]
"""
import gc
import hashlib
import os
import sys

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _fixture  # noqa: E402  (beside this script)
import _rcnn_projects as projects  # noqa: E402
import faster_rcnn_reference as boxes  # noqa: E402
import mask_rcnn_reference as masks  # noqa: E402
import rcnn_checkpoint_reference as published  # noqa: E402

projects.activate()

import mmcv  # noqa: E402
import mmdet.models  # noqa: E402, F401  (registers the models)
from detectron2.config import get_cfg  # noqa: E402
from detectron2.data import transforms  # noqa: E402
from detectron2.modeling import build_model  # noqa: E402
from detectron2.structures import BitMasks, Boxes, ImageList, Instances  # noqa: E402
from detectron2.utils.events import EventStorage  # noqa: E402
from mmdet.registry import MODELS  # noqa: E402
from mmdet.structures import DetDataSample  # noqa: E402
from mmdet.structures.mask import BitmapMasks  # noqa: E402
from mmengine.config import Config  # noqa: E402
from mmengine.registry import init_default_scope  # noqa: E402
from mmengine.structures import InstanceData  # noqa: E402

init_default_scope("mmdet")
OUT = os.path.join(_fixture.REPO, "tests", "AiDotNet.Tests", "ComputerVision", "ReferenceData", "rcnn_preset_reference.json")
IMAGE_HEIGHT, IMAGE_WIDTH, SAMPLE, MAX_DETECTIONS, CHECKPOINT_STRIDE = 53, 90, 4096, 12, 9973
CUSTOM = {"proposal_beta": 0.2, "beta": 0.3, "sampling_ratio": 3, "aligned": False, "first_convolution": True, "bgr": True,
          "train_norms": False, "ignore_outside": True, "training_proposals": 1500}
FILES = {("MMDetection", False): "faster_rcnn_r50_fpn_1x_coco_20200130-047c8118.pth",
         ("MMDetection", True): "mask_rcnn_r50_fpn_1x_coco_20200205-d4b0c5d6.pth",
         ("Detectron2", False): "model_final_b275ba.pkl", ("Detectron2", True): "model_final_a54504.pkl"}


class MMDetection:
    PIXEL_SCALE = 1.0

    def __init__(self, mask, classes, small, custom=None):
        config = Config.fromfile(os.path.join(projects.MMDETECTION, "configs", "_base_", "models",
                                              f"{'mask' if mask else 'faster'}-rcnn_r50_fpn.py")).model
        config.backbone.init_cfg = None
        heads = [config.roi_head.bbox_head] + ([config.roi_head.mask_head] if mask else [])
        for head in heads:
            head.num_classes = classes
        self.short, self.long = (boxes.MIN_SIZE, boxes.MAX_SIZE) if small else (800, 1333)
        if small:
            config.test_cfg.rcnn.max_per_img = MAX_DETECTIONS
            config.train_cfg.rpn.sampler.num = config.train_cfg.rcnn.sampler.num = SAMPLE
        if custom:
            config.rpn_head.loss_bbox = dict(type="SmoothL1Loss", beta=custom["proposal_beta"])
            config.roi_head.bbox_head.loss_bbox = dict(type="SmoothL1Loss", beta=custom["beta"])
            config.roi_head.bbox_roi_extractor.roi_layer.update(sampling_ratio=custom["sampling_ratio"], aligned=custom["aligned"])
            config.backbone.style = "caffe"
            config.backbone.norm_cfg.requires_grad = custom["train_norms"]
            config.train_cfg.rpn.allowed_border = 0
            config.train_cfg.rpn_proposal.update(nms_pre=custom["training_proposals"], max_per_img=custom["training_proposals"])
        self.model, self.bgr = MODELS.build(config).double(), bool(custom and custom["bgr"])
        # The preprocessor's statistics, applied here because it casts the pixels itself.
        self.mean, self.std = (torch.tensor(config.data_preprocessor[k]).reshape(3, 1, 1) for k in ("mean", "std"))

    def samples(self, size, targets=None, original=None, padded=None):
        original = original or size
        meta = {"img_shape": size, "ori_shape": original, "pad_shape": padded or size, "batch_input_shape": padded or size,
                "scale_factor": (size[1] / original[1], size[0] / original[0])}
        result = []
        for objects in targets or [None]:
            sample = DetDataSample(metainfo=meta)
            if objects is not None:
                sample.gt_instances = InstanceData(
                    bboxes=torch.tensor([o[1:] for o in objects], dtype=torch.float64), labels=torch.tensor([o[0] for o in objects]),
                    masks=BitmapMasks(np.stack([masks.ellipse(*o[1:]).numpy() for o in objects]), *size))
                sample.ignored_instances = InstanceData(bboxes=torch.zeros((0, 4)), labels=torch.zeros(0, dtype=torch.long))
            result.append(sample)
        return result

    def losses(self, images):
        found = self.model.loss(images.flip(1) if self.bgr else images, self.samples((boxes.HEIGHT, boxes.WIDTH), boxes.OBJECTS))
        return {name: sum(value) if isinstance(value, (list, tuple)) else value for name, value in found.items() if "loss" in name}

    def detect(self, rgb):
        image = mmcv.imrescale(np.ascontiguousarray(rgb[:, :, ::-1]), (self.long, self.short))
        pixels = torch.from_numpy(image[:, :, ::-1].copy()).permute(2, 0, 1).double()
        size = tuple(pixels.shape[1:])
        pixels = (pixels - self.mean) / self.std
        batch = torch.zeros(1, 3, *(-(-side // 32) * 32 for side in size), dtype=torch.float64)
        batch[0, :, :size[0], :size[1]] = pixels.flip(0) if self.bgr else pixels
        samples = self.samples(size, original=rgb.shape[:2], padded=tuple(batch.shape[2:]))
        found = self.model.predict(batch, samples, rescale=True)[0].pred_instances
        return found.bboxes, found.scores, found.labels, found.get("masks")

    def load(self, path):
        state = published.legacy_state(path)["state_dict"]
        missing, unexpected = self.model.load_state_dict(state, strict=False)
        assert not unexpected and all(name.endswith("num_batches_tracked") for name in missing), (missing, unexpected)


class Detectron2:
    PIXEL_SCALE = 64.0

    def __init__(self, mask, classes, small, custom=None):
        assert not custom
        config = get_cfg()
        config.merge_from_file(os.path.join(projects.DETECTRON2, "configs", *(
            ("COCO-InstanceSegmentation", "mask_rcnn_R_50_FPN_1x.yaml") if mask else ("COCO-Detection", "faster_rcnn_R_50_FPN_1x.yaml"))))
        config.MODEL.DEVICE, config.MODEL.ROI_HEADS.NUM_CLASSES = "cpu", classes
        self.short, self.long = (boxes.MIN_SIZE, boxes.MAX_SIZE) if small else (config.INPUT.MIN_SIZE_TEST, config.INPUT.MAX_SIZE_TEST)
        if small:
            config.TEST.DETECTIONS_PER_IMAGE = MAX_DETECTIONS
            config.MODEL.RPN.BATCH_SIZE_PER_IMAGE = config.MODEL.ROI_HEADS.BATCH_SIZE_PER_IMAGE = SAMPLE
        assert config.INPUT.FORMAT == "BGR"
        self.model = build_model(config).double()

    def losses(self, images):
        size = (boxes.HEIGHT, boxes.WIDTH)
        targets = [Instances(size, gt_boxes=Boxes(torch.tensor([o[1:] for o in objects], dtype=torch.float64)),
                             gt_classes=torch.tensor([o[0] for o in objects]),
                             gt_masks=BitMasks(torch.stack([masks.ellipse(*o[1:]).bool() for o in objects]))) for objects in boxes.OBJECTS]
        batch = ImageList(images.flip(1), [size] * len(targets))
        with EventStorage():
            features = self.model.backbone(batch.tensor)
            proposals, rpn = self.model.proposal_generator(batch, features, targets)
            _, roi = self.model.roi_heads(batch, features, proposals, targets)
        return {**rpn, **roi}

    def detect(self, rgb):
        image = transforms.ResizeShortestEdge([self.short, self.short], self.long).get_transform(rgb).apply_image(rgb[:, :, ::-1].copy())
        tensor = torch.from_numpy(image.transpose(2, 0, 1).copy()).double()
        found = self.model.inference([{"image": tensor, "height": rgb.shape[0], "width": rgb.shape[1]}])[0]["instances"]
        return found.pred_boxes.tensor, found.scores, found.pred_classes, found.pred_masks if found.has("pred_masks") else None

    def load(self, path):
        with open(path, "rb") as handle:
            state = projects.numpy_state(handle.read())
        missing, unexpected = self.model.load_state_dict(state, strict=False)
        assert not missing and all("anchor" in name or name.startswith("pixel_") for name in unexpected), (missing, unexpected)


PROJECTS = {"MMDetection": MMDetection, "Detectron2": Detectron2}


def build(project, mask, custom=None):
    runner = PROJECTS[project](mask, boxes.NC, True, custom)
    with torch.no_grad():
        for name, tensor in runner.model.state_dict().items():
            if not name.endswith("num_batches_tracked"):
                tensor.copy_(boxes.value(name, list(tensor.shape)) / (runner.PIXEL_SCALE if name.endswith("stem.conv1.weight") else 1.0))
    return runner


def rows(runner, rgb, stride):
    runner.model.eval()
    with torch.no_grad():
        found, scores, labels, binary = runner.detect(rgb)
    assert len(scores) > 1, "the fixture needs several detections"
    result = []
    for i in range(len(scores)):
        row = {"detection": [*map(float, found[i]), float(scores[i]), int(labels[i])]}
        if binary is not None:
            row["mask_pixels"] = int(binary[i].sum())
            row["mask"] = [int(v) for v in binary[i].reshape(-1)[::stride]]
        result.append(row)
    return result


def small_image():
    return (boxes.wave(IMAGE_HEIGHT, IMAGE_WIDTH) * 255.0).round()[0].permute(1, 2, 0).to(torch.uint8).numpy()


def two_steps(runner):
    images = torch.cat([boxes.wave(boxes.HEIGHT, boxes.WIDTH), boxes.wave(boxes.HEIGHT, boxes.WIDTH, 1.1)]) * runner.PIXEL_SCALE
    runner.model.train()
    learned = boxes.trained_parameters(runner.model)
    before = [p.detach().clone() for p in learned]
    optimizer = torch.optim.SGD(learned, lr=0.02 / 16, momentum=0.9, weight_decay=1e-4)
    entry = {"trained_parameter_count": sum(p.numel() for p in learned), "trained_losses": []}
    for step in range(2):
        optimizer.zero_grad()
        parts = runner.losses(images)
        total = sum(parts.values())
        total.backward()
        if step == 0:
            assert all(float(p.detach()) > 1e-6 for p in parts.values()), parts
            pairs = [(p.grad, p.detach()) for p in learned if p.grad is not None]
            entry.update({"losses": {name: float(p.detach()) for name, p in parts.items()}, "loss": float(total.detach()),
                          "gradient_abs_sum": float(sum(g.abs().sum() for g, _ in pairs)),
                          "gradient_square_sum": float(sum((g * g).sum() for g, _ in pairs)),
                          "gradient_weight_sum": float(sum((g * p).sum() for g, p in pairs))})
        optimizer.step()
        entry["trained_losses"].append(float(total.detach()))
    updates = [p.detach() - b for p, b in zip(learned, before)]
    entry["update_abs_sum"] = float(sum(u.abs().sum() for u in updates))
    entry["update_square_sum"] = float(sum((u * u).sum() for u in updates))
    return entry


def main():
    args = _fixture.parse_args(__doc__)
    torch.manual_seed(0)
    data = {"generator": "tools/reference-data/rcnn_preset_reference.py", "torch": torch.__version__, "num_classes": boxes.NC,
            "gain": boxes.GAIN, "input": [boxes.HEIGHT, boxes.WIDTH], "image": [IMAGE_HEIGHT, IMAGE_WIDTH],
            "input_size": [boxes.MIN_SIZE, boxes.MAX_SIZE], "sample": SAMPLE, "max_detections": MAX_DETECTIONS,
            "mask_stride": masks.MASK_STRIDE, "checkpoint_mask_stride": CHECKPOINT_STRIDE,
            "objects": [[list(o) for o in objects] for objects in boxes.OBJECTS],
            "custom": CUSTOM, "generated": {}, "checkpoints": {}}
    for name, project, mask, custom in (("MMDetection FasterRCNN", "MMDetection", False, None), ("MMDetection MaskRCNN", "MMDetection", True, None),
                                        ("Detectron2 FasterRCNN", "Detectron2", False, None), ("Detectron2 MaskRCNN", "Detectron2", True, None),
                                        ("custom FasterRCNN", "MMDetection", False, CUSTOM)):
        runner = build(project, mask, custom)
        data["generated"][name] = {"pixel_scale": runner.PIXEL_SCALE,
                                   "detections": rows(runner, small_image(), masks.MASK_STRIDE), **two_steps(runner)}
        entry = data["generated"][name]
        print(name, len(entry["detections"]), entry["losses"], entry["trained_losses"], entry["trained_parameter_count"], flush=True)
        del runner
        gc.collect()
    photograph = (published.photograph() * 255).round().permute(1, 2, 0).to(torch.uint8).numpy()
    for (project, mask), file in FILES.items():
        path = os.path.join(os.environ["RCNN_CHECKPOINTS"], file)
        with open(path, "rb") as handle:
            digest = hashlib.sha256(handle.read()).hexdigest()
        runner = PROJECTS[project](mask, 80, False)
        runner.load(path)
        found = rows(runner, photograph, CHECKPOINT_STRIDE)
        name = f"{project} {'Mask' if mask else 'Faster'}RCNN"
        data["checkpoints"][name] = {"file": file, "sha256": digest, "detections": found}
        print(name, digest, len(found), found[0]["detection"], flush=True)
        del runner
        gc.collect()
    _fixture.write_or_verify(OUT, data, args.write, relative_tolerance=1e-7, versions=("generator", "torch"))


if __name__ == "__main__":
    main()
