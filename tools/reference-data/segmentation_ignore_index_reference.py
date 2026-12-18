"""Ignore-index reference (SegmentationIgnoreIndexReferenceTests): the segmentation label losses with an ignored label.

SegmentationModelOptions.IgnoreIndex leaves the pixels that carry the ignored label out of the loss. The cross-entropy
follows torch.nn.CrossEntropyLoss(ignore_index=...): the mean runs over the scored pixels only. The Dice terms follow
MONAI's masked Dice (monai.losses.MaskedDiceLoss / MaskedLoss): the probabilities and the one-hot target are both
multiplied by the mask of the scored pixels before the Dice sums. Each loss is computed here by its reference:

- TransUNet: 0.5 * CrossEntropyLoss(ignore_index) + 0.5 * MaskedDiceLoss(squared_pred=True, batch=True,
  smooth_nr=smooth_dr=1e-5) on the softmax, which is Beckschen/TransUNet's utils.DiceLoss (per class
  1 - (2 sum p y + 1e-5) / (sum p^2 + sum y^2 + 1e-5) over the batch, averaged over the classes) with the mask.
- Swin UNETR: CrossEntropyLoss(ignore_index) + MaskedDiceLoss(squared_pred=True, smooth_nr=0, smooth_dr=1e-6) on the
  softmax, MONAI's DiceCELoss configuration from research-contributions/SwinUNETR/BTCV with the mask.
- nnU-Net: nnU-Net v2's own DC_and_CE_loss(ignore_label=...) with MemoryEfficientSoftDiceLoss (batch Dice, no
  background, smooth 1e-5), which masks its Dice with loss_mask and averages its RobustCrossEntropyLoss over the
  scored voxels (and drops it when none is scored). Set NNUNETV2_SRC to the extracted nnunetv2-2.9.0 sdist.
- ViM-UNet: torch_em's DiceLoss (torch_em/loss/dice.py at the commit vimunet_reference.py pins) wrapped in MONAI's
  MaskedLoss, on sigmoid probabilities and the one-hot labels.

Inputs: logits 2 sin(0.37 i + 0.1) over the flat index i; labels floor(j * 7 / 5) mod C over the flat pixel index j,
with every pixel j where j mod 4 == 1 replaced by the ignored label.

Run with torch, numpy and monai==1.5.1 (installed with --no-deps) available:
python tools/reference-data/segmentation_ignore_index_reference.py
"""
import importlib.util
import json
import math
import os
import sys
import tempfile
import types
import urllib.request

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

# Upstream sources are downloaded into a directory private to this run (mkdtemp: owner-only, unpredictable name), so
# no file another user pre-created in the shared temporary directory, and no partial download of an earlier run, is
# ever imported.
DOWNLOADS = tempfile.mkdtemp(prefix="aidotnet-torch-em-")
import _fixture  # noqa: E402

OUT = _fixture.fixture_path("tests/AiDotNet.Tests/ComputerVision/ReferenceData/segmentation_ignore_index_reference.json")
TORCH_EM_COMMIT = "8f178ebdabf10dc391979bbc45e8d1719935fc4c"
TORCH_EM_LOSS = f"https://raw.githubusercontent.com/constantinpape/torch-em/{TORCH_EM_COMMIT}/torch_em/loss/"


def inputs(shape, ignore, every_pixel=False):
    i = torch.arange(math.prod(shape), dtype=torch.float64)
    logits = (2.0 * torch.sin(0.37 * i + 0.1)).reshape(shape)
    spatial = shape[2:]
    j = torch.arange(shape[0] * math.prod(spatial))
    labels = (j * 7) // 5 % shape[1]
    ignored = torch.ones_like(j, dtype=torch.bool) if every_pixel else (j % 4 == 1)
    labels = torch.where(ignored, torch.full_like(labels, ignore), labels)
    return logits, labels.reshape([shape[0]] + spatial)


def masked_targets(labels, classes, ignore):
    """The one-hot target [B, C, ...] and the mask [B, 1, ...] of the scored pixels."""
    mask = (labels != ignore).unsqueeze(1).double()
    safe = torch.where(labels == ignore, torch.zeros_like(labels), labels)
    one_hot = torch.nn.functional.one_hot(safe, classes).movedim(-1, 1).double()
    return one_hot, mask


def transunet(logits, labels, ignore):
    from monai.losses import MaskedDiceLoss
    one_hot, mask = masked_targets(labels, logits.shape[1], ignore)
    ce = torch.nn.CrossEntropyLoss(ignore_index=ignore)(logits, labels)
    dice = MaskedDiceLoss(squared_pred=True, batch=True, smooth_nr=1e-5, smooth_dr=1e-5)(
        torch.softmax(logits, 1), one_hot, mask)
    return float(0.5 * ce + 0.5 * dice)


def swinunetr(logits, labels, ignore):
    from monai.losses import MaskedDiceLoss
    one_hot, mask = masked_targets(labels, logits.shape[1], ignore)
    ce = torch.nn.CrossEntropyLoss(ignore_index=ignore)(logits, labels)
    dice = MaskedDiceLoss(squared_pred=True, smooth_nr=0.0, smooth_dr=1e-6)(torch.softmax(logits, 1), one_hot, mask)
    return float(ce + dice)


def nnunet(logits, labels, ignore):
    sys.path.insert(0, os.environ["NNUNETV2_SRC"])
    from nnunetv2.training.loss import dice as dice_module
    from nnunetv2.training.loss.compound_losses import DC_and_CE_loss
    # MemoryEfficientSoftDiceLoss sums in float32; run those sums in float64 like the rest of the reference.
    proxy = types.SimpleNamespace(**{k: getattr(torch, k) for k in dir(torch) if not k.startswith("__")})
    proxy.float32 = torch.float64
    dice_module.torch = proxy
    try:
        loss = DC_and_CE_loss({"batch_dice": True, "smooth": 1e-5, "do_bg": False, "ddp": False}, {}, weight_ce=1,
                              weight_dice=1, ignore_label=ignore, dice_class=dice_module.MemoryEfficientSoftDiceLoss)
        return float(loss(logits, labels.unsqueeze(1).double()))
    finally:
        dice_module.torch = torch


def load_torch_em_dice():
    directory = DOWNLOADS
    os.makedirs(directory, exist_ok=True)
    path = os.path.join(directory, "dice.py")
    if not os.path.exists(path):
        urllib.request.urlretrieve(TORCH_EM_LOSS + "dice.py", path)
    spec = importlib.util.spec_from_file_location("torch_em_dice", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def channelwise_dice(logits, labels, ignore, reduce_channel):
    from monai.losses.spatial_mask import MaskedLoss
    one_hot, mask = masked_targets(labels, logits.shape[1], ignore)
    loss = MaskedLoss(load_torch_em_dice().DiceLoss(reduce_channel=reduce_channel))
    return float(loss(torch.sigmoid(logits), one_hot, mask))


CASES = {
    "TransUNet": (transunet, [("Ignore255", [2, 3, 4, 5], 255, False), ("IgnoreClass1", [2, 3, 4, 5], 1, False)]),
    "SwinUNETR": (swinunetr, [("Ignore255", [2, 3, 4, 5], 255, False), ("Volume", [1, 4, 3, 4, 5], 255, False)]),
    "NnUNet": (nnunet, [("Ignore255", [2, 3, 4, 5], 255, False), ("IgnoreClass2", [2, 3, 4, 5], 2, False),
                        ("AllIgnored", [2, 3, 4, 5], 255, True)]),
}


RELATIVE_TOLERANCE = 1e-9  # float64 recomputation; other builds of the libraries differ in the last few ulps


def compare(comparison, label, committed, recomputed):
    """Compares a recomputed fixture with the committed one, recursively; the torch version and generator are not data."""
    if isinstance(committed, dict) and isinstance(recomputed, dict):
        keys = [k for k in committed if k not in ("torch", "generator")]
        comparison.exact(f"{label} keys", sorted(keys), sorted(k for k in recomputed if k not in ("torch", "generator")))
        for key in keys:
            if key in recomputed:
                compare(comparison, f"{label}.{key}", committed[key], recomputed[key])
    elif isinstance(committed, list) and committed and all(isinstance(v, list) or isinstance(v, dict) for v in committed):
        if not isinstance(recomputed, list) or len(recomputed) != len(committed):
            comparison.exact(label, committed, recomputed)
            return
        for i, (a, b) in enumerate(zip(committed, recomputed)):
            compare(comparison, f"{label}[{i}]", a, b)
    elif isinstance(committed, (int, float, list)) and not isinstance(committed, bool) and isinstance(recomputed, (int, float, list)):
        comparison.floats(label, committed, recomputed, RELATIVE_TOLERANCE, np.float64)
    else:
        comparison.exact(label, committed, recomputed)


def finish(args, relative, data, write):
    """--write rewrites the fixture; by default the recomputed values are compared with it, which is left unchanged."""
    if args.write:
        write()
        return
    comparison = _fixture.Comparison(os.path.basename(relative))
    compare(comparison, "fixture", _fixture.load(relative), json.loads(json.dumps(data)))
    comparison.report(exact=False)


def main():
    args = _fixture.parse_args(__doc__.splitlines()[0])
    torch.set_default_dtype(torch.float64)
    data = {"losses": {}}
    for loss_name, (compute, cases) in CASES.items():
        data["losses"][loss_name] = {}
        for name, shape, ignore, every_pixel in cases:
            logits, labels = inputs(shape, ignore, every_pixel)
            value = compute(logits, labels, ignore)
            data["losses"][loss_name][name] = {"shape": shape, "ignore_index": ignore, "all_ignored": every_pixel,
                                               "loss": value}
            print(loss_name, name, value)
    data["losses"]["ChannelwiseDice"] = {}
    for name, reduce in (("Sum", "sum"), ("Mean", "mean")):
        logits, labels = inputs([2, 3, 4, 5], 255)
        value = channelwise_dice(logits, labels, 255, reduce)
        data["losses"]["ChannelwiseDice"][name] = {"shape": [2, 3, 4, 5], "ignore_index": 255, "all_ignored": False,
                                                   "reduce_channel": reduce, "loss": value}
        print("ChannelwiseDice", name, value)
    relative = "tests/AiDotNet.Tests/ComputerVision/ReferenceData/segmentation_ignore_index_reference.json"
    finish(args, relative, data, lambda: _fixture.save(relative, data, __file__))


if __name__ == "__main__":
    main()
