"""TransUNet reference (TransUNetReferenceTests): Beckschen/TransUNet, the official implementation of Chen et al. 2021.

The script downloads networks/vit_seg_modeling.py, vit_seg_modeling_resnet_skip.py and vit_seg_configs.py at the
commit pinned below and builds VisionTransformer from the R50-ViT-B_16 configuration as train.py does
(patches.grid = img_size / 16, n_skip = 3), with the transformer shrunk for the test: width 32, 2 layers, 4 heads,
MLP 64. The ResNetV2 stem keeps its published layout (width 64, 3 + 4 + 9 units). ml_collections, which the configs
import, is replaced by a minimal ConfigDict. Every state-dict tensor (BatchNorm running statistics included) is filled
from the formula below, which the C# test regenerates by name; the model runs in float64 eval mode on fixed inputs: a
batch of two 3-channel 32x32 images, and a 1-channel 48x48 image (repeated to three channels; its stride-4 map is one
pixel short and zero-padded).

The training loss is checked too: 0.5 * CrossEntropyLoss + 0.5 * utils.DiceLoss(softmax=True), the class executed
from the downloaded utils.py (whose other imports are not needed).

Run with torch, numpy and scipy installed: python tools/reference-data/transunet_reference.py
"""
import ast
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
DOWNLOADS = tempfile.mkdtemp(prefix="aidotnet-transunet-")
import _fixture  # noqa: E402  (beside this script)

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(REPO, "tests", "AiDotNet.Tests", "ComputerVision", "ReferenceData", "transunet_reference.json")
COMMIT = "02ef0010b36eb8328b5e689eadaf613602edf9b8"
BASE = f"https://raw.githubusercontent.com/Beckschen/TransUNet/{COMMIT}/"
SAMPLE_STRIDE = 7


def name_hash(name):
    return sum((i + 1) * ord(ch) for i, ch in enumerate(name)) % 9973


def uniform(name, count):
    """A 32-bit integer hash of (name, flat index) mapped to [-1, 1): exact in any language."""
    mask = np.uint64(0xFFFFFFFF)
    x = (np.arange(count, dtype=np.uint64) * np.uint64(0x9E3779B1) + np.uint64(name_hash(name)) * np.uint64(0x85EBCA77)) & mask
    x ^= x >> np.uint64(16)
    x = (x * np.uint64(0x85EBCA6B)) & mask
    x ^= x >> np.uint64(13)
    x = (x * np.uint64(0xC2B2AE35)) & mask
    x ^= x >> np.uint64(16)
    return torch.from_numpy(x.astype(np.float64) / 2147483648.0 - 1.0)


def value(name, shape):
    """Norm scales and running variances near 1, biases, running means and position embeddings small, other tensors
    uniform with variance 1 / fan_in."""
    u = uniform(name, math.prod(shape))
    if (name.endswith(".weight") and len(shape) == 1) or name.endswith("running_var"):
        v = 1.0 + 0.2 * u
    elif name.endswith(".bias") or name.endswith("running_mean") or name.endswith("position_embeddings"):
        v = 0.1 * u
    else:
        fan_in = math.prod(shape[1:]) if len(shape) > 1 else 1
        v = math.sqrt(3.0 / fan_in) * u
    return v.reshape(shape)


def sample_input(shape):
    i = torch.arange(math.prod(shape), dtype=torch.float64)
    return (0.5 + 0.5 * torch.sin(0.1 * i + 0.3)).reshape(shape)


class ConfigDict(dict):
    """The part of ml_collections.ConfigDict the configs use: attribute access over a dict."""

    def __getattr__(self, key):
        try:
            return self[key]
        except KeyError as error:
            raise AttributeError(key) from error

    def __setattr__(self, key, val):
        self[key] = val


def fetch(path):
    cache = DOWNLOADS
    os.makedirs(cache, exist_ok=True)
    local = os.path.join(cache, os.path.basename(path))
    if not os.path.exists(local):
        urllib.request.urlretrieve(BASE + path, local)
    return local


def load_networks():
    sys.modules["ml_collections"] = types.SimpleNamespace(ConfigDict=lambda d=None: ConfigDict(d or {}))
    package = types.ModuleType("transunet_networks")
    package.__path__ = []
    sys.modules["transunet_networks"] = package
    modules = {}
    for name in ("vit_seg_configs", "vit_seg_modeling_resnet_skip", "vit_seg_modeling"):
        spec = importlib.util.spec_from_file_location("transunet_networks." + name, fetch("networks/" + name + ".py"))
        module = importlib.util.module_from_spec(spec)
        sys.modules["transunet_networks." + name] = module
        setattr(package, name, module)
        spec.loader.exec_module(module)
        modules[name] = module
    return modules


def load_dice_loss():
    """utils.DiceLoss, executed alone: utils.py also imports medpy and SimpleITK for its metrics."""
    source = open(fetch("utils.py"), encoding="utf-8").read()
    tree = ast.parse(source)
    node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == "DiceLoss")
    scope = {"torch": torch, "nn": torch.nn}
    exec(compile(ast.Module(body=[node], type_ignores=[]), "utils.py", "exec"), scope)
    return scope["DiceLoss"]


def build(modules, img_size, classes):
    config = modules["vit_seg_configs"].get_r50_b16_config()
    config.hidden_size = 32
    config.transformer.num_layers = 2
    config.transformer.num_heads = 4
    config.transformer.mlp_dim = 64
    config.n_classes = classes
    config.n_skip = 3
    config.patches.grid = (img_size // 16, img_size // 16)
    return modules["vit_seg_modeling"].VisionTransformer(config, img_size=img_size, num_classes=classes)


def record(output):
    flat = output.reshape(-1)
    return {"shape": list(output.shape), "sum": float(flat.sum()), "abs_sum": float(flat.abs().sum()),
            "samples": [float(v) for v in flat[::SAMPLE_STRIDE]]}


def loss_cases(dice_class):
    """0.5 * CE + 0.5 * Dice on logits 2 sin(0.37 i + 0.1) and labels floor(i * 7 / 5) mod C, as trainer.py combines them."""
    cases = {}
    for name, shape in (("Batch2Classes3", [2, 3, 4, 5]), ("Batch1Classes4", [1, 4, 6, 6])):
        i = torch.arange(math.prod(shape), dtype=torch.float64)
        logits = (2.0 * torch.sin(0.37 * i + 0.1)).reshape(shape)
        b, c, h, w = shape
        j = torch.arange(b * h * w)
        labels = ((j * 7) // 5 % c).reshape(b, h, w)
        ce = torch.nn.CrossEntropyLoss()(logits, labels)
        dice = dice_class(c)(logits, labels.double(), softmax=True)
        cases[name] = {"shape": shape, "loss": float(0.5 * ce + 0.5 * dice)}
        print(name, float(0.5 * ce + 0.5 * dice))
    return cases


def main():
    torch.set_default_dtype(torch.float64)
    modules = load_networks()
    data = {"generator": "tools/reference-data/transunet_reference.py", "commit": COMMIT, "sample_stride": SAMPLE_STRIDE,
            "cases": {}}
    for name, img_size, shape, classes in (("Image32Batch2", 32, [2, 3, 32, 32], 4), ("Image48Gray", 48, [1, 1, 48, 48], 3)):
        torch.manual_seed(0)
        model = build(modules, img_size, classes).double().eval()
        with torch.no_grad():
            for key, tensor in list(model.named_parameters()) + list(model.named_buffers()):
                if tensor.dtype.is_floating_point:
                    tensor.copy_(value(key, list(tensor.shape)))
            output = model(sample_input(shape))
        data["cases"][name] = {"img_size": img_size, "input_shape": shape, "classes": classes,
                               "parameter_count": sum(p.numel() for p in model.parameters()), "output": record(output)}
        print(name, list(output.shape), float(output.abs().sum()))
    data["loss"] = loss_cases(load_dice_loss())
    _fixture.write_json(OUT, data)


if __name__ == "__main__":
    main()
