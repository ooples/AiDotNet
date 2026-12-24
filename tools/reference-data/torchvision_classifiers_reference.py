"""Image classifier reference: torchvision's MobileNetV2, MobileNetV3, VGG, DenseNet and the Vision Transformer, run in float64 on CPU.

These are the full networks, too large to store. Both sides therefore fill every weight and buffer, and the images, from
the same integer hash of the tensor's name and the element's index (`values` below), and the fixture holds results only.
Dropout is off. Per network, for two 3x64x64 images and 10 classes:
- the logits in eval mode;
- the cross-entropy in training mode against classes (1, 3), and that loss after one plain SGD step (lr 0.05; 0.0005 for VGG);
- the norm of every parameter's gradient, and the first and the last batch normalization's running statistics;
- the loss after one step of the published recipe: label smoothing 0.1, weight decay on the weights of ordinary
  convolutions and linear layers, and TensorFlow's RMSProp (mean square from 1, epsilon inside the root), written out
  here from its documentation; for VGG no smoothing, and the first step of SGD with weight decay;
  for DenseNet Nesterov momentum 0.9 and decay of every parameter; for the Vision Transformer torch's AdamW at the
  paper's rate and decay after clipping at norm 1.
The attention's stacked weight counts as three parameters. Its key bias is left out: it changes no output.
VGG's classifier is narrowed to 64 outputs and pools to 3x3, which 64x64 images reach with 2x2 features.
The Vision Transformer's positions for 4x4 patches are also interpolated to 5x3, as interpolate_embeddings does.
It also holds the full networks' parameter counts for 1000 classes.
Default: verify; --write: regenerate tests/AiDotNet.Tests/ComputerVision/ReferenceData/torchvision_classifiers_reference.json.
"""
import math

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import DenseNet, densenet121, densenet161, densenet169, densenet201, mobilenet_v2, vit_b_16
from torchvision.models.mobilenetv3 import MobileNetV3, _mobilenet_v3_conf
from torchvision.models.vision_transformer import VisionTransformer
from torchvision.models.vgg import VGG, cfgs, make_layers, vgg16_bn

from _fixture import Comparison, load, parse_args, save

FIXTURE = "tests/AiDotNet.Tests/ComputerVision/ReferenceData/torchvision_classifiers_reference.json"


def uniform(name, count):
    """Numbers in [-1, 1) from a 32-bit hash of the name (FNV-1a) and the index."""
    seed = 2166136261
    for c in name.encode("ascii"):
        seed = ((seed ^ c) * 16777619) & 0xFFFFFFFF
    mask = np.uint64(0xFFFFFFFF)
    h = (np.arange(count, dtype=np.uint64) * np.uint64(2654435761) + np.uint64(seed)) & mask
    h = ((h ^ (h >> np.uint64(15))) * np.uint64(2246822519)) & mask
    h = ((h ^ (h >> np.uint64(13))) * np.uint64(3266489917)) & mask
    h ^= h >> np.uint64(16)
    return h.astype(np.float64) / 2147483648.0 - 1.0


def values(name, shape):
    u = uniform(name, math.prod(shape))
    if len(shape) > 1:
        u = u * math.sqrt(6.0 / math.prod(shape[1:]))
    elif name.endswith("running_var"):
        u = 1 + 0.5 * u
    elif name.endswith("weight"):
        u = 1 + 0.2 * u
    else:
        u = 0.1 * u
    return torch.from_numpy(u.reshape(shape))


def fill(model):
    with torch.no_grad():
        for name, tensor in model.state_dict().items():
            if not name.endswith("num_batches_tracked"):
                tensor.copy_(values(name, tuple(tensor.shape)))
    for module in model.modules():
        if isinstance(module, nn.Dropout):
            module.p = 0.0
    return model


def v3(arch, classes, **conf):
    settings, last = _mobilenet_v3_conf(arch, **conf)
    return MobileNetV3(settings, last, num_classes=classes)


def vgg(name, classes=10, width=64, pool=3):
    model = VGG(make_layers(cfgs[{"11": "A", "13": "B", "16": "D", "19": "E"}[name[:2]]], batch_norm=name.endswith("bn")))
    model.avgpool = nn.AdaptiveAvgPool2d(pool)
    model.classifier[0] = nn.Linear(512 * pool * pool, width)
    model.classifier[3] = nn.Linear(width, width)
    model.classifier[6] = nn.Linear(width, classes)
    return model


def decayed(model):
    names = set()
    for name, module in model.named_modules():
        if isinstance(module, nn.Linear) or (isinstance(module, nn.Conv2d) and module.groups == 1):
            names.add(name + ".weight")
    return names


def vit(size=64, **options):
    return VisionTransformer(image_size=size, patch_size=16, num_layers=2, num_heads=3, hidden_dim=24, mlp_dim=40, num_classes=10, **options)


def gradient_norms(model):
    norms = {}
    for name, p in model.named_parameters():
        if ".in_proj_" not in name:
            norms[name] = p.grad.norm().item()
            continue
        for part, grad in zip("qkv", p.grad.chunk(3)):
            if part == "k" and name.endswith("bias"):
                assert grad.abs().max() < 1e-12
            else:
                norms[f"{name}.{part}"] = grad.norm().item()
    return norms


def case(build, rate, decay, epsilon, smoothing=0.1, sgd_rate=0.05, decay_all=False, adamw=False):
    images = torch.from_numpy(uniform("images", 2 * 3 * 64 * 64).reshape(2, 3, 64, 64))
    targets = torch.tensor([1, 3])
    model = fill(build())
    result = {"logits": model.eval()(images).flatten().tolist()}
    model.train()
    loss = F.cross_entropy(model(images), targets)
    loss.backward()
    norms = [m for m in model.modules() if isinstance(m, nn.BatchNorm2d)]
    for key, norm in (("first", norms[0]), ("last", norms[-1])) if norms else ():
        result[key + "_running_mean"] = norm.running_mean.tolist()
        result[key + "_running_var"] = norm.running_var.tolist()
    result["loss"] = loss.item()
    result["sgd_rate"] = sgd_rate
    result["gradient_norms"] = gradient_norms(model)
    with torch.no_grad():
        for p in model.parameters():
            p -= sgd_rate * p.grad
        result["loss_after_sgd"] = F.cross_entropy(model(images), targets).item()

    model = fill(build()).train()
    F.cross_entropy(model(images), targets, label_smoothing=smoothing).backward()
    regularized = decayed(model)
    if adamw:
        nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        torch.optim.AdamW(model.parameters(), lr=rate, weight_decay=decay).step()
    with torch.no_grad():
        for name, p in () if adamw else model.named_parameters():
            g = p.grad + (decay * p if decay_all or name in regularized else 0)
            p -= rate * (g if epsilon is None else g / torch.sqrt(0.9 + 0.1 * g * g + epsilon))
        result["loss_after_recipe_step"] = F.cross_entropy(model(images), targets, label_smoothing=smoothing).item()
    return result


def positions():
    """interpolate_embeddings, which only makes square grids, for 5x3."""
    stored = torch.from_numpy(uniform("positions", 17 * 4).reshape(17, 4))
    grid = stored[1:].T.reshape(1, 4, 4, 4)
    grid = F.interpolate(grid, size=(5, 3), mode="bicubic", align_corners=True)
    return torch.cat([stored[:1], grid.flatten(2)[0].T]).flatten().tolist()


def compute():
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(4)
    count = lambda m: sum(p.numel() for p in m.parameters())
    return {
        "cases": {
            "mobilenet_v2_035": case(lambda: mobilenet_v2(num_classes=10, width_mult=0.35), 0.045, 4e-5, 1.0),
            "mobilenet_v3_small": case(lambda: v3("mobilenet_v3_small", 10), 0.1, 1e-5, 0.002),
            "mobilenet_v3_large_075_reduced": case(
                lambda: v3("mobilenet_v3_large", 10, width_mult=0.75, reduced_tail=True), 0.1, 1e-5, 0.002),
            # The first Nesterov step moves by (1 + momentum) times the gradient.
            "densenet_narrow": case(lambda: DenseNet(8, (2, 3, 2), 16, num_classes=10), 0.19, 1e-4, None, 0, decay_all=True),
            "vit": case(vit, 3e-3, 0.3, None, 0, adamw=True),
            "vit_representation": case(lambda: vit(representation_size=20), 3e-3, 0.3, None, 0, adamw=True),
            "vgg11": case(lambda: vgg("11"), 0.01, 5e-4, None, 0, 5e-4),
            "vgg13_bn": case(lambda: vgg("13_bn"), 0.01, 5e-4, None, 0, 5e-4),
        },
        "positions_5x3": positions(),
        "parameter_counts": {
            **{f"mobilenet_v2_{round(100 * w):03d}": count(mobilenet_v2(width_mult=w)) for w in (.35, .5, .75, 1.0, 1.25, 1.3, 1.4)},
            **{f"mobilenet_v3_{size}_{round(100 * w):03d}": count(v3(f"mobilenet_v3_{size}", 1000, width_mult=w))
               for size in ("small", "large") for w in (.75, 1.0)},
            **{f"densenet{n}": count(m()) for n, m in ((121, densenet121), (161, densenet161), (169, densenet169), (201, densenet201))},
            "vgg16_bn": count(vgg16_bn()),
            "vit_b_16": count(vit_b_16()),
            **{f"vgg{name}_narrow": count(vgg(name)) for depth in (11, 13, 16, 19) for name in (f"{depth}", f"{depth}_bn")},
        },
    }


def main():
    args = parse_args(__doc__)
    result = compute()
    if args.write:
        save(FIXTURE, result, __file__)
        for name, c in result["cases"].items():
            print(name, c["loss"], c["loss_after_sgd"], c["loss_after_recipe_step"], max(map(abs, c["logits"])))
        print(result["parameter_counts"])
        return
    committed = load(FIXTURE)
    comparison = Comparison("torchvision classifiers")
    assert committed["parameter_counts"] == result["parameter_counts"]
    comparison.floats("positions_5x3", committed["positions_5x3"], result["positions_5x3"], 1e-12, np.float64)
    for name, c in result["cases"].items():
        for key, value in c.items():
            stored = committed["cases"][name][key]
            if isinstance(value, dict):
                assert list(stored) == list(value), f"{name}.{key}: names differ"
                stored, value = list(stored.values()), list(value.values())
            comparison.floats(f"{name}.{key}", np.atleast_1d(stored), np.atleast_1d(value), 1e-9, np.float64)
    if comparison.failures:
        raise SystemExit("\n".join(comparison.failures))
    print("ok")


if __name__ == "__main__":
    main()
