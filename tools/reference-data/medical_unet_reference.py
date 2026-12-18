"""Reference outputs for the medical U-Nets (MedicalUNetReferenceTests).

Builds each network with its official implementation, fills every state-dict tensor from the formula below (the C#
test regenerates the same values by name), runs it in float64 eval mode on a fixed input and records the logits.

- NnUNet2D / NnUNet3D: dynamic_network_architectures' PlainConvUNet (the nnU-Net default network) with the plan the
  nnU-Net planner gives an isotropic patch (2D 32x32: 4 stages of 32-256 channels; 3D 16^3: 3 stages of 32-128),
  instance norm (eps 1e-5, affine), LeakyReLU(0.01), conv bias, deep supervision. The deep-supervision outputs are
  recorded too, and so is nnU-Net v2's training loss (nnunetv2 2.9.0's DC_and_CE_loss with MemoryEfficientSoftDiceLoss,
  smooth 1e-5, do_bg False, wrapped in DeepSupervisionWrapper with the weights nnUNetTrainer._build_loss gives) on a
  batch of two samples, with and without batch Dice. The targets for the lower-resolution outputs are downsampled as
  batchgeneratorsv2's DownsampleSegForDSTransform does (every k-th voxel from k // 2). The Dice sums run in float64
  rather than float32 so the comparison can be tight. Set NNUNETV2_SRC to the extracted nnunetv2-2.9.0 sdist.
- MedNeXt2D / MedNeXt2DBaseK5 / MedNeXt3D: nnunet_mednext's MedNeXt (create_mednext_v1 sizes: S with k3 in 2D and 3D,
  B with k5 in 2D), deep supervision on. Its unused dummy_tensor parameter is not part of the network.
- UMambaBot2D / UMambaEnc2D / UMambaBot3D: the official U-Mamba networks (bowang-lab/U-Mamba umamba/nnunetv2/nets/
  UMamba{Bot,Enc}_{2d,3d}.py) with the nnU-Net plan for the patch, deep supervision on. mamba_ssm needs CUDA, so its
  2.2.2 Python sources are imported with the CUDA scan replaced by the package's own pure-PyTorch selective_scan_ref
  (the slow path mamba_ssm.Mamba takes without causal_conv1d), run in float64. Set UMAMBA_NETS to the directory with
  the four nets files and MAMBA_SSM_SRC to the extracted mamba_ssm-2.2.2 sdist.

Set up the environment and the three source directories as tools/reference-data/README.md describes (its
"Segmentation references" section), then run: python tools/reference-data/medical_unet_reference.py
"""
import json
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _fixture  # noqa: E402  (beside this script)

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(REPO, "tests", "AiDotNet.Tests", "ComputerVision", "ReferenceData", "medical_unet_reference.json")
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


def value(name, shape, gain):
    """The test's weight formula: a hash of the name and flat index, scaled by the tensor's role."""
    u = uniform(name, math.prod(shape))
    if name.endswith("norm.weight"):
        v = 1.0 + 0.2 * u
    elif name.endswith(".bias"):
        v = 0.1 * u
    else:
        fan_in = math.prod(shape[1:]) if len(shape) > 1 else 1
        v = gain * math.sqrt(3.0 / fan_in) * u
    return v.reshape(shape)


def fill(model, gain):
    # named_parameters() lists each shared tensor once, under its first name: ConvDropoutNormReLU's all_modules.* and
    # the decoder's reference to the encoder alias tensors registered earlier (conv/norm, encoder.*).
    with torch.no_grad():
        for name, tensor in list(model.named_parameters()) + list(model.named_buffers()):
            if tensor.dtype.is_floating_point:
                tensor.copy_(value(name, list(tensor.shape), gain))
    return model


def sample_input(shape):
    i = torch.arange(math.prod(shape), dtype=torch.float64)
    return (0.5 + 0.5 * torch.sin(0.1 * i + 0.3)).reshape(shape)


def nnunet(dims, side, channels, classes):
    from dynamic_network_architectures.architectures.unet import PlainConvUNet
    pools = 0
    while (side >> pools) % 2 == 0 and (side >> (pools + 1)) >= 4:
        pools += 1
    stages = pools + 1
    cap = 512 if dims == 2 else 320
    conv = torch.nn.Conv2d if dims == 2 else torch.nn.Conv3d
    norm = torch.nn.InstanceNorm2d if dims == 2 else torch.nn.InstanceNorm3d
    model = PlainConvUNet(channels, stages, [min(32 * 2 ** s, cap) for s in range(stages)], conv, 3,
                          [1] + [2] * (stages - 1), 2, classes, 2, True, norm, {"eps": 1e-5, "affine": True},
                          None, None, torch.nn.LeakyReLU, {"inplace": True}, deep_supervision=True)
    return model


def mednext(size, dims, channels, classes, kernel):
    from nnunet_mednext.network_architecture.mednextv1.create_mednext_v1 import create_mednext_v1
    model = create_mednext_v1(channels, classes, size, kernel_size=kernel, deep_supervision=True)
    if dims == 2:
        from nnunet_mednext.network_architecture.mednextv1.MedNextV1 import MedNeXt
        exp = {"S": 2, "B": [2, 3, 4, 4, 4, 4, 4, 3, 2]}[size]
        model = MedNeXt(in_channels=channels, n_channels=32, n_classes=classes, exp_r=exp, kernel_size=kernel,
                        deep_supervision=True, do_res=True, do_res_up_down=True, block_counts=[2] * 9, dim="2d")
    return model


def load_umamba(name):
    import importlib.util
    import sys
    import types
    if "mamba_ssm" not in sys.modules:
        sys.modules["selective_scan_cuda"] = types.ModuleType("selective_scan_cuda")
        package = types.ModuleType("mamba_ssm")
        package.__path__ = [os.path.join(os.environ["MAMBA_SSM_SRC"], "mamba_ssm")]
        sys.modules["mamba_ssm"] = package
        from mamba_ssm.modules import mamba_simple
        from mamba_ssm.ops.selective_scan_interface import selective_scan_ref
        mamba_simple.selective_scan_fn = selective_scan_ref
        package.Mamba = mamba_simple.Mamba
        for module in ("nnunetv2", "nnunetv2.utilities", "nnunetv2.utilities.plans_handling",
                       "nnunetv2.utilities.plans_handling.plans_handler", "nnunetv2.utilities.network_initialization"):
            sys.modules[module] = types.ModuleType(module)
        sys.modules["nnunetv2.utilities.plans_handling.plans_handler"].ConfigurationManager = object
        sys.modules["nnunetv2.utilities.plans_handling.plans_handler"].PlansManager = object
        sys.modules["nnunetv2.utilities.network_initialization"].InitWeights_He = object
    spec = importlib.util.spec_from_file_location(name, os.path.join(os.environ["UMAMBA_NETS"], name + ".py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def umamba(variant, dims, side, channels, classes):
    module = load_umamba(f"UMamba{variant}_{dims}d")
    pools = 0
    while (side >> pools) % 2 == 0 and (side >> (pools + 1)) >= 4:
        pools += 1
    stages = pools + 1
    cap = 512 if dims == 2 else 320
    conv = torch.nn.Conv2d if dims == 2 else torch.nn.Conv3d
    norm = torch.nn.InstanceNorm2d if dims == 2 else torch.nn.InstanceNorm3d
    args = [channels, stages, [min(32 * 2 ** s, cap) for s in range(stages)], conv, [[3] * dims] * stages,
            [[1] * dims] + [[2] * dims] * (stages - 1),
            [2] * stages, classes, [2] * (stages - 1), True, norm, {"eps": 1e-5, "affine": True}, None, None,
            torch.nn.LeakyReLU, {"inplace": True}, True]
    if variant == "Enc":
        return module.UMambaEnc([side] * dims, *args)
    return module.UMambaBot(*args)


MODELS = {
    "NnUNet2D": dict(build=lambda: nnunet(2, 32, 2, 3), input=[1, 2, 32, 32], gain=1.0),
    "NnUNet3D": dict(build=lambda: nnunet(3, 16, 2, 3), input=[1, 2, 16, 16, 16], gain=1.0),
    "MedNeXt2D": dict(build=lambda: mednext("S", 2, 2, 3, 3), input=[1, 2, 32, 32], gain=1.0),
    "MedNeXt2DBaseK5": dict(build=lambda: mednext("B", 2, 2, 3, 5), input=[1, 2, 32, 32], gain=1.0),
    "MedNeXt3D": dict(build=lambda: mednext("S", 3, 2, 3, 3), input=[1, 2, 16, 32, 32], gain=1.0),
    "UMambaBot2D": dict(build=lambda: umamba("Bot", 2, 32, 2, 3), input=[1, 2, 32, 32], gain=1.0),
    "UMambaEnc2D": dict(build=lambda: umamba("Enc", 2, 32, 2, 3), input=[1, 2, 32, 32], gain=1.0),
    "UMambaBot3D": dict(build=lambda: umamba("Bot", 3, 16, 2, 3), input=[1, 2, 16, 16, 16], gain=1.0),
}


def loss_samples(dims, channels, classes):
    """Batch-of-two input and class labels [2, 1, ...] for the training-loss check."""
    side = 32 if dims == 2 else 16
    shape = [2, channels] + [side] * dims
    i = torch.arange(2 * side ** dims, dtype=torch.float64)
    labels = torch.floor(i * 7 / 5) % classes
    return sample_input(shape), labels.reshape([2, 1] + [side] * dims)


def nnunet_loss(model, x, labels, classes, batch_dice):
    import sys
    sys.path.insert(0, os.environ["NNUNETV2_SRC"])
    import types
    from nnunetv2.training.loss import dice as dice_module
    from nnunetv2.training.loss.compound_losses import DC_and_CE_loss
    from nnunetv2.training.loss.deep_supervision import DeepSupervisionWrapper
    # MemoryEfficientSoftDiceLoss sums in float32; run those sums in float64 like the rest of the reference.
    proxy = types.SimpleNamespace(**{k: getattr(torch, k) for k in dir(torch) if not k.startswith("__")})
    proxy.float32 = torch.float64
    dice_module.torch = proxy
    try:
        outputs = model(x)
        weights = np.array([1 / (2 ** i) for i in range(len(outputs))])
        weights[-1] = 0
        weights = weights / weights.sum()
        loss = DeepSupervisionWrapper(DC_and_CE_loss({"batch_dice": batch_dice, "smooth": 1e-5, "do_bg": False,
                                                      "ddp": False}, {}, weight_ce=1, weight_dice=1,
                                                     ignore_label=None, dice_class=dice_module.MemoryEfficientSoftDiceLoss),
                                      weights)
        targets = []
        for o in outputs:
            ks = [labels.shape[a] // o.shape[a] for a in range(2, labels.ndim)]
            targets.append(labels[(slice(None), slice(None)) + tuple(slice(k // 2, None, k) for k in ks)].contiguous())
        return float(loss(outputs, targets)), [float(w) for w in weights]
    finally:
        dice_module.torch = torch


def record(output):
    flat = output.reshape(-1)
    return {"shape": list(output.shape), "sum": float(flat.sum()), "abs_sum": float(flat.abs().sum()),
            "samples": [float(v) for v in flat[::SAMPLE_STRIDE]]}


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
    torch.set_grad_enabled(False)
    torch.set_default_dtype(torch.float64)
    data = {"generator": "tools/reference-data/medical_unet_reference.py", "torch": torch.__version__,
            "sample_stride": SAMPLE_STRIDE, "models": {}}
    for name, spec in MODELS.items():
        model = fill(spec["build"]().double().eval(), spec["gain"])
        x = sample_input(spec["input"])
        # mamba_ssm's slow path casts to float32 with .float(); keep the whole computation in float64.
        original_float = torch.Tensor.float
        torch.Tensor.float = lambda self, *args, **kwargs: self.double()
        try:
            outputs = model(x)
        finally:
            torch.Tensor.float = original_float
        if isinstance(outputs, (list, tuple)):
            main_output, extra = outputs[0], list(outputs[1:])
        else:
            main_output, extra = outputs, []
        entry = {"input_shape": spec["input"], "gain": spec["gain"],
                 "parameter_count": sum(p.numel() for n, p in model.named_parameters() if n != "dummy_tensor"),
                 "output": record(main_output), "deep_supervision": [record(o) for o in extra]}
        if name.startswith("NnUNet"):
            dims = len(spec["input"]) - 2
            classes = main_output.shape[1]
            lx, labels = loss_samples(dims, spec["input"][1], classes)
            entry["training_loss"] = {"input_shape": list(lx.shape), "label_rule": "floor(i * 7 / 5) % classes"}
            for batch_dice in (True, False):
                value_, weights = nnunet_loss(model, lx, labels, classes, batch_dice)
                entry["training_loss"]["batch_dice" if batch_dice else "sample_dice"] = value_
                entry["training_loss"]["weights"] = weights
            print(name, "loss", entry["training_loss"])
        data["models"][name] = entry
        print(name, entry["output"]["shape"], entry["output"]["abs_sum"], entry["parameter_count"])
    finish(args, "tests/AiDotNet.Tests/ComputerVision/ReferenceData/medical_unet_reference.json", data,
           lambda: _fixture.write_json(OUT, data))


if __name__ == "__main__":
    main()
