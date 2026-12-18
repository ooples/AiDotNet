"""ViM-UNet reference (ViMUNetReferenceTests): torch_em's ViM-UNet, the official implementation of Archit and Pape 2024.

torch_em (constantinpape/torch-em, torch_em/model/vim.py, unetr.py and unet.py at the commit pinned below) builds
ViM-UNet as get_vimunet_model does: its ViM encoder (hustvl/Vim's VisionMamba with RMSNorm, residual in fp32, fused
add + norm, final_pool_type 'all', an absolute position embedding, bimamba v2 with divided output and a class token in
the middle of the sequence; the forward drops the sequence's first token and reshapes the rest to the patch grid) and
UNETR(resize_input=False, use_skip_connection=False, final_activation="Sigmoid") as the decoder. The Vim sources and
the replacement of their CUDA/Triton kernels by the repository's own pure-PyTorch references come from
vim_reference.py: the bidirectional mixer runs mamba_inner_ref without its output projection on the sequence and on
its reverse, which is how Vim's fast path computes the backward direction (its slow path has none).

get_vim_encoder fixes vim_t (width 192, 24 layers, 1024-pixel images); the fixture keeps every other argument and
shrinks those for the test: width 16, 2 layers, state 4, 16-pixel patches, 32- and 48-pixel images. Every state-dict
tensor (BatchNorm running statistics included) is filled from the formula below, which the C# test regenerates by
name; the model runs in float64 eval mode on fixed inputs: a batch of two 32x32 images, and a 40x44 image that the
UNETR pads to 48x48 and crops back.

Set up the environment as tools/reference-data/README.md ("Segmentation references") describes, then run:
python tools/reference-data/vimunet_reference.py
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
import vim_reference  # noqa: E402
import _fixture  # noqa: E402  (beside this script)

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(REPO, "tests", "AiDotNet.Tests", "ComputerVision", "ReferenceData", "vimunet_reference.json")
TORCH_EM_COMMIT = "8f178ebdabf10dc391979bbc45e8d1719935fc4c"
TORCH_EM = f"https://raw.githubusercontent.com/constantinpape/torch-em/{TORCH_EM_COMMIT}/torch_em/model/"
SAMPLE_STRIDE = 5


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
    """The test's formula: a hash of the name and flat index, scaled by the tensor's role."""
    u = uniform(name, math.prod(shape))
    if name.endswith("norm.weight") or name.endswith("running_var"):
        v = 1.0 + 0.2 * u
    elif name.endswith(".bias") or name.endswith("running_mean"):
        v = 0.1 * u
    else:
        fan_in = math.prod(shape[1:]) if len(shape) > 1 else 1
        v = math.sqrt(3.0 / fan_in) * u
    return v.reshape(shape)


def sample_input(shape):
    i = torch.arange(math.prod(shape), dtype=torch.float64)
    return (0.5 + 0.5 * torch.sin(0.1 * i + 0.3)).reshape(shape)


def load_torch_em():
    cache = os.path.join(tempfile.gettempdir(), "aidotnet-torch-em-" + TORCH_EM_COMMIT[:12])
    os.makedirs(cache, exist_ok=True)
    package = types.ModuleType("torch_em_model")
    package.__path__ = []
    sys.modules["torch_em_model"] = package
    # unetr.py imports these for its other encoders; ViM-UNet passes its own encoder module.
    vim_reference.module("torch_em_model.util", VIT_CONFIGS={})
    vim_reference.module("torch_em_model.vit", get_vision_transformer=None)
    modules = {}
    for name in ("unet", "unetr", "vim"):
        path = os.path.join(cache, name + ".py")
        if not os.path.exists(path):
            urllib.request.urlretrieve(TORCH_EM + name + ".py", path)
        spec = importlib.util.spec_from_file_location("torch_em_model." + name, path)
        module = importlib.util.module_from_spec(spec)
        sys.modules["torch_em_model." + name] = module
        spec.loader.exec_module(module)
        modules[name] = module
    return modules


def build(modules, img_size):
    vim = modules["vim"]
    # get_vim_encoder's arguments, with the width, depth, state and image size shrunk.
    encoder = vim.ViM(img_size=img_size, patch_size=16, embed_dim=16, depth=2, d_state=4, rms_norm=True,
                      residual_in_fp32=True, fused_add_norm=True, final_pool_type="all", if_abs_pos_embed=True,
                      if_rope=False, if_rope_residual=False, bimamba_type="v2", if_cls_token=True, if_divide_out=True,
                      use_middle_cls_token=True)
    encoder.img_size = encoder.patch_embed.img_size[0]
    # get_vimunet_model's decoder.
    return vim.UNETR(encoder=encoder, out_channels=2, resize_input=False, use_skip_connection=False,
                     final_activation="Sigmoid")


def load_dice():
    """torch_em's DiceLoss (torch_em/loss/dice.py), the loss ViM-UNet trains with."""
    path = os.path.join(tempfile.gettempdir(), "aidotnet-torch-em-" + TORCH_EM_COMMIT[:12], "dice.py")
    if not os.path.exists(path):
        urllib.request.urlretrieve(TORCH_EM.replace("/model/", "/loss/") + "dice.py", path)
    spec = importlib.util.spec_from_file_location("torch_em_dice", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def loss_cases():
    """DiceLoss on fixed probabilities and binary targets: 0.5 + 0.5 sin(0.1 i + 0.3) and cos(0.7 i) > 0."""
    dice = load_dice()
    cases = {}
    for name, shape, reduce in (("Batch2Sum", [2, 3, 4, 5], "sum"), ("Batch2Mean", [2, 3, 4, 5], "mean"),
                                ("Batch1Sum", [1, 2, 6, 7], "sum"), ("Volume", [2, 2, 3, 4, 5], "sum")):
        i = torch.arange(math.prod(shape), dtype=torch.float64)
        target = (torch.cos(0.7 * i) > 0).double().reshape(shape)
        loss = dice.DiceLoss(reduce_channel=reduce)(sample_input(shape), target)
        cases[name] = {"shape": shape, "reduce_channel": reduce, "loss": float(loss)}
        print(name, float(loss))
    return cases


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
    torch.set_default_dtype(torch.float64)
    vim_models = vim_reference.install(vim_reference.fetch())
    # torch_em's vim.py imports these from the installed Vim package.
    sys.modules["vim"] = types.ModuleType("vim")
    sys.modules["vim"].__path__ = []
    sys.modules["vim.models_mamba"] = vim_models
    modules = load_torch_em()
    # As in vim_reference.py: the official .float() casts are fp32 floors for half-precision training; keep float64.
    to_float = torch.Tensor.float
    torch.Tensor.float = lambda self, *a, **k: self if self.dtype == torch.float64 else (
        self.double() if not self.is_floating_point() else to_float(self, *a, **k))

    data = {"generator": "tools/reference-data/vimunet_reference.py", "torch_em_commit": TORCH_EM_COMMIT,
            "vim_commit": vim_reference.COMMIT, "sample_stride": SAMPLE_STRIDE, "cases": {}}
    for name, img_size, shape in (("Image32Batch2", 32, [2, 3, 32, 32]), ("Image48Padded", 48, [1, 3, 40, 44])):
        torch.manual_seed(0)
        model = build(modules, img_size).double().eval()
        with torch.no_grad():
            for key, tensor in list(model.named_parameters()) + list(model.named_buffers()):
                if tensor.dtype.is_floating_point:
                    tensor.copy_(value(key, list(tensor.shape)))
            output = model(sample_input(shape))
        head = sum(p.numel() for n, p in model.named_parameters() if n.startswith("encoder.head."))
        data["cases"][name] = {"img_size": img_size, "input_shape": shape,
                               "parameter_count": sum(p.numel() for p in model.parameters()),
                               "classifier_head_parameters": head, "output": record(output)}
        print(name, list(output.shape), float(output.abs().sum()))
    data["dice_loss"] = loss_cases()
    finish(args, "tests/AiDotNet.Tests/ComputerVision/ReferenceData/vimunet_reference.json", data,
           lambda: _fixture.write_json(OUT, data))


if __name__ == "__main__":
    main()
