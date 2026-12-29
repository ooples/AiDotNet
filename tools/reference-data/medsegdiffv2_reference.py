"""MedSegDiff-V2 reference (MedSegDiffV2ReferenceTests): KidsWithTokens/MedSegDiff, the official implementation of
Wu et al. 2024.

The script downloads guided_diffusion/{unet,nn,utils,fp16_util,losses,gaussian_diffusion,respace}.py at the commit
pinned below and builds the repository's default model (`version='new'`, `UNetModel_newpreview`): the guided-diffusion
U-Net over [image, noisy mask] with the nnU-Net-style highway (`Generic_UNet(..., anchor_out=True,
upscale_logits=True)`) whose decoder anchors are added after the first input block and whose sigmoid output is the
calibration map. The modules the computed path never calls (logger, train_util.visualize, dpm_solver,
batchgenerators) are stubbed so the files import without their training-time dependencies.

Scaled down so it runs in float64 on a CPU: model_channels 64 (the highway's base width is a quarter of it, 16, so
its anchors still sum to model_channels as the released 128 / 32 do), channel_mult (1, 2), 32x32 and 64x32 inputs.
Every state-dict tensor is filled from the formula below, which the C# test regenerates by name; the model runs in
evaluation mode (batch-norm running statistics, no dropout).

Three things are recorded:
  * the network outputs (noise and variance prediction, calibration map) for two configurations;
  * `p_mean_variance` of the 1000-step linear-schedule diffusion with learned-range variance (the README's
    `--learn_sigma True --diffusion_steps 1000 --noise_schedule linear`) at t = 640 and t = 0, with clipping;
  * `training_losses_segmentation` (noise MSE plus the variational bound) and the calibration MSE, combined as
    `train_util.py` does: `(loss * weights + loss_cal * 10).mean()` with the uniform sampler's unit weights.
The official code casts to float32 in several places (`x.type(self.dtype)`, `.float()`, the float32 frequencies of
`timestep_embedding`); the script keeps everything in float64 by setting the model's dtype, giving nn.py a float64
`float32`, and running every call with `Tensor.float` mapped to float64.

Run with torch and numpy installed (see tools/reference-data/README.md, "Segmentation references"):
python tools/reference-data/medsegdiffv2_reference.py
"""
import contextlib
import importlib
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
DOWNLOADS = tempfile.mkdtemp(prefix="aidotnet-medsegdiff-")
import _fixture  # noqa: E402  (beside this script)

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(REPO, "tests", "AiDotNet.Tests", "ComputerVision", "ReferenceData", "medsegdiffv2_reference.json")
STEP_OUT = os.path.join(os.path.dirname(OUT), "medsegdiffv2_adamw.json")
COMMIT = "28b343fddd6bb6dc1bccdaed94ca7ebefe9142f3"
BASE = f"https://raw.githubusercontent.com/KidsWithTokens/MedSegDiff/{COMMIT}/"
SAMPLE_STRIDE = 13
FILES = ("unet.py", "nn.py", "utils.py", "fp16_util.py", "losses.py", "gaussian_diffusion.py", "respace.py")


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
    """Running variances near 1, running means and biases small, norm scales near 1, the highway's (LeakyReLU)
    kernels uniform with variance 2 / fan_in and every other kernel with variance 1 / fan_in."""
    u = uniform(name, math.prod(shape))
    if name.endswith("running_var"):
        v = 1.0 + 0.25 * u
    elif name.endswith("running_mean") or name.endswith(".bias"):
        v = 0.1 * u
    elif len(shape) == 1:
        v = 1.0 + 0.1 * u
    else:
        v = math.sqrt((6.0 if name.startswith("hwm.") else 3.0) / math.prod(shape[1:])) * u
    return v.reshape(shape)


def pattern(shape, a, b, scale=0.5, offset=0.5):
    i = torch.arange(math.prod(shape), dtype=torch.float64)
    return (offset + scale * torch.sin(a * i + b)).reshape(shape)


def load_guided_diffusion():
    cache = os.path.join(DOWNLOADS, "guided_diffusion")
    os.makedirs(cache, exist_ok=True)
    for f in FILES:
        local = os.path.join(cache, f)
        if not os.path.exists(local):
            urllib.request.urlretrieve(BASE + "guided_diffusion/" + f, local)

    def stub(name, **members):
        module = types.ModuleType(name)
        module.__dict__.update(members)
        sys.modules[name] = module
        return module

    package = stub("guided_diffusion")
    package.__path__ = [cache]
    stub("guided_diffusion.logger")
    stub("guided_diffusion.train_util", visualize=lambda x: x)
    stub("guided_diffusion.dpm_solver", NoiseScheduleVP=None, model_wrapper=None, DPM_Solver=None)
    stub("batchgenerators")
    stub("batchgenerators.augmentations")
    stub("batchgenerators.augmentations.utils", pad_nd_image=None)
    nn_module = importlib.import_module("guided_diffusion.nn")
    # timestep_embedding builds its frequencies with dtype=th.float32; this run is float64 throughout.
    nn_module.th = types.SimpleNamespace(**{k: getattr(torch, k) for k in dir(torch) if not k.startswith("__")})
    nn_module.th.float32 = torch.float64
    unet = importlib.import_module("guided_diffusion.unet")
    gd = importlib.import_module("guided_diffusion.gaussian_diffusion")
    respace = importlib.import_module("guided_diffusion.respace")
    return unet, gd, respace


@contextlib.contextmanager
def float64_casts():
    original = torch.Tensor.float
    torch.Tensor.float = lambda self, *args, **kwargs: self.to(torch.float64)
    try:
        yield
    finally:
        torch.Tensor.float = original


def record(output):
    flat = output.reshape(-1)
    return {"shape": list(output.shape), "sum": float(flat.sum()), "abs_sum": float(flat.abs().sum()),
            "samples": [float(v) for v in flat[::SAMPLE_STRIDE]]}


CONFIGS = {
    # batch, image channels, height, width, num_res_blocks, attention ds, heads, use_scale_shift_norm, timesteps
    "Heads1Plain": dict(batch=2, image_channels=3, height=32, width=32, res_blocks=1, attention=[2], heads=1,
                        scale_shift=False, timesteps=[3, 721]),
    "Heads2ScaleShift": dict(batch=1, image_channels=1, height=64, width=32, res_blocks=2, attention=[2], heads=2,
                             scale_shift=True, timesteps=[250]),
}


def build(unet, cfg):
    model = unet.UNetModel_newpreview(
        image_size=cfg["height"], in_channels=cfg["image_channels"] + 1, model_channels=64, out_channels=2,
        num_res_blocks=cfg["res_blocks"], attention_resolutions=tuple(cfg["attention"]), dropout=0,
        channel_mult=(1, 2), num_heads=cfg["heads"], use_scale_shift_norm=cfg["scale_shift"])
    # The released highway is Generic_UNet(in - 1, 32, 1, 5, ...) under model_channels 128: its anchors (32 + 32 + 64
    # channels) are added to the 128-channel first block. A quarter of model_channels keeps that sum here.
    model.hwm = unet.Generic_UNet(cfg["image_channels"], 16, 1, 5, anchor_out=True, upscale_logits=True)
    model = model.double().eval()
    model.dtype = torch.float64
    with torch.no_grad():
        for key, tensor in model.state_dict().items():
            if tensor.is_floating_point():
                tensor.copy_(value(key, list(tensor.shape)))
    return model


def inputs(cfg):
    b, c, h, w = cfg["batch"], cfg["image_channels"], cfg["height"], cfg["width"]
    image = pattern([b, c, h, w], 0.1, 0.3)
    noisy = pattern([b, 1, h, w], 0.21, 0.4, scale=1.3, offset=0.0)
    return image, noisy


def main():
    torch.set_default_dtype(torch.float64)
    unet, gd, respace = load_guided_diffusion()
    data = {"generator": "tools/reference-data/medsegdiffv2_reference.py", "commit": COMMIT,
            "sample_stride": SAMPLE_STRIDE, "cases": {}}
    for name, cfg in CONFIGS.items():
        torch.manual_seed(0)
        model = build(unet, cfg)
        image, noisy = inputs(cfg)
        with torch.no_grad(), float64_casts():
            out, cal = model(torch.cat([image, noisy], 1), torch.tensor(cfg["timesteps"]))
        data["cases"][name] = dict(cfg, parameter_count=sum(p.numel() for p in model.parameters()),
                                   output=record(out), calibration=record(cal))
        print(name, list(out.shape), float(out.abs().sum()), float(cal.abs().sum()))

    # script_util.create_gaussian_diffusion uses START_X for --predict_xstart True and EPSILON by default.
    predict_xstart = "--predict-xstart" in sys.argv
    diffusion = respace.SpacedDiffusion(
        use_timesteps=respace.space_timesteps(1000, [1000]), betas=gd.get_named_beta_schedule("linear", 1000),
        model_mean_type=gd.ModelMeanType.START_X if predict_xstart else gd.ModelMeanType.EPSILON,
        model_var_type=gd.ModelVarType.LEARNED_RANGE,
        loss_type=gd.LossType.MSE, dpm_solver=False, rescale_timesteps=False)
    cfg = CONFIGS["Heads1Plain"]
    torch.manual_seed(0)
    model = build(unet, cfg)
    image, noisy = inputs(cfg)
    steps = {}
    with torch.no_grad(), float64_casts():
        for t in (640, 0):
            out = diffusion.p_mean_variance(model, torch.cat([image, noisy], 1), torch.tensor([t] * cfg["batch"]),
                                            clip_denoised=True)
            steps[str(t)] = {"mean": record(out["mean"]), "log_variance": record(out["log_variance"])}
            print("step", t, float(out["mean"].abs().sum()))
    data["posterior_steps"] = steps

    mask = (pattern([cfg["batch"], 1, cfg["height"], cfg["width"]], 0.013, 0.5) > 0.6).double()
    noise = pattern([cfg["batch"], 1, cfg["height"], cfg["width"]], 0.17, 0.9, scale=1.3, offset=0.0)
    t = torch.tensor([0, 537])
    # Hold BatchNorm and dropout in evaluation mode as for the forward fixture, but differentiate the
    # actual training objective, including the detached mean in the variational term and the highway loss.
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-4, weight_decay=0.0)
    with float64_casts():
        terms, _ = diffusion.training_losses_segmentation(model, None, torch.cat([image, mask], 1), t, noise=noise)
        total = (terms["loss"] * 1.0 + terms["loss_cal"] * 10).mean()
        total.backward()
    data["training_loss"] = {"timesteps": t.tolist(), "loss_diff": terms["loss_diff"].tolist(), "vb": terms["vb"].tolist(),
                             "loss_cal": terms["loss_cal"].tolist(), "total": float(total.detach())}
    print("loss", data["training_loss"])
    optimizer.step()
    step = {
        name: {"gradient": record(param.grad), "weight": record(param.detach())}
        for name, param in model.named_parameters()
        if name in ("input_blocks.0.0.weight", "out.2.weight", "hwm.seg_outputs.0.weight")
    }
    if predict_xstart:
        _fixture.write_json(os.path.join(os.path.dirname(OUT), "medsegdiffv2_xstart.json"),
                            {"generator": data["generator"] + " --predict-xstart", "commit": COMMIT,
                             "posterior_steps": steps, "training_loss": data["training_loss"], "adamw_step": step})
        return
    _fixture.write_json(STEP_OUT, {"generator": data["generator"], "commit": COMMIT, "adamw_step": step})
    if "--step-only" not in sys.argv:
        _fixture.write_json(OUT, data)


if __name__ == "__main__":
    main()
