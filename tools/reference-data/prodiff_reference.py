"""ProDiff's released code (Rongjiehuang/ProDiff) at a small size, in float64 on the CPU: the noise schedules, the denoiser,
the teacher's loss, the student's distillation loss, and sampling by both.

FastSpeech 2 is replaced by a fixed condition; the denoisers (usr/diff/net.py), the two GaussianDiffusion classes and the mel
losses are the official ones, unchanged. The noise comes from stored uniform numbers (Box-Muller), so other code can repeat it.

--official names a checkout. Needs torch, numpy, einops and tqdm. Default: verify against the committed fixture; --write:
regenerate.
"""
import argparse
import ast
import json
import os
import sys
import types

import numpy as np
import torch
import torch.nn.functional as F

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FIXTURE = os.path.join(ROOT, "tests", "AiDotNet.Tests", "TextToSpeech", "ReferenceData", "prodiff_reference.json")
FRAMES, BINS, HIDDEN = 7, 8, 6
HPARAMS = {"schedule_type": "vpsde", "keep_bins": BINS, "hidden_size": HIDDEN, "residual_layers": 2, "residual_channels": 8,
           "dilation_cycle_length": 1}


class FixedCondition(torch.nn.Module):
    """Stands in for FastSpeech2: the variance adaptor's output is given."""

    def __init__(self, *_):
        super().__init__()

    def forward(self, tokens, mel2ph, *_, **__):
        return {"decoder_inp": self.condition[None], "mel2ph": torch.ones(1, FRAMES, dtype=torch.long)}


def module(name, **members):
    made = types.ModuleType(name)
    made.__dict__.update(members)
    sys.modules[name] = made


def losses(official):
    """The mel losses of the training task, as methods of a bare object."""
    from modules.commons.ssim import ssim
    space = {"torch": torch, "F": F, "ssim": ssim}
    wanted = {("tasks/tts/fs2.py", "l1_loss"), ("tasks/tts/fs2.py", "ssim_loss"), ("tasks/tts/tts_base.py", "weights_nonzero_speech")}
    for file, name in wanted:
        with open(os.path.join(official, file), encoding="utf-8") as f:
            tree = ast.parse(f.read())
        node = next(n for n in ast.walk(tree) if isinstance(n, ast.FunctionDef) and n.name == name)
        exec(compile(ast.Module([node], []), file, "exec"), space)
    task = types.SimpleNamespace()
    for _, name in wanted:
        setattr(task, name, types.MethodType(space[name], task))
    return task


class Noise:
    """Standard normal draws in [frames, bins] order from uniform pairs; torch.randn asks for [1, 1, bins, frames]."""

    def __init__(self, uniforms):
        self.uniforms, self.position = uniforms, 0

    def __call__(self, *_, **__):
        pairs = self.uniforms[self.position:self.position + 2 * FRAMES * BINS].reshape(-1, 2)
        self.position += pairs.size
        draws = np.sqrt(-2 * np.log(1 - pairs[:, 0])) * np.cos(2 * np.pi * pairs[:, 1])
        return torch.from_numpy(draws.reshape(FRAMES, BINS).T.copy())[None, None]


def build(official):
    sys.path.insert(0, official)
    module("utils.hparams", hparams=HPARAMS)
    module("modules.fastspeech.fs2", FastSpeech2=FixedCondition)
    from modules.ProDiff.model.ProDiff import GaussianDiffusion as Student
    from modules.ProDiff.model.ProDiff_teacher import GaussianDiffusion as Teacher
    from usr.diff.net import DiffNet
    from usr.diff.shallow_diffusion_tts import get_noise_schedule_list

    rng = np.random.default_rng(3)
    condition = np.round(rng.normal(size=(FRAMES, HIDDEN)), 5)
    mel = np.round(rng.normal(size=(FRAMES, BINS)) - 3, 5)
    uniforms = np.round(rng.uniform(size=12 * FRAMES * BINS), 6)

    def denoiser(seed):
        torch.manual_seed(seed)
        net = DiffNet(BINS)
        torch.nn.init.normal_(net.output_projection.weight, std=0.3)
        with torch.no_grad():
            for p in net.parameters():
                p.copy_(torch.round(p, decimals=5))
        return net

    def weights(net):
        return {k: v.flatten().tolist() for k, v in net.state_dict().items()}

    teacher_net, student_net = denoiser(1), denoiser(2)
    teacher = Teacher(None, BINS, teacher_net, timesteps=4, time_scale=1, spec_min=[0.0] * BINS, spec_max=[0.0] * BINS)
    student = Student(None, BINS, student_net, teacher_steps=4, timesteps=2, time_scale=2, spec_min=[0.0] * BINS, spec_max=[0.0] * BINS)
    teacher.fs2.condition = student.fs2.condition = torch.from_numpy(condition)
    target = torch.from_numpy(mel)[None]
    task = losses(official)
    kept = torch.randn, torch.randn_like, torch.randint
    out = {"condition": condition.tolist(), "mel": mel.tolist(), "uniforms": uniforms.tolist(),
           "teacher_weights": weights(teacher_net), "student_weights": weights(student_net)}
    for name in ("vpsde", "cosine"):
        betas = get_noise_schedule_list(name, timesteps=5, min_beta=0.1, max_beta=40, s=0.008)
        out[name] = np.cumprod(1 - betas).tolist()
    # float32 buffers of the official classes, in float64, so the comparison is not limited by their rounding.
    betas = get_noise_schedule_list("vpsde", timesteps=5, min_beta=0.1, max_beta=40, s=0.008)
    bar = np.cumprod(1 - betas)
    previous = np.append(1.0, bar[:-1])
    variance = betas * (1 - previous) / (1 - bar)
    exact = {"sqrt_alphas_cumprod": np.sqrt(bar), "sqrt_one_minus_alphas_cumprod": np.sqrt(1 - bar),
             "posterior_variance": variance, "posterior_log_variance_clipped": np.log(np.maximum(variance, 1e-20)),
             "posterior_mean_coef1": betas * np.sqrt(previous) / (1 - bar),
             "posterior_mean_coef2": (1 - previous) * np.sqrt(1 - betas) / (1 - bar)}
    for diffusion in (teacher, student):
        for name, values in exact.items():
            old = getattr(diffusion, name)
            np.testing.assert_allclose(old.numpy(), values, rtol=1e-6)
            setattr(diffusion, name, torch.from_numpy(values))

    def run(diffusion, step=None, **arguments):
        noise = Noise(uniforms)
        torch.randn = torch.randn_like = noise
        if step is not None:
            torch.randint = lambda *_, **__: torch.tensor([step])
        try:
            return diffusion(torch.zeros(1, 3), mel2ph=torch.ones(1, FRAMES, dtype=torch.long), **arguments)["mel_out"]
        finally:
            torch.randn, torch.randn_like, torch.randint = kept

    with torch.no_grad():
        out["teacher_losses"] = []
        for step in range(5):
            predicted = run(teacher, step, ref_mels=target)
            out["teacher_losses"].append(float(0.5 * task.ssim_loss(predicted, target) + 0.5 * task.l1_loss(predicted, target)))
        out["student_losses"] = [float(run(student, k, teacher_fn=teacher, ref_mels=target)) for k in (1, 2)]
        out["teacher_sample"] = run(teacher, infer=True)[0].tolist()
        out["student_sample"] = run(student, infer=True)[0].tolist()
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--official", required=True)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    torch.set_default_dtype(torch.float64)
    torch.Tensor.float = torch.Tensor.double
    made = build(os.path.abspath(args.official))
    if args.write:
        with open(FIXTURE, "w", encoding="utf-8", newline="\n") as f:
            json.dump(made, f, separators=(",", ":"))
            f.write("\n")
        print("wrote", FIXTURE)
        return
    with open(FIXTURE, encoding="utf-8") as f:
        kept = json.load(f)
    for name in ("vpsde", "cosine", "teacher_losses", "student_losses", "teacher_sample", "student_sample"):
        np.testing.assert_allclose(made[name], kept[name], rtol=0, atol=1e-10, err_msg=name)
    print("the fixture matches")


if __name__ == "__main__":
    main()
