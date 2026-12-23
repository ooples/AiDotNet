"""Vocoder reference: modules of three official repositories, run in float64 on the CPU.

- descriptinc/melgan-neurips 6488045: the generator with one residual block per stage (ngf 1, 2 mel bands);
- gemelo-ai/vocos eb39abf: DiscriminatorR (FFT 32, 2 channels) and FeatureMatchingLoss;
- kaistmm/fregrad 29889cb: remove_cutoff_frequency (the priors), remove_cutoff_alias (the generated sub-bands) and
  NumpyDataset.__getitem__ (a mel spectrogram to the two priors, with file reading and the mel transform replaced).

Only the classes and functions named above are executed, unchanged, from the pinned files. Each weight-normalized
convolution is stored as v, g and bias, one after the other. The weights are drawn here and rounded, so a few digits
state them exactly.

Needs torch, torchaudio, einops and numpy. Default: verify against the committed fixture; --write: regenerate.
"""
import ast
import hashlib
import types
import urllib.request

import numpy as np
import torch
import torchaudio
from einops import rearrange
from torch import nn
from torch.nn.utils import weight_norm
from typing import List, Optional, Tuple

import _fixture

FIXTURE = "tests/AiDotNet.Tests/TextToSpeech/ReferenceData/gan_vocoder_modules_reference.json"
SOURCES = {
    "descriptinc/melgan-neurips/6488045bfba1975602288de07a58570c7b4d66ea/mel2wav/modules.py": "da39c5d61efcc5593413a3650edc5a57e2dd0319",
    "gemelo-ai/vocos/eb39abfc42c1dee4854d9b10d44dd7d4fd3b0e53/vocos/discriminators.py": "2c62574a78bc963eb35dedffd6ef13a96f4e4193",
    "gemelo-ai/vocos/eb39abfc42c1dee4854d9b10d44dd7d4fd3b0e53/vocos/loss.py": "029f6ac0407d767b94abafa6fdf013755daabf44",
    "kaistmm/fregrad/29889cb7c634c5cacf9a8013eb8793490c4a6225/dataset.py": "67e4d96a46467e473daed4c372857fcfa1baf42a",
    "kaistmm/fregrad/29889cb7c634c5cacf9a8013eb8793490c4a6225/inference.py": "da5391ece193ad552b246b79324f6c68974fe084",
}


def official(end, names, namespace):
    path = next(p for p in SOURCES if p.endswith(end))
    data = urllib.request.urlopen("https://raw.githubusercontent.com/" + path).read()
    blob = hashlib.sha1(b"blob " + str(len(data)).encode() + b"\0" + data).hexdigest()
    assert blob == SOURCES[path], f"{path} is {blob}"
    nodes = [n for n in ast.parse(data).body if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in names]
    assert len(nodes) == len(names)
    exec(compile(ast.Module(body=nodes, type_ignores=[]), path, "exec"), namespace)
    return [namespace[n] for n in names]


def fill(module, seed):
    """Draws v, g and bias of every convolution, in registration order, and returns them as one list per convolution."""
    generator = torch.Generator().manual_seed(seed)
    stored = []
    for layer in module.modules():
        if not hasattr(layer, "weight_v"):
            continue
        values = []
        for tensor, scale in ((layer.weight_v, 0.5), (layer.weight_g, 0.5), (layer.bias, 0.1)):
            draw = torch.randn(tensor.shape, generator=generator, dtype=torch.float64) * scale
            if tensor is layer.weight_g:
                draw = draw.abs() + 0.5
            draw = (draw * 1000).round() / 1000
            with torch.no_grad():
                tensor.copy_(draw)
            values += draw.reshape(-1).tolist()
        stored.append(values)
    return stored


def values(tensor):
    return [float(v) for v in tensor.detach().reshape(-1)]


def melgan():
    space = dict(nn=nn, np=np, weight_norm=weight_norm)
    generator = official("mel2wav/modules.py", ["weights_init", "WNConv1d", "WNConvTranspose1d", "ResnetBlock", "Generator"], space)[-1]
    model = generator(2, 1, 1).double()
    weights = fill(model, 5)
    mel = torch.sin(torch.arange(10, dtype=torch.float64) * 0.7).reshape(1, 2, 5)
    return dict(mel=values(mel), weights=weights, wave=values(model(mel)))


def vocos():
    space = dict(nn=nn, torch=torch, weight_norm=weight_norm, rearrange=rearrange, Spectrogram=torchaudio.transforms.Spectrogram,
                 List=List, Optional=Optional, Tuple=Tuple)
    discriminator = official("vocos/discriminators.py", ["DiscriminatorR"], space)[0]
    matching = official("vocos/loss.py", ["FeatureMatchingLoss"], space)[0]()
    # Spectrogram constructs the Hann window eagerly. Casting the resulting float32
    # window to double leaves rounded coefficients in an otherwise float64 reference.
    previous = torch.get_default_dtype()
    try:
        torch.set_default_dtype(torch.float64)
        model = discriminator(window_length=32, channels=2)
    finally:
        torch.set_default_dtype(previous)
    weights = fill(model, 7)
    time = torch.arange(96, dtype=torch.float64)
    real, fake = 0.3 + 0.4 * torch.sin(time * 0.37), 0.2 * torch.cos(time * 0.9) - 0.1
    fake.requires_grad_(True)
    _, real_maps = model(real[None])
    score, fake_maps = model(fake[None])
    loss = matching([real_maps], [fake_maps]) + score.mean()
    loss.backward()
    return dict(real=values(real), fake=values(fake), weights=weights, score=values(score),
                features=[values(f) for f in fake_maps], loss=float(loss.detach()), gradient=values(fake.grad))


def fregrad():
    space = dict(torchaudio=torchaudio, torch=torch)
    prior = official("fregrad/29889cb7c634c5cacf9a8013eb8793490c4a6225/dataset.py", ["remove_cutoff_frequency"], space)[0]
    alias = official("inference.py", ["remove_cutoff_alias"], space)[0]
    # The whole path from a mel spectrogram to the priors, as the official data set runs it.
    frames = torch.arange(12, dtype=torch.float64)
    mel = torch.stack([-4 + 0.02 * band + 1.5 * torch.sin(0.7 * frames + 0.1 * band) for band in range(80)])[None]
    silence = np.zeros(12 * 256)
    data_space = dict(torch=torch, torchaudio=torchaudio, np=np, random=None, MAX_WAV_VALUE=32768.0, normalize=lambda a: a,
                      read=lambda name: (22050, silence), get_mel=lambda audio, params: mel, remove_cutoff_frequency=prior)
    dataset_class = official("dataset.py", ["NumpyDataset"], data_space)[0]
    dataset = object.__new__(dataset_class)
    dataset.__dict__.update(filenames=["recording"], params=types.SimpleNamespace(sample_rate=22050, hop_samples=256),
                            is_training=False, use_prior=True, max_energy_override=4.0, energy_max=4.0, energy_min=0.0241, std_min=0.1)
    item = dataset[0]
    time = torch.arange(40, dtype=torch.float64)
    levels = 0.1 + 0.8 * torch.sin(time * 0.3).abs()
    low, high = 0.9 * torch.sin(time * 0.2) + 0.4, 1.2 * torch.cos(time * 2.9)
    low_out, high_out = alias(low[None], high[None])
    return dict(levels=values(levels), filtered_levels=values(prior(levels[None])), low=values(low), high=values(high),
                filtered_low=values(low_out), filtered_high=values(high_out),
                mel=values(mel), prior_low=values(item["target_std"]), prior_high=values(item["target_std_hb"]))


def main():
    args = _fixture.parse_args(__doc__)
    torch.set_num_threads(1)
    data = dict(melgan=melgan(), vocos=vocos(), fregrad=fregrad())
    if args.write:
        _fixture.save(FIXTURE, data, __file__)
        return
    committed = _fixture.load(FIXTURE)
    comparison = _fixture.Comparison("gan_vocoder_modules")
    for part in data:
        _fixture._compare_tree(comparison, part, committed[part], data[part], 1e-12)
    comparison.report(exact=False)


if __name__ == "__main__":
    main()
