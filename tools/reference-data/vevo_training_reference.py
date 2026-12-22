"""Vevo training-step reference: the release's own trainers (Amphion models/vc at 26f6883), small, in float64 on the CPU.

Each network is trained by its trainer's unchanged _train_step (losses, gradient clipping, optimizer and scheduler calls)
with BaseTrainer's _build_optimizer and _build_scheduler and VCCollator's batch:
- ar_tts: egs/vc/AutoregressiveTransformer/ar_synthesis.json (phones to content-style tokens);
- ar_vc: the same trainer with train_both_vc_and_tts, whose random.random() here picks TTS and VC in turn;
- fmt: egs/vc/FlowMatchingTransformer/fm_contentstyle.json.
The warm-up is 2 steps, so the four updates have the rates 0, 1/2, 1 and sqrt(2/3) of the peak.

The networks and the recording are vevo_reference.py's, each trained tensor shifted by its own sine (_fixture.shifted)
so that no two are equal. Draws come from UNIFORMS: t, the prompt's drop and its length, and each noise value as
sqrt(-2 ln(1 - u1)) cos(2 pi u2). The flow trainer squeezes the batch away when it holds one recording, so its batch
holds the recording twice, with the same draws.

Differences from the released code: .float() keeps float64 values in float64 (the losses are computed in float32
otherwise). Not covered: VCEmiliaDataset's reading, padding and resampling of audio files.

Stored per network: the first step's gradients before clipping, their norm, each update's loss and every tensor's change
divided by the peak rate (as _fixture.digest). start: how the three networks start (_weight_start.py).

Usage: AMPHION=<checkout> python vevo_training_reference.py [--write]; needs vevo_reference.py's packages and accelerate.
"""
import argparse
import json
import os
import random
import sys
import types
from unittest import mock

import numpy as np
import torch
import torchaudio

import _fixture
import _weight_start
import vevo_reference as base

FIXTURE = "tests/AiDotNet.Tests/TextToSpeech/ReferenceData/vevo_training_reference.json"
WARMUP, UPDATES = 2, 4
RATES = {"ar_tts": 2e-4, "ar_vc": 2e-4, "fmt": 7.5e-5}         # egs/vc
TASKS = [0.7, 0.2, 0.9, 0.4]                                   # below 0.5 trains TTS
STEPS = [dict(t=0.3, drop=0.9, prompt=7), dict(t=0.65, drop=0.1, prompt=0), dict(t=0.05, drop=0.5, prompt=5), dict(t=0.99, drop=0.3, prompt=11)]


def load_trainers():
    # Logging, audio-file and phone tools the training step never calls.
    for name in ("utils.util", "models.base.base_sampler", "models.base.emilia_dataset"):
        module = types.ModuleType(name)
        for attribute in ("Logger", "ValueWindow", "VariableSampler", "WarningFilter", "EmiliaDataset"):
            setattr(module, attribute, type(attribute, (), {"filter": lambda self, record: True}))
        sys.modules[name] = module
    # Not models/base/__init__.py, which imports every other trainer.
    package = types.ModuleType("models.base")
    package.__path__ = [os.path.join(path, "models", "base") for path in sys.path if os.path.isdir(os.path.join(path, "models", "base"))]
    sys.modules["models.base"] = package
    from models.base.base_trainer import BaseTrainer
    from models.vc.autoregressive_transformer.ar_trainer import AutoregressiveTransformerTrainer
    from models.vc.base.vc_emilia_dataset import VCCollator
    from models.vc.flow_matching_transformer.fmt_trainer import FlowMatchingTransformerTrainer
    return BaseTrainer, AutoregressiveTransformerTrainer, FlowMatchingTransformerTrainer, VCCollator


def uniform(index):
    return (0.5 + (index + 1) * 0.6180339887498949) % 1.0


def noise(count, step):
    u = np.array([uniform(2 * count * step + i) for i in range(2 * count)]).reshape(count, 2)
    return torch.tensor(np.sqrt(-2 * np.log(1 - u[:, 0])) * np.cos(2 * np.pi * u[:, 1]))


class Hubert:
    """The small HuBERT read at its own layer whatever layer the trainer names (18, of HuBERT-Large)."""

    def __init__(self, model):
        self.model = model

    def extract_features(self, wavs, lengths=None, num_layers=None):
        return self.model.extract_features(wavs, lengths=lengths, num_layers=base.HUBERT["read_layer"])


def namespace(**values):
    return types.SimpleNamespace(**values)


def config(network, preprocess):
    train = namespace(adam={"lr": RATES[network]}, lr_warmup_steps=WARMUP)
    if network == "fmt":
        model = namespace(cond_type="hubert_codec", cond_sample_rate=16000, flow_matching_transformer=namespace(sigma=1e-5))
    else:
        both = network == "ar_vc"
        model = namespace(autoregressive_transformer=namespace(use_global_style_encoder=False), train_both_vc_and_tts=both, train_vc=False,
                          train_tts=not both, vc_input_token_type="hubert_vevo_codec", output_token_type="hubert_codec",
                          vc_random_mask_input_prob=-1, vc_input_vocab_size=base.CONTENT_CODES, tts_input_vocab_size=base.TTS_VOCAB)
    return namespace(train=train, model=model, preprocess=preprocess)


def train(network, model, networks, mel_model, batch, trainers, statistics):
    import accelerate
    base_trainer, ar, flow, _ = trainers
    trainer = (flow if network == "fmt" else ar).__new__(flow if network == "fmt" else ar)
    trainer.cfg = config(network, namespace(mel_mean=base.MEL_MEAN, mel_var=base.MEL_VAR))
    trainer.accelerator = accelerate.Accelerator(cpu=True)
    trainer.model = model.train()
    trainer.hubert = Hubert(networks.hubert)
    trainer.feat_norm_mean, trainer.feat_norm_std = statistics
    trainer.vqvae = trainer.vqvae_output = networks.content_style
    trainer.vqvae_input = networks.content
    trainer.mel_model = mel_model
    trainer.optimizer = base_trainer._build_optimizer(trainer)
    trainer.scheduler = base_trainer._build_scheduler(trainer)
    parameters = {name: p for name, p in model.named_parameters() if p.numel()}
    out = {"losses": [], "updates": [], "optimizer": {k: trainer.optimizer.param_groups[0][k] for k in ("betas", "eps", "weight_decay")}}
    clip = trainer.accelerator.clip_grad_norm_

    def recorded(tensors, limit):
        if "gradients" not in out:
            out["gradients"] = {n: _fixture.digest(p.grad) for n, p in parameters.items() if p.grad is not None}
            out["gradient_norm"] = float(torch.sqrt(sum((p.grad ** 2).sum() for p in parameters.values() if p.grad is not None)))
        return clip(tensors, limit)

    trainer.accelerator.clip_grad_norm_ = recorded
    for index in range(UPDATES):
        step = STEPS[index]
        copies = batch["wav"].shape[0]
        fixed = {}
        if network == "fmt":
            shape = (min(batch["mask"].shape[1], CODE_FRAMES[0]), base.MEL["num_mels"])
            values = noise(shape[0] * shape[1], index).reshape(1, *shape).repeat(copies, 1, 1)
            fixed = dict(randn=[values], rand=[torch.full((copies,), step["t"]), torch.tensor([step["drop"]])],
                         randint=[torch.full((copies,), step["prompt"])])
        before = {n: p.detach().clone() for n, p in parameters.items()}
        with base.Fixed(**fixed), mock.patch.object(random, "random", lambda: TASKS[index]), _fixture.float64_kept():
            loss, _, _ = trainer._train_step(batch)
        out["losses"].append(loss)
        out["updates"].append({n: _fixture.digest((p.detach() - before[n]) / RATES[network]) for n, p in parameters.items()})
    return out


CODE_FRAMES = [0]


def starts(shapes):
    """How the three networks start: the trainers build them (_build_model) and load nothing."""
    def build():
        out = {}
        for name, network in zip(RATES, base.trained_networks()):
            out.update(_weight_start.weights_of(network, name + "."))
        return out

    return {"source": "official", "code": "open-mmlab/Amphion 26f6883 models/vc: AutoregressiveTransformer and FlowMatchingTransformer, built by their trainers",
            "weights": _weight_start.collect(build, 200),
            "pretrained": {name: shape for name, shape in shapes.items() if name.split(".")[0] not in RATES}}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="regenerate the fixture (default: verify it)")
    args = parser.parse_args()
    trainers = load_trainers()
    released = _fixture.load(base.FIXTURE)
    networks = base.networks()
    for index, network in enumerate(RATES):
        model = getattr(networks, network)
        state = {n: p.detach() for n, p in model.named_parameters() if p.numel()}
        model.load_state_dict(_fixture.shifted(state, 100 * index), strict=False)
    wave = torch.tensor(released["wave24k"])
    wave16 = torchaudio.functional.resample(wave.unsqueeze(0), 24000, 16000)[0]
    statistics = torch.tensor(released["hubert_mean"]), torch.tensor(released["hubert_std"])
    CODE_FRAMES[0] = len(released["content_style_codes"])
    hop = base.MEL["hop_size"]
    item = {"wav_24000": wave, "wav_24000_len": len(wave), "wav_16000": wave16, "wav_16000_len": len(wave16), "wav": wave, "wav_len": len(wave),
            "mask": np.ones(len(wave) // hop), "phone_id": torch.tensor(base.PHONES), "phone_mask": np.ones(len(base.PHONES))}
    collate = trainers[3](None)
    mel_model = base.MelSpectrogram(**base.MEL).double()
    data = {"warmup": WARMUP, "rates": RATES, "tasks": TASKS, "steps": STEPS, "phones": base.PHONES}
    for network in RATES:
        data[network] = train(network, getattr(networks, network), networks, mel_model, collate([item] * (2 if network == "fmt" else 1)),
                              trainers, statistics)
        print(network, data[network]["losses"], data[network]["gradient_norm"], len(data[network]["gradients"]), len(data[network]["updates"][0]))
    data["start"] = starts(released["shapes"])
    if args.write:
        _fixture.save(FIXTURE, data, __file__)
        print("wrote " + FIXTURE)
        return
    _fixture.write_or_verify(_fixture.fixture_path(FIXTURE), json.loads(json.dumps(data)), False, 1e-8)


if __name__ == "__main__":
    main()
