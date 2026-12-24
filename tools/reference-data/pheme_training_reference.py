"""Pheme training-step reference: PolyAI-LDN/pheme's own datasets, collation, models and optimizers.

Three updates of each of Pheme's two networks, in float64 on the CPU with dropout 0:
- text to semantic: train_t2s.py's Hugging Face Trainer (gradient norm clipped to 1, linear warm-up and decay) on
  T2S's "test" configuration. The release leaves beta2 at the Trainer's 0.999; the paper states 0.98, which our model
  follows and this script sets;
- semantic to acoustic: the Lightning module's training_step and configure_optimizers, from the weights in
  pheme_s2a_reference.json. The level, prompt length, mask ratio and mask draws come from SCRIPT, through torch.rand and
  torch.randint, so the module's own code turns them into a mask.
The warm-up is 2 steps, so the first update has rate 0, the second half the peak and the third the peak.

start: how the two trainers build their networks (_weight_start.py); the speaker encoder and the codec are pretrained and frozen.

Stored: the text network's logits, each network's first loss and gradients, then for each update its loss and every tensor's change divided by the
peak rate (as _fixture.digest). A tensor that a step does not use has no gradient and must not move, not even by weight
decay.

T5's layer norm and softmax stay in float64 (the library computes them in float32). ChanLayerNorm keeps its float32
epsilon and the attention uses the einsum path, as in pheme_s2a_reference.py. Packages that only read audio or text files
(pyannote, phonemizer) are replaced by empty modules.

Needs torch, transformers, accelerate, pytorch_lightning, einops, librosa and soundfile. Default: verify; --write:
regenerate.
"""
import argparse
import base64
import json
import os
import re
import sys
import tempfile
from types import SimpleNamespace
from unittest import mock

import numpy as np
import torch
from safetensors.torch import load as load_safetensors
from safetensors.torch import save as save_safetensors

import _fixture
import _weight_start
import pheme_s2a_reference as base

FIXTURE = "tests/AiDotNet.Tests/TextToSpeech/ReferenceData/pheme_training_reference.json"
SYMBOLS = "src/TextToSpeech/FrontEnd/LibriTtsPhonemeTable.cs"
CODES = 16
PHONEMES = ["h", "ə", "l", "oʊ", "_", "ð", "ɛɹ"]
PEAK, WARMUP, TOTAL, UPDATES = 3e-3, 2, 10, 3
FRAMES = 8
UNIFORMS = [0.31, 0.92, 0.07, 0.55, 0.83, 0.18, 0.97, 0.42]
SCRIPT = [dict(level=1, start=2, ratio=0.4), dict(level=0, start=3, ratio=0.55), dict(level=1, start=1, ratio=0.7)]


def t5_layer_norm64(self, hidden_states):
    """T5LayerNorm takes its variance in float32; this is the same formula in the input's precision."""
    return self.weight * (hidden_states * torch.rsqrt(hidden_states.pow(2).mean(-1, keepdim=True) + self.variance_epsilon))


def symbols():
    with open(_fixture.fixture_path(SYMBOLS), encoding="utf-8") as handle:
        table = handle.read().split("Symbols =", 1)[1].split("};", 1)[0]
    return [json.loads(s) for s in re.findall(r'"(?:\\.|[^"\\])*"', table)]


def load(root):
    sys.path.insert(0, root)
    import accelerate  # noqa: F401  (both look for optional packages, so they load before the empty modules exist)
    from transformers import Trainer  # noqa: F401
    for name in ("pyannote", "pyannote.audio", "phonemizer", "phonemizer.backend", "phonemizer.backend.espeak",
                 "phonemizer.backend.espeak.language_switch", "phonemizer.backend.espeak.words_mismatch",
                 "phonemizer.punctuation", "phonemizer.separator"):
        sys.modules[name] = mock.MagicMock()
    import utils
    utils.load_checkpoint = None                               # not in the published repository
    import constants
    from data import collation, semantic_dataset, single_speaker_dataset
    from modules import conformer, s2a_model, t2s_model
    # The published constants fit 1,024 codes; the tests use fewer.
    constants.PAD, constants.SPKR_1, constants.SPKR_2 = CODES, CODES + 1, CODES + 2
    from transformers.models.t5 import modeling_t5
    modeling_t5.T5LayerNorm.forward = t5_layer_norm64
    conformer.ChanLayerNorm.forward = base._chan_layer_norm_float32_epsilon
    return SimpleNamespace(collation=collation, semantic=semantic_dataset, acoustic=single_speaker_dataset, s2a=s2a_model, t2s=t2s_model)


def codes():
    g = torch.Generator().manual_seed(19)
    speaker = torch.randn(512, generator=g, dtype=torch.float32)
    return torch.randint(0, CODES, (FRAMES, 3), generator=g).numpy(), speaker


def text_item(pheme, folder, semantic):
    dataset = pheme.semantic.ConcatenateSemanticDataset.__new__(pheme.semantic.ConcatenateSemanticDataset)
    dataset.n_samples = 0
    dataset.text_collater = pheme.collation.TextTokenCollater(symbols() + [str(c) for c in range(CODES)])
    path = os.path.join(folder, "semantic.npy")
    np.save(path, semantic)
    dataset.data = [{"phoneme": "|".join(PHONEMES), "semantic_path": path}]
    return dataset, len(dataset.text_collater.idx2token)


def acoustic_batch(pheme, folder, values, speaker):
    import soundfile
    for part in ("audios", "audios-speech-tokenizer/acoustic", "audios-speech-tokenizer/semantic"):
        os.makedirs(os.path.join(folder, part))
    soundfile.write(os.path.join(folder, "audios", "a.wav"), np.sin(np.arange(1600) / 9.0) * 0.3, 16000)
    np.save(os.path.join(folder, "audios-speech-tokenizer/acoustic", "a.npy"), values[:, 1:].T)
    np.save(os.path.join(folder, "audios-speech-tokenizer/semantic", "a.npy"), values[:, 0])
    metadata = os.path.join(folder, "meta.json")
    with open(metadata, "w", encoding="utf-8") as handle:
        json.dump({"a.wav": {"duration": 1.0}}, handle)
    hp = SimpleNamespace(n_semantic_codes=CODES, max_dataset_samples=-1, vocoder_type="SPEECHTOKENIZER", sample_rate=16000,
                         max_length=1600)
    with mock.patch.dict(os.environ, {"HUGGING_FACE_HUB_TOKEN": ""}):
        dataset = pheme.acoustic.QuantizeDataset(hp, metadata, datadir=os.path.join(folder, "audios"))
    dataset.spkr_embedding = lambda _: speaker.numpy()
    return pheme.collation.GlobalCollater(CODES, CODES).collate([dataset[0]])


def changes(before, parameters):
    return {n: _fixture.digest((p.detach() - before[n]) / PEAK) for n, p in parameters.items()}


def gradients(parameters):
    return {n: _fixture.digest(p.grad) for n, p in parameters.items() if p.grad is not None}


def text_network(pheme, vocabulary):
    config = pheme.t2s.T2S._define_model_config(SimpleNamespace(vocab_size=vocabulary), "test")
    config.dropout_rate = 0.0
    return pheme.t2s.T5ForConditionalGeneration(config), config


def train_text(pheme, folder, semantic, state):
    from transformers import Trainer, TrainerCallback, TrainingArguments
    dataset, vocabulary = text_item(pheme, folder, semantic)
    model, config = text_network(pheme, vocabulary)
    model.load_state_dict(state, strict=False)
    model = model.double().train()
    parameters = dict(model.named_parameters())
    collate = pheme.semantic.Collator().collate
    out = {"config": {k: getattr(config, k) for k in ("d_ff", "d_model", "d_kv", "num_heads", "num_layers", "num_decoder_layers")},
           "input_ids": dataset[0]["input_ids"].tolist(), "labels": dataset[0]["labels"].tolist(), "losses": [], "updates": []}
    with _fixture.float64_kept():
        start = model(**collate([dataset[0]]))
    loss, out["logits"] = start.loss, start.logits.detach().reshape(-1).tolist()
    loss.backward()
    out["start_loss"], out["gradients"] = float(loss.detach()), gradients(parameters)
    out["gradient_norm"] = float(torch.sqrt(sum((p.grad ** 2).sum() for p in parameters.values())))
    model.zero_grad(set_to_none=True)
    before = {}

    class Record(TrainerCallback):
        def on_step_begin(self, args, state, control, **kwargs):
            before.clear()
            before.update({n: p.detach().clone() for n, p in parameters.items()})

        def on_step_end(self, args, state, control, **kwargs):
            out["updates"].append(changes(before, parameters))
            control.should_training_stop = state.global_step >= UPDATES

    class Recorded(Trainer):
        def compute_loss(self, *args, **kwargs):
            loss = super().compute_loss(*args, **kwargs)
            out["losses"].append(float((loss[0] if isinstance(loss, tuple) else loss).detach()))
            return loss

    arguments = TrainingArguments(output_dir=os.path.join(folder, "out"), learning_rate=PEAK, per_device_train_batch_size=1,
                                  max_steps=TOTAL, warmup_steps=WARMUP, bf16=False, adam_beta2=0.98, report_to=[],
                                  save_strategy="no", use_cpu=True, disable_tqdm=True, logging_strategy="no")
    trainer = Recorded(model=model, args=arguments, data_collator=collate, train_dataset=dataset, callbacks=[Record()])
    with _fixture.float64_kept():
        trainer.train()
    assert len(out["updates"]) == UPDATES
    out["optimizer"] = {k: trainer.optimizer.param_groups[0][k] for k in ("betas", "eps")}
    return out


class Draws:
    """torch.randint and torch.rand answering from the script."""

    def __init__(self, step, levels, frames):
        self.answers = [("randint", (0, levels), step["level"]), ("randint", (1, frames - 1), step["start"]),
                        ("rand", None, [step["ratio"]]), ("rand", None, UNIFORMS[:frames - step["start"]])]

    def randint(self, low, high, size):
        kind, bounds, value = self.answers.pop(0)
        assert kind == "randint" and bounds == (low, high)
        return torch.tensor([value])

    def rand(self, *size, **kwargs):
        kind, _, values = self.answers.pop(0)
        size = size[0] if isinstance(size[0], tuple) else size
        assert kind == "rand" and int(np.prod(size)) == len(values)
        return torch.tensor(values, dtype=torch.float64).reshape(size)


def acoustic_network(pheme):
    hp = argparse.Namespace(**base.HP, label_smoothing=0.0, pretrained_path=None, only_inference=False, lr=PEAK, adam_beta1=0.9,
                            adam_beta2=0.98, training_step=TOTAL, warmup_step=WARMUP, optim_flat_percent=0.0, first_n_lvls=7)
    return pheme.s2a.Pheme(hp)


def starts(pheme, vocabulary):
    def build():
        return {**_weight_start.weights_of(text_network(pheme, vocabulary)[0], "t."),
                **_weight_start.weights_of(acoustic_network(pheme), "a.")}

    return {"source": "official", "code": "PolyAI-LDN/pheme 3a520340: T2S (train_t2s.py) and Pheme (train_s2a.py), built without a checkpoint",
            "weights": _weight_start.collect(build, 200)}


def train_acoustic(pheme, folder, values, speaker, state):
    batch = acoustic_batch(pheme, folder, values, speaker)
    batch["speaker"] = batch["speaker"].double()
    model = acoustic_network(pheme)
    for module in model.modules():
        if hasattr(module, "flash"):
            module.flash = False
    model.load_state_dict(state, strict=True)
    model = model.double().train()
    parameters = dict(model.named_parameters())
    frames = batch["tts_quantize_input"].shape[1]

    def step(index):
        draws = Draws(SCRIPT[index], base.HP["n_cluster_groups"], frames)
        with mock.patch.object(torch, "randint", draws.randint), mock.patch.object(torch, "rand", draws.rand):
            loss = model.training_step(batch, index)
        assert not draws.answers
        model.zero_grad(set_to_none=True)
        loss.backward()
        return float(loss.detach())

    out = {"acoustic": batch["tts_quantize_input"][0].tolist(), "semantic": batch["semantic_tokens"][0].tolist(), "losses": [], "updates": []}
    out["start_loss"], out["gradients"] = step(0), gradients(parameters)
    [optimizer], [schedule] = model.configure_optimizers()
    for index in range(UPDATES):
        before = {n: p.detach().clone() for n, p in parameters.items()}
        out["losses"].append(step(index))
        optimizer.step()
        schedule["scheduler"].step()
        out["updates"].append(changes(before, parameters))
    out["optimizer"] = {k: optimizer.param_groups[0][k] for k in ("betas", "eps", "weight_decay")}
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--pheme", required=True, help="a checkout of PolyAI-LDN/pheme")
    parser.add_argument("--write", action="store_true", help="regenerate the fixture (default: verify it)")
    args = parser.parse_args()
    pheme = load(os.path.abspath(args.pheme))
    values, speaker = codes()
    acoustic_state = {k: v.double() for k, v in load_safetensors(base64.b64decode(_fixture.load(base.FIXTURE)["safetensors_base64"])).items()}
    with tempfile.TemporaryDirectory() as folder:
        _, vocabulary = text_item(pheme, folder, values[:, 0])
        if args.write:
            torch.manual_seed(2401)
            network, _ = text_network(pheme, vocabulary)
            text_state = {n: v.float().contiguous() for n, v in _fixture.shifted(
                {n: p.detach() for n, p in network.named_parameters()}).items()}
            encoded = base64.b64encode(save_safetensors(text_state)).decode("ascii")
        else:
            encoded = _fixture.load(FIXTURE)["text_safetensors_base64"]
        text_state = load_safetensors(base64.b64decode(encoded))
        data = {"codes": values.tolist(), "phonemes": PHONEMES, "speaker": [float(v) for v in speaker], "peak": PEAK, "warmup": WARMUP,
                "total": TOTAL, "script": SCRIPT, "uniforms": UNIFORMS, "text_safetensors_base64": encoded,
                "text": train_text(pheme, folder, values[:, 0], text_state),
                "acoustic": train_acoustic(pheme, os.path.join(folder, "s2a"), values, speaker, acoustic_state),
                "start": starts(pheme, vocabulary)}
    if args.write:
        _fixture.save(FIXTURE, data, __file__)
        print("wrote " + FIXTURE)
        return
    _fixture.write_or_verify(_fixture.fixture_path(FIXTURE), json.loads(json.dumps(data)), False, 1e-8)


if __name__ == "__main__":
    main()
