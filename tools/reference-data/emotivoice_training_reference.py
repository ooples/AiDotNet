"""EmotiVoice training-step reference: two updates of netease-youdao/EmotiVoice's released joint training
(train_am_vocoder_joint.py), run from that file's own statements.

The recording and weights come from emotivoice_reference.json. Every generator tensor is shifted by a fixed small sine so
that no two tensors are equal (the release starts all biases at zero). The discriminators are the release's own, with
every width divided by DIVISOR; their weights and power-iteration vectors are stored here in float32. The optimizers, the
discriminator's update and the generator's update are the statements of train(), taken from the file by their position in
its syntax tree and executed on the CPU in float64. Dropout is 0, because two libraries cannot draw the same masks, and
the two random segments are fixed.

Stored: both objectives' gradients at the start (discriminators in evaluation mode), and for each of the two updates the
generator's loss and every tensor's change divided by the learning rate. A tensor is stored as two projections, its norm
and two values, in PyTorch's layout. The attention keys' biases have no gradient (softmax ignores a constant added to every
score), only rounding, which Adam divides by its epsilon; they are listed in zero_gradient and stored without values.

Precision patches, as in emotivoice_reference.py: the duration loss, the mel bases and the features run in float64.

Needs torch, librosa, pyworld (setuptools below 81), numba, munch and scipy. Default: verify; --write: regenerate.
"""
import argparse
import ast
import base64
import copy
import os

import numpy as np
import torch
from munch import munchify
from safetensors.torch import load as load_safetensors
from safetensors.torch import save as save_safetensors

import _fixture
import emotivoice_reference as base

FIXTURE = "tests/AiDotNet.Tests/TextToSpeech/ReferenceData/emotivoice_training_reference.json"
DIVISOR = 64
STARTS = [97, 160]
CONTENT_IDS = [2, 8, 21, 3]
PITCH_STATS = (225.089, 53.78)
ENERGY_STATS = (30.610, 21.78)


def config():
    c = copy.deepcopy(base.CONFIG)
    for key in c["model"]:
        if key.endswith("dropout"):
            c["model"][key] = 0.0
    c.update(pretrained_discriminator="", optimizer=dict(lr=1.25e-5, betas=[0.5, 0.9], eps=1e-9, weight_decay=0.0),
             scheduler=dict(gamma=0.999875))
    return munchify(c)


def training_statements(root):
    """The optimizers' construction and one update, from train()'s syntax tree."""
    with open(os.path.join(root, "train_am_vocoder_joint.py"), encoding="utf-8") as handle:
        tree = ast.parse(handle.read())
    train = next(n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name == "train")

    def target(node):
        return node.targets[0].id if isinstance(node, ast.Assign) and isinstance(node.targets[0], ast.Name) else None

    optimizers = [n for n in train.body if target(n) in ("optim_g", "optim_d")]
    epochs = next(n for n in train.body if isinstance(n, ast.For) and ast.unparse(n.target) == "epoch")
    batches = next(n for n in epochs.body if isinstance(n, ast.For))
    last = max(i for i, n in enumerate(batches.body) if ast.unparse(n) == "optim_g.step()")
    update = [n for n in batches.body[:last + 1] if not isinstance(n, ast.If)]
    assert len(optimizers) == 2 and sum(ast.unparse(n) == "optim_d.step()" for n in update) == 1

    def code(nodes):
        return compile(ast.Module(body=nodes, type_ignores=[]), "train_am_vocoder_joint.py", "exec")

    return code(optimizers), code(update)


def narrow_discriminator(conf):
    """The release's Discriminator with its literal widths divided."""
    from models.hifigan import models, pretrained_discriminator

    def narrowed(kind):
        def build(inputs, outputs, *args, groups=1, **kwargs):
            inputs, outputs = (1 if c == 1 else max(1, c // DIVISOR) for c in (inputs, outputs))
            while inputs % groups:
                groups -= 1
            return kind(inputs, outputs, *args, groups=groups, **kwargs)
        return build

    originals = models.Conv1d, models.Conv2d
    models.Conv1d, models.Conv2d = narrowed(originals[0]), narrowed(originals[1])
    try:
        return pretrained_discriminator.Discriminator(conf)
    finally:
        models.Conv1d, models.Conv2d = originals


def released_name(name):
    """The released checkpoints' weight-norm names (torch.nn.utils.weight_norm)."""
    return name.replace("parametrizations.weight.original0", "weight_g").replace("parametrizations.weight.original1", "weight_v")


def shifted(state):
    out = {}
    for k, name in enumerate(sorted(state)):
        value = state[name].double()
        steps = torch.arange(value.numel(), dtype=torch.float64).reshape(value.shape)
        out[name] = value + 0.01 * torch.sin(1 + 31 * k + steps)
    return out


def digest(tensor):
    v = tensor.detach().double().reshape(-1).numpy()
    i = np.arange(v.size, dtype=np.float64)
    return [float(np.sum(v * np.cos(i + 1))), float(np.sum(v * np.sin(2 * i + 1))), float(np.sqrt(np.sum(v * v))),
            float(v[0]), float(v[v.size // 2])]


def batch(loaded, stored):
    voice = np.asarray(stored["voice"], dtype=np.float32)
    trimmed = base.trim(torch.from_numpy(voice))
    f = base.features(loaded, trimmed.numpy())
    bstate = {k[5:]: v for k, v in load_safetensors(base64.b64decode(stored["bert_safetensors_base64"])).items()}
    frames = f["mel"].shape[1]

    def standardized(values, stats):
        values = (torch.as_tensor(np.asarray(values, dtype=np.float64)) - stats[0]) / stats[1]
        assert values.numel() == frames
        return values[None]

    def embedding(ids):
        return torch.tensor(base.bert_pooled(bstate, ids)[1], dtype=torch.float64)[None]

    return {"phoneme_id": torch.tensor([base.PHONEMES]), "phoneme_lens": torch.tensor([len(base.PHONEMES)]),
            "mel": f["mel"][None], "mel_lens": torch.tensor([frames]), "speaker": torch.tensor([base.SPEAKER]),
            "style_embedding": embedding(base.STYLE_IDS), "content_embedding": embedding(CONTENT_IDS),
            "pitch": standardized(f["pitch"], PITCH_STATS), "energy": standardized(f["energy"], ENERGY_STATS),
            "wav": trimmed.double()[None]}


def run(loaded, root, stored, dstate, noise=0.0):
    JETSGenerator, loss, _, _, mel_process = loaded
    from models.hifigan import models as hifigan
    from models.prompt_tts_modified.jets import get_segments
    conf = config()
    generator = JETSGenerator(conf).double()
    generator.load_state_dict(shifted(load_safetensors(base64.b64decode(stored["safetensors_base64"]))), strict=True)
    discriminator = narrow_discriminator(conf).double()
    discriminator.load_state_dict({k: dstate[released_name(k)].double() for k in discriminator.state_dict()}, strict=True)
    assert all(m.p == 0 for m in generator.modules() if isinstance(m, torch.nn.Dropout))
    data = batch(loaded, stored)
    if noise:
        g = torch.Generator().manual_seed(1)
        for key in ("mel", "pitch", "energy", "style_embedding", "content_embedding"):
            data[key] = data[key] + noise * torch.randn(data[key].shape, generator=g, dtype=torch.float64)
    frames = int(data["mel_lens"][0])
    optimizers, update = training_statements(root)
    settings = munchify(dict(filter_length=base.FFT, n_mel_channels=base.MELS, sampling_rate=base.SR, hop_length=base.HOP,
                             win_length=base.FFT, mel_fmin=0, mel_fmax=8000))
    names = {"torch": torch, "F": torch.nn.functional, "conf": conf, "config": settings, "generator": generator,
             "discriminator": discriminator, "device": "cpu", "rank": 1, "batch": data, "iteration": 0,
             "mel_spectrogram_torch": mel_process.mel_spectrogram_torch, "get_segments": get_segments,
             "discriminator_loss": hifigan.discriminator_loss, "generator_loss": hifigan.generator_loss,
             "feature_loss": hifigan.feature_loss, "loss_fn": loss.TTSLoss()}
    parameters = {"g." + released_name(n): p for n, p in generator.named_parameters()}
    parameters.update({"d." + released_name(n): p for n, p in discriminator.named_parameters()})
    start = [0]
    original = torch.rand, torch.Tensor.float
    torch.rand = lambda shape: torch.full(shape, (start[0] + 0.5) / (frames - conf.segment_size))
    prosody = loss.ProsodyReconLoss.forward

    def in_double(*args, **kwargs):
        torch.Tensor.float = torch.Tensor.double
        try:
            return prosody(*args, **kwargs)
        finally:
            torch.Tensor.float = original[1]

    loss.ProsodyReconLoss.forward = in_double
    previous = torch.get_default_dtype()
    torch.set_default_dtype(torch.float64)
    out = {}
    try:
        # The gradients alone: the update's statements with optimizers that do nothing.
        class Still:
            def __init__(self, owned, keep):
                self.owned, self.keep = owned, keep

            def zero_grad(self):
                for p in self.owned.parameters():
                    p.grad = None

            def step(self):
                self.keep.update({id(p): None if p.grad is None else p.grad.clone() for p in self.owned.parameters()})

        generator.train()
        discriminator.eval()
        start[0] = STARTS[0]
        kept = {}
        frozen = dict(names, optim_g=Still(generator, kept), optim_d=Still(discriminator, kept))
        exec(update, frozen)
        out["start_losses"] = [float(frozen["loss_disc_all"].detach()), float(frozen["loss_gen_all"].detach())]
        out["gradients"] = {n: digest(kept[id(p)]) for n, p in parameters.items() if kept[id(p)] is not None}
        out["without_gradient"] = sorted(n for n, p in parameters.items() if kept[id(p)] is None)

        generator.zero_grad(set_to_none=True)
        discriminator.zero_grad(set_to_none=True)
        discriminator.train()
        exec(optimizers, names)
        out["optimizer"] = {k: names["optim_g"].defaults[k] for k in ("lr", "betas", "eps", "weight_decay")}
        out["losses"], out["updates"] = [], []
        for s in STARTS:
            start[0] = s
            before = {n: p.detach().clone() for n, p in parameters.items()}
            exec(update, names)
            assert int(names["output"]["z_start_idxs"][0]) == s
            out["losses"].append(float(names["loss_gen_all"].detach()))
            out["updates"].append({n: digest((p.detach() - before[n]) / conf.optimizer.lr) for n, p in parameters.items()})
    finally:
        torch.set_default_dtype(previous)
        torch.rand = original[0]
        loss.ProsodyReconLoss.forward = prosody
    out["frames"] = frames
    out["zero_gradient"] = sorted(n for n, v in out["gradients"].items() if v[2] < 1e-12)
    assert all(n.endswith("linear_k.bias") for n in out["zero_gradient"])
    for values in [out["gradients"], *out["updates"]]:
        for n in out["zero_gradient"]:
            del values[n]
    return out


def compare(check, stored, again):
    for key in ("frames", "without_gradient", "zero_gradient"):
        check.exact(key, stored[key], again[key])
    check.exact("optimizer", {k: str(list(v) if isinstance(v, tuple) else v) for k, v in stored["optimizer"].items()},
                {k: str(list(v) if isinstance(v, tuple) else v) for k, v in again["optimizer"].items()})
    for key in ("start_losses", "losses"):
        check.floats(key, stored[key], again[key], 1e-9, float)
    pairs = [("gradients", stored["gradients"], again["gradients"])]
    pairs += [(f"update {i + 1}", a, b) for i, (a, b) in enumerate(zip(stored["updates"], again["updates"]))]
    for what, a, b in pairs:
        check.exact(what + " tensors", sorted(a), sorted(b))
        for name in a:
            check.floats(f"{what} {name}", a[name], b[name], 1e-8, float)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--emotivoice", required=True, help="a checkout of netease-youdao/EmotiVoice")
    parser.add_argument("--write", action="store_true", help="regenerate the fixture (default: verify it)")
    parser.add_argument("--noise", type=float, default=0.0, help="disturb the features by this much, to see how firm the values are")
    args = parser.parse_args()
    root = os.path.abspath(args.emotivoice)
    stored = _fixture.load(base.FIXTURE)
    loaded = base.load(root)
    if args.write:
        torch.manual_seed(4177)
        discriminator = narrow_discriminator(config())
        # Two power iterations: random vectors can give a singular value near 0 and an objective near 1e9. The estimate is
        # still far enough from converged for the order of the two vector updates to matter.
        with torch.no_grad():
            wave = torch.randn(1, 1, base.HOP * base.CONFIG["segment_size"])
            discriminator(wave, wave)
        dstate = {released_name(k): v.float().clone().contiguous() for k, v in discriminator.state_dict().items()}
        data = {"divisor": DIVISOR, "starts": STARTS, "content_ids": CONTENT_IDS,
                "discriminators_base64": base64.b64encode(save_safetensors(dstate)).decode("ascii"),
                **run(loaded, root, stored, dstate)}
        _fixture.save(FIXTURE, data, __file__)
        print("wrote " + FIXTURE)
        return
    data = _fixture.load(FIXTURE)
    check = _fixture.Comparison("EmotiVoice training step")
    compare(check, data, run(loaded, root, stored, load_safetensors(base64.b64decode(data["discriminators_base64"])), args.noise))
    check.report(exact=False)


if __name__ == "__main__":
    main()
