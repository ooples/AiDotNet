"""Mel spectrograms of a synthetic recording by the official code of the text-to-speech models, in float64 on the CPU.

- F5-TTS / E2-TTS: get_vocos_mel_spectrogram and get_bigvgan_mel_spectrogram (SWivid/F5-TTS model/modules.py);
- Grad-TTS, CoMoSpeech, Matcha-TTS and CosyVoice 2: mel_spectrogram (shivammehta25/Matcha-TTS matcha/utils/audio.py);
- DiTTo-TTS: mel_spectrogram of its vocoder (NVIDIA/BigVGAN meldataset.py), bigvgan_22khz_80band;
- StyleTTS, StyleTTS 2, StyleTTS-ZS: preprocess (yl4579/StyleTTS meldataset.py);
- Non-Attentive Tacotron: the paper's table 6 on librosa's STFT and filters (there is no official code).

The official functions convert their filters and recordings to float32; here Tensor.float keeps float64, so the values
are exact enough to compare quiet bands.

--official names a folder with the checkouts f5-tts, matcha, bigvgan and styletts. Needs torch, torchaudio, librosa and
numpy. Default: verify against the committed fixture; --write: regenerate.
"""
import argparse
import ast
import json
import math
import os

import librosa
import numpy as np
import torch
import torchaudio

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FIXTURE = os.path.join(ROOT, "tests", "AiDotNet.Tests", "TextToSpeech", "ReferenceData", "tts_mel_reference.json")
SAMPLES = 6000


def recording():
    """A sweep, a high tone and noise, so every mel band stays above the log floor."""
    n = np.arange(SAMPLES, dtype=np.int64)
    noise = (31 * n * n + 17 * n) % 997 / 997 - 0.5
    return 0.5 * np.sin(0.02 * n + 2e-4 * n * n) + 0.1 * np.sin(2.3 * n) + 0.1 * noise


def functions(folder, file, names, assigned=()):
    """Runs the named functions and assignments of an official file, unchanged."""
    path = next(os.path.join(d, file) for d, _, files in sorted(os.walk(folder)) if file in files)
    with open(path, encoding="utf-8") as f:
        tree = ast.parse(f.read())
    space = {"torch": torch, "np": np, "math": math, "librosa_mel_fn": librosa.filters.mel, "torchaudio": torchaudio}
    nodes = [n for n in tree.body if isinstance(n, ast.FunctionDef) and n.name in names
             or isinstance(n, ast.Assign) and {t.id for t in ast.walk(n.targets[0]) if isinstance(t, ast.Name)} & set(assigned)]
    missing = set(names) - {n.name for n in nodes if isinstance(n, ast.FunctionDef)}
    assert not missing, f"{path} lacks {missing}"
    exec(compile(ast.Module(body=nodes, type_ignores=[]), path, "exec"), space)
    return space


def frames(mel):
    """[mels, frames] as the count and the first, a middle and the last frame."""
    mel = np.asarray(mel, dtype=np.float64)
    picked = [0, mel.shape[1] // 2, mel.shape[1] - 1]
    return {"frames": mel.shape[1], "rows": picked, "values": [[round(float(v), 9) for v in mel[:, i]] for i in picked]}


def build(official):
    wave = torch.from_numpy(recording())[None]
    out = {}
    f5 = functions(os.path.join(official, "f5-tts"), "modules.py", ["get_bigvgan_mel_spectrogram", "get_vocos_mel_spectrogram"],
                   ["mel_basis_cache", "hann_window_cache", "vocos_mel_stft_cache"])
    out["F5TTSVocos"] = frames(f5["get_vocos_mel_spectrogram"](wave)[0])
    out["F5TTSBigVgan"] = frames(f5["get_bigvgan_mel_spectrogram"](wave)[0])

    path = os.path.join(official, "matcha")
    names = ["mel_spectrogram", "spectral_normalize_torch", "dynamic_range_compression_torch", "_get_cached_mel_basis_and_window"]
    matcha = functions(path, "audio.py", names, ["_mel_cache"])
    out["MatchaTTS"] = frames(matcha["mel_spectrogram"](wave, 1024, 80, 22050, 256, 1024, 0, 8000)[0])
    out["CosyVoice2"] = frames(matcha["mel_spectrogram"](wave, 1920, 80, 24000, 480, 1920, 0, 8000)[0])

    big = functions(os.path.join(official, "bigvgan"), "meldataset.py",
                    ["mel_spectrogram", "spectral_normalize_torch", "dynamic_range_compression_torch"], ["mel_basis_cache", "hann_window_cache"])
    out["DiTToTTS"] = frames(big["mel_spectrogram"](wave, 1024, 80, 22050, 256, 1024, 0, 8000)[0])

    style = functions(os.path.join(official, "styletts"), "meldataset.py", ["preprocess"], ["to_mel", "mean", "std"])
    style["to_mel"] = style["to_mel"].double()
    out["StyleTTS"] = frames(torch.squeeze(style["preprocess"](wave[0].numpy())))

    magnitude = np.abs(librosa.stft(wave[0].numpy(), n_fft=2048, hop_length=300, win_length=1200, window="hann", center=True, pad_mode="reflect"))
    bands = librosa.filters.mel(sr=24000, n_fft=2048, n_mels=128, fmin=20, fmax=12000, dtype=np.float64)
    out["NonAttentiveTacotron"] = frames(np.log(bands @ magnitude + 0.001))
    return {"samples": SAMPLES, **out}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--official", required=True)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    torch.set_default_dtype(torch.float64)
    torch.Tensor.float = torch.Tensor.double
    made = build(args.official)
    if args.write:
        with open(FIXTURE, "w", encoding="utf-8", newline="\n") as f:
            json.dump(made, f, separators=(",", ":"))
            f.write("\n")
        print("wrote", FIXTURE)
        return
    with open(FIXTURE, encoding="utf-8") as f:
        kept = json.load(f)
    for name, value in made.items():
        if name == "samples":
            assert kept[name] == value
        else:
            assert kept[name]["frames"] == value["frames"]
            np.testing.assert_allclose(kept[name]["values"], value["values"], atol=1e-6)
    print("the fixture matches")


if __name__ == "__main__":
    main()
