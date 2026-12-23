"""openai-whisper 20240930 reference (MIT): beam search, the translate task, and one training step.

Runs the tiny randomly initialized model stored in openai_whisper_reference.json (see openai_whisper_reference.py, whose
float64 patches this reuses). Records in tests/AiDotNet.Tests/Audio/ReferenceData/openai_whisper_beam_reference.json:

- decode(beam_size=5) of the first window, for transcription and for translation, and with sample_len=12, where no beam
  finishes and the unfinished ones are ranked, and with the end token's embedding set to 1.02 times a frequent token's, so
  that beams do finish;
- transcribe(beam_size=5, temperature=0.0) of the stored 7 s of audio in both tasks, language detected;
- one training step on a transcript, teacher-forced after <|startoftranscript|><|en|><|transcribe|><|notimestamps|>
  (Radford et al. 2022, section 2.3): the mean cross-entropy over the transcript and <|endoftext|>, every parameter's
  gradient norm and first values, and the parameters after clipping to norm 1 and one torch.optim.AdamW step with the
  paper's settings (Table 17: betas 0.9 and 0.98, eps 1e-6, weight decay 0.1) at learning rate 1e-3; then the loss and
  the parameters of a second step on a different transcript of the same length.

Default: verify; --write: regenerate.
"""
import argparse
import base64

import numpy as np
import torch

import _fixture
import openai_whisper_reference as base

FIXTURE = "tests/AiDotNet.Tests/Audio/ReferenceData/openai_whisper_beam_reference.json"
TRANSCRIPT = " Hello, world."
SECOND = " Good, night."
HEAD = 6


def decoded(result):
    return {"tokens": result.tokens, "text": result.text, "avg_logprob": result.avg_logprob, "language": result.language,
            "no_speech_prob": result.no_speech_prob, "compression_ratio": result.compression_ratio}


def head(t):
    return [float(v) for v in t.detach().reshape(-1)[:HEAD]]


def run():
    from safetensors.torch import load
    from whisper.audio import N_FRAMES, N_SAMPLES, log_mel_spectrogram, pad_or_trim
    from whisper.decoding import DecodingOptions
    from whisper.tokenizer import get_tokenizer
    stored = _fixture.load(base.FIXTURE)
    model = base.build({k: v.float() for k, v in load(base64.b64decode(stored["safetensors_base64"])).items()})
    audio = torch.from_numpy(np.frombuffer(base64.b64decode(stored["audio"]), "<f4").copy()).double()
    window = pad_or_trim(log_mel_spectrogram(audio, base.DIMS["n_mels"], padding=N_SAMPLES), N_FRAMES)
    out = {}
    for name, options in (("transcribe", {}), ("translate", {"task": "translate"}), ("short", {"sample_len": 12})):
        out["decode_" + name] = decoded(model.decode(window, DecodingOptions(beam_size=5, fp16=False, language="en", **options)))
    text = [t for t in out["decode_transcribe"]["tokens"] if t < 50257]
    frequent = max(sorted(set(text)), key=text.count)
    embedding = model.decoder.token_embedding.weight
    kept = embedding[50257].detach().clone()
    with torch.no_grad():
        embedding[50257] = 1.02 * embedding[frequent]
    out["decode_ending"] = dict(decoded(model.decode(window, DecodingOptions(beam_size=5, fp16=False, language="en"))), frequent=frequent)
    with torch.no_grad():
        embedding[50257] = kept
    for task in ("transcribe", "translate"):
        t = model.transcribe(audio, beam_size=5, temperature=0.0, task=task, fp16=False, verbose=None)
        out["transcribe_" + task] = {"text": t["text"], "language": t["language"], "segments": [
            {k: s[k] for k in ("seek", "start", "end", "text", "tokens", "avg_logprob", "no_speech_prob")} for s in t["segments"]]}
    english = get_tokenizer(True, num_languages=model.num_languages, language="en", task="transcribe")
    prompt, transcript = list(english.sot_sequence_including_notimestamps), english.encode(TRANSCRIPT)
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-3, betas=(0.9, 0.98), eps=1e-6, weight_decay=0.1)

    def objective(tokens):
        logits = model(window[None], torch.tensor([prompt + tokens]))[0, len(prompt) - 1:]
        return torch.nn.functional.cross_entropy(logits, torch.tensor(tokens + [english.eot]))

    loss = objective(transcript)
    loss.backward()
    named = [(n, p) for n, p in model.named_parameters()]
    step = {"transcript": transcript, "loss": loss.item(),
            "gradients": {n: {"norm": float(p.grad.norm()), "head": head(p.grad)} for n, p in named}}
    step["total_norm"] = float(torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0))
    optimizer.step()
    step["updated"] = {n: head(p) for n, p in named}
    second = english.encode(SECOND)
    assert len(second) == len(transcript)
    optimizer.zero_grad()
    loss = objective(second)
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    optimizer.step()
    step["second"] = {"transcript": second, "loss": loss.item(), "updated": {n: head(p) for n, p in named}}
    out["training_step"] = step
    return base.clean(out)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    base.patch()
    data = run()
    if args.write:
        _fixture.save(FIXTURE, data, __file__)
        print("wrote", FIXTURE, data["training_step"]["loss"], {k: len(v["tokens"]) for k, v in data.items() if k.startswith("decode_")})
        return
    check = _fixture.Comparison("openai-whisper beam search and training step")
    stored = _fixture.load(FIXTURE)
    for key in data:
        check.exact(key, stored[key], data[key])
    check.report(exact=False)


if __name__ == "__main__":
    main()
