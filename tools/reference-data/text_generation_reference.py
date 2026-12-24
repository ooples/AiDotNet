"""Text generation reference: Hugging Face transformers' generate() on a small Llama, run in float64 on CPU.

The model has 40 tokens, width 16, two layers of four heads (two key-value heads) and random weights (recorded). For a
prompt of six tokens the fixture records what generate returns for greedy search and beam search under each setting of
TextGenerationOptions: the new tokens, for beam search the scores of all returned sequences, and the tokens'
log-probabilities from the unprocessed logits. Sampling is random, so for it the fixture records one row of logits, the
tokens before it and the scores after the processors and warpers of generate (repetition penalty, no repeated n-gram,
temperature, top-k, top-p), from which the draw is made.

Where the classes and generate fix float32 (normalization, attention, rotary tables, scores), float64 is used instead.
Each search also runs in float32 with the unchanged classes ("single").
Default: verify; --write: regenerate tests/AiDotNet.Tests/NeuralNetworks/ReferenceData/text_generation_reference.json.
"""
import argparse
import json
import os
import sys

FIXTURE = "tests/AiDotNet.Tests/NeuralNetworks/ReferenceData/text_generation_reference.json"
VOCABULARY = 40


def patch_float64():
    import torch
    from transformers.models.llama import modeling_llama as llama
    softmax, to = torch.nn.functional.softmax, torch.Tensor.to
    torch.nn.functional.softmax = lambda input, dim=None, dtype=None, **_: softmax(input, dim=dim)

    def wide(self, *args, **kwargs):
        if kwargs.get("dtype") is torch.float32:
            kwargs["dtype"] = torch.float64
        return to(self, *(torch.float64 if a is torch.float32 else a for a in args), **kwargs)

    def rotary(self, x, position_ids, **_):
        c = self.config
        size = c.hidden_size // c.num_attention_heads
        frequency = 1.0 / c.rope_parameters["rope_theta"] ** (torch.arange(0, size, 2).double() / size)
        angle = position_ids[:, :, None].double() * frequency
        angle = torch.cat((angle, angle), dim=-1)
        return angle.cos(), angle.sin()

    original = llama.LlamaRotaryEmbedding.forward
    torch.Tensor.to = wide
    llama.LlamaRotaryEmbedding.forward = rotary

    def undo():
        torch.nn.functional.softmax, torch.Tensor.to, llama.LlamaRotaryEmbedding.forward = softmax, to, original
    return undo


def compute():
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
    from transformers.generation.logits_process import (
        LogitsProcessorList, NoRepeatNGramLogitsProcessor, RepetitionPenaltyLogitsProcessor, TemperatureLogitsWarper,
        TopKLogitsWarper, TopPLogitsWarper)

    undo = patch_float64()
    torch.manual_seed(7)
    config = LlamaConfig(vocab_size=VOCABULARY, hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=4,
                         num_key_value_heads=2, max_position_embeddings=128, rms_norm_eps=1e-5, attn_implementation="eager",
                         bos_token_id=None, eos_token_id=None, pad_token_id=0, tie_word_embeddings=False)
    model = LlamaForCausalLM(config).double().eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            # Weights large enough that the next token depends on the text before it.
            p.copy_(1 + 0.1 * torch.randn_like(p) if "norm" in name else (0.25 if p.dim() > 1 else 1.0) * torch.randn_like(p))
        model.lm_head.weight.mul_(4)
    state = {k: v.flatten().tolist() for k, v in model.state_dict().items()}
    prompt = torch.tensor([[3, 17, 8, 3, 29, 11]])

    def log_probabilities(tokens):
        with torch.no_grad():
            log = torch.log_softmax(model(torch.cat([prompt, torch.tensor([tokens])], 1)).logits[0], -1)
        return [log[prompt.shape[1] - 1 + i, t].item() for i, t in enumerate(tokens)]

    def run(name, eos=None, count=1, **settings):
        out = model.generate(prompt, do_sample=False, pad_token_id=0, eos_token_id=eos, num_return_sequences=count,
                             return_dict_in_generate=True, output_scores=True, **settings)
        ends = [] if eos is None else eos if isinstance(eos, list) else [eos]
        sequences = []
        for i in range(count):
            tokens = out.sequences[i, prompt.shape[1]:].tolist()
            stop = next((k for k, t in enumerate(tokens) if t in ends), None)
            tokens = tokens if stop is None else tokens[:stop + 1]
            sequences.append({"tokens": tokens, "log_probabilities": log_probabilities(tokens),
                              "score": out.sequences_scores[i].item() if settings.get("num_beams", 1) > 1 else None})
        return {"name": name, "eos": ends, "settings": settings, "sequences": sequences}

    plain = run("greedy", max_new_tokens=12)
    greedy = plain["sequences"][0]["tokens"]
    beams = run("beams", max_new_tokens=12, num_beams=4, count=4)
    # End tokens that the search meets on its way.
    late = beams["sequences"][0]["tokens"][5]
    other = beams["sequences"][1]["tokens"][3]
    cases = [
        plain, beams,
        run("greedy with an end token", max_new_tokens=12, eos=greedy[4]),
        run("greedy with a minimum length", max_new_tokens=12, eos=greedy[4], min_new_tokens=8),
        run("greedy with a repetition penalty", max_new_tokens=12, repetition_penalty=1.7),
        run("greedy without repeated pairs", max_new_tokens=12, no_repeat_ngram_size=2),
        run("greedy without repeated tokens", max_new_tokens=12, no_repeat_ngram_size=1),
    ]
    for penalty in (-1.0, 0.0, 1.0, 2.0):
        for early in (False, True):
            cases.append(run(f"beams, length penalty {penalty}, early {early}", max_new_tokens=12, num_beams=3, count=3,
                             eos=[late, other], length_penalty=penalty, early_stopping=early))
    cases += [
        run("beams with a repetition penalty", max_new_tokens=10, num_beams=3, count=2, eos=late, repetition_penalty=1.3),
        run("beams without repeated triples", max_new_tokens=14, num_beams=2, count=2, eos=late, no_repeat_ngram_size=3),
        run("beams with a minimum length", max_new_tokens=10, num_beams=3, count=3, eos=late, min_new_tokens=7),
    ]

    before = torch.cat([prompt, torch.tensor([greedy[:5]])], 1)
    with torch.no_grad():
        logits = model(before).logits[:, -1]
    warps = []
    for temperature, top_k, top_p, repetition, ngram in (
            (0.7, 0, 1.0, 1.0, 0), (1.0, 5, 1.0, 1.0, 0), (1.0, 0, 0.8, 1.0, 0), (1.6, 12, 0.9, 1.2, 2), (0.5, 1, 1.0, 1.0, 0),
            (1.0, 0, 0.01, 1.0, 0)):
        steps = LogitsProcessorList()
        if repetition != 1.0:
            steps.append(RepetitionPenaltyLogitsProcessor(repetition))
        if ngram:
            steps.append(NoRepeatNGramLogitsProcessor(ngram))
        if temperature != 1.0:
            steps.append(TemperatureLogitsWarper(temperature))
        if top_k:
            steps.append(TopKLogitsWarper(top_k))
        if top_p < 1.0:
            steps.append(TopPLogitsWarper(top_p))
        probabilities = torch.softmax(steps(before, logits.clone()), -1)[0]
        warps.append({"temperature": temperature, "top_k": top_k, "top_p": top_p, "repetition_penalty": repetition,
                      "no_repeat_ngram_size": ngram, "probabilities": probabilities.tolist()})
    undo()
    model.float()
    for case in cases:
        case["single"] = run(case["name"], case["eos"] or None, len(case["sequences"]), **case["settings"])["sequences"]
    return {"state": state, "prompt": prompt[0].tolist(), "cases": cases,
            "sampling": {"written": greedy[:5], "logits": logits[0].tolist(), "warps": warps}}


def close(a, b, path=""):
    if isinstance(a, dict):
        assert a.keys() == b.keys(), path
        for k in a:
            close(a[k], b[k], f"{path}.{k}")
    elif isinstance(a, list):
        assert len(a) == len(b), path
        for i, (x, y) in enumerate(zip(a, b)):
            close(x, y, f"{path}[{i}]")
    elif isinstance(a, float) and isinstance(b, float):
        assert abs(a - b) <= 1e-5 * max(1.0, abs(b)), f"{path}: {a} != {b}"
    else:
        assert a == b, f"{path}: {a} != {b}"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    write = parser.parse_args().write
    root = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
    path = os.path.join(root, FIXTURE)
    result = compute()
    if write:
        with open(path, "w", encoding="utf-8", newline="\n") as f:
            json.dump(result, f)
        print(f"wrote {path}")
        for case in result["cases"]:
            print(case["name"], case["eos"], [(s["tokens"], s["score"]) for s in case["sequences"]])
    else:
        with open(path, encoding="utf-8") as f:
            close(json.load(f), json.loads(json.dumps(result)))
        print("the fixture matches")
    return 0


if __name__ == "__main__":
    sys.exit(main())
