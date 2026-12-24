"""Logits of small random Bark transformers by the official code (suno-ai/bark bark/model.py and model_fine.py), in float64
on the CPU: the semantic prompt with merge_context, one step after it through the cache, and every head of the fine stage.

--official names a checkout of suno-ai/bark. Needs torch and numpy. Default: verify against the committed fixture;
--write: regenerate.
"""
import argparse
import importlib.util
import json
import os
import sys
import types

import numpy as np
import torch

ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
FIXTURE = os.path.join(ROOT, "tests", "AiDotNet.Tests", "TextToSpeech", "ReferenceData", "bark_reference.json")


def official(folder, name):
    """Loads one file of the package without its __init__, which imports the whole pipeline."""
    if "bark" not in sys.modules:
        package = types.ModuleType("bark")
        package.__path__ = [os.path.join(folder, "bark")]
        sys.modules["bark"] = package
    spec = importlib.util.spec_from_file_location("bark." + name, os.path.join(folder, "bark", name + ".py"))
    module = importlib.util.module_from_spec(spec)
    sys.modules["bark." + name] = module
    spec.loader.exec_module(module)
    return module


def weights(model):
    return {k: {"shape": list(v.shape), "values": [round(x, 6) for x in v.flatten().tolist()]}
            for k, v in model.state_dict().items() if not k.endswith("attn.bias")}


def rounded(model):
    """Six decimals, so the fixture stays small and both sides use the same weights."""
    with torch.no_grad():
        for p in model.parameters():
            p.copy_(torch.round(p, decimals=6))
    return model.eval()


def compute(folder):
    gpt = official(folder, "model")
    fine = official(folder, "model_fine")
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(5)

    # The prompt is the released one: 256 text tokens, 256 history tokens, the inference token.
    semantic = rounded(gpt.GPT(gpt.GPTConfig(block_size=264, input_vocab_size=24, output_vocab_size=12, n_layer=2, n_head=2,
                                             n_embd=8, bias=False)))
    text = [12 + 3, 12 + 7, 12 + 1] + [22] * 253
    history = [1, 4, 2, 9, 5] + [10] * 251
    ids = torch.tensor([text + history + [23]])
    with torch.no_grad():
        prompt, cache = semantic(ids, merge_context=True, use_cache=True)
        step, _ = semantic(torch.tensor([[6]]), merge_context=True, past_kv=cache, use_cache=True)

    stage = rounded(fine.FineGPT(fine.FineGPTConfig(block_size=8, input_vocab_size=12, output_vocab_size=12, n_layer=2, n_head=2,
                                                    n_embd=8, bias=False, n_codes_total=4, n_codes_given=1)))
    codes = torch.tensor([[(3 * q + 5 * t + 1) % 11 for q in range(4)] for t in range(6)])[None]
    with torch.no_grad():
        heads = [stage(q, codes)[0].flatten().tolist() for q in range(1, 4)]
    return {"semantic_weights": weights(semantic), "prompt_logits": prompt.flatten().tolist(), "step_logits": step.flatten().tolist(),
            "fine_weights": weights(stage), "fine_codes": codes[0].T.tolist(), "fine_logits": heads}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official", required=True)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    data = compute(args.official)
    if args.write:
        with open(FIXTURE, "w", encoding="utf-8", newline="\n") as f:
            json.dump(data, f)
        return
    with open(FIXTURE, encoding="utf-8") as f:
        stored = json.load(f)
    for key in ("prompt_logits", "step_logits", "fine_logits"):
        np.testing.assert_allclose(np.array(data[key]), np.array(stored[key]), rtol=0, atol=1e-10, err_msg=key)
    print("fixture verified")


if __name__ == "__main__":
    main()
