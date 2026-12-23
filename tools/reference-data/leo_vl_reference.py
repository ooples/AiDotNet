"""LEO-VL reference (Huang et al. 2025, arXiv 2506.09935): a scene's condensed feature grid, one question, one instruction-tuning
step, and one SceneDPO step.

The authors published no code. The grid, the position encodings and the losses are written here from the paper with torch, one
voxel at a time, independently of the library. The language model is Hugging Face's LlamaForCausalLM with Qwen2's biases on the
queries, keys and values, and peft's LoRA; float64 on CPU (llama_reference).
Default: verify; --write: regenerate tests/AiDotNet.Tests/VisionLanguage/ReferenceData/leo_vl_reference.json.
"""

import argparse
import copy
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glamm_reference  # noqa: E402
import llama_reference  # noqa: E402
from three_d_graph_llm_reference import compare, noise  # noqa: E402

FIXTURE = "tests/AiDotNet.Tests/VisionLanguage/ReferenceData/leo_vl_reference.json"
WIDTH, POINTS, VOXEL, MOST = 32, 80, 0.2, 9
PIECES = ["<unk>", "<|im_start|>", "<|im_end|>", "<|vision_start|>", "<|vision_end|>", "<|endoftext|>", "\n"]
VOCABULARY = len(PIECES) + 95
QUESTION, ANSWER, BAD = "What is it?", "A sofa.", "Two lamps."
WEIGHT_ANSWER, WEIGHT_SCENE, BETA_ANSWER, BETA_SCENE = 0.7, 0.4, 0.3, 0.2


def points(name, box=None):
    """Features, the mark of the referred box, and positions."""
    import torch
    positions = noise(name + ".positions", POINTS, 3)
    marks = torch.zeros(POINTS, 1)
    if box is not None:
        center, size = torch.tensor(box[:3]), torch.tensor(box[3:])
        marks = ((positions - center).abs() <= size / 2).all(1, keepdim=True).double()
    return torch.cat([noise(name + ".features", POINTS, WIDTH) - 0.5, marks, positions], 1)


class SceneEncoder:
    def __new__(cls):
        import torch
        return torch.nn.ModuleDict({
            "frequencies": torch.nn.Linear(2, WIDTH // 2, bias=False), "anchor": torch.nn.Linear(1, WIDTH, bias=False),
            "position": torch.nn.Sequential(torch.nn.Linear(WIDTH, WIDTH), torch.nn.GELU(), torch.nn.Linear(WIDTH, WIDTH))})


def rotated(feature, height):
    """RoPE: every pair of values turned by the height times its frequency 10000^(-2i/d)."""
    import torch
    angle = height * 10000.0 ** (-2 * torch.arange(WIDTH // 2, dtype=torch.float64) / WIDTH)
    turned = torch.view_as_complex(feature.reshape(-1, 2)) * torch.polar(torch.ones_like(angle), angle)
    return torch.view_as_real(turned).reshape(-1)


def grid(encoder, p):
    import torch
    cells = torch.floor(p[:, -3:] / VOXEL).long()
    pillars = {}
    for cell in torch.unique(cells, dim=0).tolist():
        inside = p[(cells == torch.tensor(cell)).all(1)].mean(0)
        feature = inside[:WIDTH]
        if inside[WIDTH] >= 0.5:
            feature = feature + encoder["anchor"].weight[:, 0]
        pillars.setdefault((cell[0], cell[1]), []).append(rotated(feature, (cell[2] + 0.5) * VOXEL))
    kept = sorted(sorted(pillars, key=lambda xy: -len(pillars[xy]))[:MOST])
    tokens = torch.stack([sum(pillars[xy]) / len(pillars[xy]) for xy in kept])
    angles = 2 * math.pi * encoder["frequencies"]((torch.tensor(kept) + 0.5) * VOXEL)
    return tokens + encoder["position"](torch.cat([angles.cos(), angles.sin()], 1) / math.sqrt(WIDTH))


def build():
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import LlamaConfig, LlamaForCausalLM
    llm = LlamaForCausalLM(LlamaConfig(vocab_size=VOCABULARY, hidden_size=WIDTH, intermediate_size=64, num_hidden_layers=2,
                                       num_attention_heads=4, num_key_value_heads=2, rope_theta=1000000.0, rms_norm_eps=1e-6,
                                       max_position_embeddings=512, tie_word_embeddings=False, attention_bias=True, attn_implementation="eager"))
    for layer in llm.model.layers:
        layer.self_attn.o_proj.bias = None
    names = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    llm = get_peft_model(llm, LoraConfig(r=4, lora_alpha=16, target_modules=names, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM"))
    model = torch.nn.ModuleDict({"encoder": SceneEncoder(), "llm": llm}).double()
    with torch.no_grad():
        for name, p in model.named_parameters():
            name = name.removeprefix("encoder.").removeprefix("llm.base_model.model.").replace(".base_layer.", ".").replace(".default.", ".")
            p.copy_(torch.tensor(glamm_reference.synthetic(name, list(p.shape)), dtype=torch.float64).reshape(p.shape))
    return model


def encode(text):
    ids = []
    while text:
        whole = next((i for i, piece in enumerate(PIECES) if text.startswith(piece)), None)
        ids.append(whole if whole is not None else len(PIECES) + ord(text[0]) - 32)
        text = text[len(PIECES[whole]) if whole is not None else 1:]
    return ids


def answer(model, scene, text):
    """The answer tokens' log-probabilities, and the scores of the first one."""
    import torch
    table = model["llm"].get_input_embeddings()
    before = "<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n<|im_start|>user\n<|vision_start|>"
    after = f"<|vision_end|>{QUESTION}<|im_end|>\n<|im_start|>assistant\n"
    target = torch.tensor(encode(text + "<|im_end|>"))
    prompt = torch.cat([table(torch.tensor(encode(before))), grid(model["encoder"], scene), table(torch.tensor(encode(after)))])
    scores = torch.log_softmax(model["llm"](inputs_embeds=torch.cat([prompt, table(target)])[None]).logits[0, len(prompt) - 1:-1], -1)
    return scores[torch.arange(len(target)), target], scores[0]


def step(model, loss):
    import torch
    trained = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(trained, lr=1e-3, weight_decay=0.05)
    loss().backward()
    torch.nn.utils.clip_grad_norm_(trained, 5.0)
    optimizer.step()
    with torch.no_grad():
        return loss().item()


def compute():
    import torch
    from torch.nn.functional import logsigmoid
    torch.set_default_dtype(torch.float64)
    llama_reference.patch_float64()
    scene, referred, other = points("scene"), points("scene", [0.5, 0.5, 0.5, 0.6, 0.6, 0.6]), points("other")
    model = build()
    with torch.no_grad():
        result = {"grid": grid(model["encoder"], scene).flatten().tolist(), "referred": grid(model["encoder"], referred).flatten().tolist()}
        scores, first = answer(model, referred, ANSWER)
        result["loss"], result["log_probabilities"] = -scores.mean().item(), first.tolist()
    result["loss_after"] = step(model, lambda: -answer(model, referred, ANSWER)[0].mean())

    # SceneDPO from the tuned model, equations 5 to 8.
    reference = copy.deepcopy(model)

    def preference():
        def ratios(scene, text):
            with torch.no_grad():
                start = answer(reference, scene, text)[0].sum()
            scores = answer(model, scene, text)[0]
            return scores.sum() - start, scores
        good, scores = ratios(referred, ANSWER)
        return (-WEIGHT_ANSWER * logsigmoid(BETA_ANSWER * (good - ratios(referred, BAD)[0]))
                - WEIGHT_SCENE * logsigmoid(BETA_SCENE * (good - ratios(other, ANSWER)[0])) - scores.mean())

    with torch.no_grad():
        result["preference"] = preference().item()
    result["preference_after"] = step(model, preference)
    result["trained_values"] = sum(p.numel() for p in model.parameters() if p.requires_grad)
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    write = parser.parse_args().write
    result = compute()
    if write:
        with open(FIXTURE, "w", encoding="utf-8", newline="\n") as f:
            json.dump(result, f)
            f.write("\n")
        print("wrote", len(result["grid"]) // WIDTH, {k: v for k, v in result.items() if not isinstance(v, list)})
        return
    with open(FIXTURE, encoding="utf-8") as f:
        compare(json.load(f), result)
    print("The fixture matches.")


if __name__ == "__main__":
    main()
