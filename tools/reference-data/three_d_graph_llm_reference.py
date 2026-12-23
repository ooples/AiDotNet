"""3DGraphLLM reference (Zemskova and Yudin 2024): the released model's forward and one training step on small widths, float64, CPU.

The scene layout, prompt, labels and trained parameters follow the released code (MIT, github.com/CognitiveAISystems/3DGraphLLM,
models/graph3dllm.py), run with Hugging Face's LlamaForCausalLM and peft's LoRA; dropout is off, and the float32 steps of
Llama and its loss are patched to float64 (llama_reference). Every parameter is generated
from its name in the released checkpoint (glamm_reference.synthetic), and features from uniforms, on both sides.
Text is read by a character tokenizer: the library's CharacterTokenizer.CreateAscii.
Default: verify; --write: regenerate tests/AiDotNet.Tests/VisionLanguage/ReferenceData/three_d_graph_llm_reference.json and
three_d_graph_llm.pth, the trained tensors laid out as the published 3dgraphllm.pth.
"""

import argparse
import json
import math
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glamm_reference  # noqa: E402
import llama_reference  # noqa: E402

FIXTURE = "tests/AiDotNet.Tests/VisionLanguage/ReferenceData/three_d_graph_llm_reference.json"
CHECKPOINT = FIXTURE.replace("_reference.json", ".pth")
OBJECTS, POINTS, IMAGES, RELATIONS, NEIGHBORS, MAX_OBJECTS, WIDTH = 6, 6, 5, 4, 2, 8, 32
FIRST_CHARACTER = 7  # after the tokenizer's special tokens
VOCABULARY = FIRST_CHARACTER + 95
SYSTEM = ("A chat between a curious user and an artificial intelligence assistant. The assistant gives helpful, detailed, and "
          "polite answers to the user's questions. The conversation centers around an indoor scene. Object information: "
          "[<REPLACE>].")
QUESTION, ANSWER = "What is <OBJ001> next to?", "It is <OBJ004>, a chair."
ORDER = [3, 0, 5, 1, 4, 2]  # the object each number stands for in the shuffled step
LEARNING_RATE, WEIGHT_DECAY, MAX_NORM = 1e-3, 0.02, 0.01


def noise(name, *shape):
    import torch
    return torch.tensor(glamm_reference.uniforms(name, math.prod(shape)), dtype=torch.float64).reshape(shape)


def boxes():
    """Six boxes; the fourth is a duplicate of the last, and the third lies within a centimeter of the first."""
    import torch
    b = torch.cat([4 * noise("centers", OBJECTS, 3), 0.5 + noise("sizes", OBJECTS, 3)], 1)
    b[3] = b[5]
    b[2, :3] = b[0, :3] + 0.002
    return b


def encode(text):
    ids = []
    for part in re.split(r"(<OBJ\d{3}>)", text):
        if re.fullmatch(r"<OBJ\d{3}>", part):
            ids.append(VOCABULARY + int(part[4:7]))
        else:
            ids += [FIRST_CHARACTER + ord(c) - 32 for c in part]
    return ids


def build():
    import torch
    from peft import LoraConfig, get_peft_model
    from torch import nn
    from transformers import LlamaConfig, LlamaForCausalLM
    llama = LlamaForCausalLM(LlamaConfig(vocab_size=VOCABULARY + MAX_OBJECTS, hidden_size=WIDTH, intermediate_size=64, num_hidden_layers=2,
                                         num_attention_heads=4, num_key_value_heads=2, rope_theta=500000.0, rms_norm_eps=1e-5,
                                         max_position_embeddings=8192, tie_word_embeddings=False, attn_implementation="eager"))
    names = ["q_proj", "v_proj", "k_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]
    llama = get_peft_model(llama, LoraConfig(r=4, lora_alpha=16, target_modules=names, lora_dropout=0.0, bias="none", task_type="CAUSAL_LM"))
    llama.model.lm_head.weight.requires_grad = True
    llama.model.model.embed_tokens.weight.requires_grad = True

    def projection(inputs):
        return nn.Sequential(nn.Linear(inputs, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH))

    model = nn.ModuleDict({"llama_model": llama, "object_proj": projection(POINTS), "object_img_proj": projection(IMAGES),
                           "edge_proj": nn.Sequential(nn.Linear(RELATIONS, WIDTH), nn.GELU(), nn.Dropout(0.0), nn.LayerNorm(WIDTH),
                                                      nn.Linear(WIDTH, WIDTH))}).double()
    with torch.no_grad():
        for name, p in model.named_parameters():
            name = name.replace(".base_layer.", ".")
            p.copy_(torch.tensor(glamm_reference.synthetic("model." + name, list(p.shape)), dtype=torch.float64).reshape(p.shape))
    return model


def neighbors(b):
    """dataset/base_dataset.py's duplicates and graph3dllm.py's nearest neighbors, in the objects' own order."""
    import torch
    low, high = b[:, :3] - b[:, 3:] / 2, b[:, :3] + b[:, 3:] / 2
    kept = []
    for i in range(OBJECTS):
        def overlap(j):
            shared = (torch.minimum(high[i], high[j]) - torch.maximum(low[i], low[j])).clamp(min=0).prod()
            return shared / ((high[i] - low[i]).prod() + (high[j] - low[j]).prod() - shared + 1e-8)
        if all(overlap(j) <= 0.99 for j in range(i + 1, OBJECTS)):
            kept.append(i)
    distance = torch.sqrt(((b[:, None, :3] - b[None, kept, :3]) ** 2).sum(2) + 1e-10)
    distance[distance < 0.01] = 100.0
    return torch.tensor(kept)[torch.topk(distance, NEIGHBORS, dim=1, largest=False).indices]


def scene_tokens(model, order):
    import torch
    from torch.nn.functional import normalize
    points = model["object_proj"](normalize(noise("points", OBJECTS, POINTS) - 0.5, dim=-1))
    images = model["object_img_proj"](normalize(noise("images", OBJECTS, IMAGES) - 0.5, dim=-1))
    relations = model["edge_proj"](normalize(noise("relations", OBJECTS, NEIGHBORS, RELATIONS) - 0.5, dim=-1))
    near = neighbors(boxes())
    names = model["llama_model"].model.model.embed_tokens.weight[VOCABULARY:]
    rows = []
    for number, i in enumerate(order):
        rows += [names[number], images[i]]
        for k in range(NEIGHBORS):
            rows += [points[i], relations[i, k], points[near[i, k]]]
    return torch.stack(rows)


def text_embeddings(model, ids):
    """get_text_emb: only the added tokens keep their gradient."""
    import torch
    ids = torch.tensor(ids)
    rows = model["llama_model"].model.model.embed_tokens(ids)
    added = (ids >= VOCABULARY)[:, None].double()
    return (1 - added) * rows.detach() + added * rows


def sequence(model, order, question, evaluating):
    import torch
    before, after = (SYSTEM + " USER: ").split("<REPLACE>")
    prompt = f"{' ' if evaluating else ''}{question} ASSISTANT: "
    return torch.cat([text_embeddings(model, encode(before)), scene_tokens(model, order), text_embeddings(model, encode(after)),
                      text_embeddings(model, encode(prompt))])


def loss(model, order):
    import torch
    numbers = {old: new for new, old in enumerate(order)}
    question, answer = (re.sub(r"<OBJ(\d{3})>", lambda m: f"<OBJ{numbers[int(m[1])]:03}>", t) for t in (QUESTION, ANSWER))
    prompt, target = sequence(model, order, question, False), encode(answer + "</s>")
    embeddings = torch.cat([prompt, text_embeddings(model, target)])[None]
    # LlamaForCausalLM's loss, without its cast to float32.
    logits = model["llama_model"](inputs_embeds=embeddings).logits[0, len(prompt) - 1:-1]
    return torch.nn.functional.cross_entropy(logits, torch.tensor(target))


def compute():
    import torch
    torch.set_default_dtype(torch.float64)
    llama_reference.patch_float64()
    model = build()
    result = {"neighbors": neighbors(boxes()).tolist()}
    with torch.no_grad():
        result["scene"] = scene_tokens(model, range(OBJECTS)).flatten().tolist()
        logits = model["llama_model"](inputs_embeds=sequence(model, range(OBJECTS), QUESTION, True)[None]).logits
        result["log_probabilities"] = torch.log_softmax(logits[0, -1], -1).tolist()
        result["loss"] = loss(model, range(OBJECTS)).item()
    # utils/optimizer.py: AdamW, without decay on biases and other vectors; the gradient norm is clipped.
    trained = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([{"params": [p for _, p in trained if p.ndim > 1], "weight_decay": WEIGHT_DECAY},
                                   {"params": [p for _, p in trained if p.ndim == 1], "weight_decay": 0.0}], lr=LEARNING_RATE)
    result["steps"] = []
    for _ in range(3):
        optimizer.zero_grad()
        value = loss(model, ORDER)
        value.backward()
        torch.nn.utils.clip_grad_norm_([p for _, p in trained], MAX_NORM)
        optimizer.step()
        result["steps"].append(value.item())
    with torch.no_grad():
        result["after"] = loss(model, range(OBJECTS)).item()
    result["trained"] = sorted("model." + n for n, _ in trained)
    return result


def write_checkpoint():
    """The release's file: bfloat16 tensors under "model", with two modules the model does not use, and the run's config, a
    dictionary class of the easydict package."""
    import types
    import torch
    module = types.ModuleType("easydict")
    module.EasyDict = type("EasyDict", (dict,), {"__module__": "easydict"})
    sys.modules["easydict"] = module
    model = {n: p.detach().bfloat16() for n, p in build().named_parameters() if p.requires_grad}
    model["pos_embedding.gauss_B"] = torch.zeros(3, 2, dtype=torch.bfloat16)
    model["pos_proj.0.weight"] = torch.zeros(2, 4, dtype=torch.bfloat16)
    torch.save({"model": model, "config": module.EasyDict(train=module.EasyDict(lr=5e-6), epochs=3), "epoch": 2, "global_step": 9}, CHECKPOINT)


def compare(expected, actual, path=""):
    if isinstance(expected, dict):
        for key in expected:
            compare(expected[key], actual[key], f"{path}.{key}")
    elif isinstance(expected, list):
        assert len(expected) == len(actual), path
        for i, (e, a) in enumerate(zip(expected, actual)):
            compare(e, a, f"{path}[{i}]")
    elif isinstance(expected, float):
        assert math.isclose(expected, actual, rel_tol=1e-9, abs_tol=1e-10), f"{path}: {expected} and {actual}"
    else:
        assert expected == actual, path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    write = parser.parse_args().write
    result = compute()
    if write:
        with open(FIXTURE, "w", encoding="utf-8", newline="\n") as f:
            json.dump(result, f)
            f.write("\n")
        write_checkpoint()
        print("wrote", result["neighbors"], result["loss"], result["steps"], result["after"])
        return
    with open(FIXTURE, encoding="utf-8") as f:
        compare(json.load(f), result)
    print("The fixture matches.")


if __name__ == "__main__":
    main()
