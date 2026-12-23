"""Scene-LLM reference (Fu et al. 2024, arXiv 2403.11401): one scene, one question and one AdamW step in each training stage.

The authors published no code. The voxels, the update rule, the projection and the prompt are written here from the paper with
scipy and torch, independently of the library, and joined to Hugging Face's LlamaForCausalLM; float64 on CPU (llama_reference).
Default: verify; --write: regenerate tests/AiDotNet.Tests/VisionLanguage/ReferenceData/scene_llm_reference.json.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glamm_reference  # noqa: E402
import llama_reference  # noqa: E402
from three_d_graph_llm_reference import compare, noise  # noqa: E402

FIXTURE = "tests/AiDotNet.Tests/VisionLanguage/ReferenceData/scene_llm_reference.json"
SEMANTIC, HIDDEN, WIDTH, POINTS, VOXEL, NEIGHBORS = 4, 12, 32, 90, 0.18, 3
PIECES = ["<unk>", "<s>", "</s>"]
VOCABULARY = len(PIECES) + 95
QUESTION, ANSWER = "What is on the table? A:", "A lamp."


def points(name, count, extent):
    """Semantic values, color, and positions in a box of the given edge around the origin."""
    import torch
    return torch.cat([noise(name + ".values", count, SEMANTIC + 3), extent * (noise(name + ".positions", count, 3) - 0.5)], 1)


def voxels(p):
    """Section 4.1: per voxel the mean of the largest nearest-neighbor cluster, in the order of the grid."""
    import numpy as np
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components
    from scipy.spatial import cKDTree
    p = p.numpy()
    cells = np.floor(p[:, -3:] / VOXEL).astype(int)
    rows = {}
    for cell in np.unique(cells, axis=0):
        inside = p[(cells == cell).all(1)]
        k = min(NEIGHBORS, len(inside) - 1)
        if k > 0:
            near = cKDTree(inside[:, -3:]).query(inside[:, -3:], k=k + 1)[1]
            graph = coo_matrix((np.ones(near.size), (np.repeat(np.arange(len(inside)), k + 1), near.ravel())), shape=(len(inside),) * 2)
            labels = connected_components(graph, directed=False)[1]
            inside = inside[labels == np.bincount(labels).argmax()]
        rows[tuple(int(c) for c in cell)] = inside.mean(0)
    return rows


def stacked(rows):
    import numpy as np
    import torch
    return torch.tensor(np.stack([rows[cell] for cell in sorted(rows)]))


def build():
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
    model = torch.nn.ModuleDict({
        "projection": torch.nn.Sequential(torch.nn.Linear(SEMANTIC + 6, HIDDEN), torch.nn.GELU(), torch.nn.Linear(HIDDEN, WIDTH)),
        "llm": LlamaForCausalLM(LlamaConfig(vocab_size=VOCABULARY + 2, hidden_size=WIDTH, intermediate_size=64, num_hidden_layers=2,
                                            num_attention_heads=4, num_key_value_heads=4, rope_theta=10000.0, rms_norm_eps=1e-5,
                                            max_position_embeddings=512, tie_word_embeddings=False, attn_implementation="eager"))}).double()
    with torch.no_grad():
        for name, p in model.named_parameters():
            p.copy_(torch.tensor(glamm_reference.synthetic(name.removeprefix("llm."), list(p.shape)), dtype=torch.float64).reshape(p.shape))
    return model


def encode(text):
    return [len(PIECES) + ord(c) - 32 for c in text]


def loss(model, scene):
    import torch
    table = model["llm"].model.embed_tokens
    answer = encode(ANSWER) + [2]
    prompt = torch.cat([table(torch.tensor([1, VOCABULARY])), model["projection"](scene), table(torch.tensor([VOCABULARY + 1] + encode(QUESTION)))])
    logits = model["llm"](inputs_embeds=torch.cat([prompt, table(torch.tensor(answer))])[None]).logits[0]
    return (torch.nn.functional.cross_entropy(logits[len(prompt) - 1:-1], torch.tensor(answer)),
            torch.log_softmax(logits[len(prompt) - 1], -1))


def compute():
    import torch
    torch.set_default_dtype(torch.float64)
    llama_reference.patch_float64()
    scene, frame = voxels(points("scene", POINTS, 0.5)), voxels(points("frame", 20, 0.9))
    result = {"voxels": stacked(scene).flatten().tolist(), "updated": stacked({**scene, **frame}).flatten().tolist()}
    model = build()
    with torch.no_grad():
        value, scores = loss(model, stacked(scene))
    result["loss"], result["log_probabilities"] = value.item(), scores.tolist()
    # Both stages of section 4.2: the projection alone, and with the language model.
    for stage in ("alignment", "finetuning"):
        model = build()
        trained = list(model["projection"].parameters() if stage == "alignment" else model.parameters())
        optimizer = torch.optim.AdamW(trained, lr=1e-3, weight_decay=0.01)
        loss(model, stacked(scene))[0].backward()
        torch.nn.utils.clip_grad_norm_(trained, 1.0)
        optimizer.step()
        with torch.no_grad():
            result[f"loss_after_{stage}"] = loss(model, stacked(scene))[0].item()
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
        print("wrote", len(result["voxels"]) // (SEMANTIC + 6), len(result["updated"]) // (SEMANTIC + 6),
              result["loss"], result["loss_after_alignment"], result["loss_after_finetuning"])
        return
    with open(FIXTURE, encoding="utf-8") as f:
        compare(json.load(f), result)
    print("The fixture matches.")


if __name__ == "__main__":
    main()
