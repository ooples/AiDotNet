"""BLIP-2's Q-Former and OPT from Hugging Face transformers (Apache-2.0), at a small size, float64 on CPU.

Q-Former: Blip2QFormerModel with its queries alone, with text beside them, with padding, and InstructBLIP's text alone; and the
UniLM mask with which LAVIS writes captions, given as a three-dimensional mask. OPT: OPTForCausalLM on input embeddings with a
padded row, and its loss. Weights are the synthetic ones of glamm_reference, by name.
Default: verify; --write: regenerate tests/AiDotNet.Tests/VisionLanguage/ReferenceData/qformer_opt_reference.json.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glamm_reference  # noqa: E402
import llama_reference  # noqa: E402
from three_d_graph_llm_reference import compare, noise  # noqa: E402

FIXTURE = "tests/AiDotNet.Tests/VisionLanguage/ReferenceData/qformer_opt_reference.json"
TEXT = [[5, 9, 2, 7, 11], [3, 8, 1, 0, 0]]
MASK = [[1, 1, 1, 1, 1], [1, 1, 1, 0, 0]]


def fill(module, prefix=""):
    import torch
    with torch.no_grad():
        for name, p in module.named_parameters():
            p.copy_(torch.tensor(glamm_reference.synthetic(prefix + name, list(p.shape)), dtype=torch.float64).reshape(p.shape))
    return module.double().eval()


def qformer():
    import torch
    from transformers import Blip2QFormerConfig, Blip2QFormerModel
    from transformers.models.blip_2.modeling_blip_2 import Blip2TextEmbeddings
    config = Blip2QFormerConfig(vocab_size=20, hidden_size=16, num_hidden_layers=3, num_attention_heads=4, intermediate_size=24,
                                max_position_embeddings=12, cross_attention_frequency=2, encoder_hidden_size=10,
                                use_qformer_text_input=True, attn_implementation="eager")
    model = fill(Blip2QFormerModel(config))
    embeddings = fill(Blip2TextEmbeddings(config), "embeddings.")
    queries = torch.tensor(glamm_reference.synthetic("query_tokens", [1, 4, 16]), dtype=torch.float64).reshape(1, 4, 16).expand(2, -1, -1)
    features = noise("features", 2, 6 * 10).reshape(2, 6, 10) - 0.5
    ids, padding = torch.tensor(TEXT), torch.tensor(MASK)
    both = torch.cat([torch.ones(2, 4, dtype=torch.long), padding], 1)

    def run(x, count, mask=None, reads=None):
        return model(query_embeds=x, query_length=count, attention_mask=mask, encoder_hidden_states=features,
                     encoder_attention_mask=reads).last_hidden_state.flatten().tolist()

    with_text = embeddings(input_ids=ids, query_embeds=queries)
    # UniLM: the queries see each other, a token sees them and the tokens up to itself.
    order = torch.arange(9)
    allowed = (order[None] < 4) | ((order[:, None] >= 4) & (order[None] <= order[:, None]))
    writing = allowed[None, None] & both[:, None, None, :].bool()
    blocked = torch.where(writing, 0.0, torch.finfo(torch.float64).min)
    return {
        "queries": run(queries, 4), "with_text": run(with_text, 4, both),
        "masked_features": run(queries, 4, None, torch.tensor([[1, 1, 1, 1, 1, 1], [1, 1, 0, 0, 1, 1]])),
        "text": run(embeddings(input_ids=ids), 0, padding), "writing": run(with_text, 4, blocked),
    }


def opt():
    import torch
    from transformers import OPTConfig, OPTForCausalLM
    config = OPTConfig(vocab_size=30, hidden_size=16, num_hidden_layers=2, num_attention_heads=4, ffn_dim=24, max_position_embeddings=14,
                       word_embed_proj_dim=16, dropout=0.0, attn_implementation="eager")
    model = fill(OPTForCausalLM(config))
    x = noise("opt", 2, 7 * 16).reshape(2, 7, 16) - 0.5
    # The first row has padding after its first token, which OPT's positions skip.
    mask = torch.tensor([[1, 0, 0, 1, 1, 1, 1], [1, 1, 1, 1, 1, 1, 1]])
    labels = torch.tensor([[-100, -100, -100, 4, 9, 12, 2], [-100, 3, 17, 21, 4, 4, 2]])
    out = model(inputs_embeds=x, attention_mask=mask, labels=labels)
    names = ["model.decoder.embed_positions.weight", "model.decoder.layers.1.fc1.weight", "model.decoder.layers.0.self_attn.out_proj.bias"]
    grads = torch.autograd.grad(out.loss, [dict(model.named_parameters())[n] for n in names])
    return {"logits": out.logits[1].flatten().tolist(), "padded_logits": out.logits[0, 3:].flatten().tolist(), "loss": out.loss.item(),
            "gradient_norms": [g.norm().item() for g in grads]}


def compute():
    import torch
    torch.set_default_dtype(torch.float64)
    llama_reference.patch_float64()
    return {"qformer": qformer(), "opt": opt()}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    write = parser.parse_args().write
    result = compute()
    if write:
        os.makedirs(os.path.dirname(FIXTURE), exist_ok=True)
        with open(FIXTURE, "w", encoding="utf-8", newline="\n") as f:
            json.dump(result, f)
            f.write("\n")
        print("wrote", {k: len(v) for k, v in result["qformer"].items()}, result["opt"]["loss"], result["opt"]["gradient_norms"])
        return
    with open(FIXTURE, encoding="utf-8") as f:
        expected = json.load(f)
    for part in expected:
        compare(expected[part], result[part])
    print("The fixture matches.")


if __name__ == "__main__":
    main()
