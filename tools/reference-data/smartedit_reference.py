"""SmartEdit's language path: the official TencentARC/SmartEdit code (Apache-2.0) at a65f1262dfcba68c138ea95fe9936df1bd2c111d,
with Hugging Face's CLIP and LLaMA, which that code builds on.

The official model file cannot be built small: it loads bert-base-uncased, Stable Diffusion and LLaVA in its constructor.
So the parts are built here from the official classes and put together as DS_SmartEdit_model.py's inference and forward do:
CLIP's second-to-last layer, LLaVA's linear projector, LLaMA with LoRA branches on the query and value projections, the
QFormer (model/LLMSD_QFormerv01.py) and the interaction module (model/two_way_transformer.py). Weights are float32 values run
in float64.

The fixture records the state dict with the official names, the image features, the states of the image tokens when the
model writes no words, a finished answer's image states and summed cross-entropy, what the denoiser reads from them, and
gradients of one scalar over all outputs for four parameters.

Usage: python smartedit_reference.py --repo <SmartEdit checkout> [--write]
Needs torch and transformers. Default: verify; --write: regenerate
tests/AiDotNet.Tests/ComputerVision/ReferenceData/smartedit_reference.json.
"""
import argparse
import json
import math
import os
import sys

FIXTURE = "tests/AiDotNet.Tests/ComputerVision/ReferenceData/smartedit_reference.json"
VOCABULARY, IMAGE_TOKENS, VISION, HIDDEN, QUERY, QUERIES, RANK, ALPHA = 20, 4, 16, 16, 8, 5, 2, 3.0
BEFORE, AFTER = [1, 5, VOCABULARY, 7, VOCABULARY + 1], [VOCABULARY + 2, 3, 4]
FIRST = VOCABULARY + 3
ANSWER = [6, 9] + list(range(FIRST, FIRST + IMAGE_TOKENS)) + [2]


def compute(repo):
    import torch
    import torch.nn.functional as F
    import transformers
    import transformers.modeling_utils as modeling
    import transformers.pytorch_utils as utils
    from transformers import BertConfig, CLIPVisionConfig, CLIPVisionModel, LlamaConfig, LlamaForCausalLM
    # The official QFormer imports helpers that newer transformers versions moved or removed; none of them runs here.
    for name in ("apply_chunking_to_forward", "find_pruneable_heads_and_indices", "prune_linear_layer"):
        if not hasattr(modeling, name):
            setattr(modeling, name, getattr(utils, name, None))
    if modeling.apply_chunking_to_forward is None:
        modeling.apply_chunking_to_forward = lambda forward, size, dim, *inputs: forward(*inputs)
    sys.path.insert(0, os.path.abspath(repo))
    from model.LLMSD_QFormerv01 import BertEmbeddings, BertEncoder
    from model.two_way_transformer import PositionEmbeddingRandom, TwoWayTransformer

    torch.set_default_dtype(torch.float64)
    # The same formulas without Hugging Face's casts to float32: "sdpa" attention for CLIP and LLaMA (the "eager" code
    # rounds the softmax), LLaMA's normalization and its rotary angles.
    from transformers.models.llama import modeling_llama as llama_code
    llama_code.LlamaRMSNorm.forward = lambda self, x: self.weight * x * torch.rsqrt(
        x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)

    def rotary(self, x, position_ids):
        width = HIDDEN // 2
        angles = position_ids[:, :, None].double() / 10000.0 ** (torch.arange(0, width, 2).double() / width)
        angles = torch.cat((angles, angles), dim=-1)
        return angles.cos(), angles.sin()

    llama_code.LlamaRotaryEmbedding.forward = rotary
    torch.manual_seed(3)
    clip = CLIPVisionModel(CLIPVisionConfig(hidden_size=VISION, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2,
                                            image_size=28, patch_size=14, attn_implementation="sdpa"))
    llama = LlamaForCausalLM(LlamaConfig(vocab_size=VOCABULARY + 3 + IMAGE_TOKENS, hidden_size=HIDDEN, intermediate_size=24,
                                         num_hidden_layers=2, num_attention_heads=2, num_key_value_heads=2, rms_norm_eps=1e-6,
                                         tie_word_embeddings=False, attn_implementation="sdpa"))
    projector = torch.nn.Linear(VISION, HIDDEN)
    config = BertConfig(hidden_size=QUERY, num_hidden_layers=3, num_attention_heads=2, intermediate_size=4 * QUERY,
                        attn_implementation="eager")
    config.encoder_width, config.add_cross_attention, config.cross_attention_freq, config.query_length = HIDDEN, True, 2, QUERIES
    embeddings, encoder = BertEmbeddings(config), BertEncoder(config)
    queries = torch.nn.Parameter(0.02 * torch.randn(1, QUERIES, QUERY))
    head = torch.nn.Linear(QUERY, VISION)
    transformer = TwoWayTransformer(depth=2, embedding_dim=VISION, mlp_dim=2 * VISION, num_heads=8)
    position = PositionEmbeddingRandom(VISION // 2)
    image_out, text_out = torch.nn.Conv2d(VISION, 6, 1), torch.nn.Linear(VISION, QUERY)
    parts = [clip, llama, projector, embeddings, encoder, head, transformer, position, image_out, text_out]
    with torch.no_grad():
        for tensor in [p for m in parts for p in list(m.parameters()) + list(m.buffers())] + [queries]:
            if tensor.is_floating_point():
                tensor.copy_(tensor.float().double())
    for m in parts:
        m.eval()

    # peft's LoRA: the frozen projection plus alpha / r B A.
    lora = {}
    for i in range(2):
        for name in ("q_proj", "v_proj"):
            a = torch.nn.Parameter((0.3 * torch.randn(RANK, HIDDEN)).float().double())
            b = torch.nn.Parameter((0.3 * torch.randn(HIDDEN, RANK)).float().double())
            lora[f"model.layers.{i}.self_attn.{name}"] = (a, b)
            module = getattr(llama.model.layers[i].self_attn, name)
            module.register_forward_hook(lambda _, args, out, a=a, b=b: out + ALPHA / RANK * args[0] @ a.T @ b.T)

    clip_state = {k if k.startswith("vision_model.") else "vision_model." + k: v for k, v in clip.state_dict().items()}
    state = {"vision_tower.vision_tower." + k: v for k, v in clip_state.items() if "position_ids" not in k}
    state.update({"mm_projector." + k: v for k, v in projector.state_dict().items()})
    state.update({k: v for k, v in llama.state_dict().items() if "rotary" not in k})
    for name, (a, b) in lora.items():
        state[name + ".lora_A.weight"], state[name + ".lora_B.weight"] = a, b
    state["sd_query_tokens"] = queries
    state.update({"sd_qformer.embeddings." + k: v for k, v in embeddings.state_dict().items() if k.startswith("LayerNorm")})
    unused = (".output.dense", ".output.LayerNorm", ".intermediate.")
    state.update({"sd_qformer.encoder." + k: v for k, v in encoder.state_dict().items()
                  if "attention" in k or not any(u in k for u in unused)})
    state.update({"modulate_head." + k: v for k, v in head.state_dict().items()})
    state.update({"modulate_transformer." + k: v for k, v in transformer.state_dict().items()})
    state.update({"pe_layer." + k: v for k, v in position.state_dict().items()})
    state.update({"dimension_reduction_head_zeroconv." + k: v for k, v in image_out.state_dict().items()})
    state.update({"dimension_reduction_head_qformer_out." + k: v for k, v in text_out.state_dict().items()})
    state["null_text_embeddings"] = torch.randn(1, QUERIES, QUERY).float().double()

    image = torch.randn(1, 3, 28, 28).float().double()
    hidden = clip(image, output_hidden_states=True).hidden_states
    features = hidden[-2][:, 1:].detach()

    def words(ids):
        return llama.model.embed_tokens(torch.tensor([ids]))

    def read(after):
        return llama.model(inputs_embeds=torch.cat([words(BEFORE), projector(features), words(after)], 1)).last_hidden_state

    def guide(states):
        x = embeddings(query_embeds=queries)
        output = encoder(x, attention_mask=None, head_mask=[None] * 3, encoder_hidden_states=states, encoder_attention_mask=None,
                         return_dict=True, query_length=QUERIES).last_hidden_state
        grid = features.permute(0, 2, 1).reshape(1, VISION, 2, 2)
        text, picture = transformer(grid, position((2, 2)).unsqueeze(0), head(output))
        picture = picture.transpose(1, 2).view(1, VISION, 2, 2)
        picture = image_out(F.interpolate(picture, size=(4, 4), mode="bilinear", align_corners=False))
        return output + 0.5 * text_out(text), picture

    silent = read(AFTER + list(range(FIRST, FIRST + IMAGE_TOKENS)))[:, -IMAGE_TOKENS:]
    full = read(AFTER + ANSWER)
    start = len(BEFORE) + features.shape[1] + len(AFTER)
    logits = llama.lm_head(full[0, start - 1:start - 1 + len(ANSWER)])
    loss = F.cross_entropy(logits, torch.tensor(ANSWER), reduction="sum")
    offset = start + ANSWER.index(FIRST)
    states = full[:, offset:offset + IMAGE_TOKENS]
    text, picture = guide(states)
    total = loss + (text ** 2).sum() + (picture ** 2).sum()
    a, b = lora["model.layers.0.self_attn.q_proj"]
    wanted = {"sd_query_tokens": queries, "lora_a": a, "lora_b": b, "embed_tokens": llama.model.embed_tokens.weight}
    gradients = dict(zip(wanted, torch.autograd.grad(total, list(wanted.values()))))

    def flat(tensor):
        return [float(f"{v:.12g}") for v in tensor.detach().flatten().tolist()]

    return {
        "state": {k: [float(f"{v:.9g}") for v in t.detach().flatten().tolist()] for k, t in state.items()},
        "image": [float(f"{v:.9g}") for v in image.flatten().tolist()],
        "features": flat(features), "silent_states": flat(silent), "answer_states": flat(states), "answer_loss": loss.item(),
        "text": flat(text), "picture": flat(picture), "gradients": {k: flat(v) for k, v in gradients.items()},
        "torch": torch.__version__, "transformers": transformers.__version__,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--repo", required=True, help="checkout of TencentARC/SmartEdit")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    root = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    path = os.path.join(root, *FIXTURE.split("/"))
    data = compute(args.repo)
    if args.write:
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(data, handle)
        print("wrote", os.path.getsize(path), "bytes")
        return
    with open(path, encoding="utf-8") as handle:
        committed = json.load(handle)
    failures = []

    def check(name, a, b):
        if isinstance(a, dict):
            for key in a:
                check(f"{name}.{key}", a[key], b.get(key))
        elif isinstance(a, list):
            if b is None or len(a) != len(b) or any(not math.isclose(x, y, rel_tol=1e-6, abs_tol=1e-8) for x, y in zip(a, b)):
                failures.append(name)
        elif isinstance(a, float) and not math.isclose(a, b, rel_tol=1e-8):
            failures.append(name)

    check("fixture", committed, data)
    print("differs: " + ", ".join(failures) if failures else "verified")
    sys.exit(1 if failures else 0)


if __name__ == "__main__":
    main()
