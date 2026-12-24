"""Rebuild the CPU mPLUG-DocOwl single-page decoder fixture.

The 2023 model is described at https://arxiv.org/abs/2307.02499 .
The bridge follows X-PLUG/mPLUG-Owl revision 0f3068f, mPLUG-Owl/mplug_owl/
modeling_mplug_owl.py, MplugOwlVisualAbstractorAttention through
MplugOwlVisualAbstractorModel. The corresponding media span in
processing_mplug_owl.py is 65. DocOwl uses one grid and has no UReader crops.
CLIP and LLaMA use Transformers 5.24.1, PyTorch 2.14.1, float64 on CPU.
The synthetic parameter rule is shared with MPLUGDocOwlPaperTests. No downloads.
"""
import argparse
import json
import math
from unittest.mock import patch
from pathlib import Path

import torch
import torch.nn.functional as F
from transformers import CLIPVisionConfig, CLIPVisionModel, LlamaConfig, LlamaForCausalLM
from transformers.models.llama.modeling_llama import LlamaRMSNorm, LlamaRotaryEmbedding


def parameter(name, *shape):
    key = sum((i + 1) * ord(c) for i, c in enumerate(name))
    values = torch.arange(math.prod(shape), dtype=torch.float64)
    values = ((values.square() + 71 * values + key) % 509 - 254) / 1400
    if "norm" in name and name.endswith("weight"):
        values += 1
    return values.reshape(shape)


def fill(model, prefix=""):
    for key, parameter_tensor in model.named_parameters():
        parameter_tensor.copy_(parameter(prefix + key, *parameter_tensor.shape))


def abstractor(features, intermediate=32, offset=None, weight=parameter):
    prefix = "abstractor.encoder.layers.0.crossattention."

    def norm(x, key, eps=1e-5):
        width = x.shape[-1]
        return F.layer_norm(x, (width,), weight(prefix + key + ".weight", width),
                            weight(prefix + key + ".bias", width), eps)

    def linear(x, name, width=8):
        return F.linear(x, weight(prefix + name + ".weight", width, x.shape[-1]),
                        weight(prefix + name + ".bias", width))

    def heads(x):
        return x.reshape(1, -1, 2, 4).transpose(1, 2)

    q = norm(weight("query_tokens", 1, 64, 8), "norm1")
    kv = torch.cat((q, norm(features, "normk")), dim=1)
    h = F.scaled_dot_product_attention(heads(linear(q, "attention.query")),
                                       heads(linear(kv, "attention.key")),
                                       heads(linear(kv, "attention.value")))
    residual = q + linear(h.transpose(1, 2).reshape(1, 64, 8), "output.out_proj")
    x = norm(residual, "output.norm2")
    gate = F.silu(linear(x, "output.mlp.w1", intermediate)) * linear(x, "output.mlp.w3", intermediate)
    y = residual + linear(norm(gate, "output.mlp.ffn_ln", 1e-6), "output.mlp.w2")
    if offset is not None:
        y = y + offset
    z = F.linear(y, weight("abstractor.visual_fc.weight", 8, 8), weight("abstractor.visual_fc.bias", 8))
    return torch.cat((z, weight("abstractor.vit_eos", 1, 1, 8)), dim=1)


# The reference normally downcasts rotary positions, RMS normalization, and
# attention probabilities to float32. Keep the same formulas in double precision
# for comparison against the C# double implementation. Restore each method on exit.
def rms(layer, x):
    return F.rms_norm(x, (x.shape[-1],), layer.weight, layer.variance_epsilon)


def rotary(layer, x, position_ids):
    width = 2 * layer.inv_freq.numel()
    inv = 10000.0 ** (-torch.arange(0, width, 2, dtype=x.dtype) / width)
    angles = (position_ids[..., None] * inv).repeat(1, 1, 2)
    return angles.cos(), angles.sin()


def softmax(input, dim=None, **kwargs):
    return input.softmax(dim)


def visual_states(vision, x):
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(1, 3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(1, 3, 1, 1)
    return vision(pixel_values=(x - mean) / std).last_hidden_state


@torch.no_grad()
def networks():
    vision = CLIPVisionModel(CLIPVisionConfig(image_size=28, patch_size=14, hidden_size=8,
                             intermediate_size=32, num_hidden_layers=1, num_attention_heads=2,
                             layer_norm_eps=1e-6, hidden_act="quick_gelu", attn_implementation="eager")).double().eval()
    decoder = LlamaForCausalLM(LlamaConfig(vocab_size=32, hidden_size=8, intermediate_size=256,
                             num_hidden_layers=1, num_attention_heads=2, num_key_value_heads=2,
                             rms_norm_eps=1e-6, attn_implementation="eager")).double().eval()
    fill(vision, "vision_model.")
    fill(decoder, "language_model.")
    return vision, decoder


@torch.no_grad()
@patch.object(LlamaRMSNorm, "forward", rms)
@patch.object(LlamaRotaryEmbedding, "forward", rotary)
@patch.object(F, "softmax", softmax)
def reference(tiles=None):
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    vision, decoder = networks()
    if tiles is None:
        x = (torch.arange(3 * 28 * 28) % 256).reshape(1, 3, 28, 28) / 255
        offsets = [None]
    else:
        x, offsets = tiles()
    hidden = visual_states(vision, x)
    def encode(width):
        return torch.cat([abstractor(vision.post_layernorm(features), width, position)
                          for features, position in zip(hidden.split(1), offsets, strict=True)], dim=1)

    visual = encode(32)
    embed = decoder.get_input_embeddings()
    prefix = torch.cat((embed(torch.tensor([[1]])), visual), dim=1)
    rows = []
    # Recompute the entire sequence to check the incremental, cached implementation.
    for _ in range(3):
        logits = decoder(inputs_embeds=prefix, use_cache=False).logits[:, -1]
        rows.extend(logits.flatten().tolist())
        token = logits.argmax(-1, keepdim=True)
        if token.item() == 2:
            break
        prefix = torch.cat((prefix, embed(token)), dim=1)
    # The published base checkpoint uses a 2816-wide FFN at hidden width 1024.
    # Exercise that same 2.75 ratio for the strict checkpoint-reader test.
    released = encode(22)
    prefix = torch.cat((embed(torch.tensor([[1]])), released), dim=1)
    pretrained = decoder(inputs_embeds=prefix, use_cache=False).logits[:, -1]
    return {"visual": visual.flatten().tolist(), "logits": rows, "pretrained": pretrained.flatten().tolist()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    fixture = Path(__file__).resolve().parents[2] / "tests/AiDotNet.Tests/NeuralNetworks/ReferenceData/mplug_docowl_reference.json"
    result = reference()
    if args.write:
        fixture.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    else:
        expected = json.loads(fixture.read_text(encoding="utf-8"))
        for key, actual in result.items():
            torch.testing.assert_close(torch.tensor(actual), torch.tensor(expected[key]), atol=1e-10, rtol=0)
