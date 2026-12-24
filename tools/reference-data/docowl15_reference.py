"""Reproduce DocOwl 1.5's visual reducer and modality-adaptive decoder on CPU.

Reference: X-PLUG/mPLUG-DocOwl revision f91a7685, DocOwl1.5/mplug_docowl/model/
visual_encoder.py (MplugDocOwlHReducerModel), modeling_llama2.py (MultiwayNetwork),
modeling_mplug_docowl.py (causal loss on unmasked labels). See also arXiv:2403.12895.
PyTorch 2.14.1 and Transformers 5.24.1. Use real conv2d and indexed modality dispatch.
Use double-precision attention, norms and rotary positions throughout, removing
float32 casts for this comparison. Check one explicit SGD step on all active
parameters. This fixture measures the numerical core only. No downloads.
"""
import argparse
import json
from pathlib import Path

import torch
from torch.nn import functional as F
from transformers import CLIPVisionConfig, CLIPVisionModel

from mplug_docowl_reference import fill, parameter
from ureader_reference import parameter_order, render


def layout():
    # Public parameter order for the shared CLIP stack, then the reducer, LLaMA
    # text branch and each decoder block's additional image-specific tensors.
    for name in parameter_order():
        if not name.startswith("vision_model."):
            break
        yield "model." + name
    for layer in ("reducer_before.0", "reducer", "visual_fc"):
        for part in ("weight", "bias"):
            yield f"model.vision2text.{layer}.{part}"
    yield "model.vision2text.vit_eos"
    yield "model.embed_tokens.weight"
    for index in range(2):
        for part in ("input_layernorm.multiway.0", "self_attn.q_proj", "self_attn.k_proj.multiway.0",
                     "self_attn.v_proj.multiway.0", "self_attn.o_proj", "post_attention_layernorm.multiway.0",
                     "mlp.gate_proj", "mlp.up_proj", "mlp.down_proj"):
            yield f"model.layers.{index}.{part}.weight"
    yield "model.norm.weight"
    yield "lm_head.weight"
    for index in range(2):
        for part in ("input_layernorm", "self_attn.k_proj", "self_attn.v_proj", "post_attention_layernorm"):
            yield f"model.layers.{index}.{part}.multiway.1.weight"


def reference():
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    clip = CLIPVisionModel(CLIPVisionConfig(image_size=56, patch_size=14, hidden_size=4, intermediate_size=16,
                           num_hidden_layers=1, num_attention_heads=2, layer_norm_eps=1e-6,
                           hidden_act="quick_gelu", attn_implementation="eager")).double().eval()
    with torch.no_grad():
        fill(clip, "model.vision_model.")
    params = {"model.vision_model." + k: v for k, v in clip.named_parameters()}

    def weight(name, *shape):
        if name not in params:
            params[name] = torch.nn.Parameter(parameter(name, *shape))
        return params[name]

    def reduce(pixels):
        states = clip.post_layernorm(clip(pixel_values=pixels).last_hidden_state)[:, 1:]
        patches = states.transpose(1, 2).reshape(2, 4, 4, 4)
        name = "model.vision2text."

        def conv(x, key, channels):
            return F.conv2d(x, weight(name + key + ".weight", channels, 4, 1, 4),
                            weight(name + key + ".bias", channels), stride=(1, 4))

        hidden = F.gelu(conv(patches, "reducer_before.0", 16))
        # Channel order X,D, unfold X horizontally before reducing again.
        reordered = hidden.reshape(2, 4, 4, 4, 1).permute(0, 2, 3, 4, 1).reshape(2, 4, 4, 4)
        rows = conv(reordered, "reducer", 4).flatten(2).transpose(1, 2)
        projected = F.linear(rows, weight(name + "visual_fc.weight", 8, 4), weight(name + "visual_fc.bias", 8))
        return torch.cat((projected, weight(name + "vit_eos", 1, 1, 8).expand(2, 1, 8)), dim=1)

    def layer(states, image, index):
        prefix = f"model.layers.{index}."

        def projection(x, key, width=8):
            return F.linear(x, weight(prefix + key + ".weight", width, x.shape[-1]))

        def adaptive(x, key):
            result = torch.empty_like(x)
            for branch in (0, 1):
                selected = image == branch
                name = key + f".multiway.{branch}"
                if "layernorm" in key:
                    result[selected] = F.rms_norm(x[selected], (8,), weight(prefix + name + ".weight", 8), 1e-6)
                else:
                    result[selected] = projection(x[selected], name)
            return result

        def heads(x):
            return x.reshape(2, -1, 2, 4).transpose(1, 2)

        def rotate(x):
            angles = torch.outer(torch.arange(x.shape[2], dtype=x.dtype), torch.tensor([1.0, 0.01])).repeat(1, 2)
            return x * angles.cos() + torch.cat((-x[..., 2:], x[..., :2]), dim=-1) * angles.sin()

        h = adaptive(states, "input_layernorm")
        q = rotate(heads(projection(h, "self_attn.q_proj")))
        k = rotate(heads(adaptive(h, "self_attn.k_proj")))
        v = heads(adaptive(h, "self_attn.v_proj"))
        attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
        residual = states + projection(attn.transpose(1, 2).reshape_as(h), "self_attn.o_proj")
        h = adaptive(residual, "post_attention_layernorm")
        gated = F.silu(projection(h, "mlp.gate_proj", 16)) * projection(h, "mlp.up_proj", 16)
        return residual + projection(gated, "mlp.down_proj")

    def forward():
        pixels = (torch.arange(2 * 3 * 56 * 56) % 257).reshape(2, 3, 56, 56) / 128 - 1
        visual = reduce(pixels)
        text = F.embedding(torch.tensor([[1, 4, 7, 10], [1, 3, 8, 11]]), weight("model.embed_tokens.weight", 32, 8))
        image = torch.zeros(2, 9, dtype=torch.bool)
        image[0, 1:6] = True
        image[1, 2:7] = True
        x = torch.stack([torch.cat((text[i, :n], visual[i], text[i, n:])) for i, n in enumerate((1, 2))])
        for i in range(2):
            x = layer(x, image, i)
        hidden = F.rms_norm(x, (8,), weight("model.norm.weight", 8), 1e-6)
        return visual, F.linear(hidden, weight("lm_head.weight", 32, 8))

    images, scores = forward()
    keys = list(layout())
    assert set(keys) == set(params) and len(keys) == len(params)

    def flatten(gradient):
        flat = []
        for key in keys:
            value = params[key].grad if gradient else params[key].detach()
            if value.ndim == 4:
                value = value.flatten(1).T
            elif value.ndim == 2 and key not in ("model.embed_tokens.weight", "model.vision_model.embeddings.position_embedding.weight"):
                value = value.T
            flat.extend(value.flatten().tolist())
        return flat

    optimizer = torch.optim.SGD(params.values(), lr=0.001)
    labels = torch.full((2, 9), -100)
    labels[:, 7:] = torch.tensor([[7, 10], [8, 11]])
    loss = F.cross_entropy(scores[:, :-1].reshape(-1, 32), labels[:, 1:].reshape(-1))
    loss.backward()
    gradients = flatten(gradient=True)
    optimizer.step()
    with torch.no_grad():
        trained = forward()[1]
    return {"visual": images.detach().flatten().tolist(), "logits": scores.detach().flatten().tolist(),
            "loss": [loss.item()], "gradients": gradients, "updated": flatten(gradient=False),
            "trained": trained.flatten().tolist()}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    fixture = Path(__file__).resolve().parents[2] / "tests/AiDotNet.Tests/NeuralNetworks/ReferenceData/docowl15_reference.json"
    result = reference()
    if parser.parse_args().write:
        fixture.write_text(render(result), encoding="utf-8")
    else:
        expected = json.loads(fixture.read_text(encoding="utf-8"))
        for key, actual in result.items():
            torch.testing.assert_close(torch.tensor(actual), torch.tensor(expected[key]), atol=1e-10, rtol=0)
