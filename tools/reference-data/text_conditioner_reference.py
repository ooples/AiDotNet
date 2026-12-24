"""CLIP, SigLIP and T5 text encoder references: Hugging Face transformers, run in float64 on CPU.

Six small random models, state dict recorded, over the same padded ids:
  clip_quick  CLIPTextModelWithProjection, quick GELU, legacy eos_token_id 2 (OpenAI's ViT-L/14 configuration)
  clip_gelu   CLIPTextModelWithProjection, exact GELU, a real eos_token_id, other epsilon and feed-forward width (OpenCLIP)
  siglip      SiglipTextModel, tanh GELU, no causal mask, a head with bias over the last position
  t5_v11      T5EncoderModel, gated GELU, heads * d_kv != d_model (T5 v1.1)
  t5_v10      T5EncoderModel, ReLU, 8 buckets and maximum distance 6 (original T5)
  t5_wide     T5EncoderModel wider than two CLIP encoders together, for the sd3 case

sd3 is diffusers' StableDiffusion3Pipeline.encode_prompt over clip_quick, clip_gelu and t5_wide, with and without T5.
flux is diffusers' FluxPipeline.encode_prompt over clip_quick without its projection, and t5_wide.

Each records the output without and with an attention mask, CLIP's and SigLIP's hidden states and pooled output, and
one SGD step (lr 0.05) on the loss mean((output - target)^2), plus mean(pooled^2) where there is one: loss, every gradient, every updated weight, loss after.
transformers softmaxes attention and T5 computes its norms in float32 even in a float64 model; both are patched to float64,
as the C# side computes them.
Default: verify; --write: regenerate tests/AiDotNet.Tests/NeuralNetworks/ReferenceData/text_conditioner_reference.json, and
text_conditioner_t5_v10.bin, that model's float32 state dict as torch.save writes it (T5 v1.1 is published in that form only).
"""
import argparse
import json
import math
import os
import sys

FIXTURE = "tests/AiDotNet.Tests/NeuralNetworks/ReferenceData/text_conditioner_reference.json"
BIN_FIXTURE = "tests/AiDotNet.Tests/NeuralNetworks/ReferenceData/text_conditioner_t5_v10.bin"
LEARNING_RATE = 0.05


def patch_float64():
    import torch
    import transformers.models.clip.modeling_clip as clip
    import transformers.models.t5.modeling_t5 as t5

    original = torch.nn.functional.softmax

    def softmax(input, dim=None, dtype=None, **kwargs):
        return original(input, dim=dim)

    torch.nn.functional.softmax = softmax
    clip.nn.functional.softmax = softmax
    t5.nn.functional.softmax = softmax

    def forward(self, x):
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)

    t5.T5LayerNorm.forward = forward


def flat(t):
    return t.detach().flatten().tolist()


def randomize(model, generator):
    """Unit norms and zero biases would hide wiring mistakes."""
    import torch
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("bias"):
                p.copy_(0.05 * torch.randn(p.shape, generator=generator))
            elif "norm" in name:
                p.copy_(1 + 0.1 * torch.randn(p.shape, generator=generator))
            else:
                p.copy_(0.2 * torch.randn(p.shape, generator=generator))


def record(model, ids, mask, pooled_name, generator):
    import torch
    state = {k: flat(v) for k, v in model.state_dict().items() if not k.endswith("position_ids")}
    shapes = {k: list(v.shape) for k, v in model.state_dict().items() if k in state}
    config = {k: v for k, v in model.config.to_dict().items() if isinstance(v, (int, float, str)) and not k.startswith("_")}
    result = {"state": state, "shapes": shapes, "config": config, "ids": ids.flatten().tolist(), "shape": list(ids.shape), "mask": mask.flatten().tolist()}
    with torch.no_grad():
        plain = model(input_ids=ids, output_hidden_states=True)
        masked = model(input_ids=ids, attention_mask=mask)
    result["output"] = flat(plain.last_hidden_state)
    result["masked"] = flat(masked.last_hidden_state)
    if pooled_name:
        result["pooled"] = flat(getattr(plain, pooled_name))
        result["hidden_states"] = [flat(h) for h in plain.hidden_states]
    target = torch.randn(plain.last_hidden_state.shape, generator=generator)
    result["target"] = flat(target)

    def loss_of():
        output = model(input_ids=ids)
        loss = ((output.last_hidden_state - target) ** 2).mean()
        return loss + (getattr(output, pooled_name) ** 2).mean() if pooled_name else loss

    model.zero_grad()
    loss = loss_of()
    loss.backward()
    gradients, updated = {}, {}
    with torch.no_grad():
        for name, p in model.named_parameters():
            gradients[name] = flat(p.grad)
            p -= LEARNING_RATE * p.grad
            updated[name] = flat(p)
        result.update(loss=loss.item(), gradients=gradients, updated=updated, loss_after=loss_of().item())
    return result


def stable_diffusion_3(clip_l, clip_g, t5):
    """The pipeline's own encode_prompt; its tokenizers return fixed ids, which the fixture records."""
    import types
    import torch
    from diffusers import StableDiffusion3Pipeline as Pipeline
    ids = {
        "clip_l": torch.tensor([[14, 3, 7, 15, 15, 15, 15, 15, 15], [14, 5, 9, 2, 6, 15, 15, 15, 15]]),
        "clip_g": torch.tensor([[14, 3, 7, 15, 0, 0, 0, 0, 0], [14, 5, 9, 2, 6, 15, 0, 0, 0]]),
        "t5": torch.tensor([[4, 9, 3, 12, 7, 5, 8, 1, 0, 0], [6, 2, 11, 1, 0, 0, 0, 0, 0, 0]]),
    }

    class Encoder(Pipeline):
        def __init__(self, text_encoder_3):
            for name, value in dict(
                text_encoder=clip_l, text_encoder_2=clip_g, text_encoder_3=text_encoder_3, tokenizer_max_length=9,
                transformer=types.SimpleNamespace(config=types.SimpleNamespace(joint_attention_dim=t5.config.d_model)),
                **{n: (lambda *_, key=key, **__: types.SimpleNamespace(input_ids=ids[key]))
                   for n, key in (("tokenizer", "clip_l"), ("tokenizer_2", "clip_g"), ("tokenizer_3", "t5"))},
            ).items():
                object.__setattr__(self, name, value)

    result = {name: value.flatten().tolist() for name, value in ids.items()}
    for suffix, encoder in (("", t5), ("_without_t5", None)):
        with torch.no_grad():
            sequence, _, pooled, _ = Encoder(encoder).encode_prompt(
                ["a", "b"], None, None, device=torch.device("cpu"), do_classifier_free_guidance=False, max_sequence_length=10)
        result["sequence" + suffix] = flat(sequence)
        result["shape" + suffix] = list(sequence.shape)
        result["pooled" + suffix] = flat(pooled)
    return result


def flux(clip, t5):
    """The pipeline's own encode_prompt with fixed ids. Its CLIP is the text model without the projection."""
    import types
    import torch
    from diffusers import FluxPipeline
    from transformers import CLIPTextModel
    ids = {
        "clip": torch.tensor([[14, 3, 7, 15, 15, 15, 15, 15, 15], [14, 5, 9, 2, 6, 15, 15, 15, 15]]),
        "t5": torch.tensor([[4, 9, 3, 12, 7, 5, 8, 1, 0, 0], [6, 2, 11, 1, 0, 0, 0, 0, 0, 0]]),
    }
    plain = CLIPTextModel(clip.config).double().eval()
    plain.load_state_dict({k.removeprefix("text_model."): v for k, v in clip.state_dict().items() if not k.startswith("text_projection")})

    class Encoder(FluxPipeline):
        def maybe_convert_prompt(self, prompt, tokenizer):
            return prompt

        def __init__(self):
            for name, value in dict(
                text_encoder=plain, text_encoder_2=t5, tokenizer_max_length=9,
                **{n: (lambda *_, key=key, **__: types.SimpleNamespace(input_ids=ids[key]))
                   for n, key in (("tokenizer", "clip"), ("tokenizer_2", "t5"))},
            ).items():
                object.__setattr__(self, name, value)

    with torch.no_grad():
        sequence, pooled, _ = Encoder().encode_prompt(["a", "b"], device=torch.device("cpu"), max_sequence_length=10)
    return {**{name: value.flatten().tolist() for name, value in ids.items()}, "sequence": flat(sequence), "pooled": flat(pooled)}


def compute():
    import torch
    from transformers import CLIPTextConfig, CLIPTextModelWithProjection, SiglipTextConfig, SiglipTextModel, T5Config, T5EncoderModel
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(4)
    patch_float64()
    generator = torch.Generator().manual_seed(29)
    result, models = {}, {}
    # The end token is the largest id; the padding after it repeats it (row 0) or is id 0 (row 1), so that pooling the last
    # position, or the last end token, gives another answer.
    clip_ids = torch.tensor([[14, 3, 7, 15, 15, 15, 15], [14, 5, 9, 2, 6, 15, 0]])
    clip_mask = torch.tensor([[1, 1, 1, 1, 0, 0, 0], [1, 1, 1, 1, 1, 1, 0]])
    common = dict(vocab_size=16, hidden_size=12, num_hidden_layers=2, num_attention_heads=3, max_position_embeddings=9,
                  bos_token_id=14, pad_token_id=0, attn_implementation="eager")
    for name, extra in (
        ("clip_quick", dict(hidden_act="quick_gelu", eos_token_id=2, intermediate_size=48, projection_dim=12)),
        ("clip_gelu", dict(hidden_act="gelu", eos_token_id=15, intermediate_size=20, projection_dim=5, layer_norm_eps=1e-3)),
    ):
        config = CLIPTextConfig(**common, **extra)
        model = CLIPTextModelWithProjection(config).double().eval()
        randomize(model, generator)
        result[name] = record(model, clip_ids, clip_mask, "text_embeds", generator)
        models[name] = model

    config = SiglipTextConfig(**{k: v for k, v in common.items() if k not in ("bos_token_id", "pad_token_id")},
                              hidden_act="gelu_pytorch_tanh", intermediate_size=20, projection_size=5)
    model = SiglipTextModel(config).double().eval()
    randomize(model, generator)
    result["siglip"] = record(model, clip_ids, clip_mask, "pooler_output", generator)

    t5_ids = torch.tensor([[4, 9, 3, 12, 7, 5, 8, 1, 0, 0], [6, 2, 11, 1, 0, 0, 0, 0, 0, 0]])
    t5_mask = (t5_ids != 0).long()
    for name, extra in (
        ("t5_v11", dict(d_model=12, d_ff=20, d_kv=5, num_heads=3, feed_forward_proj="gated-gelu",
                        relative_attention_num_buckets=32, relative_attention_max_distance=128)),
        ("t5_v10", dict(d_model=8, d_ff=16, d_kv=4, num_heads=2, feed_forward_proj="relu", layer_norm_epsilon=1e-3,
                        relative_attention_num_buckets=8, relative_attention_max_distance=6)),
        ("t5_wide", dict(d_model=28, d_ff=16, d_kv=4, num_heads=2, feed_forward_proj="gated-gelu",
                         relative_attention_num_buckets=32, relative_attention_max_distance=128)),
    ):
        config = T5Config(vocab_size=16, num_layers=2, dropout_rate=0.1, **extra)
        model = T5EncoderModel(config).double().eval()
        randomize(model, generator)
        result[name] = record(model, t5_ids, t5_mask, None, generator)
        models[name] = model
    # record takes a training step; go back to the weights it recorded.
    for name, model in models.items():
        shapes = result[name]["shapes"]
        model.load_state_dict({k: torch.tensor(v).reshape(shapes[k]) for k, v in result[name]["state"].items()}, strict=False)
    result["sd3"] = stable_diffusion_3(models["clip_quick"], models["clip_gelu"], models["t5_wide"])
    result["flux"] = flux(models["clip_quick"], models["t5_wide"])
    return result


def differs(a, b):
    if isinstance(a, dict):
        return a.keys() != b.keys() or any(differs(a[k], b[k]) for k in a)
    if isinstance(a, (str, bool)):
        return a != b
    if isinstance(a, list):
        return len(a) != len(b) or any(differs(x, y) for x, y in zip(a, b))
    return not math.isfinite(a) or not math.isfinite(b) or abs(a - b) > 1e-10


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = compute()
    if args.write:
        os.makedirs(os.path.dirname(FIXTURE), exist_ok=True)
        with open(FIXTURE, "w", encoding="utf-8", newline="\n") as f:
            json.dump(result, f)
        import torch
        state = result["t5_v10"]["state"]
        torch.save({k: torch.tensor(v, dtype=torch.float32).reshape(result["t5_v10"]["shapes"][k]) for k, v in state.items()}, BIN_FIXTURE)
        print("wrote", {k: (v["loss"], v["loss_after"]) for k, v in result.items() if "loss" in v})
        return
    with open(FIXTURE, encoding="utf-8") as f:
        bad = differs(json.load(f), result)
    print("fixture differs" if bad else "fixture matches")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
