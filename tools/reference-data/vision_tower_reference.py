"""Vision tower reference: the official vision transformers, run in float64 on CPU.

Small models with random weights (state dicts recorded), each on images of its own size and of another size, so the
position resize is covered too:
  clip       Hugging Face CLIPVisionModelWithProjection: class token, first norm, quick GELU, projection.
  siglip     Hugging Face SiglipVisionModel: patch positions, tanh GELU, the attention-pooling head.
  vit        timm VisionTransformer: one projection for query, key and value.
  dinov2     Hugging Face Dinov2Model with masked patches: layer scale, bicubic positions.
  dinov2reg  Hugging Face Dinov2WithRegistersModel, gated feed-forward: antialiased bicubic positions.
  eva02      timm Eva as EVA-02 builds it: indexed rotary positions, a gated feed-forward block with a norm, no key bias.
  dinov3     Hugging Face DINOv3ViTModel, gated feed-forward: rotary positions, registers.
The reference computes some steps in float32 even in a float64 model; they are patched to float64, as the C# side does.

For each case the fixture records the tokens after the final norm, the pooled embedding, a loss over both and that loss
after one plain SGD step (lr 0.01), on both image sizes.
Default: verify; --write: regenerate tests/AiDotNet.Tests/NeuralNetworks/ReferenceData/vision_tower_reference.json.
"""
import argparse
import json
from pathlib import Path

FIXTURE = Path(__file__).resolve().parents[2] / "tests/AiDotNet.Tests/NeuralNetworks/ReferenceData/vision_tower_reference.json"
WIDTH, HEADS, INNER, DEPTH, PATCH = 16, 2, 24, 2, 4


class Float64Torch:
    """The torch module with float32 replaced, for modules that cast inside a float64 model."""

    def __getattr__(self, name):
        import torch
        return torch.float64 if name == "float32" else getattr(torch, name)


def in_float64(function):
    """The function with its tensor.float() casts replaced, for timm's position resize."""
    def run(*args, **kwargs):
        import torch
        single = torch.Tensor.float
        torch.Tensor.float = torch.Tensor.double
        try:
            return function(*args, **kwargs)
        finally:
            torch.Tensor.float = single
    return run


def models():
    import timm.models.eva as eva
    import timm.models.vision_transformer as vit
    import transformers.models.dinov2.modeling_dinov2 as dinov2
    import transformers.models.dinov2_with_registers.modeling_dinov2_with_registers as dinov2reg
    import transformers.models.dinov3_vit.modeling_dinov3_vit as dinov3
    import transformers.models.clip.modeling_clip as clip
    import transformers.models.siglip.modeling_siglip as siglip
    import transformers.models.internvl.modeling_internvl as internvl
    import transformers.models.vitdet.modeling_vitdet as vitdet
    from transformers import InternVLVisionConfig, VitDetConfig, CLIPVisionConfig, Dinov2Config, Dinov2WithRegistersConfig, DINOv3ViTConfig, SiglipVisionConfig
    # timm's rotary tables are float32 by default arguments too, so those are replaced as well.
    import inspect
    import timm.layers.pos_embed_sincos as sincos
    import torch
    sincos.torch = Float64Torch()
    for _, function in inspect.getmembers(sincos, inspect.isfunction):
        if function.__defaults__:
            function.__defaults__ = tuple(torch.float64 if d is torch.float32 else d for d in function.__defaults__)
    vit.resample_abs_pos_embed = in_float64(vit.resample_abs_pos_embed)
    eva.resample_abs_pos_embed = in_float64(eva.resample_abs_pos_embed)
    for module in (dinov2, dinov2reg, dinov3, clip, siglip, internvl):
        module.torch = Float64Torch()
    size = dict(hidden_size=WIDTH, num_hidden_layers=DEPTH, num_attention_heads=HEADS, patch_size=PATCH, image_size=16,
                attn_implementation="eager")
    gated = (int(WIDTH * 2 * 2 / 3) + 7) // 8 * 8
    assert gated == INNER

    def pooled(output):
        return output.last_hidden_state, output.pooler_output

    clip_model = clip.CLIPVisionModelWithProjection(CLIPVisionConfig(
        **size, intermediate_size=INNER, hidden_act="quick_gelu", projection_dim=10))

    def run_clip(m, x, mask):
        out = m(pixel_values=x, interpolate_pos_encoding=True)
        return m.vision_model.post_layernorm(out.last_hidden_state), out.image_embeds

    def run_vit(m, x, mask):
        tokens = m.forward_features(x)
        return tokens, tokens[:, 0]

    class Windowed(torch.nn.Module):
        """ViTDet's plain backbone, one windowed and one global block, with a final LayerNorm; the pooled output is the mean."""

        def __init__(self):
            super().__init__()
            self.model = vitdet.VitDetModel(VitDetConfig(
                hidden_size=WIDTH, num_hidden_layers=DEPTH, num_attention_heads=HEADS, mlp_ratio=2, image_size=16,
                pretrain_image_size=16, patch_size=PATCH, window_block_indices=[0], window_size=3))
            self.norm = torch.nn.LayerNorm(WIDTH, eps=1e-6)

        def forward(self, x):
            tokens = self.norm(self.model(x).last_hidden_state.flatten(2).transpose(1, 2))
            return tokens, tokens.mean(1)

    def internvit(**options):
        def run(m, x, mask):  # the model has no pooled output; the tower's is the patches' mean
            tokens = m(pixel_values=x).last_hidden_state
            return tokens, tokens[:, 1:].mean(1)

        return internvl.InternVLVisionModel(InternVLVisionConfig(**size, intermediate_size=INNER, **options)), run

    return {
        "internvit300m": internvit(attention_bias=True),
        "internvit6b": internvit(norm_type="rms_norm", use_qk_norm=True),
        "windows": (Windowed(), lambda m, x, mask: m(x)),
        "clip": (clip_model, run_clip),
        "siglip": (siglip.SiglipVisionModel(SiglipVisionConfig(**size, intermediate_size=INNER)),
                   lambda m, x, mask: pooled(m(pixel_values=x, interpolate_pos_encoding=True))),
        "vit": (vit.VisionTransformer(img_size=16, patch_size=PATCH, embed_dim=WIDTH, depth=DEPTH, num_heads=HEADS,
                                      mlp_ratio=INNER / WIDTH, num_classes=0, dynamic_img_size=True), run_vit),
        "eva02": (eva.Eva(img_size=16, patch_size=PATCH, embed_dim=WIDTH, depth=DEPTH, num_heads=HEADS, mlp_ratio=INNER / WIDTH,
                          num_classes=0, global_pool="token", qkv_fused=False, swiglu_mlp=True, scale_mlp=True, use_rot_pos_emb=True,
                          ref_feat_shape=(3, 3), dynamic_img_size=True), run_vit),
        "dinov2": (dinov2.Dinov2Model(Dinov2Config(**size, mlp_ratio=2)),
                   lambda m, x, mask: pooled(m(pixel_values=x, bool_masked_pos=mask))),
        "dinov2reg": (dinov2reg.Dinov2WithRegistersModel(Dinov2WithRegistersConfig(
            **size, mlp_ratio=2, num_register_tokens=2, use_swiglu_ffn=True)), lambda m, x, mask: pooled(m(pixel_values=x))),
        "dinov3": (dinov3.DINOv3ViTModel(DINOv3ViTConfig(
            **size, intermediate_size=INNER, num_register_tokens=2, use_gated_mlp=True, hidden_act="silu")),
            lambda m, x, mask: pooled(m(pixel_values=x, bool_masked_pos=mask))),
    }


def compute():
    import torch
    torch.set_default_dtype(torch.float64)
    torch.manual_seed(29)
    images = {"own": torch.randn(2, 3, 16, 16), "other": torch.randn(2, 3, 20, 12)}
    masks = {"own": torch.rand(2, 16) < 0.4, "other": torch.rand(2, 15) < 0.4}
    result = {"images": {k: v.flatten().tolist() for k, v in images.items()},
              "masks": {k: v.double().flatten().tolist() for k, v in masks.items()}, "cases": {}}
    for name, (model, forward) in models().items():
        model = model.double().eval()
        with torch.no_grad():  # unit norms, zero biases and tiny scales would hide wiring mistakes
            for key, p in model.named_parameters():
                if p.dim() == 1 and not key.endswith("bias"):
                    p.copy_(1 + 0.1 * torch.randn_like(p))
                elif key.endswith("bias"):
                    p.copy_(0.05 * torch.randn_like(p))
                else:
                    p.copy_(0.2 * torch.randn_like(p))

        def published(state):
            """The names of the published DINOv2 checkpoints, which transformers renames (and splits) while loading."""
            if name == "windows":  # timm's names; ViTDet drops the class token's position, so the tower's table starts after it
                for new, old in (("patch_embed.proj", "embeddings.projection"), ("pos_embed", "embeddings.position_embeddings"),
                                 ("blocks.", "encoder.layer."), (".attn.", ".attention.")):
                    state = {k.replace("model.", "").replace(old, new): v for k, v in state.items()}
                state["pos_embed"] = state["pos_embed"][:, 1:]
                return state
            if name.startswith("internvit"):  # the InternVL checkpoints' names, with one matrix for query, key and value
                renamed = {}
                for key, v in state.items():
                    if ".q_proj." in key:
                        v = torch.cat([v, state[key.replace("q_proj", "k_proj")], state[key.replace("q_proj", "v_proj")]])
                    for new, old in (("class_embedding", "cls_token"), ("position_embedding", "position_embeddings"),
                                     ("patch_embedding", "patch_embeddings.projection"), ("encoder.layers.", "encoder.layer."),
                                     (".attn.qkv.", ".attention.q_proj."), (".attn.proj.", ".attention.projection_layer."),
                                     (".attn.", ".attention."), (".norm1.", ".layernorm_before."), (".norm2.", ".layernorm_after."),
                                     (".ls1", ".lambda_1"), (".ls2", ".lambda_2")):
                        key = key.replace(old, new)
                    if ".k_proj." not in key and ".v_proj." not in key:
                        renamed[key] = v
                return renamed
            if name not in ("dinov2", "dinov2reg"):
                return state
            renamed = {}
            for key, v in state.items():
                for new, old in (("attention.q_proj", "attention.attention.query"), ("attention.k_proj", "attention.attention.key"),
                                 ("attention.v_proj", "attention.attention.value"), ("attention.o_proj", "attention.output.dense"),
                                 ("mlp.down_proj", "mlp.weights_out")):
                    key = key.replace(new, old)
                if "mlp.gate_proj" in key:
                    v = torch.cat([v, state[key.replace("gate_proj", "up_proj")]])
                    key = key.replace("gate_proj", "weights_in")
                if "mlp.up_proj" not in key:
                    renamed[key] = v
            return renamed

        def key_of(key):
            for prefix in ("vision_model.", "model."):
                key = key[len(prefix):] if key.startswith(prefix) else key
            return key

        state = {key_of(k): {"shape": list(v.shape), "values": v.detach().flatten().tolist()} for k, v in published(model.state_dict()).items()
                 if not k.endswith("position_ids") and "inv_freq" not in k}
        case = {"state": state, "sizes": {}}

        def losses():
            total, outputs = 0.0, {}
            for size in images:
                tokens, embedding = forward(model, images[size], masks[size])
                outputs[size] = (tokens, embedding)
                total = total + (tokens ** 2).mean() + (embedding ** 2).mean()
            return total, outputs

        loss, outputs = losses()
        loss.backward()
        for size, (tokens, embedding) in outputs.items():
            case["sizes"][size] = {"tokens": tokens.detach().flatten().tolist(), "pooled": embedding.detach().flatten().tolist()}
        with torch.no_grad():
            for p in model.parameters():
                if p.grad is not None:
                    p -= 0.01 * p.grad
            after, _ = losses()
        case["loss"], case["loss_after_sgd"] = loss.item(), after.item()
        result["cases"][name] = case
    return result


def verify(stored, expected, path="fixture"):
    """Check every field and report the first mismatch, including its tensor index."""
    if isinstance(expected, dict):
        if not isinstance(stored, dict) or stored.keys() != expected.keys():
            raise ValueError(f"{path}: different fields")
        for key, value in expected.items():
            verify(stored[key], value, f"{path}.{key}")
    elif isinstance(expected, list):
        if not isinstance(stored, list) or len(stored) != len(expected):
            raise ValueError(f"{path}: expected {len(expected)} entries")
        for i, value in enumerate(expected):
            verify(stored[i], value, f"{path}[{i}]")
    elif isinstance(expected, float):
        if type(stored) not in (int, float) or not abs(stored - expected) < 1e-12:
            raise ValueError(f"{path}: expected {expected}, found {stored}")
    elif type(stored) is not type(expected) or stored != expected:
        raise ValueError(f"{path}: expected {expected}, found {stored}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = compute()
    if args.write:
        FIXTURE.parent.mkdir(parents=True, exist_ok=True)
        with open(FIXTURE, "w", encoding="utf-8", newline="\n") as f:
            json.dump(result, f)
        for name, case in result["cases"].items():
            print(name, case["loss"], case["loss_after_sgd"], sorted(case["state"]))
        return
    with open(FIXTURE, encoding="utf-8") as f:
        stored = json.load(f)
    try:
        verify(stored, result)
    except ValueError as error:
        raise SystemExit(f"fixture differs: {error}") from None
    print("fixture matches")


if __name__ == "__main__":
    main()
