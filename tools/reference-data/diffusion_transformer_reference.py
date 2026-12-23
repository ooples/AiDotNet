"""Writes the fixture that pins AiDotNet's image diffusion transformers to diffusers.

One small random network per published kind, in double precision: weights, inputs, the prediction, and for a mean squared
error its value, its gradients and its value after one step of gradient descent.

    python tools/reference-data/diffusion_transformer_reference.py [--write]

Without --write the values are recomputed and compared with the fixture. Made with torch 2.16.0 and diffusers 0.43.0.
"""
import argparse
import json
import math
import pathlib
import sys

FIXTURE = pathlib.Path(__file__).resolve().parents[2] / "tests/AiDotNet.Tests/NeuralNetworks/ReferenceData/diffusion_transformer_reference.json"
LEARNING_RATE = 0.05
TOLERANCE = 1e-9


def patch_float64():
    """diffusers computes the sinusoids, the rotary angles and RMSNorm in float32 whatever the model's precision is."""
    import torch
    import diffusers.models.embeddings as embeddings
    import diffusers.models.transformers.transformer_flux as transformer_flux
    import diffusers.models.transformers.transformer_flux2 as transformer_flux2
    from diffusers.models.normalization import RMSNorm

    def get_timestep_embedding(timesteps, embedding_dim, flip_sin_to_cos=False, downscale_freq_shift=1, scale=1, max_period=10000):
        half = embedding_dim // 2
        frequencies = torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float64) / (half - downscale_freq_shift))
        angles = scale * timesteps[:, None].double() * frequencies[None]
        parts = [torch.cos(angles), torch.sin(angles)] if flip_sin_to_cos else [torch.sin(angles), torch.cos(angles)]
        return torch.cat(parts, dim=-1)

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight

    def get_1d_rotary_pos_embed(dim, pos, theta=10000.0, use_real=False, repeat_interleave_real=True, freqs_dtype=None):
        assert use_real and repeat_interleave_real
        angles = torch.outer(pos.double(), theta ** (-torch.arange(0, dim, 2, dtype=torch.float64) / dim))
        return angles.cos().repeat_interleave(2, dim=1), angles.sin().repeat_interleave(2, dim=1)

    def apply_rotary_emb(x, freqs_cis, sequence_dim=2):
        assert sequence_dim == 1
        cos, sin = (part[None, :, None, :] for part in freqs_cis)
        real, imaginary = x.reshape(*x.shape[:-1], -1, 2).unbind(-1)
        return x * cos + torch.stack([-imaginary, real], dim=-1).flatten(3) * sin

    embeddings.get_timestep_embedding = get_timestep_embedding
    for network in (transformer_flux, transformer_flux2):
        network.get_1d_rotary_pos_embed = get_1d_rotary_pos_embed
        network.apply_rotary_emb = apply_rotary_emb
    RMSNorm.forward = forward


def flat(t):
    return t.detach().flatten().tolist()


def randomize(model, generator, scale=0.3):
    """Unit norms and zero biases would hide wiring mistakes."""
    import torch
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("bias"):
                p.copy_(0.05 * torch.randn(p.shape, generator=generator))
            elif p.dim() == 1:
                p.copy_(1 + 0.1 * torch.randn(p.shape, generator=generator))
            else:
                p.copy_(scale * torch.randn(p.shape, generator=generator))


def record(model, inputs, predict, generator, learning_rate=LEARNING_RATE):
    """`predict(timesteps)` runs the network on `inputs`."""
    import torch
    parameters = dict(model.named_parameters())
    result = {
        "config": {k: list(v) if isinstance(v, (list, tuple)) else v for k, v in model.config.items() if not k.startswith("_")},
        "state": {k: flat(v) for k, v in model.state_dict().items()},
        "shapes": {k: list(v.shape) for k, v in model.state_dict().items()},
        "inputs": {k: {"shape": list(v.shape), "values": flat(v)} for k, v in inputs.items()},
        "learning_rate": learning_rate,
    }
    with torch.no_grad():
        output = predict(inputs["timesteps"])
        result["output"] = flat(output)
        result["output_at_300"] = flat(predict(torch.full_like(inputs["timesteps"], 300.0)))
    target = torch.randn(output.shape, generator=generator)
    result["target"] = flat(target)
    loss = ((predict(inputs["timesteps"]) - target) ** 2).mean()
    loss.backward()
    with torch.no_grad():
        result["loss"] = loss.item()
        result["gradients"] = {name: flat(p.grad) for name, p in parameters.items()}
        for p in parameters.values():
            p -= learning_rate * p.grad
        result["loss_after"] = ((predict(inputs["timesteps"]) - target) ** 2).mean().item()
    return result


def published_positions(width, table, sample, patch):
    """The table the Stable Diffusion 3 checkpoints store (Esser et al. 2024, Sec. 5.3.2). from_pretrained puts it in place of
    the one diffusers' constructor computes, which has another spacing and origin."""
    import torch
    places = (torch.arange(table, dtype=torch.float64) - (table - sample // patch) / 2) * 32 / sample
    quarter = width // 4
    angles = places[:, None] * 10000 ** (-torch.arange(quarter, dtype=torch.float64) / quarter)
    axis = torch.cat([angles.sin(), angles.cos()], dim=1)
    rows = axis[:, None].expand(table, table, -1)
    columns = axis[None].expand(table, table, -1)
    return torch.cat([columns, rows], dim=-1).reshape(1, table * table, width)


def stable_diffusion_3(seed, **config):
    import torch
    from diffusers import SD3Transformer2DModel
    generator = torch.Generator().manual_seed(seed)
    model = SD3Transformer2DModel(
        sample_size=8, patch_size=2, in_channels=4, num_layers=2, attention_head_dim=4, num_attention_heads=2, joint_attention_dim=6,
        caption_projection_dim=8, pooled_projection_dim=5, pos_embed_max_size=7, **config).double()
    randomize(model, generator)
    model.pos_embed.pos_embed = published_positions(8, 7, 8, 2)
    # Not square, and an odd difference to the table, so that a wrong axis or crop shows.
    inputs = {
        "sample": torch.randn(2, 4, 8, 4, generator=generator, dtype=torch.float64),
        "text": torch.randn(2, 3, 6, generator=generator, dtype=torch.float64),
        "pooled": torch.randn(2, 5, generator=generator, dtype=torch.float64),
        "timesteps": torch.tensor([125.5, 731.0], dtype=torch.float64),
    }
    return record(model, inputs, lambda t: model(
        hidden_states=inputs["sample"], encoder_hidden_states=inputs["text"], pooled_projections=inputs["pooled"], timestep=t).sample, generator)


def flux(seed, guided):
    """FluxPipeline's inputs around the transformer: it packs the latent, numbers the patches and unpacks the prediction."""
    import torch
    from diffusers import FluxPipeline, FluxTransformer2DModel
    generator = torch.Generator().manual_seed(seed)
    channels, height, width = 4, 8, 4
    model = FluxTransformer2DModel(
        patch_size=1, in_channels=4 * channels, num_layers=2, num_single_layers=2, attention_head_dim=16, num_attention_heads=2,
        joint_attention_dim=6, pooled_projection_dim=5, guidance_embeds=guided, axes_dims_rope=(4, 6, 6)).double()
    randomize(model, generator, scale=0.12)
    # Not square, so that swapped rows and columns show.
    inputs = {
        "sample": torch.randn(2, channels, height, width, generator=generator, dtype=torch.float64),
        "text": torch.randn(2, 3, 6, generator=generator, dtype=torch.float64),
        "pooled": torch.randn(2, 5, generator=generator, dtype=torch.float64),
        "timesteps": torch.tensor([125.5, 731.0], dtype=torch.float64),
    }
    places = FluxPipeline._prepare_latent_image_ids(2, height // 2, width // 2, "cpu", torch.float64)

    def predict(t, scale=3.5):
        # The transformer multiplies the timestep and the scale by 1000.
        tokens = model(
            hidden_states=FluxPipeline._pack_latents(inputs["sample"], 2, channels, height, width),
            encoder_hidden_states=inputs["text"], pooled_projections=inputs["pooled"], timestep=t / 1000, img_ids=places,
            txt_ids=torch.zeros(3, 3, dtype=torch.float64),
            guidance=torch.full((2,), scale, dtype=torch.float64) if guided else None).sample
        return FluxPipeline._unpack_latents(tokens, 8 * height, 8 * width, 8)

    with torch.no_grad():
        other_scale = flat(predict(inputs["timesteps"], 1.5))
    result = record(model, inputs, predict, generator, learning_rate=0.01)
    if guided:
        # Taken before the training step, like "output".
        result["output_at_scale_1_5"] = other_scale
    return result


def flux_2(seed, guided):
    """Flux2Pipeline's inputs around the transformer: it packs the latent, numbers patches and words and unpacks the prediction."""
    import torch
    from diffusers import Flux2Pipeline, Flux2Transformer2DModel
    generator = torch.Generator().manual_seed(seed)
    channels, height, width = 3, 8, 4
    model = Flux2Transformer2DModel(
        patch_size=1, in_channels=4 * channels, num_layers=2, num_single_layers=1, attention_head_dim=12, num_attention_heads=2,
        joint_attention_dim=6, mlp_ratio=1.5, guidance_embeds=guided, axes_dims_rope=(2, 2, 4, 4)).double()
    randomize(model, generator, scale=0.12)
    inputs = {
        "sample": torch.randn(2, channels, height, width, generator=generator, dtype=torch.float64),
        "text": torch.randn(2, 3, 6, generator=generator, dtype=torch.float64),
        "timesteps": torch.tensor([125.5, 731.0], dtype=torch.float64),
    }

    def predict(t, scale=4.0):
        packed = Flux2Pipeline._patchify_latents(inputs["sample"])
        places = Flux2Pipeline._prepare_latent_ids(packed)
        tokens = model(
            hidden_states=Flux2Pipeline._pack_latents(packed), encoder_hidden_states=inputs["text"], timestep=t / 1000,
            img_ids=places, txt_ids=Flux2Pipeline._prepare_text_ids(inputs["text"]),
            guidance=torch.full((2,), scale, dtype=torch.float64) if guided else None).sample
        return Flux2Pipeline._unpatchify_latents(Flux2Pipeline._unpack_latents_with_ids(tokens, places))

    with torch.no_grad():
        other_scale = flat(predict(inputs["timesteps"], 1.5))
    result = record(model, inputs, predict, generator, learning_rate=0.01)
    if guided:
        result["output_at_scale_1_5"] = other_scale
    return result


def compute():
    import torch
    torch.set_num_threads(4)
    torch.set_default_dtype(torch.float64)
    patch_float64()
    return {
        "sd3_medium": stable_diffusion_3(1, out_channels=4),
        "sd35_medium": stable_diffusion_3(2, out_channels=4, qk_norm="rms_norm", dual_attention_layers=(0,)),
        "sd35_large": stable_diffusion_3(3, out_channels=3, qk_norm="rms_norm"),
        "flux_dev": flux(4, True),
        "flux_schnell": flux(5, False),
        "flux_2_dev": flux_2(6, True),
        "flux_2_klein": flux_2(7, False),
    }


def differs(a, b):
    if isinstance(a, dict):
        return not isinstance(b, dict) or a.keys() != b.keys() or any(differs(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return not isinstance(b, list) or len(a) != len(b) or any(differs(x, y) for x, y in zip(a, b))
    if isinstance(a, float) or isinstance(b, float):
        return abs(a - b) > TOLERANCE
    return a != b


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--write", action="store_true", help="write the fixture instead of comparing with it")
    if parser.parse_args().write:
        FIXTURE.write_text(json.dumps(compute(), separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
        return 0
    # Through JSON, so that tuples and lists compare alike.
    expected, actual = json.loads(FIXTURE.read_text(encoding="utf-8")), json.loads(json.dumps(compute()))
    wrong = [name for name in sorted(set(expected) | set(actual)) if differs(expected.get(name), actual.get(name))]
    print("differs: " + ", ".join(wrong) if wrong else "all values match")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
