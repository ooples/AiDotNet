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
    """diffusers computes the sinusoids and RMSNorm in float32 whatever the model's precision is."""
    import torch
    import diffusers.models.embeddings as embeddings
    from diffusers.models.normalization import RMSNorm

    def get_timestep_embedding(timesteps, embedding_dim, flip_sin_to_cos=False, downscale_freq_shift=1, scale=1, max_period=10000):
        half = embedding_dim // 2
        frequencies = torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float64) / (half - downscale_freq_shift))
        angles = scale * timesteps[:, None].double() * frequencies[None]
        parts = [torch.cos(angles), torch.sin(angles)] if flip_sin_to_cos else [torch.sin(angles), torch.cos(angles)]
        return torch.cat(parts, dim=-1)

    def forward(self, x):
        return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps) * self.weight

    embeddings.get_timestep_embedding = get_timestep_embedding
    RMSNorm.forward = forward


def flat(t):
    return t.detach().flatten().tolist()


def randomize(model, generator):
    """Unit norms and zero biases would hide wiring mistakes."""
    import torch
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name.endswith("bias"):
                p.copy_(0.05 * torch.randn(p.shape, generator=generator))
            elif p.dim() == 1:
                p.copy_(1 + 0.1 * torch.randn(p.shape, generator=generator))
            else:
                p.copy_(0.3 * torch.randn(p.shape, generator=generator))


def record(model, inputs, predict, generator):
    """`predict(timesteps)` runs the network on `inputs`."""
    import torch
    parameters = dict(model.named_parameters())
    result = {
        "config": {k: list(v) if isinstance(v, (list, tuple)) else v for k, v in model.config.items() if not k.startswith("_")},
        "state": {k: flat(v) for k, v in model.state_dict().items()},
        "shapes": {k: list(v.shape) for k, v in model.state_dict().items()},
        "inputs": {k: {"shape": list(v.shape), "values": flat(v)} for k, v in inputs.items()},
        "learning_rate": LEARNING_RATE,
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
            p -= LEARNING_RATE * p.grad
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


def compute():
    import torch
    torch.set_num_threads(4)
    torch.set_default_dtype(torch.float64)
    patch_float64()
    return {
        "sd3_medium": stable_diffusion_3(1, out_channels=4),
        "sd35_medium": stable_diffusion_3(2, out_channels=4, qk_norm="rms_norm", dual_attention_layers=(0,)),
        "sd35_large": stable_diffusion_3(3, out_channels=3, qk_norm="rms_norm"),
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
