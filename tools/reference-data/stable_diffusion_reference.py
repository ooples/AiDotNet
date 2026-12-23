"""Writes the fixture that pins AiDotNet's Stable Diffusion 1.5 to diffusers.

A small model in the published layout (U-Net, VAE, CLIP text encoder, tokenizer, PNDM), in double precision: the U-Net's
prediction, its mean squared error with the error's gradients and value after one step of gradient descent, and an image made
from a prompt. A latent consistency model with the same VAE and text encoder, whose U-Net reads the guidance scale: its images
at two scales. The weights are not stored: both sides draw them from each tensor's name with the generator in `noise`.

    python tools/reference-data/stable_diffusion_reference.py [--write]

Without --write the values are recomputed and compared with the fixture. Made with torch 2.16.0, transformers 5.27.1 and
diffusers 0.43.0.
"""
import argparse
import json
import math
import pathlib
import sys
import tempfile

import numpy as np
import torch

FIXTURE = pathlib.Path(__file__).resolve().parents[2] / "tests/AiDotNet.Tests/NeuralNetworks/ReferenceData/stable_diffusion_reference.json"
LEARNING_RATE = 0.05
TOLERANCE = 1e-9
LENGTH = 12
GUIDANCE_WIDTH = 6

UNET = dict(sample_size=8, in_channels=4, out_channels=4, block_out_channels=[32, 64], layers_per_block=1,
            down_block_types=["CrossAttnDownBlock2D", "DownBlock2D"], up_block_types=["UpBlock2D", "CrossAttnUpBlock2D"],
            cross_attention_dim=16, attention_head_dim=8, norm_num_groups=32)
VAE = dict(in_channels=3, out_channels=3, latent_channels=4, block_out_channels=[32, 64], layers_per_block=1, norm_num_groups=32,
           down_block_types=["DownEncoderBlock2D"] * 2, up_block_types=["UpDecoderBlock2D"] * 2, scaling_factor=0.18215, sample_size=16)
SCHEDULER = dict(num_train_timesteps=1000, beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear", skip_prk_steps=True,
                 set_alpha_to_one=False, steps_offset=1)


def noise(name, count):
    """SplitMix64 seeded with the name's FNV-1a hash, as numbers in [-1, 1)."""
    seed = 0xCBF29CE484222325
    for byte in name.encode("utf-8"):
        seed = ((seed ^ byte) * 0x100000001B3) & 0xFFFFFFFFFFFFFFFF
    with np.errstate(over="ignore"):
        z = np.uint64(seed) + (np.arange(count, dtype=np.uint64) + np.uint64(1)) * np.uint64(0x9E3779B97F4A7C15)
        z = (z ^ (z >> np.uint64(30))) * np.uint64(0xBF58476D1CE4E5B9)
        z = (z ^ (z >> np.uint64(27))) * np.uint64(0x94D049BB133111EB)
        z = z ^ (z >> np.uint64(31))
    return (z >> np.uint64(11)).astype(np.float64) * 2.0 ** -52 - 1.0


def tensor(name, shape):
    return torch.from_numpy(noise(name, math.prod(shape))).reshape(shape)


def weight(name, shape):
    values = tensor(name, shape)
    if name.endswith("bias"):
        return 0.05 * values
    if len(shape) == 1:
        return 1 + 0.1 * values
    return values / math.sqrt(math.prod(shape[1:]))


def fill(model, prefix):
    with torch.no_grad():
        for name, p in model.named_parameters():
            p.copy_(weight(f"{prefix}/{name}", list(p.shape)))
    return model.double().eval()


def patch_float64():
    """diffusers computes the sinusoids in float32 whatever the model's precision is."""
    import diffusers.models.embeddings as embeddings

    def get_timestep_embedding(timesteps, embedding_dim, flip_sin_to_cos=False, downscale_freq_shift=1, scale=1, max_period=10000):
        half = embedding_dim // 2
        frequencies = torch.exp(-math.log(max_period) * torch.arange(half, dtype=torch.float64) / (half - downscale_freq_shift))
        angles = scale * timesteps[:, None].double() * frequencies[None]
        parts = [torch.cos(angles), torch.sin(angles)] if flip_sin_to_cos else [torch.sin(angles), torch.cos(angles)]
        return torch.cat(parts, dim=-1)

    embeddings.get_timestep_embedding = get_timestep_embedding


def tokenizer_files():
    from transformers.convert_slow_tokenizer import bytes_to_unicode
    characters = list(bytes_to_unicode().values())
    merges = ["c a", "ca t</w>", "d o", "do g</w>"]
    tokens = characters + [c + "</w>" for c in characters] + [m.replace(" ", "") for m in merges] + ["<|startoftext|>", "<|endoftext|>"]
    config = dict(tokenizer_class="CLIPTokenizer", model_max_length=LENGTH, bos_token="<|startoftext|>", eos_token="<|endoftext|>",
                  unk_token="<|endoftext|>", pad_token="<|endoftext|>", do_lower_case=True)
    return dict(tokens=tokens, merges=merges, config=config)


def load_tokenizer(files):
    from transformers import CLIPTokenizer
    with tempfile.TemporaryDirectory() as directory:
        root = pathlib.Path(directory)
        (root / "vocab.json").write_text(json.dumps({t: i for i, t in enumerate(files["tokens"])}, ensure_ascii=False), encoding="utf-8")
        (root / "merges.txt").write_text("#version: 0.2\n" + "\n".join(files["merges"]) + "\n", encoding="utf-8")
        (root / "tokenizer_config.json").write_text(json.dumps(files["config"]), encoding="utf-8")
        return CLIPTokenizer.from_pretrained(directory)


def flat(t):
    return t.detach().flatten().tolist()


def shapes(model):
    return {name: list(p.shape) for name, p in model.named_parameters()}


def compute():
    from diffusers import AutoencoderKL, PNDMScheduler, StableDiffusionPipeline, UNet2DConditionModel
    from transformers import CLIPTextConfig, CLIPTextModel
    torch.set_num_threads(4)
    patch_float64()
    files = tokenizer_files()
    tokenizer = load_tokenizer(files)
    text_config = dict(model_type="clip_text_model", vocab_size=len(files["tokens"]), hidden_size=16, intermediate_size=32,
                       num_hidden_layers=2, num_attention_heads=2, max_position_embeddings=LENGTH, hidden_act="quick_gelu",
                       layer_norm_eps=1e-5, projection_dim=16, bos_token_id=len(files["tokens"]) - 2, eos_token_id=len(files["tokens"]) - 1,
                       pad_token_id=1)
    unet = fill(UNet2DConditionModel(**UNET), "unet")
    vae = fill(AutoencoderKL(**VAE), "vae")
    text = fill(CLIPTextModel(CLIPTextConfig(**{k: v for k, v in text_config.items() if k != "model_type"})), "text_encoder")

    # Not square, and each sample at its own timestep.
    sample, context, timesteps = tensor("sample", [2, 4, 8, 4]), tensor("context", [2, 5, 16]), torch.tensor([125, 731])
    target = tensor("target", [2, 4, 8, 4])
    predict = lambda: unet(sample, timesteps, encoder_hidden_states=context).sample
    output = predict()
    loss = ((output - target) ** 2).mean()
    loss.backward()
    directions = [sum(float((p.grad * tensor(f"direction{d}/{name}", list(p.shape))).sum()) for name, p in unet.named_parameters())
                  for d in (1, 2)]
    result = {
        "unet": {"config": UNET, "shapes": shapes(unet), "output": flat(output), "loss": loss.item(), "gradient_directions": directions,
                 "learning_rate": LEARNING_RATE},
        "vae": {"config": VAE, "shapes": shapes(vae)},
        "text_encoder": {"config": text_config, "shapes": shapes(text)},
        "scheduler": {"_class_name": "PNDMScheduler", **SCHEDULER},
        "tokenizer": files,
    }

    scheduler = PNDMScheduler(**SCHEDULER)
    betas = torch.linspace(SCHEDULER["beta_start"] ** 0.5, SCHEDULER["beta_end"] ** 0.5, 1000, dtype=torch.float64) ** 2
    scheduler.alphas_cumprod = torch.cumprod(1 - betas, dim=0)
    scheduler.final_alpha_cumprod = scheduler.alphas_cumprod[0]
    pipeline = StableDiffusionPipeline(vae=vae, text_encoder=text, tokenizer=tokenizer, unet=unet, scheduler=scheduler, safety_checker=None,
                                       feature_extractor=None, requires_safety_checker=False)
    pipeline.set_progress_bar_config(disable=True)
    ids = tokenizer(["a cat", ""], padding="max_length", max_length=LENGTH, truncation=True).input_ids
    with torch.no_grad():
        image = lambda negative: vae.decode(pipeline(
            "a cat", negative_prompt=negative, latents=tensor("latents", [1, 4, 8, 8]), height=16, width=16, num_inference_steps=3,
            guidance_scale=7.5, output_type="latent").images / VAE["scaling_factor"]).sample
        result["generation"] = {"ids": ids, "states": flat(text(torch.tensor(ids)).last_hidden_state),
                                "image": flat(image(None)), "image_away_from_dog": flat(image("dog"))}
        for p in unet.parameters():
            p -= LEARNING_RATE * p.grad
        result["unet"]["loss_after"] = ((predict() - target) ** 2).mean().item()
    result["latent_consistency"] = latent_consistency(vae, text, tokenizer, scheduler.alphas_cumprod)
    return result


def latent_consistency(vae, text, tokenizer, alphas_cumprod):
    import diffusers.schedulers.scheduling_lcm as lcm
    from diffusers import LatentConsistencyModelPipeline, LCMScheduler, UNet2DConditionModel

    class Pipeline(LatentConsistencyModelPipeline):
        def get_guidance_scale_embedding(self, w, embedding_dim=512, dtype=torch.float32):
            """diffusers' formula, which takes the logarithm in float32, in double precision."""
            half = embedding_dim // 2
            frequencies = torch.exp(-math.log(10000.0) / (half - 1) * torch.arange(half, dtype=torch.float64))
            angles = 1000 * w.double()[:, None] * frequencies[None]
            return torch.cat([torch.sin(angles), torch.cos(angles)], dim=1)

    config = dict(UNET, time_cond_proj_dim=GUIDANCE_WIDTH)
    unet = fill(UNet2DConditionModel(**config), "lcm")
    drawn = []

    def fresh_noise(shape, **_):
        drawn.append(len(drawn) + 1)
        return tensor(f"lcm_noise{drawn[-1]}", list(shape))

    lcm.randn_tensor = fresh_noise
    result = {"config": config, "shapes": shapes(unet)}
    for name, scale in (("image", 8.5), ("image_unguided", 1.0)):
        drawn.clear()
        scheduler = LCMScheduler(**{k: v for k, v in SCHEDULER.items() if k not in ("skip_prk_steps", "set_alpha_to_one")})
        scheduler.alphas_cumprod = alphas_cumprod
        pipeline = Pipeline(vae=vae, text_encoder=text, tokenizer=tokenizer, unet=unet, scheduler=scheduler, safety_checker=None,
                            feature_extractor=None, requires_safety_checker=False)
        pipeline.set_progress_bar_config(disable=True)
        with torch.no_grad():
            latents = pipeline("a cat", latents=tensor("latents", [1, 4, 8, 8]), height=16, width=16, num_inference_steps=3,
                               guidance_scale=scale, output_type="latent").images
            result[name] = flat(vae.decode(latents / VAE["scaling_factor"]).sample)
        result["timesteps"] = scheduler.timesteps.tolist()
        assert len(drawn) == 2, "fresh noise after every step but the last"
    return result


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
    expected, actual = json.loads(FIXTURE.read_text(encoding="utf-8")), json.loads(json.dumps(compute()))
    wrong = [name for name in sorted(set(expected) | set(actual)) if differs(expected.get(name), actual.get(name))]
    print("differs: " + ", ".join(wrong) if wrong else "all values match")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
