"""Writes the fixture that pins how AiDotNet scales a VAE's latents for the diffusion network, and back, to diffusers.

The published pipelines run with a VAE that returns what it is given and a network that predicts zero, so what they hand to
the network and to the VAE's decoder is their own normalization.

    python tools/reference-data/latent_normalization_reference.py [--write]

Without --write the values are recomputed and compared with the fixture. Made with torch 2.16.0 and diffusers 0.43.0. The
settings are those of the published vae/config.json files; FLUX.2's 128 statistics are in its weights only, so its case uses
random ones.
"""
import argparse
import contextlib
import json
import pathlib
import sys
from types import SimpleNamespace

FIXTURE = pathlib.Path(__file__).resolve().parents[2] / "tests/AiDotNet.Tests/NeuralNetworks/ReferenceData/latent_normalization_reference.json"
TOLERANCE = 1e-12


def flat(t):
    return t.detach().double().flatten().tolist()


def module(function, **values):
    import torch

    class Stub(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.dtype, self.device = torch.float64, torch.device("cpu")
            self.cache_context = lambda name: contextlib.nullcontext()
            for name, value in values.items():
                setattr(self, name, value)

        def forward(self, *args, **kwargs):
            return (function(args[0] if args else kwargs["hidden_states"]),)

    return Stub()


def vae(decoded, **config):
    """Encodes to the image itself and records what it has to decode."""
    config = SimpleNamespace(**{"block_out_channels": [1, 1, 1, 1], "scaling_factor": None, "shift_factor": None, "force_upcast": False,
                                "batch_norm_eps": None, "sample_size": 64, **config})

    def decode(latents, return_dict):
        decoded.append(latents)
        return (latents[:, :3],)

    return module(None, config=config, encode=lambda x: SimpleNamespace(latents=x), decode=decode)


def zero(x):
    return x * 0.0


def steps():
    from diffusers import FlowMatchEulerDiscreteScheduler
    return FlowMatchEulerDiscreteScheduler()


def flux(latents, scale, shift):
    import torch
    from diffusers import FluxImg2ImgPipeline, FluxPipeline
    decoded = []
    parts = {"scheduler": steps(), "vae": vae(decoded, scaling_factor=scale, shift_factor=shift, latent_channels=16), "text_encoder": None,
             "tokenizer": None, "text_encoder_2": None, "tokenizer_2": None}
    encoded = FluxImg2ImgPipeline(**parts, transformer=None)._encode_vae_image(latents, None)
    height, width = latents.shape[2:]
    FluxPipeline(**parts, transformer=module(zero, config=SimpleNamespace(in_channels=64, guidance_embeds=False)))(
        latents=FluxPipeline._pack_latents(latents, 1, 16, height, width), height=8 * height, width=8 * width, num_inference_steps=1,
        prompt_embeds=torch.zeros(1, 1, 1), pooled_prompt_embeds=torch.zeros(1, 1), output_type="pt")
    return encoded, decoded[0]


def stable_diffusion_3(latents, scale, shift):
    import torch
    from diffusers import StableDiffusion3Img2ImgPipeline, StableDiffusion3Pipeline
    decoded = []
    config = SimpleNamespace(in_channels=16, sample_size=64, patch_size=2)
    parts = {"scheduler": steps(), "vae": vae(decoded, scaling_factor=scale, shift_factor=shift, latent_channels=16), "text_encoder": None,
             "tokenizer": None, "text_encoder_2": None, "tokenizer_2": None, "text_encoder_3": None, "tokenizer_3": None,
             "transformer": module(zero, config=config)}
    first = StableDiffusion3Img2ImgPipeline(**parts)
    first.scheduler.scale_noise = lambda sample, timestep, noise: sample
    # Images with 16 channels count as latents there, so the VAE's output is given in its place.
    first.vae.encode = lambda x: SimpleNamespace(latents=latents)
    encoded = first.prepare_latents(latents[:, :3], None, 1, 1, torch.float64, "cpu", torch.Generator())
    height, width = latents.shape[2:]
    StableDiffusion3Pipeline(**parts)(
        latents=latents, height=8 * height, width=8 * width, num_inference_steps=1, guidance_scale=1.0,
        prompt_embeds=torch.zeros(1, 1, 1), pooled_prompt_embeds=torch.zeros(1, 1), output_type="pt")
    return encoded, decoded[0]


def stable_diffusion_xl(latents, scale, means, deviations):
    import torch
    from diffusers import DDIMScheduler, StableDiffusionXLImg2ImgPipeline, StableDiffusionXLPipeline
    decoded = []
    config = SimpleNamespace(in_channels=4, sample_size=64, time_cond_proj_dim=None, addition_time_embed_dim=1)
    unet = module(zero, config=config, add_embedding=SimpleNamespace(linear_1=SimpleNamespace(in_features=7)))
    # A step that leaves the latents alone: alpha is the same throughout. Not 1, where DDIM divides zero by zero.
    scheduler = DDIMScheduler(clip_sample=False)
    scheduler.alphas_cumprod = torch.full((1000,), 0.25, dtype=torch.float64)
    scheduler.final_alpha_cumprod = scheduler.alphas_cumprod[0]
    parts = {"scheduler": scheduler, "vae": vae(decoded, scaling_factor=scale, latents_mean=means, latents_std=deviations, latent_channels=4),
             "text_encoder": None, "tokenizer": None, "text_encoder_2": None, "tokenizer_2": None, "unet": unet}
    first = StableDiffusionXLImg2ImgPipeline(**parts)
    first.vae.encode = lambda x: SimpleNamespace(latents=latents)
    encoded = first.prepare_latents(latents[:, :3], None, 1, 1, torch.float64, "cpu", torch.Generator(), add_noise=False)
    height, width = latents.shape[2:]
    StableDiffusionXLPipeline(**parts)(
        latents=latents, height=8 * height, width=8 * width, num_inference_steps=1, guidance_scale=1.0,
        prompt_embeds=torch.zeros(1, 1, 1), pooled_prompt_embeds=torch.zeros(1, 1), output_type="pt")
    return encoded, decoded[0]


def flux_2(latents, means, variances, epsilon):
    import torch
    from diffusers import Flux2Pipeline
    decoded = []
    norm = SimpleNamespace(running_mean=torch.tensor(means), running_var=torch.tensor(variances))
    model = vae(decoded, batch_norm_eps=epsilon, latent_channels=2)
    model.bn = norm
    pipeline = Flux2Pipeline(scheduler=steps(), vae=model, text_encoder=None, tokenizer=None,
                             transformer=module(zero, config=SimpleNamespace(in_channels=8)))
    encoded = pipeline._unpatchify_latents(pipeline._encode_vae_image(latents, None))
    height, width = latents.shape[2:]
    pipeline(latents=pipeline._patchify_latents(latents), height=8 * height, width=8 * width, num_inference_steps=1,
             prompt_embeds=torch.zeros(1, 1, 1), output_type="pt")
    return encoded, decoded[0]


def compute():
    import torch
    torch.set_num_threads(4)
    torch.set_default_dtype(torch.float64)
    g = torch.Generator().manual_seed(1)

    def case(function, channels, record, *settings):
        latents = torch.randn((1, channels, 4, 6), generator=g)
        encoded, decoded = function(latents, *settings)
        return {"shape": list(latents.shape), "latents": flat(latents), "encoded": flat(encoded), "decoded": flat(decoded), **record}

    means, deviations = [-1.6574, 1.886, -1.383, 2.5155], [8.4927, 5.9022, 6.5498, 5.2299]
    packed, variances = torch.randn(8, generator=g).tolist(), (0.1 + torch.rand(8, generator=g)).tolist()
    return {
        "stable_diffusion_3": case(stable_diffusion_3, 16, {"scale": 1.5305, "shift": 0.0609}, 1.5305, 0.0609),
        "flux_1": case(flux, 16, {"scale": 0.3611, "shift": 0.1159}, 0.3611, 0.1159),
        "playground_v2_5": case(stable_diffusion_xl, 4, {"scale": 0.5, "means": means, "deviations": deviations}, 0.5, means, deviations),
        "flux_2": case(flux_2, 2, {"scale": 1.0, "patch_size": 2, "means": packed, "deviations": [(v + 1e-4) ** 0.5 for v in variances]},
                       packed, variances, 1e-4),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--write", action="store_true", help="write the fixture instead of comparing with it")
    if parser.parse_args().write:
        FIXTURE.write_text(json.dumps(compute(), allow_nan=False, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
        return 0
    expected, actual = json.loads(FIXTURE.read_text(encoding="utf-8")), json.loads(json.dumps(compute()))
    wrong = [f"{case} {name}" for case in expected for name in ("latents", "encoded", "decoded")
             if not all(abs(a - b) <= TOLERANCE for a, b in zip(expected[case][name], actual[case][name]))]
    print("differs: " + ", ".join(wrong) if wrong else "all values match")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
