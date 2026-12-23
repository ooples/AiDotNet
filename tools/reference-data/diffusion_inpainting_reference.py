"""Writes the fixture that pins AiDotNet's inpainting and editing loops to diffusers' FluxInpaintPipeline,
StableDiffusionInpaintPipeline and StableDiffusionInstructPix2PixPipeline.

The published pipelines run with a fixed formula in place of the network and latents in place of images, so the values
depend only on the noise, the mask and how each step puts the original back. The "crop" cases run the FLUX pipeline on whole
pictures with padding_mask_crop.

    python tools/reference-data/diffusion_inpainting_reference.py [--write]

Without --write the values are recomputed and compared with the fixture. Made with torch 2.16.0 and diffusers 0.43.0, whose
flow-matching scheduler computes in single precision.
"""
import argparse
import json
import pathlib
import sys
from types import SimpleNamespace

FIXTURE = pathlib.Path(__file__).resolve().parents[2] / "tests/AiDotNet.Tests/NeuralNetworks/ReferenceData/diffusion_inpainting_reference.json"
TOLERANCE = 1e-6
HEIGHT, WIDTH, STEPS = 6, 4, 4


def flat(t):
    return t.detach().double().flatten().tolist()


def inputs(channels, seed):
    import torch
    g = torch.Generator().manual_seed(seed)
    size = (2, channels, HEIGHT, WIDTH)
    return {
        "image": torch.randn(size, generator=g, dtype=torch.float64),
        "noise": torch.randn(size, generator=g, dtype=torch.float64),
        # One mask for both images, eight times the latent's size, with different values inside each latent pixel.
        "mask": (torch.rand((1, 1, 8 * HEIGHT, 8 * WIDTH), generator=g, dtype=torch.float64) > 0.5).double(),
    }


def stub(function, **config):
    import torch

    class Network(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.config = SimpleNamespace(**config)
            self.dtype, self.device = torch.float64, torch.device("cpu")

        def forward(self, *args, **kwargs):
            return (function(args[0] if args else kwargs["hidden_states"]),)

    return Network()


def predict(x):
    return 0.3 * x + 0.5 * x.cos()


def predict_masked(x):
    latents, mask, masked = x.split((4, 1, 4), dim=1)
    return predict(latents) + 0.2 * mask - 0.4 * masked


def record(values, result):
    return {"shape": list(values["image"].shape), "mask_shape": list(values["mask"].shape), "steps": STEPS,
            **{name: flat(value) for name, value in values.items()}, "output": flat(result)}


def flux():
    import torch
    from diffusers import FlowMatchEulerDiscreteScheduler, FluxInpaintPipeline
    values = inputs(16, 1)
    pipeline = FluxInpaintPipeline(
        scheduler=FlowMatchEulerDiscreteScheduler(shift=3.0), vae=None, text_encoder=None, tokenizer=None, text_encoder_2=None,
        tokenizer_2=None, transformer=stub(predict, in_channels=64, guidance_embeds=False))
    pipeline.latent_channels = 16
    pipeline.image_processor.register_to_config(vae_latent_channels=16)
    tokens = pipeline(
        image=values["image"], mask_image=values["mask"], latents=values["noise"].clone(), height=8 * HEIGHT, width=8 * WIDTH,
        masked_image_latents=values["image"],  # Read only by a network with more channels.
        strength=1.0, num_inference_steps=STEPS, prompt_embeds=torch.zeros(2, 1, 1), pooled_prompt_embeds=torch.zeros(2, 1),
        output_type="latent", return_dict=False)[0]
    return record(values, pipeline._unpack_latents(tokens, 8 * HEIGHT, 8 * WIDTH, 8))


def ddim():
    import torch
    from diffusers import DDIMScheduler
    scheduler = DDIMScheduler(beta_start=0.00085, beta_end=0.012, beta_schedule="scaled_linear", clip_sample=False,
                              timestep_spacing="trailing", set_alpha_to_one=False)
    # diffusers computes these in single precision; the first step divides by a square root of 0.07 and shows it.
    betas = torch.linspace(0.00085 ** 0.5, 0.012 ** 0.5, 1000, dtype=torch.float64) ** 2
    scheduler.alphas_cumprod = torch.cumprod(1.0 - betas, dim=0)
    scheduler.final_alpha_cumprod = scheduler.alphas_cumprod[0]
    return scheduler


def instruct_pix2pix():
    """The network reads the source image beside the latents, and a prompt of ones against a negative prompt of zeros."""
    import torch
    from diffusers import StableDiffusionInstructPix2PixPipeline
    values = inputs(4, 6)
    values.pop("mask")

    class Network(torch.nn.Module):
        config = SimpleNamespace(in_channels=8, sample_size=WIDTH, time_cond_proj_dim=None, _diffusers_version="0.43.0")
        dtype, device = torch.float64, torch.device("cpu")

        def forward(self, x, timestep, encoder_hidden_states, **kwargs):
            latents, source = x.split((4, 4), dim=1)
            return (predict(latents) - 0.4 * source + 0.1 * encoder_hidden_states[:, :1, :1, None] * (latents + source).cos(),)

    pipeline = StableDiffusionInstructPix2PixPipeline(
        vae=stub(None, scaling_factor=0.5, block_out_channels=[1, 1, 1, 1], latent_channels=4), text_encoder=None, tokenizer=None,
        scheduler=ddim(), safety_checker=None, feature_extractor=None, unet=Network(), requires_safety_checker=False)
    result = pipeline(
        image=values["image"], latents=values["noise"].clone(), num_inference_steps=STEPS, guidance_scale=7.5, image_guidance_scale=1.5,
        prompt_embeds=torch.ones(2, 1, 1), negative_prompt_embeds=torch.zeros(2, 1, 1), output_type="latent", return_dict=False)[0]
    return {"shape": list(values["image"].shape), "steps": STEPS, "scaling_factor": 0.5, "guidance_scale": 7.5, "image_guidance_scale": 1.5,
            **{name: flat(value) for name, value in values.items()}, "output": flat(result)}


def stable_diffusion(channels=4):
    import torch
    from diffusers import StableDiffusionInpaintPipeline
    values = inputs(4, 2)
    masked = values["image"] * (torch.nn.functional.interpolate(values["mask"], size=(HEIGHT, WIDTH)) < 0.5)
    vae = stub(None, scaling_factor=1.0, block_out_channels=[1, 1, 1, 1], latent_channels=4)
    pipeline = StableDiffusionInpaintPipeline(
        vae=vae, text_encoder=None, tokenizer=None, scheduler=ddim(), safety_checker=None, feature_extractor=None,
        unet=stub(predict if channels == 4 else predict_masked, in_channels=channels, sample_size=WIDTH, time_cond_proj_dim=None, _diffusers_version="0.43.0"),
        requires_safety_checker=False)
    result = pipeline(
        image=values["image"], mask_image=values["mask"], latents=values["noise"].clone(), height=8 * HEIGHT, width=8 * WIDTH,
        masked_image_latents=masked,
        strength=1.0, num_inference_steps=STEPS, guidance_scale=1.0, prompt_embeds=torch.zeros(2, 1, 1),
        output_type="latent", return_dict=False)[0]
    return record(values, result)


def cropped(seed, height, width, area, padding, blur=0.0, size=None):
    """The FLUX pipeline on 8-bit pictures with only the area around the mask generated; the VAE is the identity."""
    import torch
    import numpy as np
    from PIL import Image
    from diffusers import FlowMatchEulerDiscreteScheduler, FluxInpaintPipeline
    from diffusers.models.autoencoders.vae import DiagonalGaussianDistribution
    g = torch.Generator().manual_seed(seed)
    picture = torch.randint(0, 256, (height, width, 3), generator=g)
    # Smooth enough to look like a picture: noise would only test the overshoot.
    rows, columns = torch.meshgrid(torch.arange(height), torch.arange(width), indexing="ij")
    wave = 127.5 + 100 * torch.stack([torch.sin(rows / 5 + c) * torch.cos(columns / 7 - c) for c in range(3)], dim=-1)
    picture = (0.9 * wave + 0.1 * picture).round().to(torch.uint8)
    mask = torch.zeros(height, width, dtype=torch.uint8)
    top, left, bottom, right = area
    mask[top:bottom, left:right] = 255
    generated = size or (height, width)
    noise = 0.3 * torch.randn((1, 3, *generated), generator=g, dtype=torch.float64)

    vae = stub(None, scaling_factor=1.0, shift_factor=0.0, block_out_channels=[1], latent_channels=3)
    vae.encode = lambda x: SimpleNamespace(latents=x)

    def decode(x, return_dict):
        assert x.abs().max() < 1.0, "the pipeline would cut the picture off"
        return (x,)

    vae.decode = decode
    pipeline = FluxInpaintPipeline(
        scheduler=FlowMatchEulerDiscreteScheduler(shift=3.0), vae=vae, text_encoder=None, tokenizer=None, text_encoder_2=None,
        tokenizer_2=None, transformer=stub(lambda x: 0.3 * x + 0.2 * x.cos(), in_channels=12, guidance_embeds=False))
    image, mask_image = Image.fromarray(picture.numpy(), "RGB"), Image.fromarray(mask.numpy(), "L")
    mask_image = pipeline.mask_processor.blur(mask_image, blur) if blur else mask_image
    result = pipeline(
        image=image, mask_image=mask_image, latents=noise.clone(), height=generated[0], width=generated[1], padding_mask_crop=padding,
        strength=1.0, num_inference_steps=STEPS, prompt_embeds=torch.zeros(1, 1, 1), pooled_prompt_embeds=torch.zeros(1, 1),
        return_dict=False)[0][0]
    left, top, right, bottom = pipeline.mask_processor.get_crop_region(mask_image, generated[1], generated[0], pad=padding)
    return {"shape": [1, 3, height, width], "mask_shape": [1, 1, height, width], "noise_shape": list(noise.shape), "steps": STEPS,
            "padding": padding, "blur": blur, "region": [top, left, bottom - top, right - left],
            "image": flat(picture.permute(2, 0, 1)), "mask": flat(mask), "noise": flat(noise),
            "blurred": flat(torch.tensor(np.array(mask_image))), "output": flat(torch.tensor(np.array(result)).permute(2, 0, 1))}


def compute():
    import torch
    torch.set_num_threads(4)
    torch.set_default_dtype(torch.float64)
    return {"flux": flux(), "stable_diffusion": stable_diffusion(),
            "stable_diffusion_inpainting": stable_diffusion(9),
            "instruct_pix2pix": instruct_pix2pix(),
            # At the picture's own size; near a border, blurred and at a size of other proportions.
            "crop": cropped(3, 32, 24, (12, 8, 20, 15), 3), "crop_sized": cropped(4, 32, 40, (3, 25, 12, 36), 4, 1.5, (32, 24))}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--write", action="store_true", help="write the fixture instead of comparing with it")
    if parser.parse_args().write:
        FIXTURE.write_text(json.dumps(compute(), separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
        return 0
    expected, actual = json.loads(FIXTURE.read_text(encoding="utf-8")), json.loads(json.dumps(compute()))
    wrong = [f"{case} {name}" for case in expected for name in expected[case]
             if any(abs(a - b) > TOLERANCE for a, b in zip(*(v[case][name] if isinstance(v[case][name], list) else [v[case][name]]
                                                             for v in (expected, actual))))]
    print("differs: " + ", ".join(wrong) if wrong else "all values match")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
