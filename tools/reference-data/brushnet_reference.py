"""Writes the fixture that pins AiDotNet's BrushNet to the official code (TencentARC/BrushNet, Apache 2.0).

The official U-Net, BrushNet and pipeline run at a small size with weights from a formula in double precision. Each case records
what the second network starts from, predictions, the loss and gradients of a training step of the second network, and what the pipeline draws.

    python tools/reference-data/brushnet_reference.py CHECKOUT [--write]

CHECKOUT is a clone of https://github.com/TencentARC/BrushNet. Without --write the values are recomputed and compared with the
fixture. Made with torch 2.16.0 and diffusers 0.43.0, into which the official files are loaded.
"""
import argparse
import importlib
import importlib.util
import json
import math
import pathlib
import sys
import types
from types import SimpleNamespace

FIXTURE = pathlib.Path(__file__).resolve().parents[2] / "tests/AiDotNet.Tests/NeuralNetworks/ReferenceData/brushnet_reference.json"
TOLERANCE = 1e-9
STEPS = 4
DEVIATION = math.exp(-1)


def load(checkout):
    import diffusers.loaders
    import diffusers.models
    import diffusers.pipelines.stable_diffusion.pipeline_stable_diffusion  # noqa: F401
    source = pathlib.Path(checkout) / "src/diffusers"

    def replace(name, file):
        spec = importlib.util.spec_from_file_location(name, source / file)
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module

    replace("diffusers.models.unets.unet_2d_blocks", "models/unets/unet_2d_blocks.py")
    unet = replace("diffusers.models.unets.unet_2d_condition", "models/unets/unet_2d_condition.py")
    brushnet = replace("diffusers.models.brushnet", "models/brushnet.py")
    diffusers.models.BrushNetModel = brushnet.BrushNetModel
    diffusers.models.UNet2DConditionModel = unet.UNet2DConditionModel
    diffusers.loaders.LoraLoaderMixin = diffusers.loaders.StableDiffusionLoraLoaderMixin
    package = types.ModuleType("diffusers.pipelines.brushnet")
    package.__path__ = []
    sys.modules[package.__name__] = package
    pipeline = replace("diffusers.pipelines.brushnet.pipeline_brushnet", "pipelines/brushnet/pipeline_brushnet.py")
    return unet.UNet2DConditionModel, brushnet.BrushNetModel, pipeline.StableDiffusionBrushNetPipeline


def flat(t):
    return t.detach().double().flatten().tolist()


def tensors(values):
    return {name: {"shape": list(value.shape), "values": flat(value)} for name, value in values.items()}


def phase(name):
    return sum(ord(character) * (i + 1) for i, character in enumerate(name)) % 1000 / 100


def wave(name, count, seed):
    import torch
    return torch.sin(0.7 * torch.arange(count, dtype=torch.float64) + phase(name) + seed)


def fill(module, seed):
    """Weights a formula gives, so that the fixture needs none."""
    import torch
    with torch.no_grad():
        for name, value in module.named_parameters():
            value.copy_((0.4 * wave(name, value.numel(), seed) / max(1, value[0].numel()) ** 0.5).reshape(value.shape))


def summary(values):
    """Two numbers per tensor: its product with a wave, which depends on every value's place, and its sum of squares."""
    return {name: [(wave(name, value.numel(), 5) * value.detach().flatten()).sum().item(), value.detach().square().sum().item()]
            for name, value in values.items()}


def networks(unet_type, brushnet_type, large):
    import torch
    torch.manual_seed(0)
    config = dict(
        in_channels=4, out_channels=4, block_out_channels=(32, 64), layers_per_block=1, sample_size=8, attention_head_dim=2,
        cross_attention_dim=8)
    if large:
        # SDXL's: no attention at full size, deeper transformers, and the pooled text and picture sizes in the time embedding.
        config.update(
            down_block_types=("DownBlock2D", "CrossAttnDownBlock2D"), up_block_types=("CrossAttnUpBlock2D", "UpBlock2D"),
            transformer_layers_per_block=(1, 2), use_linear_projection=True, addition_embed_type="text_time",
            addition_time_embed_dim=24, projection_class_embeddings_input_dim=6 * 24 + 16)
    else:
        config.update(down_block_types=("CrossAttnDownBlock2D", "DownBlock2D"), up_block_types=("UpBlock2D", "CrossAttnUpBlock2D"))
    unet = unet_type(**config).double()
    fill(unet, 1)
    brushnet = brushnet_type.from_unet(unet).double()
    # from_unet makes both networks hold the same bias, which freezing the U-Net then freezes in the second one too. A second
    # network loaded from a file has its own, which is trained; so has AiDotNet's.
    brushnet.conv_in_condition.bias = torch.nn.Parameter(brushnet.conv_in_condition.bias.detach().clone())
    return unet, brushnet


def predict(unet, brushnet, sample, timestep, text, condition, added=None, **settings):
    down, mid, up = brushnet(sample, timestep, encoder_hidden_states=text, brushnet_cond=condition, return_dict=False,
                             added_cond_kwargs=added, **settings)
    return unet(sample, timestep, encoder_hidden_states=text, down_block_add_samples=list(down), mid_block_add_sample=mid,
                up_block_add_samples=list(up), added_cond_kwargs=added, return_dict=False)[0]


def case(official, large):
    import torch
    unet, brushnet = networks(official[0], official[1], large)
    g = torch.Generator().manual_seed(2)
    sample, masked, target = (torch.randn((2, 4, 8, 8), generator=g, dtype=torch.float64) for _ in range(3))
    kept = (torch.rand((2, 1, 8, 8), generator=g, dtype=torch.float64) > 0.5).double()
    text = torch.randn((2, 3, 8), generator=g, dtype=torch.float64)
    timesteps = torch.tensor([501, 37])
    added = {"text_embeds": torch.randn((2, 16), generator=g, dtype=torch.float64),
             "time_ids": torch.tensor([[64.0, 64, 0, 0, 64, 64]] * 2, dtype=torch.float64)} if large else None
    condition = torch.cat([masked, kept], 1)

    # What the second network starts from, before its zero convolutions have learned anything.
    start = {name: value.clone() for name, value in brushnet.state_dict().items() if not name.startswith("brushnet_")}
    untrained = predict(unet, brushnet, sample, 501, text, condition, added)
    assert torch.equal(untrained, unet(sample, 501, encoder_hidden_states=text, added_cond_kwargs=added, return_dict=False)[0])
    fill(brushnet, 3)

    values = {"alone": untrained, "sample": sample, "masked": masked, "kept": kept, "text": text, "target": target,
              "prediction": predict(unet, brushnet, sample, 501, text, condition, added),
              "scaled": predict(unet, brushnet, sample, 501, text, condition, added, conditioning_scale=0.7),
              "guessed": predict(unet, brushnet, sample, 501, text, condition, added, conditioning_scale=0.7, guess_mode=True)}
    if large:
        values["pooled"] = added["text_embeds"]

    unet.requires_grad_(False)
    loss = torch.nn.functional.mse_loss(predict(unet, brushnet, sample, timesteps, text, condition, added), target)
    loss.backward()
    result = {"start": summary(start), "timesteps": timesteps.tolist(), "gradients": summary({name: value.grad for name, value in brushnet.named_parameters()}),
              "loss": loss.item(), **tensors(values)}
    if not large:
        result.update(pipeline(official[2], unet, brushnet))
    return result


def pipeline(pipeline_type, unet, brushnet):
    """The pipeline with an identity in place of the VAE's network."""
    import torch
    from diffusers import AutoencoderKL
    sys.path.insert(0, str(pathlib.Path(__file__).parent))
    from diffusion_inpainting_reference import ddim
    g = torch.Generator().manual_seed(4)

    class Vae(AutoencoderKL):
        def __init__(self):
            super().__init__(in_channels=4, out_channels=4, latent_channels=4, block_out_channels=(4,), norm_num_groups=1)

        def encode(self, x):
            return SimpleNamespace(latent_dist=SimpleNamespace(sample=lambda: x + DEVIATION * values["draw"] if sampled else x))

    image, noise = (torch.randn((1, 4, 8, 8), generator=g, dtype=torch.float64) for _ in range(2))
    image = image.clamp(-1, 1)
    mask = (torch.rand((1, 1, 8, 8), generator=g, dtype=torch.float64) > 0.5).double()
    prompt, negative = (torch.randn((1, 3, 8), generator=g, dtype=torch.float64) for _ in range(2))
    # What the VAE's distribution draws for the masked image, at a log variance of -2.
    drawn = torch.randn((1, 4, 8, 8), generator=g, dtype=torch.float64)
    values = {"image": image, "mask": mask, "noise": noise, "prompt": prompt, "negative": negative, "draw": drawn}
    sampled = True

    def draw(**settings):
        run = pipeline_type(vae=Vae().double(), text_encoder=None, tokenizer=None, unet=unet, brushnet=brushnet, scheduler=ddim(),
                            safety_checker=None, feature_extractor=None, requires_safety_checker=False)
        run.set_progress_bar_config(disable=True)
        # As in test_brushnet.py, the caller makes the masked area black; -1 is black once the picture is a tensor.
        return run(image=image * (1 - mask) - mask, mask=2 * mask.expand(1, 3, 8, 8) - 1, height=8, width=8, latents=noise.clone(),
                   num_inference_steps=STEPS, guidance_scale=7.5, prompt_embeds=prompt, negative_prompt_embeds=negative,
                   output_type="latent", return_dict=False, **settings)[0]

    values["drawn"] = draw()
    values["drawn_part"] = draw(brushnet_conditioning_scale=0.6, control_guidance_start=0.25, control_guidance_end=0.75)
    values["drawn_guessing"] = draw(guess_mode=True)
    sampled = False
    values["drawn_mean"] = draw()
    return tensors({f"pipeline_{name}": value for name, value in values.items()})


def compute(checkout):
    import torch
    torch.set_num_threads(4)
    torch.set_default_dtype(torch.float64)
    official = load(checkout)
    return {"stable_diffusion": case(official, False), "stable_diffusion_xl": case(official, True)}


def numbers(value):
    if isinstance(value, dict):
        return [n for v in value.values() for n in numbers(v)]
    if isinstance(value, list):
        return [n for v in value for n in numbers(v)]
    return [value] if isinstance(value, (int, float)) else []


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("checkout")
    parser.add_argument("--write", action="store_true", help="write the fixture instead of comparing with it")
    arguments = parser.parse_args()
    actual = json.loads(json.dumps(compute(arguments.checkout)))
    if arguments.write:
        FIXTURE.write_text(json.dumps(actual, separators=(",", ":")) + "\n", encoding="utf-8", newline="\n")
        return 0
    expected = json.loads(FIXTURE.read_text(encoding="utf-8"))
    wrong = [f"{case} {name}" for case in expected for name in expected[case]
             if len(numbers(expected[case][name])) != len(numbers(actual[case][name]))
             or any(abs(a - b) > TOLERANCE for a, b in zip(numbers(expected[case][name]), numbers(actual[case][name])))]
    print("differs: " + ", ".join(wrong) if wrong else "all values match")
    return 1 if wrong else 0


if __name__ == "__main__":
    sys.exit(main())
