"""SegGPT reference (SegGPTArchitectureTests): HuggingFace transformers' SegGptForImageSegmentation, the port of
baaivision/Painter's SegGPT (Wang et al., ICCV 2023), whose SegGptConfig defaults are the published seggpt-vit-large.

The model is built from SegGptConfig shrunk for the test: a 64x32 canvas (prompt over query, 32x32 each) of 8-pixel
patches, width 32, 4 layers, 4 heads, MLP 64, a 32-pixel pretraining position table (4x4, bicubically resized to the
8x4 grid), the streams merged after layer 1, layers 2 and 3 decoded by a 16-wide head. Every parameter is filled from
the formula below, which the C# test regenerates by name, and the model runs in float64 eval mode. HuggingFace computes
the attention softmax in float32 (dtype=torch.float32) even for a float64 model; the script runs it in float64 so the
comparison can be exact to rounding.

Inputs: a canvas [B, 6, 64, 32] of 0.5 + 0.5 sin(0.1 i + 0.3): channels 0-2 are the image canvas (its top half the
prompt image, its bottom half the query), channels 3-5 the mask canvas whose top half is the prompt mask (its bottom
half is masked by the network and never read). The loss is SegGptLoss with labels 0.5 + 0.5 cos(0.07 i).

Run with torch and transformers installed: python tools/reference-data/seggpt_reference.py
"""
import math
import os
import sys

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _fixture  # noqa: E402  (beside this script)

import transformers  # noqa: E402
from transformers import SegGptConfig, SegGptForImageSegmentation  # noqa: E402

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(REPO, "tests", "AiDotNet.Tests", "ComputerVision", "ReferenceData", "seggpt_reference.json")
SAMPLE_STRIDE = 7


def name_hash(name):
    return sum((i + 1) * ord(ch) for i, ch in enumerate(name)) % 9973


def uniform(name, count):
    """A 32-bit integer hash of (name, flat index) mapped to [-1, 1): exact in any language."""
    mask = np.uint64(0xFFFFFFFF)
    x = (np.arange(count, dtype=np.uint64) * np.uint64(0x9E3779B1) + np.uint64(name_hash(name)) * np.uint64(0x85EBCA77)) & mask
    x ^= x >> np.uint64(16)
    x = (x * np.uint64(0x85EBCA6B)) & mask
    x ^= x >> np.uint64(13)
    x = (x * np.uint64(0xC2B2AE35)) & mask
    x ^= x >> np.uint64(16)
    return torch.from_numpy(x.astype(np.float64) / 2147483648.0 - 1.0)


def value(name, shape):
    """Norm scales near 1, biases and position embeddings small, other tensors uniform with variance 1 / fan_in."""
    u = uniform(name, math.prod(shape))
    if name.endswith(".weight") and len(shape) == 1:
        v = 1.0 + 0.2 * u
    elif name.endswith(".bias") or name.endswith("position_embeddings"):
        v = 0.1 * u
    else:
        fan_in = math.prod(shape[1:]) if len(shape) > 1 else 1
        v = math.sqrt(3.0 / fan_in) * u
    return v.reshape(shape)


def sample(shape, f):
    i = torch.arange(math.prod(shape), dtype=torch.float64)
    return f(i).reshape(shape)


def config():
    return SegGptConfig(hidden_size=32, num_hidden_layers=4, num_attention_heads=4, mlp_dim=64, image_size=[64, 32],
                        patch_size=8, pretrain_image_size=32, merge_index=1, intermediate_hidden_state_indices=[2, 3],
                        decoder_hidden_size=16, drop_path_rate=0.0)


def record(output):
    flat = output.reshape(-1)
    return {"shape": list(output.shape), "sum": float(flat.sum()), "abs_sum": float(flat.abs().sum()),
            "samples": [float(v) for v in flat[::SAMPLE_STRIDE]]}


def main():
    args = _fixture.parse_args(__doc__)
    torch.set_default_dtype(torch.float64)
    softmax = F.softmax
    torch.nn.functional.softmax = lambda x, dim=None, dtype=None, **kw: softmax(x, dim=dim)
    data = {"generator": "tools/reference-data/seggpt_reference.py", "transformers": transformers.__version__,
            "sample_stride": SAMPLE_STRIDE, "cases": {},
            "paper_parameter_count": None}
    with torch.device("meta"):
        data["paper_parameter_count"] = sum(p.numel() for p in SegGptForImageSegmentation(SegGptConfig()).parameters())
    for name, batch in (("Batch2", 2), ("Batch1", 1)):
        model = SegGptForImageSegmentation(config()).double().eval()
        with torch.no_grad():
            for key, tensor in model.named_parameters():
                tensor.copy_(value(key, list(tensor.shape)))
            canvas = sample([batch, 6, 64, 32], lambda i: 0.5 + 0.5 * torch.sin(0.1 * i + 0.3))
            labels = sample([batch, 3, 32, 32], lambda i: 0.5 + 0.5 * torch.cos(0.07 * i))
            images, masks = canvas[:, :3], canvas[:, 3:]
            prompt, query, prompt_masks = images[:, :, :32], images[:, :, 32:], masks[:, :, :32]
            # The default mask (bottom half of the patches) once per sample: transformers' default is [1, P], which
            # SegGptLoss broadcasts over the batch while dividing by mask.sum(), so a batch of B would record B times the mean.
            num_patches = model.model.embeddings.patch_embeddings.num_patches
            masked = torch.cat([torch.zeros(num_patches // 2, dtype=torch.bool), torch.ones(num_patches - num_patches // 2, dtype=torch.bool)])
            output = model(pixel_values=query, prompt_pixel_values=prompt, prompt_masks=prompt_masks, labels=labels,
                           bool_masked_pos=masked.unsqueeze(0).repeat(batch, 1))
        data["cases"][name] = {"input_shape": [batch, 6, 64, 32], "parameter_count": sum(p.numel() for p in model.parameters()),
                               "output": record(output.pred_masks), "loss": float(output.loss)}
        print(name, list(output.pred_masks.shape), float(output.pred_masks.abs().sum()), float(output.loss))
    print("paper parameter count", data["paper_parameter_count"])
    _fixture.write_or_verify(OUT, data, args.write, relative_tolerance=1e-5, versions=("generator", "transformers"))


if __name__ == "__main__":
    main()
