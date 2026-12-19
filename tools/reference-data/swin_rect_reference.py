"""Swin block on a non-square token map: transformers SwinLayer (Liu et al. 2021) with input_dimensions = (8, 12).

The block (dim 8, 2 heads, window 4, shift 2, exact GELU, LayerNorm eps 1e-5) gets weights named as the original Swin
state dict (norm1, attn.qkv, attn.relative_position_bias_table, attn.proj, norm2, mlp.fc1, mlp.fc2), generated from an
integer hash of the name (synthetic(), as craft_reference.py; the C# test reproduces it). The input is one 8 x 12 map,
row-major, uniform in [-1, 1). Recorded: the block output in float64.
Default: verify; --write: regenerate tests/AiDotNet.Tests/ComputerVision/ReferenceData/swin_rect_reference.json.
"""
import argparse
import json
import math
import sys

import numpy as np

FIXTURE = "tests/AiDotNet.Tests/ComputerVision/ReferenceData/swin_rect_reference.json"
H, W, DIM, HEADS, WINDOW, SHIFT = 8, 12, 8, 2, 4, 2


def uniforms(name, count):
    h = 2166136261
    for ch in name.encode("ascii"):
        h = ((h ^ ch) * 16777619) & 0xFFFFFFFF
    mask = np.uint64(0xFFFFFFFF)
    j = np.arange(count, dtype=np.uint64)
    x = (np.uint64(h) ^ ((j * np.uint64(2654435761)) & mask)) & mask
    x ^= (x << np.uint64(13)) & mask
    x ^= x >> np.uint64(17)
    x ^= (x << np.uint64(5)) & mask
    return x.astype(np.float64) / 4294967296.0


def synthetic(name, shape):
    count = int(np.prod(shape))
    u = uniforms(name, count)
    if len(shape) == 1 and name.endswith(".weight"):
        return (0.5 + u).reshape(shape)
    if name.endswith(".bias"):
        return (0.1 * (2 * u - 1)).reshape(shape)
    fan_in = count // shape[0]
    return (math.sqrt(6.0 / fan_in) * (2 * u - 1)).reshape(shape)


def run():
    import torch
    from transformers import SwinConfig
    from transformers.models.swin.modeling_swin import SwinLayer

    torch.set_default_dtype(torch.float64)
    config = SwinConfig(embed_dim=DIM, window_size=WINDOW, hidden_act="gelu", layer_norm_eps=1e-5, mlp_ratio=4.0,
                        qkv_bias=True, drop_path_rate=0.0, hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0)
    config._attn_implementation = "eager"
    layer = SwinLayer(config, dim=DIM, input_resolution=(H, W), num_heads=HEADS, shift_size=SHIFT).double().eval()
    t = lambda name, shape: torch.tensor(synthetic(name, shape))
    qkv = t("attn.qkv.weight", (3 * DIM, DIM))
    qkv_b = t("attn.qkv.bias", (3 * DIM,))
    table = layer.attention.relative_position_bias.relative_position_bias_table
    sd = {
        "layernorm_before.weight": t("norm1.weight", (DIM,)), "layernorm_before.bias": t("norm1.bias", (DIM,)),
        "attention.q_proj.weight": qkv[:DIM], "attention.q_proj.bias": qkv_b[:DIM],
        "attention.k_proj.weight": qkv[DIM:2 * DIM], "attention.k_proj.bias": qkv_b[DIM:2 * DIM],
        "attention.v_proj.weight": qkv[2 * DIM:], "attention.v_proj.bias": qkv_b[2 * DIM:],
        "attention.relative_position_bias.relative_position_bias_table": t("attn.relative_position_bias_table", tuple(table.shape)),
        "attention.o_proj.weight": t("attn.proj.weight", (DIM, DIM)), "attention.o_proj.bias": t("attn.proj.bias", (DIM,)),
        "layernorm_after.weight": t("norm2.weight", (DIM,)), "layernorm_after.bias": t("norm2.bias", (DIM,)),
        "mlp.fc1.weight": t("mlp.fc1.weight", (4 * DIM, DIM)), "mlp.fc1.bias": t("mlp.fc1.bias", (4 * DIM,)),
        "mlp.fc2.weight": t("mlp.fc2.weight", (DIM, 4 * DIM)), "mlp.fc2.bias": t("mlp.fc2.bias", (DIM,)),
    }
    layer.load_state_dict(sd, strict=True)
    x = torch.tensor(2 * uniforms("x", H * W * DIM) - 1).reshape(1, H * W, DIM)
    with torch.no_grad():
        y = layer(x, (H, W))
        y = y[0] if isinstance(y, tuple) else y
    with torch.no_grad():
        swapped = layer(x, (W, H))
        swapped = swapped[0] if isinstance(swapped, tuple) else swapped
    print("max |output(8x12) - output(12x8)| =", float((y - swapped).abs().max()))
    return {"height": H, "width": W, "dim": DIM, "heads": HEADS, "window": WINDOW, "shift": SHIFT,
            "output": y.reshape(-1).tolist()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    data = run()
    if args.write:
        with open(FIXTURE, "w") as f:
            json.dump(data, f)
        print("wrote", FIXTURE)
        return 0
    with open(FIXTURE) as f:
        old = json.load(f)
    for key in ("height", "width", "dim", "heads", "window", "shift"):
        if old.get(key) != data[key]:
            print(key, old.get(key), "!=", data[key])
            return 1
    if len(old["output"]) != len(data["output"]):
        print("output length", len(old["output"]), "!=", len(data["output"]))
        return 1
    diff = max(abs(a - b) for a, b in zip(old["output"], data["output"], strict=True))
    print("max diff", diff)
    return 0 if diff < 1e-12 else 1


if __name__ == "__main__":
    sys.exit(main())
