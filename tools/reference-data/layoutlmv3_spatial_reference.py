"""LayoutLMv2/v3 layout embedding and spatial-aware attention bias (Huang et al. 2022; transformers LayoutLMv3).

1. Layout embedding: transformers LayoutLMv3TextEmbeddings.calculate_spatial_position_embeddings (the v2/v3 concatenation
   [x(x0) | y(y0) | x(x1) | y(y1) | h | w]) plus word and 1-D position tables, hidden 12, coordinate_size 2,
   shape_size 2, vocab 10, 16 positions, 1024 2-D positions. Every table is 2u - 1 with u = uniforms(name, count)
   (EastReferenceTests.Uniforms), row-major [rows, dim]. Recorded: the sum for six packed (id, x0, y0, x1, y1) rows.
2. Attention bias: transformers LayoutLMv3Encoder._compute_position_bias (1-D 32 buckets / 128, 2-D 64 / 256, divided
   by sqrt(hidden / heads)) with hidden 8, 2 heads; bucket tables uniforms-filled as [buckets, heads] (the transpose of
   the bias-free Linear weight). Recorded: the [1, 2, 6, 6] bias and the buckets of every offset in [-300, 300].
Default: verify; --write: regenerate tests/AiDotNet.Tests/ComputerVision/ReferenceData/layoutlmv3_spatial_reference.json.
"""
import argparse
import json
import sys

import numpy as np
import torch
from transformers import LayoutLMv3Config
from transformers.models.layoutlmv3.modeling_layoutlmv3 import LayoutLMv3Encoder, LayoutLMv3TextEmbeddings

FIXTURE = "tests/AiDotNet.Tests/ComputerVision/ReferenceData/layoutlmv3_spatial_reference.json"
ROWS = [[3, 0, 10, 40, 30], [7, 3, 10, 90, 500], [1, 40, 500, 200, 520], [9, 200, 20, 999, 300],
        [2, 700, 999, 700, 999], [5, 999, 300, 999, 700]]
POSITIONS = [0, 1, 5, 20, 90, 300]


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


def table(name, rows, dim):
    return torch.tensor(2 * uniforms(name, rows * dim) - 1, dtype=torch.float64).reshape(rows, dim)


def layout_embedding():
    cfg = LayoutLMv3Config(hidden_size=12, coordinate_size=2, shape_size=2, max_2d_position_embeddings=1024,
                           vocab_size=10, max_position_embeddings=16)
    emb = LayoutLMv3TextEmbeddings(cfg).double()
    with torch.no_grad():
        emb.x_position_embeddings.weight.copy_(table("x", 1024, 2))
        emb.y_position_embeddings.weight.copy_(table("y", 1024, 2))
        emb.h_position_embeddings.weight.copy_(table("h", 1024, 2))
        emb.w_position_embeddings.weight.copy_(table("w", 1024, 2))
        rows = torch.tensor(ROWS)
        spatial = emb.calculate_spatial_position_embeddings(rows[None, :, 1:])[0]
        word = table("word", 10, 12)[rows[:, 0]]
        position = table("position", 16, 12)[: len(ROWS)]
        return (word + position + spatial).reshape(-1).tolist()


def attention_bias():
    cfg = LayoutLMv3Config(hidden_size=8, num_attention_heads=2, num_hidden_layers=1, intermediate_size=16)
    enc = LayoutLMv3Encoder(cfg).double()
    with torch.no_grad():
        enc.rel_pos_bias.weight.copy_(table("rel1d", 32, 2).T)
        enc.rel_pos_x_bias.weight.copy_(table("relx", 64, 2).T)
        enc.rel_pos_y_bias.weight.copy_(table("rely", 64, 2).T)
        bbox = torch.tensor(ROWS)[None, :, 1:]
        bias = enc._compute_position_bias(torch.tensor([POSITIONS]), bbox)
        offsets = torch.arange(-300, 301)
        b1 = enc.relative_position_bucket(offsets, num_buckets=32, max_distance=128)
        b2 = enc.relative_position_bucket(offsets, num_buckets=64, max_distance=256)
    return bias.reshape(-1).tolist(), b1.tolist(), b2.tolist()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--write", action="store_true")
    args = ap.parse_args()
    bias, b1, b2 = attention_bias()
    data = {"rows": ROWS, "positions": POSITIONS, "layout_embedding": layout_embedding(), "attention_bias": bias,
            "buckets_1d": b1, "buckets_2d": b2}
    if args.write:
        with open(FIXTURE, "w") as f:
            json.dump(data, f)
        print("wrote", FIXTURE)
        return
    with open(FIXTURE) as f:
        saved = json.load(f)
    for key in ("layout_embedding", "attention_bias"):
        err = float(np.max(np.abs(np.array(saved[key]) - np.array(data[key]))))
        print(key, "max |diff| =", err)
        if err > 1e-12:
            sys.exit(1)
    if saved["buckets_1d"] != b1 or saved["buckets_2d"] != b2:
        sys.exit(1)


if __name__ == "__main__":
    main()
