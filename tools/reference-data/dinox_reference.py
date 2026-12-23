"""DINO-X reference: the parts Ren et al. 2024 adds to Grounding DINO 1.5's detector, in float64 on the CPU.

No code of DINO-X or T-Rex2 was published, so this is written from the papers, independently of the library's code:

- the visual prompt encoder: T-Rex2 (Jiang et al. 2024), section 3.1, equations 1 to 5, with Hugging Face's Grounding DINO
  deformable attention and sine embedding (Apache-2.0); layers are residual and post-normalized, which T-Rex2 does not say;
- the alignment loss: T-Rex2, equation 9;
- the mask head: DINO-X, section 2.1.1, with Mask2Former's lateral and output convolutions and three-layer query projection;
- the keypoint head and its losses: ED-Pose (Yang et al. 2023), section 3.3, without its human queries, and a visibility output.

The detector itself is checked by grounding_dino_reference.py and grounding_dino_15_edge_reference.py. Every parameter is
generated from its name on both sides (glamm_reference.synthetic). The names are this library's own.
Default: verify; --write: regenerate tests/AiDotNet.Tests/VisionLanguage/ReferenceData/dinox_reference.json.
"""

import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glamm_reference  # noqa: E402
from owl_reference import compare  # noqa: E402

FIXTURE = "tests/AiDotNet.Tests/VisionLanguage/ReferenceData/dinox_reference.json"
DIM, HEADS, POINTS, FFN, PROMPT_FFN, STRIDE_FOUR = 32, 4, 2, 64, 48, 4
SHAPES = [(8, 8), (4, 4), (2, 2)]
# Two categories: two boxes on one, a point on the other.
PROMPTS = [[[0.3, 0.4, 0.2, 0.3], [0.7, 0.5, 0.4, 0.6]], [[0.25, 0.75]]]
BOXES = [[0.4, 0.5, 0.5, 0.6], [0.6, 0.3, 0.3, 0.4]]
KEYPOINTS = 17
SIGMAS = [.026, .025, .025, .035, .035, .079, .079, .072, .072, .062, .062, .107, .107, .087, .087, .089, .089]


def tensor(name, *shape):
    import torch
    return torch.tensor(glamm_reference.synthetic(name, list(shape)), dtype=torch.float64).reshape(shape)


def noise(name, *shape):
    import torch
    return torch.tensor(glamm_reference.uniforms(name, math.prod(shape)), dtype=torch.float64).reshape(shape)


def linear(name, x, outputs):
    import torch.nn.functional as F
    return F.linear(x, tensor(f"{name}.weight", outputs, x.shape[-1]), tensor(f"{name}.bias", outputs))


def norm(name, x):
    import torch.nn.functional as F
    return F.layer_norm(x, x.shape[-1:], tensor(f"{name}.weight", x.shape[-1]), tensor(f"{name}.bias", x.shape[-1]), 1e-5)


def mlp(name, x, widths):
    for i, width in enumerate(widths):
        x = linear(f"{name}.layers.{i}", x, width)
        if i < len(widths) - 1:
            x = x.relu()
    return x


def attention(name, q, k, v, blocked=None):
    b, n, _ = q.shape
    q, k, v = (linear(f"{name}.{part}", x, DIM).reshape(b, -1, HEADS, DIM // HEADS).transpose(1, 2)
               for part, x in (("query", q), ("key", k), ("value", v)))
    scores = q @ k.transpose(-1, -2) / math.sqrt(DIM // HEADS)
    if blocked is not None:
        scores = scores.masked_fill(blocked, -1e9)
    return linear(f"{name}.out_proj", (scores.softmax(-1) @ v).transpose(1, 2).reshape(b, n, DIM), DIM)


def deformable(name, q, memory, reference):
    """Hugging Face's multi-scale deformable attention with this name's parameters; q [1, N, D], reference [1, N, L, 2 or 4]."""
    import torch
    from transformers import GroundingDinoConfig
    from transformers.models.grounding_dino.modeling_grounding_dino import GroundingDinoMultiscaleDeformableAttention
    config = GroundingDinoConfig(d_model=DIM, num_feature_levels=len(SHAPES))
    module = GroundingDinoMultiscaleDeformableAttention(config, num_heads=HEADS, n_points=POINTS).double()
    with torch.no_grad():
        for part, p in module.named_parameters():
            p.copy_(tensor(f"{name}.{part}", *p.shape))
    shapes = torch.tensor(SHAPES)
    starts = torch.cat([shapes.new_zeros(1), shapes.prod(1).cumsum(0)[:-1]])
    return module(hidden_states=q, encoder_hidden_states=memory, reference_points=reference, spatial_shapes=shapes,
                  spatial_shapes_list=SHAPES, level_start_index=starts)[0]


def sine(coordinates, features):
    from transformers.models.grounding_dino.modeling_grounding_dino import encode_sinusoidal_position_embedding
    return encode_sinusoidal_position_embedding(coordinates, num_pos_feats=features)


def visual_prompts(memory):
    import torch
    content = tensor("prompt.content", 2, DIM)
    rows = []
    for category, prompts in enumerate(PROMPTS):
        whole = [0.5, 0.5, 1.0, 1.0] if len(prompts[0]) == 4 else [0.5, 0.5]
        rows += [(category, p, 0) for p in prompts] + [(category, whole, 1)]
    queries, references = [], []
    for _, at, which in rows:
        kind = "box" if len(at) == 4 else "point"
        at = torch.tensor(at, dtype=torch.float64)
        place = linear(f"prompt.{kind}", sine(at[None], DIM), DIM)
        queries.append(linear(f"prompt.{kind}_query", torch.cat([content[which][None], place], 1), DIM))
        references.append(at.expand(1, 1, len(SHAPES), len(at)))
    for i in range(3):
        queries = [norm(f"prompt.layers.{i}.norm", (q[None] + deformable(f"prompt.layers.{i}.cross_attn", q[None], memory, r))[0])
                   for q, r in zip(queries, references)]
    q = torch.cat(queries)[None]
    category = torch.tensor([r[0] for r in rows])
    q = norm("prompt.self_norm", q + attention("prompt.self_attn", q, q, q, category[:, None] != category[None]))
    q = norm("prompt.final_norm", q + linear("prompt.fc2", linear("prompt.fc1", q, PROMPT_FFN).relu(), DIM))
    return q[0, [i for i, r in enumerate(rows) if r[2]]]


def group_norm(name, x):
    import torch.nn.functional as F
    return F.group_norm(x, 32, tensor(f"{name}.weight", DIM), tensor(f"{name}.bias", DIM), 1e-5)


def masks(memory, stride_four, queries):
    import torch
    import torch.nn.functional as F
    h, w = SHAPES[0]
    fine = memory[0, :h * w].T.reshape(1, DIM, h, w)
    lateral = group_norm("mask.lateral_norm", F.conv2d(stride_four, tensor("mask.lateral.weight", DIM, STRIDE_FOUR, 1, 1)))
    y = lateral + F.interpolate(fine, size=stride_four.shape[-2:], mode="bilinear", align_corners=False)
    y = group_norm("mask.output_norm", F.conv2d(y, tensor("mask.output.weight", DIM, DIM, 3, 3), padding=1)).relu()
    y = F.conv2d(y, tensor("mask.features.weight", DIM, DIM, 1, 1), tensor("mask.features.bias", DIM))
    return torch.einsum("qd,dhw->qhw", mlp("mask.embed", queries, [DIM] * 3), y[0])


def logit(x):
    import torch
    return torch.special.logit(x, eps=1e-5)


def keypoints(memory, queries, boxes):
    import torch
    n = "keypoints.0"
    m = len(boxes)
    hidden = queries[:, None] + tensor(f"{n}.embeddings", KEYPOINTS, DIM)[None]
    centers = (logit(boxes[:, None, :2]) + mlp(f"{n}.centers", queries, [DIM, DIM, 2 * KEYPOINTS]).reshape(m, KEYPOINTS, 2)).sigmoid()
    sizes = boxes[:, None, 2:] * tensor(f"{n}.sizes", KEYPOINTS, 2)[None]
    points, visibility = [centers], []
    for i in range(2):
        name = f"{n}.decoder.{i}"
        reference = torch.cat([centers, sizes], -1)
        position = mlp(f"{n}.position", sine(reference, DIM // 2), [DIM, DIM])
        q = hidden + position
        hidden = norm(f"{name}.self_norm", hidden + attention(f"{name}.self_attn", q, q, hidden))
        windows = reference.reshape(1, m * KEYPOINTS, 1, 4).expand(-1, -1, len(SHAPES), -1)
        hidden = norm(f"{name}.cross_norm", hidden + deformable(f"{name}.cross_attn", (hidden + position).reshape(1, -1, DIM), memory, windows)
                      .reshape(m, KEYPOINTS, DIM))
        hidden = norm(f"{name}.final_norm", hidden + linear(f"{name}.fc2", linear(f"{name}.fc1", hidden, FFN).relu(), DIM))
        centers = (logit(centers) + mlp(f"{n}.refinement", hidden, [DIM, DIM, 2])).sigmoid()
        points.append(centers)
        visibility.append(linear(f"{n}.visibility", hidden, 1)[..., 0])
    return points, visibility


def keypoint_losses(points, visibility, boxes):
    import torch
    import torch.nn.functional as F
    gold = noise("gold keypoints", len(boxes), KEYPOINTS, 2)
    seen = noise("visible", len(boxes), KEYPOINTS) > 0.3
    l1 = oks = sight = 0
    for p in points:
        l1 = l1 + (p - gold).abs().sum(-1)[seen].sum() / seen.sum()
        squared = ((p - gold) ** 2).sum(-1)
        similarity = torch.exp(-squared / (2 * boxes[:, 2:].prod(-1)[:, None] * (2 * torch.tensor(SIGMAS, dtype=torch.float64)) ** 2))
        oks = oks + 1 - torch.stack([s[v].mean() for s, v in zip(similarity, seen)]).mean()
    for v in visibility:
        sight = sight + F.binary_cross_entropy_with_logits(v, seen.double())
    return [l1.item(), oks.item(), sight.item()]


def compute():
    import torch
    import torch.nn.functional as F
    tokens = sum(h * w for h, w in SHAPES)
    memory = noise("memory", 1, tokens, DIM) - 0.5
    stride_four = noise("stride four", 1, STRIDE_FOUR, 16, 16) - 0.5
    queries = noise("queries", len(BOXES), DIM) - 0.5
    boxes = torch.tensor(BOXES, dtype=torch.float64)
    with torch.no_grad():
        prompts = visual_prompts(memory)
        points, visibility = keypoints(memory, queries, boxes)
        return {"prompts": prompts.flatten().tolist(),
                "alignment": F.cross_entropy(prompts @ (noise("words", 2, DIM) - 0.5).T, torch.arange(2)).item(),
                "masks": masks(memory, stride_four, queries).flatten().tolist(),
                "points": [p.flatten().tolist() for p in points], "visibility": [v.flatten().tolist() for v in visibility],
                "keypoint_losses": keypoint_losses(points, visibility, boxes)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    write = parser.parse_args().write
    result = compute()
    if write:
        with open(FIXTURE, "w", encoding="utf-8", newline="\n") as f:
            json.dump(result, f)
            f.write("\n")
        print("wrote", result["alignment"], result["keypoint_losses"])
        return
    with open(FIXTURE, encoding="utf-8") as f:
        compare(json.load(f), result)
    print("The fixture matches.")


if __name__ == "__main__":
    main()
