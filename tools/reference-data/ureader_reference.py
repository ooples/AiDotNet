"""Check the UReader v1 page prefix and cached generation against PyTorch on CPU.

The published evaluation uses X-PLUG/mPLUG-DocOwl f91a7685 UReader/configs/sft/release.yaml.
See pipeline/data_utils/processors/doc_processor.py (anchor_rank and
DocNewMultiScaleSFTProcessor) and mplug_owl/modeling_mplug_owl.py (post positions).
Model and precision notes are in mplug_docowl_reference.py. No weights are downloaded.
"""
import argparse
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
from PIL import Image
import torch
from torch.nn import functional as F
from transformers.models.llama.modeling_llama import LlamaRMSNorm, LlamaRotaryEmbedding

from mplug_docowl_reference import abstractor, networks, parameter, reference, rms, rotary, softmax, visual_states


ANCHORS = (
    (1, 1), (1, 2), (2, 1), (1, 3), (3, 1), (1, 4), (2, 2), (4, 1),
    (1, 5), (5, 1), (1, 6), (2, 3), (3, 2), (6, 1), (1, 7), (7, 1),
    (1, 8), (2, 4), (4, 2), (8, 1), (1, 9), (3, 3), (9, 1), (1, 10),
    (2, 5), (5, 2), (10, 1), (1, 11), (11, 1), (2, 6), (3, 4), (4, 3),
    (6, 2), (2, 7), (7, 2), (3, 5), (5, 3), (2, 8), (4, 4), (8, 2),
    (2, 9), (3, 6), (6, 3), (9, 2), (2, 10), (4, 5), (5, 4), (10, 2),
)
SIDE = 28


def grid(height, width):
    boxes = torch.tensor(ANCHORS, dtype=torch.long) * SIDE
    shape = boxes.clone()
    shape[:, 0] = (height / width) * boxes[:, 1].float()

    def iou(other):
        intersection = torch.minimum(boxes, other).prod(dim=1)
        union = boxes.prod(dim=1) + other.prod(dim=1) - intersection
        return intersection.float() / (union.float() + 1e-5)

    index = (100 * iou(shape) + iou(torch.tensor([[height, width]]))).argmax()
    return ANCHORS[index]


def tiles(weight=parameter):
    height, width = 37, 73
    page = np.arange(3 * height * width, dtype=np.uint8).reshape(3, height, width)
    page = Image.fromarray(page.transpose(1, 2, 0))
    rows, columns = grid(height, width)

    def resize(r, c):
        pixels = page.resize((SIDE * c, SIDE * r), Image.Resampling.BICUBIC)
        return torch.tensor(np.asarray(pixels)).permute(2, 0, 1) / 255

    details = resize(rows, columns).reshape(3, rows, SIDE, columns, SIDE)
    detail_images = details.permute(1, 3, 0, 2, 4).flatten(0, 1)
    image = torch.cat((resize(1, 1).unsqueeze(0), detail_images))
    overview = max(max(pair) for pair in ANCHORS)
    coordinates = [(overview, overview)] + [(r, c) for r in range(rows) for c in range(columns)]
    row, col = (weight(f"abstractor.cut_patch_embedding_{axis}.weight", 15, 8) for axis in "hw")
    positions = [(row[r] + col[c]) / 2 for r, c in coordinates]
    return image, positions


def parameter_order():
    """The public C# gradient vector follows layer order, with dense weights [in, out]."""
    vision = "vision_model."
    block = vision + "encoder.layers.0."
    bridge = "abstractor.encoder.layers.0.crossattention."
    layer = "language_model.model.layers.0."
    for stem in ["embeddings.patch_embedding.weight", "embeddings.class_embedding",
                 "embeddings.position_embedding.weight"]:
        yield vision + stem
    for stem in [vision + "pre_layrnorm", block + "layer_norm1",
                 *(block + "self_attn." + key + "_proj" for key in ("q", "k", "v", "out")),
                 block + "layer_norm2", block + "mlp.fc1", block + "mlp.fc2", vision + "post_layernorm"]:
        yield from (stem + ".weight", stem + ".bias")
    yield "query_tokens"
    for stem in ["norm1", "normk", "attention.query", "attention.key", "attention.value", "output.out_proj",
                 "output.norm2", "output.mlp.w1", "output.mlp.w3", "output.mlp.ffn_ln", "output.mlp.w2"]:
        yield from (bridge + stem + ".weight", bridge + stem + ".bias")
    yield from ("abstractor.cut_patch_embedding_h.weight", "abstractor.cut_patch_embedding_w.weight",
                "abstractor.visual_fc.weight", "abstractor.visual_fc.bias", "abstractor.vit_eos",
                "language_model.model.embed_tokens.weight", layer + "input_layernorm.weight")
    for letter in "qkvo":
        yield layer + "self_attn." + letter + "_proj.weight"
    yield layer + "post_attention_layernorm.weight"
    for stem in ("gate", "up", "down"):
        yield layer + "mlp." + stem + "_proj.weight"
    yield "language_model.model.norm.weight"
    yield "language_model.lm_head.weight"


@patch.object(LlamaRMSNorm, "forward", rms)
@patch.object(LlamaRotaryEmbedding, "forward", rotary)
@patch.object(F, "softmax", softmax)
def training():
    """One scored answer token, the masked LLaMA objective in UReader/mplug_owl/modeling_mplug_owl.py.

    Exercise the native all-parameter AdamW step at double precision, without dropout.
    The release's distributed schedule and parameter freezing are outside this comparison.
    """
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    vision, decoder = networks()
    extra = {}

    def trainable(name, *shape):
        if name not in extra:
            extra[name] = torch.nn.Parameter(parameter(name, *shape))
        return extra[name]

    def forward():
        x, positions = tiles(trainable)
        hidden = visual_states(vision, x)
        images = [abstractor(vision.post_layernorm(features), 32, offset, trainable)
                  for features, offset in zip(hidden.split(1), positions, strict=True)]
        prefix = torch.cat([decoder.get_input_embeddings()(torch.tensor([[1]])), *images], dim=1)
        return decoder(inputs_embeds=prefix, use_cache=False).logits[:, -1]

    scores = forward()
    params = {"vision_model." + key: value for key, value in vision.named_parameters()}
    params.update(extra)
    params.update({"language_model." + key: value for key, value in decoder.named_parameters()})
    keys = list(parameter_order())
    assert len(keys) == len(params) and set(keys) == set(params)

    def flatten(gradients):
        flat = []
        for key in keys:
            value = params[key].grad if gradients else params[key].detach()
            if value.ndim > 1 and key.endswith(".weight") and "embedding" not in key and "embed_tokens" not in key:
                value = value.T
            elif key == "vision_model.embeddings.patch_embedding.weight":
                value = value.flatten(1).T
            flat.extend(value.flatten().tolist())
        return flat

    optimizer = torch.optim.AdamW(params.values(), lr=1e-4, weight_decay=0.01, foreach=False)
    loss = F.cross_entropy(scores, torch.tensor([3]))
    loss.backward()
    gradients = flatten(gradients=True)
    torch.nn.utils.clip_grad_norm_(params.values(), 1.0)
    optimizer.step()
    with torch.no_grad():
        trained = forward().flatten().tolist()
    return {"loss": [loss.item()], "gradients": gradients, "updated": flatten(gradients=False), "trained": trained}


def render(result):
    # Keep the full unrounded vectors, grouping adjacent values so a changed region is easy to review.
    parts = []
    for name, values in result.items():
        if name not in ("gradients", "updated"):
            parts.append(json.dumps({name: values}, indent=2, allow_nan=False)[2:-2])
            continue
        rows = [json.dumps(values[i:i + 8], allow_nan=False)[1:-1] for i in range(0, len(values), 8)]
        parts.append(f'  "{name}": [\n    ' + ',\n    '.join(rows) + '\n  ]')
    return '{\n' + ',\n'.join(parts) + '\n}\n'


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    fixture = Path(__file__).resolve().parents[2] / "tests/AiDotNet.Tests/NeuralNetworks/ReferenceData/ureader_reference.json"
    result = reference(tiles)
    sizes = [(28, 28), (56, 56), (73, 37), (37, 73), (91, 123), (28, 308), (280, 56),
             (140, 112), (1, 3000), (114, 57), (19, 125), (104, 72), (104, 104)]
    result["grids"] = [dim for h, w in sizes for dim in (h, w, *grid(h, w))]
    result.update(training())
    if args.write:
        fixture.write_text(render(result), encoding="utf-8")
    else:
        expected = json.loads(fixture.read_text(encoding="utf-8"))
        for key, actual in result.items():
            torch.testing.assert_close(torch.tensor(actual), torch.tensor(expected[key]), atol=1e-10, rtol=0)
