"""OWL-ViT and OWLv2 reference: small random models in float64 on the CPU.

The networks are Hugging Face's OwlViTForObjectDetection and Owlv2ForObjectDetection (Apache-2.0) with the two details
changed in which the port differs from the official code (google-research/scenic, projects/owl_vit, Apache-2.0): the box and
objectness heads use the tanh GELU, and the LayerNorm after the class-token product an epsilon of 1e-6. The loss is written
out from the official matcher and losses; for OWLv2's objectness, whose loss the paper does not name, it is the
cross-entropy with the best class score. The image preprocessing is the official one: gray padding to a square, then
skimage.transform.resize with anti-aliasing.

Every parameter is generated from its name on both sides (glamm_reference.synthetic), so the fixture stores no weights.
Default: verify; --write: regenerate tests/AiDotNet.Tests/VisionLanguage/ReferenceData/owl_reference.json.
"""

import argparse
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glamm_reference  # noqa: E402

FIXTURE = "tests/AiDotNet.Tests/VisionLanguage/ReferenceData/owl_reference.json"
SIZE, PATCH, START, END, LENGTH, LR = 64, 16, 58, 59, 6, 0.001
QUERIES = [[7], [3, 9, 12, 5], [20, 21]]
BOXES = [[0.3, 0.4, 0.3, 0.5], [0.7, 0.6, 0.4, 0.2]]
NAMES = [[0, 2], [1]]
ALPHA, GAMMA = 0.3, 2.0
EXAMPLES = [[0.1, 0.1, 0.5, 0.6], [0.55, 0.5, 0.95, 0.9], [0.0, 0.0, 0.001, 0.001]]


def build(v2):
    import torch
    from transformers import Owlv2Config, Owlv2ForObjectDetection, OwlViTConfig, OwlViTForObjectDetection
    text = dict(vocab_size=60, hidden_size=32, intermediate_size=48, num_hidden_layers=2, num_attention_heads=4,
                max_position_embeddings=LENGTH, pad_token_id=0, bos_token_id=START, eos_token_id=END)
    vision = dict(hidden_size=24, intermediate_size=40, num_hidden_layers=2, num_attention_heads=3, image_size=SIZE, patch_size=PATCH)
    make, cls = (Owlv2Config, Owlv2ForObjectDetection) if v2 else (OwlViTConfig, OwlViTForObjectDetection)
    config = make(text_config=text, vision_config=vision, projection_dim=32)
    config._attn_implementation = "eager"
    model = cls(config).double().eval()
    model.layer_norm.eps = 1e-6
    for head in [model.box_head] + ([model.objectness_head] if v2 else []):
        head.gelu = torch.nn.GELU(approximate="tanh")
    predictor = model.class_predictor
    # Without the padding mask, which nothing here needs and which turns the scores into float32.
    model.class_predictor = lambda features, queries=None, mask=None: predictor(features, queries)
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.dim() == 0:
                continue  # CLIP's temperature, which detection does not use
            p.copy_(torch.tensor(glamm_reference.synthetic(name, list(p.shape))).reshape(p.shape))
    return model


def inputs():
    import torch
    ids = torch.tensor([([START] + q + [END] + [0] * LENGTH)[:LENGTH] for q in QUERIES])
    image = torch.tensor(glamm_reference.uniforms("image", 3 * SIZE * SIZE), dtype=torch.float64).reshape(1, 3, SIZE, SIZE)
    mean = torch.tensor([0.48145466, 0.4578275, 0.40821073], dtype=torch.float64).reshape(1, 3, 1, 1)
    std = torch.tensor([0.26862954, 0.26130258, 0.27577711], dtype=torch.float64).reshape(1, 3, 1, 1)
    return ids, (image - mean) / std


def forward(model, ids, pixels):
    out = model(input_ids=ids, pixel_values=pixels, attention_mask=None)
    return out.logits[0], out.pred_boxes[0], out.objectness_logits[0] if hasattr(out, "objectness_logits") else None


def corners(b):
    import torch
    return torch.stack([b[..., 0] - b[..., 2] / 2, b[..., 1] - b[..., 3] / 2, b[..., 0] + b[..., 2] / 2, b[..., 1] + b[..., 3] / 2], -1)


def overlaps(a, b):
    """The IoU and generalized IoU of corner boxes a [..., 4] and b [..., 4]."""
    import torch
    low, high = torch.maximum(a[..., :2], b[..., :2]), torch.minimum(a[..., 2:], b[..., 2:])
    shared = (high - low).clamp(min=0).prod(-1)
    union = (a[..., 2:] - a[..., :2]).prod(-1) + (b[..., 2:] - b[..., :2]).prod(-1) - shared
    hull = (torch.maximum(a[..., 2:], b[..., 2:]) - torch.minimum(a[..., :2], b[..., :2])).prod(-1)
    iou = shared / union
    return iou, iou - (hull - union) / hull


def loss(logits, boxes, objectness):
    import torch
    import torch.nn.functional as F
    from scipy.optimize import linear_sum_assignment
    gold = torch.tensor(BOXES, dtype=torch.float64)
    named = torch.zeros(len(BOXES), logits.shape[1], dtype=torch.float64)
    for i, queries in enumerate(NAMES):
        named[i, queries] = 1.0
    with torch.no_grad():
        p = torch.sigmoid(logits)
        cost = -ALPHA * (1 - p) ** GAMMA * F.logsigmoid(logits) + (1 - ALPHA) * p ** GAMMA * F.logsigmoid(-logits)
        cost = cost @ named.T + torch.cdist(boxes, gold, p=1) - overlaps(corners(boxes)[:, None], corners(gold)[None])[1]
        token, target = linear_sum_assignment(cost.numpy())
    labels = torch.zeros_like(logits)
    labels[token] = named[target]
    p = torch.sigmoid(logits)
    right = p * labels + (1 - p) * (1 - labels)
    focal = F.binary_cross_entropy_with_logits(logits, labels, reduction="none") * (1 - right) ** GAMMA
    focal = focal * (ALPHA * labels + (1 - ALPHA) * (1 - labels))
    a, b = corners(boxes[token]), corners(gold[target])
    terms = {"loss_class": focal.sum() / named.sum(), "loss_bbox": (a - b).abs().sum() / len(BOXES),
             "loss_giou": (1 - overlaps(a, b)[1]).sum() / len(BOXES)}
    if objectness is not None:
        terms["loss_objectness"] = F.binary_cross_entropy_with_logits(objectness, torch.sigmoid(logits.max(-1).values).detach())
    matched = [int(t) for _, t in sorted(zip(target, token))]
    return sum(terms.values()), {k: v.item() for k, v in terms.items()}, matched


def example_token(box, boxes, embeddings):
    """The official Module.embed_image_query on corners (x1, y1, x2, y2)."""
    import torch
    import numpy as np
    iou, giou = (x.numpy() for x in overlaps(torch.tensor(box, dtype=torch.float64)[None], corners(boxes)))
    fit, least = iou, iou.max() * 0.8
    if np.all(iou == 0.0):
        fit, least = giou, np.max(giou.clip(None, 0.0)) * 1.2
    chosen = (fit >= least).nonzero()[0]
    return int(chosen[np.argmin(embeddings.numpy()[chosen] @ embeddings.numpy().mean(0))])


def model_case(v2):
    import torch
    model = build(v2)
    ids, pixels = inputs()
    logits, boxes, objectness = forward(model, ids, pixels)
    total, terms, matched = loss(logits, boxes, objectness)
    total.backward()
    result = {"logits": logits.flatten().tolist(), "boxes": boxes.flatten().tolist(), "loss": total.item(), **terms, "matched": matched}
    if objectness is not None:
        result["objectness"] = objectness.tolist()
    with torch.no_grad():
        features = model.image_embedder(pixels)[0].reshape(-1, 24)
        embeddings = model.class_head.dense0(features)
        result["example_tokens"] = [example_token(b, boxes, embeddings) for b in EXAMPLES]
        for p in model.parameters():
            if p.grad is not None:
                p -= LR * p.grad
        result["loss_after_sgd"] = loss(*forward(model, ids, pixels))[0].item()
    return result


def resize_case(height, width, size):
    import numpy as np
    from skimage.transform import resize
    image = np.array(glamm_reference.uniforms("resize", 3 * height * width)).reshape(3, height, width).transpose(1, 2, 0)
    side = max(height, width)
    padded = np.pad(image, ((0, side - height), (0, side - width), (0, 0)), constant_values=0.5)
    out = resize(padded, (size, size), anti_aliasing=True)
    return {"height": height, "width": width, "size": size, "values": out.transpose(2, 0, 1).flatten().tolist()}


def compute():
    return {"ids": QUERIES, "boxes": BOXES, "names": NAMES, "examples": EXAMPLES, "learning_rate": LR,
            "owlvit": model_case(False), "owlv2": model_case(True),
            "resize": [resize_case(13, 9, 8), resize_case(7, 20, 8), resize_case(5, 5, 8)]}


def compare(stored, computed, path="fixture"):
    if isinstance(computed, dict):
        if stored.keys() != computed.keys():
            raise SystemExit(f"{path}: different keys")
        for key in computed:
            compare(stored[key], computed[key], f"{path}.{key}")
    elif isinstance(computed, list):
        if len(stored) != len(computed):
            raise SystemExit(f"{path}: different lengths")
        for i, value in enumerate(computed):
            compare(stored[i], value, f"{path}[{i}]")
    elif isinstance(computed, float):
        if not math.isclose(stored, computed, rel_tol=1e-9, abs_tol=1e-9):
            raise SystemExit(f"{path}: recorded {stored}, computed {computed}")
    elif stored != computed:
        raise SystemExit(f"{path}: recorded {stored}, computed {computed}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    write = parser.parse_args().write
    result = compute()
    if write:
        with open(FIXTURE, "w", encoding="utf-8", newline="\n") as f:
            json.dump(result, f)
            f.write("\n")
        print("wrote", {k: (result[k]["loss"], result[k]["loss_after_sgd"], result[k]["matched"], result[k]["example_tokens"])
                        for k in ("owlvit", "owlv2")})
        return
    with open(FIXTURE, encoding="utf-8") as f:
        compare(json.load(f), result)
    print("The fixture matches.")


if __name__ == "__main__":
    main()
