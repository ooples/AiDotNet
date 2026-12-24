"""DINOv2 reference: the original code (https://github.com/facebookresearch/dinov2, Apache-2.0), run in float64 on CPU.

Two small models with random weights, built as dinov2/hub/backbones.py builds the published ones:
  plain      an MLP, no registers, positions resized with the offset of 0.1; some patches are masked.
  registers  a gated feed-forward block, two registers, positions resized with antialiasing.
Each runs on images of its own size and of another size. The fixture records the weights (the plain model's under the names of
the Hugging Face checkpoints, the other's under the original ones), the tokens after the final norm, the mean squared class token
as a loss, and that loss after one SGD step (lr 0.01). Without masks it records the class tokens, the own size's patch tokens and
the class tokens after one AdamW step (lr 0.001, weight decay 0.04, gradient norm clipped at 3) on the own size's loss.

Usage: python tools/reference-data/dinov2_reference.py --repo <clone of the repository> [--write]
Default: verify; --write: regenerate tests/AiDotNet.Tests/NeuralNetworks/ReferenceData/dinov2_reference.json.
"""
import argparse
import copy
import json
import os
import sys
from pathlib import Path

from vision_tower_reference import verify

FIXTURE = Path(__file__).resolve().parents[2] / "tests/AiDotNet.Tests/NeuralNetworks/ReferenceData/dinov2_reference.json"
WIDTH, HEADS, DEPTH, PATCH, SIDE = 16, 2, 2, 4, 16


def published(state):
    """The names (and the split projections) of facebook/dinov2-* and facebook/dinov2-with-registers-*."""
    import torch
    renamed = {}
    for key, v in state.items():
        if ".attn.qkv." in key:
            for part, name in zip(torch.chunk(v, 3), ("query", "key", "value")):
                renamed[key.replace("blocks.", "encoder.layer.").replace("attn.qkv", f"attention.attention.{name}")] = part
            continue
        for old, new in (("patch_embed.proj", "embeddings.patch_embeddings.projection"), ("cls_token", "embeddings.cls_token"),
                         ("register_tokens", "embeddings.register_tokens"), ("mask_token", "embeddings.mask_token"),
                         ("pos_embed", "embeddings.position_embeddings"), ("blocks.", "encoder.layer."),
                         ("attn.proj", "attention.output.dense"), ("ls1.gamma", "layer_scale1.lambda1"),
                         ("ls2.gamma", "layer_scale2.lambda1"), ("mlp.w12", "mlp.weights_in"), ("mlp.w3", "mlp.weights_out")):
            key = key.replace(old, new)
        renamed["layernorm" + key[4:] if key.startswith("norm.") else key] = v
    return renamed


def compute(repo):
    os.environ["XFORMERS_DISABLED"] = "1"
    sys.path.insert(0, repo)
    import torch
    from dinov2.models.vision_transformer import DinoVisionTransformer
    torch.set_default_dtype(torch.float64)
    # The position resize casts to float32; the C# side computes in float64 throughout.
    torch.Tensor.float = torch.Tensor.double
    torch.manual_seed(31)
    images = {"own": torch.randn(2, 3, 16, 16), "other": torch.randn(2, 3, 20, 12)}
    masks = {"own": torch.rand(2, 16) < 0.4, "other": torch.rand(2, 15) < 0.4}
    result = {"images": {k: v.flatten().tolist() for k, v in images.items()},
              "masks": {k: v.double().flatten().tolist() for k, v in masks.items()}, "cases": {}}
    common = dict(img_size=SIDE, patch_size=PATCH, embed_dim=WIDTH, depth=DEPTH, num_heads=HEADS, mlp_ratio=4, init_values=1.0,
                  block_chunks=0)
    cases = {"plain": dict(ffn_layer="mlp", interpolate_antialias=False, interpolate_offset=0.1),
             "registers": dict(ffn_layer="swiglufused", num_register_tokens=2, interpolate_antialias=True, interpolate_offset=0.0)}
    for name, options in cases.items():
        model = DinoVisionTransformer(**common, **options).eval()
        with torch.no_grad():  # unit scales and zero biases would hide wiring mistakes
            for key, p in model.named_parameters():
                p.copy_(1 + 0.1 * torch.randn_like(p) if p.dim() == 1 and not key.endswith("bias")
                        else (0.05 if key.endswith("bias") else 0.2) * torch.randn_like(p))
        case = {"state": {k: {"shape": list(v.shape), "values": v.flatten().tolist()} for k, v in (published(model.state_dict()) if name == "plain" else model.state_dict()).items()},
                "tokens": {}}

        with torch.no_grad():
            features = {size: model.forward_features(images[size]) for size in images}
        case["class"] = {size: f["x_norm_clstoken"].flatten().tolist() for size, f in features.items()}
        case["patches"] = features["own"]["x_norm_patchtokens"].flatten().tolist()
        trained = copy.deepcopy(model)
        optimizer = torch.optim.AdamW(trained.parameters(), lr=1e-3, betas=(0.9, 0.999), eps=1e-8, weight_decay=0.04)
        (trained(images["own"]) ** 2).mean().backward()
        torch.nn.utils.clip_grad_norm_(trained.parameters(), 3.0)
        optimizer.step()
        with torch.no_grad():
            case["class_after_adamw"] = trained(images["own"]).flatten().tolist()

        def run():
            loss, tokens = 0.0, {}
            for size in images:
                out = model.forward_features(images[size], masks[size] if name == "plain" else None)
                tokens[size] = model.norm(out["x_prenorm"])
                loss = loss + (out["x_norm_clstoken"] ** 2).mean()
            return loss, tokens

        loss, tokens = run()
        loss.backward()
        case["tokens"] = {size: t.detach().flatten().tolist() for size, t in tokens.items()}
        with torch.no_grad():
            for p in model.parameters():
                if p.grad is not None:
                    p -= 0.01 * p.grad
            case["loss"], case["loss_after_sgd"] = loss.item(), run()[0].item()
        result["cases"][name] = case
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--repo", required=True)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = compute(args.repo)
    if args.write:
        with open(FIXTURE, "w", encoding="utf-8", newline="\n") as f:
            json.dump(result, f)
        for name, case in result["cases"].items():
            print(name, case["loss"], case["loss_after_sgd"], sorted(case["state"]))
        return
    with open(FIXTURE, encoding="utf-8") as f:
        stored = json.load(f)
    try:
        verify(stored, result)
    except ValueError as error:
        raise SystemExit(f"fixture differs: {error}") from None
    print("fixture matches")


if __name__ == "__main__":
    main()
