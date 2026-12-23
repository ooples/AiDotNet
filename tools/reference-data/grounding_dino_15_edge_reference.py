"""Grounding DINO 1.5 Edge reference, float64 on CPU.

The official code and weights were never released. This assembles the network the paper describes (Ren et al. 2024, section
2.1.2 and figure 2b) from published implementations: Hugging Face's GroundingDinoForObjectDetection for everything the paper
keeps, timm's port of the official EfficientViT for the image backbone, and Hugging Face's RTDetrHybridEncoder without its
attention layer for the cross-scale fusion. In each enhancer layer the text is fused with the coarsest level (P5) only, and
that level's tokens use the port's plain multi-head attention in place of the deformable one.

A small model: EfficientViT of widths 2-4-8-16-32 with one block per stage and 8-channel heads, BERT of width 32 and 2
layers, model width 32, 2 enhancer and 2 decoder layers, 3 levels, 10 queries. All weights are random, rounded to 4
decimals; batch norms run on their (random) running statistics. The learned level embedding has no counterpart in the
efficient enhancer, which attends within one level, so it is zero and stays untrained here.

Recorded: the backbone's maps, the enhancer's outputs, every decoder layer's logits and boxes, a loss (mean squared box plus
mean squared logit over the scored prompt tokens, summed over decoder layers), and that loss after one plain SGD step (lr
0.00001) on every parameter.
Default: verify; --write: regenerate the fixture.
"""
import argparse
import json
import math
import types

from grounding_dino_reference import IDS, MASK, patch_float64

FIXTURE = "tests/AiDotNet.Tests/VisionLanguage/ReferenceData/grounding_dino_15_edge_reference.json"


def build():
    import torch
    from timm.models.efficientvit_mit import EfficientVitLarge, LiteMLA
    from transformers import BertConfig, GroundingDinoConfig, GroundingDinoForObjectDetection, RTDetrConfig, SwinConfig
    from transformers.models.grounding_dino.modeling_grounding_dino import GroundingDinoEncoderOutput, GroundingDinoMultiheadAttention
    from transformers.models.rt_detr.modeling_rt_detr import RTDetrHybridEncoder
    patch_float64()
    torch.manual_seed(11)
    # Swin only gives the input projections their widths (8, 16, 32); EfficientViT replaces it below.
    swin = SwinConfig(embed_dim=4, depths=[1, 1, 1, 1], num_heads=[1, 1, 1, 1], window_size=2, image_size=64, out_indices=[2, 3, 4])
    text = BertConfig(vocab_size=2100, hidden_size=32, num_hidden_layers=2, num_attention_heads=2, intermediate_size=64,
                      max_position_embeddings=64)
    config = GroundingDinoConfig(backbone_config=swin, text_config=text, d_model=32, encoder_layers=2, decoder_layers=2,
                                 encoder_attention_heads=4, decoder_attention_heads=4, encoder_ffn_dim=64, decoder_ffn_dim=64,
                                 decoder_n_points=2, num_queries=10, max_text_len=16, num_feature_levels=3,
                                 use_timm_backbone=False, backbone=None, use_pretrained_backbone=False)
    model = GroundingDinoForObjectDetection(config)

    backbone = EfficientVitLarge(widths=(2, 4, 8, 16, 32), depths=(1, 1, 1, 1, 1), head_dim=8, head_widths=(8, 8), num_classes=0)
    del backbone.head

    # Like patch_float64() above, retain the reference precision. timm's LiteMLA
    # normally casts even double inputs to float32 before the two matmuls.
    def attention_float64(self, q, k, v):
        out = q @ (k.transpose(-1, -2) @ v)
        return out[..., :-1] / (out[..., -1:] + self.eps)

    for module in backbone.modules():
        if isinstance(module, LiteMLA):
            module._attn = types.MethodType(attention_float64, module)


    def pyramid(images, return_dict=True):
        x, maps = backbone.stem(images), []
        for stage in backbone.stages:
            x = stage(x)
            maps.append(x)
        return types.SimpleNamespace(feature_maps=maps[1:])

    backbone.forward = pyramid
    model.model.backbone.conv_encoder.model = backbone

    fusion = RTDetrHybridEncoder(RTDetrConfig(encoder_hidden_dim=32, encoder_in_channels=[32] * 3, feat_strides=[8, 16, 32], encoder_layers=0))
    model.model.scale_fusion = fusion
    encoder = model.model.encoder
    for layer in encoder.layers:
        layer.image_layer = torch.nn.Module()
        layer.image_layer.self_attn = GroundingDinoMultiheadAttention(config, num_attention_heads=4)
        del layer.deformable_layer.self_attn

    def enhance(vision_features, vision_position_embedding, spatial_shapes_list, level_start_index, text_features, text_attention_mask,
                text_position_embedding, text_self_attention_masks, text_position_ids, **kwargs):
        shapes = [tuple(int(v) for v in s) for s in spatial_shapes_list]
        sizes = [h * w for h, w in shapes]
        levels = list(vision_features.split(sizes, dim=1))
        vision, position = levels[-1], vision_position_embedding.split(sizes, dim=1)[-1]
        padding = torch.zeros(vision.shape[:2], dtype=torch.bool)
        for layer in encoder.layers:
            text_position = layer.get_text_position_embeddings(text_features, text_position_embedding, text_position_ids)
            (vision, _), (text_features, _) = layer.fusion_layer(vision_features=vision, text_features=text_features,
                                                                 attention_mask_vision=padding, attention_mask_text=text_attention_mask)
            text_features, _ = layer.text_enhancer_layer(hidden_states=text_features, attention_masks=~text_self_attention_masks,
                                                         position_embeddings=text_position)
            block, query = layer.deformable_layer, vision + position
            vision = block.self_attn_layer_norm(vision + layer.image_layer.self_attn(query, query, vision)[0])
            vision = block.final_layer_norm(vision + block.fc2(torch.relu(block.fc1(vision))))
        levels[-1] = vision
        maps = [level.transpose(1, 2).reshape(level.shape[0], -1, h, w) for level, (h, w) in zip(levels, shapes)]
        fused = fusion(inputs_embeds=maps).last_hidden_state
        return GroundingDinoEncoderOutput(last_hidden_state_vision=torch.cat([m.flatten(2).transpose(1, 2) for m in fused], 1),
                                          last_hidden_state_text=text_features)

    encoder.forward = enhance
    model = model.double().eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            if p.abs().sum() == 0 or name.endswith("vision_param") or name.endswith("text_param"):
                p.normal_(0, 0.05)
        for name, b in model.named_buffers():
            if name.endswith("running_mean"):
                b.normal_(0, 0.1)
            elif name.endswith("running_var"):
                b.uniform_(0.5, 1.5)
        for t in list(model.parameters()) + [b for b in model.buffers() if b.is_floating_point()]:
            t.copy_(t.round(decimals=4))
        model.model.level_embed.zero_()
    model.model.level_embed.requires_grad_(False)
    return model


def compute():
    import torch
    torch.set_default_dtype(torch.float64)
    model = build()
    skipped = ("relative_position_index", "position_ids", "num_batches_tracked", "level_embed")
    state = {k: [round(x, 4) for x in v.detach().flatten().tolist()] for k, v in model.state_dict().items() if not k.endswith(skipped)}
    torch.manual_seed(5)
    images = torch.randn(2, 3, 64, 64).round(decimals=3)
    ids, mask = torch.tensor(IDS), torch.tensor(MASK)

    def run():
        o = model.model(pixel_values=images, input_ids=ids, attention_mask=mask)
        logits, boxes = [], []
        for level in range(o.intermediate_hidden_states.shape[1]):
            reference = o.init_reference_points if level == 0 else o.intermediate_reference_points[:, level - 1]
            reference = torch.special.logit(reference, eps=1e-5)
            logits.append(model.class_embed[level](o.intermediate_hidden_states[:, level], o.encoder_last_hidden_state_text, mask.bool()))
            boxes.append((model.bbox_embed[level](o.intermediate_hidden_states[:, level]) + reference).sigmoid())
        total = 0
        for lg, bx in zip(logits, boxes):
            valid = torch.zeros_like(lg, dtype=torch.bool)
            valid[:, :, :mask.shape[1]] = mask.bool()[:, None, :]
            total = total + (bx ** 2).mean() + (lg[valid] ** 2).mean()
        return o, logits, boxes, total

    trace = {}
    hook = model.model.backbone.conv_encoder.register_forward_hook(
        lambda module, inputs, output: trace.update({f"swin{j}": feature for j, (feature, _) in enumerate(output)}))
    o, logits, boxes, loss = run()
    hook.remove()
    trace["encoder_vision"], trace["encoder_text"] = o.encoder_last_hidden_state_vision, o.encoder_last_hidden_state_text
    model.zero_grad()
    loss.backward()
    with torch.no_grad():
        for p in model.parameters():
            if p.grad is not None:
                p -= 0.00001 * p.grad
        after = run()[3].item()

    def finite(t):
        return [v if math.isfinite(v) else None for v in t.detach().flatten().tolist()]

    return {"state": state, "images": [round(v, 3) for v in images.flatten().tolist()], "ids": IDS, "mask": MASK,
            "trace": {k: finite(v) for k, v in trace.items()}, "logits": [finite(t) for t in logits], "boxes": [finite(t) for t in boxes],
            "loss": loss.item(), "loss_after_sgd": after}


def compare_fixture(stored, computed, path="fixture"):
    if isinstance(computed, dict):
        if not isinstance(stored, dict) or stored.keys() != computed.keys():
            raise SystemExit(f"{path}: different keys")
        for key, value in computed.items():
            compare_fixture(stored[key], value, f"{path}.{key}")
    elif isinstance(computed, (list, tuple)):
        if not isinstance(stored, list) or len(stored) != len(computed):
            raise SystemExit(f"{path}: different lengths")
        for i, value in enumerate(computed):
            compare_fixture(stored[i], value, f"{path}[{i}]")
    elif isinstance(computed, float):
        if type(stored) not in (int, float) or not math.isclose(stored, computed, rel_tol=1e-10, abs_tol=1e-10):
            raise SystemExit(f"{path}: recorded {stored}, computed {computed}")
    elif type(stored) is not type(computed) or stored != computed:
        raise SystemExit(f"{path}: recorded {stored}, computed {computed}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    result = compute()
    if parser.parse_args().write:
        with open(FIXTURE, "w", encoding="utf-8", newline="\n") as f:
            json.dump(result, f)
        print(f"Wrote {FIXTURE}: loss {result['loss']}, after one step {result['loss_after_sgd']}")
        return
    with open(FIXTURE, encoding="utf-8") as f:
        compare_fixture(json.load(f), result)
    print("The fixture matches.")


if __name__ == "__main__":
    main()
