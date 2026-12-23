"""EoMT forward reference (SegmentationForwardReferenceTests.EoMT_*): the Encoder-only Mask Transformer (Kerssies et al.,
"Your ViT is Secretly an Image Segmentation Model", CVPR 2025) as the official code runs it: tue-mps/eomt
models/eomt.py (EoMT) and models/scale_block.py (ScaleBlock) are copied below verbatim apart from the import lines
(MIT License, (c) 2025 Mobile Perception Systems Lab at TU/e), over timm's VisionTransformer configured as timm's DINOv2
register backbones are (reg_tokens, no_embed_class, LayerScale, LayerNorm eps 1e-6), wrapped like models/vit.py
(backbone + ImageNet pixel_mean / pixel_std buffers).

Tiny configuration: a [2, 3, 32, 48] image of 16-pixel patches (a 2x3 grid, two ScaleBlocks to 8x12), embed 32, depth 4,
4 heads, MLP ratio 4, 4 registers, 5 queries in the last 2 blocks, 3 classes. Two runs: masked_attn_enabled (the
attention masks of every query block at attn_mask_probs 1, and every block's prediction) and unmasked (the inference
path: the final prediction only). Every parameter is filled from dinat_reference.py's value() formula by name, float64
eval mode. Inputs are 0.5 + 0.5 sin(0.05 i + 0.2).

Run: python tools/reference-data/eomt_forward_reference.py  (needs timm)
"""
import math
import os
import sys
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F
from timm.layers import LayerNorm2d
from timm.models.vision_transformer import VisionTransformer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _fixture  # noqa: E402
from mask2former_forward_reference import fill, record  # noqa: E402

SAMPLE_STRIDE = 3
IMAGE = [2, 3, 32, 48]


# ---------------------------------------------------------------- tue-mps/eomt models/scale_block.py

class ScaleBlock(nn.Module):
    def __init__(self, embed_dim, conv1_layer=nn.ConvTranspose2d):
        super().__init__()

        self.conv1 = conv1_layer(
            embed_dim,
            embed_dim,
            kernel_size=2,
            stride=2,
        )
        self.act = nn.GELU()
        self.conv2 = nn.Conv2d(
            embed_dim,
            embed_dim,
            kernel_size=3,
            padding=1,
            groups=embed_dim,
            bias=False,
        )
        self.norm = LayerNorm2d(embed_dim)

    def forward(self, x):
        x = self.conv1(x)
        x = self.act(x)
        x = self.conv2(x)
        x = self.norm(x)

        return x


# ---------------------------------------------------------------- tue-mps/eomt models/eomt.py

class EoMT(nn.Module):
    def __init__(
        self,
        encoder: nn.Module,
        num_classes,
        num_q,
        num_blocks=4,
        masked_attn_enabled=True,
    ):
        super().__init__()
        self.encoder = encoder
        self.num_q = num_q
        self.num_blocks = num_blocks
        self.masked_attn_enabled = masked_attn_enabled

        self.register_buffer("attn_mask_probs", torch.ones(num_blocks))

        self.q = nn.Embedding(num_q, self.encoder.backbone.embed_dim)

        self.class_head = nn.Linear(self.encoder.backbone.embed_dim, num_classes + 1)

        self.mask_head = nn.Sequential(
            nn.Linear(self.encoder.backbone.embed_dim, self.encoder.backbone.embed_dim),
            nn.GELU(),
            nn.Linear(self.encoder.backbone.embed_dim, self.encoder.backbone.embed_dim),
            nn.GELU(),
            nn.Linear(self.encoder.backbone.embed_dim, self.encoder.backbone.embed_dim),
        )

        patch_size = encoder.backbone.patch_embed.patch_size
        max_patch_size = max(patch_size[0], patch_size[1])
        num_upscale = max(1, int(math.log2(max_patch_size)) - 2)

        self.upscale = nn.Sequential(
            *[ScaleBlock(self.encoder.backbone.embed_dim) for _ in range(num_upscale)],
        )

    def _predict(self, x: torch.Tensor):
        q = x[:, : self.num_q, :]

        class_logits = self.class_head(q)

        x = x[:, self.num_q + self.encoder.backbone.num_prefix_tokens :, :]
        x = x.transpose(1, 2).reshape(
            x.shape[0], -1, *self.encoder.backbone.patch_embed.grid_size
        )

        mask_logits = torch.einsum(
            "bqc, bchw -> bqhw", self.mask_head(q), self.upscale(x)
        )

        return mask_logits, class_logits

    @torch.compiler.disable
    def _disable_attn_mask(self, attn_mask, prob):
        if prob < 1:
            random_queries = (
                torch.rand(attn_mask.shape[0], self.num_q, device=attn_mask.device)
                > prob
            )
            attn_mask[
                :, : self.num_q, self.num_q + self.encoder.backbone.num_prefix_tokens :
            ][random_queries] = True

        return attn_mask

    def _attn(
        self,
        module: nn.Module,
        x: torch.Tensor,
        mask: Optional[torch.Tensor],
        rope: Optional[torch.Tensor],
    ):
        if rope is not None:
            if mask is not None:
                mask = mask[:, None, ...].expand(-1, module.num_heads, -1, -1)
            return module(x, mask, rope)[0]

        B, N, C = x.shape

        qkv = module.qkv(x).reshape(B, N, 3, module.num_heads, module.head_dim)
        q, k, v = qkv.permute(2, 0, 3, 1, 4).unbind(0)
        q, k = module.q_norm(q), module.k_norm(k)

        if mask is not None:
            mask = mask[:, None, ...].expand(-1, module.num_heads, -1, -1)

        dropout_p = module.attn_drop.p if self.training else 0.0

        if module.fused_attn:
            x = F.scaled_dot_product_attention(q, k, v, mask, dropout_p)
        else:
            attn = (q @ k.transpose(-2, -1)) * module.scale
            if mask is not None:
                attn = attn.masked_fill(~mask, float("-inf"))
            attn = F.softmax(attn, dim=-1)
            attn = module.attn_drop(attn)
            x = attn @ v

        x = module.proj_drop(module.proj(x.transpose(1, 2).reshape(B, N, C)))

        return x

    def _attn_mask(self, x: torch.Tensor, mask_logits: torch.Tensor, i: int):
        attn_mask = torch.ones(
            x.shape[0],
            x.shape[1],
            x.shape[1],
            dtype=torch.bool,
            device=x.device,
        )
        interpolated = F.interpolate(
            mask_logits,
            self.encoder.backbone.patch_embed.grid_size,
            mode="bilinear",
        )
        interpolated = interpolated.view(interpolated.size(0), interpolated.size(1), -1)
        attn_mask[
            :,
            : self.num_q,
            self.num_q + self.encoder.backbone.num_prefix_tokens :,
        ] = (
            interpolated > 0
        )
        attn_mask = self._disable_attn_mask(
            attn_mask,
            self.attn_mask_probs[
                i - len(self.encoder.backbone.blocks) + self.num_blocks
            ],
        )
        return attn_mask

    def forward(self, x: torch.Tensor):
        x = (x - self.encoder.pixel_mean) / self.encoder.pixel_std

        rope = None
        if hasattr(self.encoder.backbone, "rope_embeddings"):
            rope = self.encoder.backbone.rope_embeddings(x)

        x = self.encoder.backbone.patch_embed(x)

        if hasattr(self.encoder.backbone, "_pos_embed"):
            x = self.encoder.backbone._pos_embed(x)

        attn_mask = None
        mask_logits_per_layer, class_logits_per_layer = [], []

        for i, block in enumerate(self.encoder.backbone.blocks):
            if i == len(self.encoder.backbone.blocks) - self.num_blocks:
                x = torch.cat(
                    (self.q.weight[None, :, :].expand(x.shape[0], -1, -1), x), dim=1
                )

            if (
                self.masked_attn_enabled
                and i >= len(self.encoder.backbone.blocks) - self.num_blocks
            ):
                mask_logits, class_logits = self._predict(self.encoder.backbone.norm(x))
                mask_logits_per_layer.append(mask_logits)
                class_logits_per_layer.append(class_logits)

                attn_mask = self._attn_mask(x, mask_logits, i)

            if hasattr(block, "attn"):
                attn = block.attn
            else:
                attn = block.attention
            attn_out = self._attn(attn, block.norm1(x), attn_mask, rope=rope)
            if hasattr(block, "ls1"):
                x = x + block.ls1(attn_out)
            elif hasattr(block, "layer_scale1"):
                x = x + block.layer_scale1(attn_out)

            mlp_out = block.mlp(block.norm2(x))
            if hasattr(block, "ls2"):
                x = x + block.ls2(mlp_out)
            elif hasattr(block, "layer_scale2"):
                x = x + block.layer_scale2(mlp_out)

        mask_logits, class_logits = self._predict(self.encoder.backbone.norm(x))
        mask_logits_per_layer.append(mask_logits)
        class_logits_per_layer.append(class_logits)

        return (
            mask_logits_per_layer,
            class_logits_per_layer,
        )


# ---------------------------------------------------------------- models/vit.py's wrapper over a tiny timm DINOv2 ViT

class Encoder(nn.Module):
    def __init__(self):
        super().__init__()
        self.backbone = VisionTransformer(
            img_size=IMAGE[2:], patch_size=16, embed_dim=32, depth=4, num_heads=4, mlp_ratio=4.0, init_values=1e-5,
            reg_tokens=4, no_embed_class=True, class_token=True, num_classes=0, global_pool="token")
        self.register_buffer("pixel_mean", torch.tensor([0.485, 0.456, 0.406]).reshape(1, -1, 1, 1))
        self.register_buffer("pixel_std", torch.tensor([0.229, 0.224, 0.225]).reshape(1, -1, 1, 1))


def main():
    args = _fixture.parse_args(__doc__)
    torch.set_default_dtype(torch.float64)
    i = torch.arange(math.prod(IMAGE), dtype=torch.float64)
    image = (0.5 + 0.5 * torch.sin(0.05 * i + 0.2)).reshape(IMAGE)
    data = {"sample_stride": SAMPLE_STRIDE, "image_shape": IMAGE, "cases": {}}
    for case, masked in (("Masked", True), ("Unmasked", False)):
        model = EoMT(Encoder(), num_classes=3, num_q=5, num_blocks=2, masked_attn_enabled=masked).double().eval()
        fill(model, "")
        with torch.no_grad():
            masks, classes = model(image)
        data["parameter_count"] = sum(t.numel() for t in model.parameters())
        data["cases"][case] = [{"class_logits": record(c, SAMPLE_STRIDE), "mask_logits": record(m, SAMPLE_STRIDE)}
                               for m, c in zip(masks, classes)]
        print(case, len(masks), [round(float(m.abs().sum()), 6) for m in masks])
    print("parameters", data["parameter_count"])
    _fixture.save_or_verify("tests/AiDotNet.Tests/ComputerVision/ReferenceData/eomt_forward_reference.json", data, __file__, args.write)


if __name__ == "__main__":
    main()
