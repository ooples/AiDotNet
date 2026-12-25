"""SAM-HQ forward reference (SegmentationForwardReferenceTests.SamHq_*): HQ-SAM (Ke et al., "Segment Anything in High
Quality", NeurIPS 2023) from its official repository's own modules (SysCV/sam-hq, segment_anything/modeling:
ImageEncoderViT returning the global blocks' interm_embeddings, PromptEncoder, MaskDecoderHQ over TwoWayTransformer,
Sam.preprocess / postprocess_masks), built at sam_reference.py's small size: 96-pixel images, 16-pixel patches (6x6
grid), width 32, 2 heads, 3 blocks with window 4 except the global block 1 (whose output is the early ViT feature HQ-SAM
fuses), relative positions, 16 output channels; prompt width 16 with 8 mask-input channels; a two-layer TwoWayTransformer
(2 heads, MLP 32); IoU head hidden 16; vit_dim 32.

Every parameter and the prompt encoder's Fourier matrix are filled from dinat_reference.py's value() formula by name and
run in float64 (the prompt encoder's float32 casts kept in float64, as sam_reference.py does). For one 3x80x72 image
(padded to 96 by Sam.preprocess; pixels 127.5 + 127.5 sin(0.013 i + 0.4)) and sam_reference.py's four prompt sets (two
points, a box, a box with a point, a box with a 24x24 low-resolution mask 2 sin(0.37 i)), the fixture records the image
embedding and, with multimask output on and off (hq_token_only False: SAM's selected mask plus the HQ mask), the
low-resolution logits and IoU predictions.

Usage: python sam_hq_forward_reference.py --refs DIR, where DIR holds sam-hq-main (github.com/SysCV/sam-hq as downloaded).
"""
import argparse
import math
import os
import sys
from functools import partial

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _fixture  # noqa: E402
from mask2former_forward_reference import record, value  # noqa: E402
from sam_family_reference import find_repo, package  # noqa: E402
from sam_reference import PROMPTS  # noqa: E402

SAMPLE_STRIDE = 3


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--refs", required=True)
    parser.add_argument("--write", action="store_true", help="rewrite the fixture instead of verifying it")
    args = parser.parse_args()
    root = os.path.join(args.refs, "sam-hq-main")  # other SAM repositories under DIR also hold a segment_anything
    repo = os.path.dirname(find_repo(root if os.path.isdir(root) else args.refs, "segment_anything"))
    mod = package(repo, "segment_anything")
    torch.set_default_dtype(torch.float64)
    to, ones = torch.Tensor.to, torch.ones
    torch.Tensor.to = lambda self, *a, **k: self if (a and a[0] is torch.float32 and self.dtype == torch.float64) else to(self, *a, **k)
    torch.ones = lambda *a, **k: ones(*a, **{**k, "dtype": torch.float64} if k.get("dtype") is torch.float32 else k)

    encoder = mod("modeling.image_encoder").ImageEncoderViT(
        img_size=96, patch_size=16, in_chans=3, embed_dim=32, depth=3, num_heads=2, mlp_ratio=4.0, out_chans=16,
        qkv_bias=True, norm_layer=partial(torch.nn.LayerNorm, eps=1e-6), use_abs_pos=True, use_rel_pos=True,
        rel_pos_zero_init=True, window_size=4, global_attn_indexes=(1,))
    prompt = mod("modeling.prompt_encoder").PromptEncoder(embed_dim=16, image_embedding_size=(6, 6),
                                                          input_image_size=(96, 96), mask_in_chans=8)
    transformer = mod("modeling.transformer").TwoWayTransformer(depth=2, embedding_dim=16, mlp_dim=32, num_heads=2)
    decoder = mod("modeling.mask_decoder_hq").MaskDecoderHQ(
        num_multimask_outputs=3, transformer=transformer, transformer_dim=16, iou_head_depth=3, iou_head_hidden_dim=16,
        vit_dim=32)
    sam = mod("modeling.sam").Sam(image_encoder=encoder, prompt_encoder=prompt, mask_decoder=decoder).double().eval()
    with torch.no_grad():
        for name, tensor in list(sam.named_parameters()) + [
                ("prompt_encoder.pe_layer.positional_encoding_gaussian_matrix",
                 sam.prompt_encoder.pe_layer.positional_encoding_gaussian_matrix)]:
            tensor.copy_(value(name, list(tensor.shape)))

    i = torch.arange(3 * 80 * 72, dtype=torch.float64)
    image = (127.5 + 127.5 * torch.sin(0.013 * i + 0.4)).reshape(3, 80, 72)
    low_mask = (2 * torch.sin(0.37 * torch.arange(24 * 24, dtype=torch.float64))).reshape(1, 1, 24, 24)
    results = []
    with torch.no_grad():
        embedding, interm = sam.image_encoder(sam.preprocess(image)[None])
        dense_pe = sam.prompt_encoder.get_dense_pe()
        for p in PROMPTS:
            points = (torch.tensor([p["points"]]), torch.tensor([p["labels"]])) if "points" in p else None
            boxes = torch.tensor([p["box"]]) if "box" in p else None
            sparse, dense = sam.prompt_encoder(points=points, boxes=boxes, masks=low_mask if p.get("mask") else None)
            for multi in (True, False):
                logits, iou = sam.mask_decoder(image_embeddings=embedding, image_pe=dense_pe, sparse_prompt_embeddings=sparse,
                                               dense_prompt_embeddings=dense, multimask_output=multi, hq_token_only=False,
                                               interm_embeddings=interm[0].unsqueeze(0))
                results.append({"prompt": p["name"], "multimask": multi, "logits": record(logits, SAMPLE_STRIDE),
                                "iou": record(iou, 1)})
    data = {"sample_stride": SAMPLE_STRIDE, "parameter_count": sum(t.numel() for t in sam.parameters()), "prompts": PROMPTS,
            "embedding": record(embedding, SAMPLE_STRIDE), "early_features": record(interm[0], SAMPLE_STRIDE),
            "results": results}
    print("parameters", data["parameter_count"], [r["logits"]["abs_sum"] for r in results])
    _fixture.save_or_verify("tests/AiDotNet.Tests/ComputerVision/ReferenceData/sam_hq_forward_reference.json", data, __file__, args.write)


if __name__ == "__main__":
    main()
