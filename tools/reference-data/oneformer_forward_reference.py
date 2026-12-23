"""OneFormer forward reference (SegmentationForwardReferenceTests.OneFormer_*): OneFormer's head (Jain et al., "OneFormer:
One Transformer to Rule Universal Image Segmentation", CVPR 2023) on the task-token path, run against HuggingFace
transformers' OneFormer modules (a port of SHI-Labs/OneFormer, converted from and checked against its checkpoints):
OneFormerPixelDecoder (MSDeformAttn), OneFormerTaskModel (task_mlp over the 77 task-token ids), and
OneFormerTransformerModule: the task token normalized by decoder_norm, the 2-layer class transformer (memory = the sine
encoding of the 1/4 grid, keys + query_input_projection(mask features), as the official class_transformer(feats, ...,
class_input_proj(mask_features)) call), its N - 1 outputs plus the task token as the initial queries, and the
masked-attention decoder with the linear class head and mask MLP.

The backbone is not part of this reference: the res2..res5 maps are the inputs of mask2former_forward_reference.py.
Tiny configuration: hidden 32, 4 heads, encoder FFN 48, 2 deformable encoder layers, decoder FFN 64, decoder_layers 4
(3 masked-attention layers), 2 class-transformer layers, 6 queries, 3 classes, task "the task is semantic" (CLIP BPE
ids, zero padded to 77), batch 2. Weights from dinat_reference.py's value() formula by name, float64 eval mode.

Run: python tools/reference-data/oneformer_forward_reference.py
"""
import os
import sys

import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _fixture  # noqa: E402
from mask2former_forward_reference import BATCH, CHANNELS, SIZES, features, fill, record  # noqa: E402

from transformers import OneFormerConfig, SwinConfig  # noqa: E402
from transformers.models.oneformer.modeling_oneformer import (  # noqa: E402
    OneFormerPixelDecoder, OneFormerTaskModel, OneFormerTransformerModule)

SAMPLE_STRIDE = 5
TASK = [49406, 518, 10549, 533, 29119, 1550, 49407]  # "the task is semantic"


def main():
    args = _fixture.parse_args(__doc__)
    torch.set_default_dtype(torch.float64)
    config = OneFormerConfig(
        backbone_config=SwinConfig(), conv_dim=32, mask_dim=32, hidden_dim=32, encoder_feedforward_dim=48,
        dim_feedforward=64, encoder_layers=2, decoder_layers=4, query_dec_layers=2, num_attention_heads=4, num_queries=6,
        num_labels=3, dropout=0.0, pre_norm=False, use_task_norm=True, use_auxiliary_loss=True, is_training=False,
        enforce_input_projection=False, common_stride=4, strides=[4, 8, 16, 32], task_seq_len=77)
    pixel = OneFormerPixelDecoder(config, feature_channels=CHANNELS).double().eval()
    task = OneFormerTaskModel(config).double().eval()
    transformer = OneFormerTransformerModule(in_features=config.conv_dim, config=config).double().eval()
    fill(pixel, "pixel_decoder.")
    fill(task, "task_encoder.")
    fill(transformer, "transformer_module.")
    tokens = torch.zeros(BATCH, 77)
    tokens[:, :len(TASK)] = torch.tensor(TASK, dtype=torch.float64)
    with torch.no_grad():
        p = pixel(features(), return_dict=True)
        out = transformer(multi_scale_features=p.multi_scale_features, mask_features=p.mask_features, task_token=task(tokens))
    predictions = list(out.auxiliary_predictions) + [
        {"class_queries_logits": out.prediction_class, "masks_queries_logits": out.prediction_masks}]
    count = sum(t.numel() for m in (pixel, task, transformer) for t in m.parameters())
    data = {"sample_stride": SAMPLE_STRIDE, "channels": CHANNELS, "sizes": [list(s) for s in SIZES], "batch": BATCH,
            "task_ids": TASK, "parameter_count": count,
            "predictions": [{"class_logits": record(q["class_queries_logits"], SAMPLE_STRIDE),
                             "mask_logits": record(q["masks_queries_logits"], SAMPLE_STRIDE)} for q in predictions]}
    print("parameters", count, "predictions", len(predictions),
          [round(float(q["masks_queries_logits"].abs().sum()), 6) for q in predictions])
    _fixture.save_or_verify("tests/AiDotNet.Tests/ComputerVision/ReferenceData/oneformer_forward_reference.json", data, __file__, args.write)


if __name__ == "__main__":
    main()
