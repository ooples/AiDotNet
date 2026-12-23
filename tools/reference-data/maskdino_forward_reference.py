"""Mask DINO decoder forward reference (SegmentationForwardReferenceTests.MaskDino_*): the decoder of Mask DINO (Li et al.,
"Mask DINO: Towards A Unified Transformer-based Framework for Object Detection and Segmentation", CVPR 2023). The
official code (IDEA-Research/MaskDINO at main) needs detectron2 and compiled MSDeformAttn ops, so this is a faithful
re-implementation of its decoder forward in eval mode (denoising off): MaskDINODecoder.forward on the two-stage path with
initialize_box_type 'mask2box' and initial_pred (the released configs), forward_prediction_heads and pred_box
(maskdino/modeling/transformer_decoder/maskdino_decoder.py), TransformerDecoder and DeformableTransformerDecoderLayer
(dino_decoder.py), MLP, inverse_sigmoid, gen_encoder_output_proposals and gen_sineembed_for_position (utils/utils.py),
masks_to_boxes and box_xyxy_to_cxcywh (utils/box_ops.py), and Deformable DETR's MSDeformAttn with its pure-PyTorch core
ms_deform_attn_core_pytorch (the fallback the official module calls on CPU) -- line for line apart from two
generalizations: gen_sineembed_for_position's hard-coded 128 features per coordinate is d_model / 2 (the official value
at d_model 256), and the proposal grid, sine frequencies and mask boxes are computed in float64 rather than float32.
The bbox_embed MLP is shared by every layer and the encoder head, as the official decoder shares it.

Tiny configuration: hidden 32, 4 heads, 4 points, FFN 48, 3 decoder layers, 4 feature levels (coarse first 2x3, 3x4,
6x8, 12x16, flattened finest first as the decoder reads x[L - 1 - i]), 5 selected queries, 3 classes, mask features
32 x 24x32, batch 2; inputs 0.5 sin(0.07 i + 0.11 c) + 0.25 cos(0.13 i). Every parameter from dinat_reference.py's
value() formula by name, float64.

Run: python tools/reference-data/maskdino_forward_reference.py
"""
import copy
import math
import os
import sys

import torch
import torch.nn.functional as F
from torch import nn

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _fixture  # noqa: E402
from mask2former_forward_reference import features, fill, record  # noqa: E402

SAMPLE_STRIDE = 5
LEVELS = [(2, 3), (3, 4), (6, 8), (12, 16)]
MASK = (24, 32)
D, HEADS, POINTS, FFN, LAYERS, QUERIES, CLASSES, BATCH = 32, 4, 4, 48, 3, 5, 3, 2


# ---------------------------------------------------------------- Deformable DETR MSDeformAttn (pure-PyTorch core)

def ms_deform_attn_core_pytorch(value, value_spatial_shapes, sampling_locations, attention_weights):
    N_, S_, M_, D_ = value.shape
    _, Lq_, M_, L_, P_, _ = sampling_locations.shape
    value_list = value.split([H_ * W_ for H_, W_ in value_spatial_shapes], dim=1)
    sampling_grids = 2 * sampling_locations - 1
    sampling_value_list = []
    for lid_, (H_, W_) in enumerate(value_spatial_shapes):
        value_l_ = value_list[lid_].flatten(2).transpose(1, 2).reshape(N_*M_, D_, H_, W_)
        sampling_grid_l_ = sampling_grids[:, :, :, lid_].transpose(1, 2).flatten(0, 1)
        sampling_value_l_ = F.grid_sample(value_l_, sampling_grid_l_,
                                          mode='bilinear', padding_mode='zeros', align_corners=False)
        sampling_value_list.append(sampling_value_l_)
    attention_weights = attention_weights.transpose(1, 2).reshape(N_*M_, 1, Lq_, L_*P_)
    output = (torch.stack(sampling_value_list, dim=-2).flatten(-2) * attention_weights).sum(-1).view(N_, M_*D_, Lq_)
    return output.transpose(1, 2).contiguous()


class MSDeformAttn(nn.Module):
    def __init__(self, d_model=256, n_levels=4, n_heads=8, n_points=4):
        super().__init__()
        self.d_model = d_model
        self.n_levels = n_levels
        self.n_heads = n_heads
        self.n_points = n_points
        self.sampling_offsets = nn.Linear(d_model, n_heads * n_levels * n_points * 2)
        self.attention_weights = nn.Linear(d_model, n_heads * n_levels * n_points)
        self.value_proj = nn.Linear(d_model, d_model)
        self.output_proj = nn.Linear(d_model, d_model)

    def forward(self, query, reference_points, input_flatten, input_spatial_shapes, input_level_start_index, input_padding_mask=None):
        N, Len_q, _ = query.shape
        N, Len_in, _ = input_flatten.shape
        value = self.value_proj(input_flatten)
        if input_padding_mask is not None:
            value = value.masked_fill(input_padding_mask[..., None], float(0))
        value = value.view(N, Len_in, self.n_heads, self.d_model // self.n_heads)
        sampling_offsets = self.sampling_offsets(query).view(N, Len_q, self.n_heads, self.n_levels, self.n_points, 2)
        attention_weights = self.attention_weights(query).view(N, Len_q, self.n_heads, self.n_levels * self.n_points)
        attention_weights = F.softmax(attention_weights, -1).view(N, Len_q, self.n_heads, self.n_levels, self.n_points)
        if reference_points.shape[-1] == 2:
            offset_normalizer = torch.stack([input_spatial_shapes[..., 1], input_spatial_shapes[..., 0]], -1)
            sampling_locations = reference_points[:, :, None, :, None, :] \
                                 + sampling_offsets / offset_normalizer[None, None, None, :, None, :]
        else:
            sampling_locations = reference_points[:, :, None, :, None, :2] \
                                 + sampling_offsets / self.n_points * reference_points[:, :, None, :, None, 2:] * 0.5
        output = ms_deform_attn_core_pytorch(value, input_spatial_shapes, sampling_locations, attention_weights)
        output = self.output_proj(output)
        return output


# ---------------------------------------------------------------- maskdino/utils

class MLP(nn.Module):
    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim]))

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x


def inverse_sigmoid(x, eps=1e-5):
    x = x.clamp(min=0, max=1)
    x1 = x.clamp(min=eps)
    x2 = (1 - x).clamp(min=eps)
    return torch.log(x1/x2)


def gen_encoder_output_proposals(memory, memory_padding_mask, spatial_shapes):
    N_, S_, C_ = memory.shape
    proposals = []
    _cur = 0
    for lvl, (H_, W_) in enumerate(spatial_shapes):
        mask_flatten_ = memory_padding_mask[:, _cur:(_cur + H_ * W_)].view(N_, H_, W_, 1)
        valid_H = torch.sum(~mask_flatten_[:, :, 0, 0], 1)
        valid_W = torch.sum(~mask_flatten_[:, 0, :, 0], 1)
        grid_y, grid_x = torch.meshgrid(torch.linspace(0, H_ - 1, H_, dtype=torch.float64),
                                        torch.linspace(0, W_ - 1, W_, dtype=torch.float64), indexing="ij")
        grid = torch.cat([grid_x.unsqueeze(-1), grid_y.unsqueeze(-1)], -1)
        scale = torch.cat([valid_W.unsqueeze(-1), valid_H.unsqueeze(-1)], 1).view(N_, 1, 1, 2)
        grid = (grid.unsqueeze(0).expand(N_, -1, -1, -1) + 0.5) / scale
        wh = torch.ones_like(grid) * 0.05 * (2.0 ** lvl)
        proposal = torch.cat((grid, wh), -1).view(N_, -1, 4)
        proposals.append(proposal)
        _cur += (H_ * W_)
    output_proposals = torch.cat(proposals, 1)
    output_proposals_valid = ((output_proposals > 0.01) & (output_proposals < 0.99)).all(-1, keepdim=True)
    output_proposals = torch.log(output_proposals / (1 - output_proposals))
    output_proposals = output_proposals.masked_fill(memory_padding_mask.unsqueeze(-1), float('inf'))
    output_proposals = output_proposals.masked_fill(~output_proposals_valid, float('inf'))
    output_memory = memory
    output_memory = output_memory.masked_fill(memory_padding_mask.unsqueeze(-1), float(0))
    output_memory = output_memory.masked_fill(~output_proposals_valid, float(0))
    return output_memory, output_proposals


def gen_sineembed_for_position(pos_tensor, features):
    scale = 2 * math.pi
    dim_t = torch.arange(features, dtype=torch.float64)
    dim_t = 10000 ** (2 * (dim_t // 2) / features)
    x_embed = pos_tensor[:, :, 0] * scale
    y_embed = pos_tensor[:, :, 1] * scale
    pos_x = x_embed[:, :, None] / dim_t
    pos_y = y_embed[:, :, None] / dim_t
    pos_x = torch.stack((pos_x[:, :, 0::2].sin(), pos_x[:, :, 1::2].cos()), dim=3).flatten(2)
    pos_y = torch.stack((pos_y[:, :, 0::2].sin(), pos_y[:, :, 1::2].cos()), dim=3).flatten(2)
    w_embed = pos_tensor[:, :, 2] * scale
    pos_w = w_embed[:, :, None] / dim_t
    pos_w = torch.stack((pos_w[:, :, 0::2].sin(), pos_w[:, :, 1::2].cos()), dim=3).flatten(2)
    h_embed = pos_tensor[:, :, 3] * scale
    pos_h = h_embed[:, :, None] / dim_t
    pos_h = torch.stack((pos_h[:, :, 0::2].sin(), pos_h[:, :, 1::2].cos()), dim=3).flatten(2)
    return torch.cat((pos_y, pos_x, pos_w, pos_h), dim=2)


def masks_to_boxes(masks):
    h, w = masks.shape[-2:]
    y = torch.arange(0, h, dtype=torch.float64)
    x = torch.arange(0, w, dtype=torch.float64)
    y, x = torch.meshgrid(y, x, indexing="ij")
    x_mask = (masks * x.unsqueeze(0))
    x_max = x_mask.flatten(1).max(-1)[0]
    x_min = x_mask.masked_fill(~(masks.bool()), 1e8).flatten(1).min(-1)[0]
    y_mask = (masks * y.unsqueeze(0))
    y_max = y_mask.flatten(1).max(-1)[0]
    y_min = y_mask.masked_fill(~(masks.bool()), 1e8).flatten(1).min(-1)[0]
    return torch.stack([x_min, y_min, x_max, y_max], 1)


def box_xyxy_to_cxcywh(x):
    x0, y0, x1, y1 = x.unbind(-1)
    b = [(x0 + x1) / 2, (y0 + y1) / 2, (x1 - x0), (y1 - y0)]
    return torch.stack(b, dim=-1)


# ---------------------------------------------------------------- dino_decoder.py

class DeformableTransformerDecoderLayer(nn.Module):
    def __init__(self, d_model=256, d_ffn=1024, n_levels=4, n_heads=8, n_points=4):
        super().__init__()
        self.cross_attn = MSDeformAttn(d_model, n_levels, n_heads, n_points)
        self.norm1 = nn.LayerNorm(d_model)
        self.self_attn = nn.MultiheadAttention(d_model, n_heads, dropout=0.0)
        self.norm2 = nn.LayerNorm(d_model)
        self.linear1 = nn.Linear(d_model, d_ffn)
        self.activation = F.relu
        self.linear2 = nn.Linear(d_ffn, d_model)
        self.norm3 = nn.LayerNorm(d_model)

    @staticmethod
    def with_pos_embed(tensor, pos):
        return tensor if pos is None else tensor + pos

    def forward_ffn(self, tgt):
        tgt2 = self.linear2(self.activation(self.linear1(tgt)))
        tgt = tgt + tgt2
        tgt = self.norm3(tgt)
        return tgt

    def forward(self, tgt, tgt_query_pos, tgt_reference_points, memory, memory_level_start_index, memory_spatial_shapes):
        q = k = self.with_pos_embed(tgt, tgt_query_pos)
        tgt2 = self.self_attn(q, k, tgt, attn_mask=None)[0]
        tgt = tgt + tgt2
        tgt = self.norm2(tgt)
        tgt2 = self.cross_attn(self.with_pos_embed(tgt, tgt_query_pos).transpose(0, 1),
                               tgt_reference_points.transpose(0, 1).contiguous(),
                               memory.transpose(0, 1), memory_spatial_shapes, memory_level_start_index, None).transpose(0, 1)
        tgt = tgt + tgt2
        tgt = self.norm1(tgt)
        tgt = self.forward_ffn(tgt)
        return tgt


class TransformerDecoder(nn.Module):
    def __init__(self, decoder_layer, num_layers, norm, d_model):
        super().__init__()
        self.layers = nn.ModuleList([copy.deepcopy(decoder_layer) for _ in range(num_layers)])
        self.norm = norm
        self.ref_point_head = MLP(2 * d_model, d_model, d_model, 2)
        self.bbox_embed = None
        self.d_model = d_model

    def forward(self, tgt, memory, refpoints_unsigmoid, level_start_index, spatial_shapes, valid_ratios):
        output = tgt
        intermediate = []
        reference_points = refpoints_unsigmoid.sigmoid()
        ref_points = [reference_points]
        for layer_id, layer in enumerate(self.layers):
            reference_points_input = reference_points[:, :, None] * torch.cat([valid_ratios, valid_ratios], -1)[None, :]
            query_sine_embed = gen_sineembed_for_position(reference_points_input[:, :, 0, :], self.d_model // 2)
            query_pos = self.ref_point_head(query_sine_embed)
            output = layer(tgt=output, tgt_query_pos=query_pos, tgt_reference_points=reference_points_input, memory=memory,
                           memory_level_start_index=level_start_index, memory_spatial_shapes=spatial_shapes)
            reference_before_sigmoid = inverse_sigmoid(reference_points)
            delta_unsig = self.bbox_embed[layer_id](output)
            outputs_unsig = delta_unsig + reference_before_sigmoid
            new_reference_points = outputs_unsig.sigmoid()
            reference_points = new_reference_points.detach()
            ref_points.append(new_reference_points)
            intermediate.append(self.norm(output))
        return [[itm_out.transpose(0, 1) for itm_out in intermediate], [itm_refpoint.transpose(0, 1) for itm_refpoint in ref_points]]


# ---------------------------------------------------------------- maskdino_decoder.py (two-stage, mask2box, eval)

class MaskDINODecoder(nn.Module):
    def __init__(self, num_classes, hidden_dim, num_queries, nheads, dim_feedforward, dec_layers, mask_dim,
                 total_num_feature_levels=4, dec_n_points=4):
        super().__init__()
        self.num_feature_levels = total_num_feature_levels
        self.num_layers = dec_layers
        self.num_queries = num_queries
        self.hidden_dim = hidden_dim
        self.enc_output = nn.Linear(hidden_dim, hidden_dim)
        self.enc_output_norm = nn.LayerNorm(hidden_dim)
        self.class_embed = nn.Linear(hidden_dim, num_classes)
        self.label_enc = nn.Embedding(num_classes, hidden_dim)
        self.mask_embed = MLP(hidden_dim, hidden_dim, mask_dim, 3)
        self.decoder_norm = decoder_norm = nn.LayerNorm(hidden_dim)
        decoder_layer = DeformableTransformerDecoderLayer(hidden_dim, dim_feedforward, self.num_feature_levels, nheads, dec_n_points)
        self.decoder = TransformerDecoder(decoder_layer, self.num_layers, decoder_norm, d_model=hidden_dim)
        self._bbox_embed = _bbox_embed = MLP(hidden_dim, hidden_dim, 4, 3)
        box_embed_layerlist = [_bbox_embed for i in range(self.num_layers)]
        self.bbox_embed = nn.ModuleList(box_embed_layerlist)
        self.decoder.bbox_embed = self.bbox_embed

    def pred_box(self, reference, hs, ref0=None):
        outputs_coord_list = [ref0]
        for dec_lid, (layer_ref_sig, layer_bbox_embed, layer_hs) in enumerate(zip(reference[:-1], self.bbox_embed, hs)):
            layer_delta_unsig = layer_bbox_embed(layer_hs)
            layer_outputs_unsig = layer_delta_unsig + inverse_sigmoid(layer_ref_sig)
            outputs_coord_list.append(layer_outputs_unsig.sigmoid())
        return outputs_coord_list

    def forward_prediction_heads(self, output, mask_features):
        decoder_output = self.decoder_norm(output)
        decoder_output = decoder_output.transpose(0, 1)
        outputs_class = self.class_embed(decoder_output)
        mask_embed = self.mask_embed(decoder_output)
        outputs_mask = torch.einsum("bqc,bchw->bqhw", mask_embed, mask_features)
        return outputs_class, outputs_mask

    def forward(self, x, mask_features):
        masks = [torch.zeros((src.size(0), src.size(2), src.size(3)), dtype=torch.bool) for src in x]
        src_flatten, mask_flatten, spatial_shapes = [], [], []
        for i in range(self.num_feature_levels):
            idx = self.num_feature_levels - 1 - i
            bs, c, h, w = x[idx].shape
            spatial_shapes.append(x[idx].shape[-2:])
            src_flatten.append(x[idx].flatten(2).transpose(1, 2))
            mask_flatten.append(masks[i].flatten(1))
        src_flatten = torch.cat(src_flatten, 1)
        mask_flatten = torch.cat(mask_flatten, 1)
        spatial_shapes = torch.as_tensor(spatial_shapes, dtype=torch.long)
        level_start_index = torch.cat((spatial_shapes.new_zeros((1,)), spatial_shapes.prod(1).cumsum(0)[:-1]))
        valid_ratios = torch.ones(bs, self.num_feature_levels, 2)

        predictions = []
        output_memory, output_proposals = gen_encoder_output_proposals(src_flatten, mask_flatten, spatial_shapes)
        output_memory = self.enc_output_norm(self.enc_output(output_memory))
        enc_outputs_class_unselected = self.class_embed(output_memory)
        enc_outputs_coord_unselected = self._bbox_embed(output_memory) + output_proposals
        topk = self.num_queries
        topk_proposals = torch.topk(enc_outputs_class_unselected.max(-1)[0], topk, dim=1)[1]
        refpoint_embed_undetach = torch.gather(enc_outputs_coord_unselected, 1, topk_proposals.unsqueeze(-1).repeat(1, 1, 4))
        tgt_undetach = torch.gather(output_memory, 1, topk_proposals.unsqueeze(-1).repeat(1, 1, self.hidden_dim))
        outputs_class, outputs_mask = self.forward_prediction_heads(tgt_undetach.transpose(0, 1), mask_features)
        tgt = tgt_undetach.detach()
        predictions.append((outputs_class, outputs_mask, refpoint_embed_undetach.sigmoid()))   # interm_outputs

        flaten_mask = outputs_mask.detach().flatten(0, 1)
        h, w = outputs_mask.shape[-2:]
        refpoint_embed = masks_to_boxes(flaten_mask > 0)
        refpoint_embed = box_xyxy_to_cxcywh(refpoint_embed) / torch.as_tensor([w, h, w, h], dtype=torch.float64)
        refpoint_embed = refpoint_embed.reshape(outputs_mask.shape[0], outputs_mask.shape[1], 4)
        refpoint_embed = inverse_sigmoid(refpoint_embed)

        outputs_class, outputs_mask = self.forward_prediction_heads(tgt.transpose(0, 1), mask_features)
        initial = (outputs_class, outputs_mask)
        hs, references = self.decoder(tgt=tgt.transpose(0, 1), memory=src_flatten.transpose(0, 1),
                                      refpoints_unsigmoid=refpoint_embed.transpose(0, 1), level_start_index=level_start_index,
                                      spatial_shapes=spatial_shapes, valid_ratios=valid_ratios)
        heads = [initial] + [self.forward_prediction_heads(output.transpose(0, 1), mask_features) for output in hs]
        boxes = self.pred_box(references, hs, refpoint_embed.sigmoid())
        predictions += [(c, m, b) for (c, m), b in zip(heads, boxes)]
        return predictions


def main():
    args = _fixture.parse_args(__doc__)
    torch.set_default_dtype(torch.float64)
    maps = features([D] * 5, LEVELS + [MASK], BATCH)
    decoder = MaskDINODecoder(num_classes=CLASSES, hidden_dim=D, num_queries=QUERIES, nheads=HEADS, dim_feedforward=FFN,
                              dec_layers=LAYERS, mask_dim=D, total_num_feature_levels=len(LEVELS), dec_n_points=POINTS).double().eval()
    fill(decoder, "")
    with torch.no_grad():
        predictions = decoder(maps[:4], maps[4])
    names = {n for n, _ in decoder.named_parameters()}
    count = sum(t.numel() for t in decoder.parameters())
    data = {"sample_stride": SAMPLE_STRIDE, "channels": [D] * 4, "sizes": [list(s) for s in LEVELS], "mask_size": list(MASK),
            "batch": BATCH, "parameter_count": count,
            "predictions": [{"class_logits": record(c, SAMPLE_STRIDE), "mask_logits": record(m, SAMPLE_STRIDE),
                             "boxes": record(b, 1)} for c, m, b in predictions]}
    print("parameters", count, "names", len(names), [round(float(m.abs().sum()), 6) for _, m, _ in predictions])
    _fixture.save_or_verify("tests/AiDotNet.Tests/ComputerVision/ReferenceData/maskdino_forward_reference.json", data, __file__, args.write)


if __name__ == "__main__":
    main()
