"""UNINEXT's early-fusion block, retrieval head and CondInst dynamic mask head (MasterBin-IIAU/UNINEXT), re-implemented
in PyTorch.

The UNINEXT package needs detectron2, BERT checkpoints and its CUDA deformable-attention extension, so the three pieces
the C# components mirror are re-implemented here line for line from the reference sources (projects/UNINEXT/uninext):
  * models/deformable_detr/fuse_helper.py  BiMultiHeadAttention (scale head_dim^-0.5, the +-50000 clamps, the
    text-side softmax over the visual tokens, no prompt padding mask) and BiAttentionBlockForCheckpoint (pre-LayerNorm of
    both modalities, v = LN(v) + gamma_v * delta_v, l = LN(l) + gamma_l * delta_l), in eval mode (no dropout),
  * models/deformable_detr/deformable_detr.py  VL_Align (F.normalize, the text projection of embedding / 2, the
    embedding . bias_lang + bias0 prompt bias, / exp(log_scale), the +-50000 clamp),
  * models/ddetrs_dn.py  MaskHeadSmallConv (fpns=None: lay3, nearest upsampling + lay4, nearest + jia_dcn, lay1, lay2,
    ReLU after each), compute_locations (stride 8), dynamic_mask_with_coords (rel_coord: the reference point in pixels
    minus the locations, unnormalized; per-image concatenation; grouped 1x1 conv2d via parse_dynamic_params and
    mask_heads_forward; dynamic_mask_channels 8, CTRL_LAYERS 3) and aligned_bilinear (factor 2),
  * models/deformable_detr/matcher.py  HungarianMatcherVL.forward_ota (SimOTA: compute_cost with the focal class cost,
    3 x -GIoU, +100 outside the box-and-centre prior, +10000 outside every prior; dynamic_k_matching with its repair
    loop), the decoder layers' matcher under image_joint_r50.yaml's OTA: True,
  * models/ddetrs_dn.py  prepare_for_cdn's contrastive denoising boxes and attention mask (DYNAMIC_LABEL_ENC: no label
    noise; positive and negative copies, corner noise in [0, 1) and [1, 2) times the half sizes, BOX_NOISE_SCALE 1.0)
    with the random signs and magnitudes given explicitly.
With --official PATH (a UNINEXT checkout's projects/UNINEXT) the script also checks the re-implementation against the
official classes and functions (stubbing their detectron2 / CUDA imports).

Fixture: random float64 weights and inputs; the fusion block (Dv 8, Dl 6, embed 8, 2 heads) on [2, 5, 8] visual and
[2, 3, 6] prompt tokens; the retrieval head (D 8, Dl 6) on [2, 4, 8] queries and [2, 3, 6] prompts; the CondInst head at
D 32 on stride-32/16/8 maps of a 64 x 64 image ([2, 32, 2, 2], [2, 32, 4, 4], [2, 32, 8, 8]) with 3 queries per image,
their controller outputs (D / 32 + 2 = 3 dynamic inputs: 24 + 64 + 8 weights and 8 + 8 + 1 biases, 113 per query) and
normalized centres, giving [2, 3, 16, 16] mask logits; SimOTA on two images (12 queries / 3 objects and 5 queries / 4
objects, 4 classes); contrastive denoising of [2, 1] objects with DN_NUMBER 5 (2 groups) before 3 matching queries.
Default: verify; --write: regenerate tests/AiDotNet.Tests/ComputerVision/ReferenceData/uninext_reference.json.
"""
import argparse
import os
import sys

import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _fixture  # noqa: E402  (beside this script)

FIXTURE = "tests/AiDotNet.Tests/ComputerVision/ReferenceData/uninext_reference.json"
torch.set_default_dtype(torch.float64)


# ---- fuse_helper.py ----
class BiMultiHeadAttention(nn.Module):
    def __init__(self, v_dim, l_dim, embed_dim, num_heads):
        super().__init__()
        self.embed_dim, self.num_heads, self.head_dim = embed_dim, num_heads, embed_dim // num_heads
        self.scale = self.head_dim ** (-0.5)
        self.v_proj = nn.Linear(v_dim, embed_dim)
        self.l_proj = nn.Linear(l_dim, embed_dim)
        self.values_v_proj = nn.Linear(v_dim, embed_dim)
        self.values_l_proj = nn.Linear(l_dim, embed_dim)
        self.out_v_proj = nn.Linear(embed_dim, v_dim)
        self.out_l_proj = nn.Linear(embed_dim, l_dim)

    def _shape(self, tensor, seq_len, bsz):
        return tensor.view(bsz, seq_len, self.num_heads, self.head_dim).transpose(1, 2).contiguous()

    def forward(self, v, l):
        bsz, tgt_len, _ = v.size()
        query_states = self.v_proj(v) * self.scale
        key_states = self._shape(self.l_proj(l), -1, bsz)
        value_v_states = self._shape(self.values_v_proj(v), -1, bsz)
        value_l_states = self._shape(self.values_l_proj(l), -1, bsz)
        proj_shape = (bsz * self.num_heads, -1, self.head_dim)
        query_states = self._shape(query_states, tgt_len, bsz).view(*proj_shape)
        key_states = key_states.view(*proj_shape)
        value_v_states = value_v_states.view(*proj_shape)
        value_l_states = value_l_states.view(*proj_shape)
        src_len = key_states.size(1)
        attn_weights = torch.bmm(query_states, key_states.transpose(1, 2))
        attn_weights = torch.clamp(attn_weights, min=-50000)
        attn_weights = torch.clamp(attn_weights, max=50000)
        attn_weights_T = attn_weights.transpose(1, 2)
        attn_weights_l = attn_weights_T - torch.max(attn_weights_T, dim=-1, keepdim=True)[0]
        attn_weights_l = torch.clamp(attn_weights_l, min=-50000)
        attn_weights_l = torch.clamp(attn_weights_l, max=50000)
        attn_weights_l = attn_weights_l.softmax(dim=-1)
        attn_weights_v = F.softmax(attn_weights, dim=-1)
        attn_output_v = torch.bmm(attn_weights_v, value_l_states)
        attn_output_l = torch.bmm(attn_weights_l, value_v_states)
        attn_output_v = attn_output_v.view(bsz, self.num_heads, tgt_len, self.head_dim).transpose(1, 2).reshape(bsz, tgt_len, self.embed_dim)
        attn_output_l = attn_output_l.view(bsz, self.num_heads, src_len, self.head_dim).transpose(1, 2).reshape(bsz, src_len, self.embed_dim)
        return self.out_v_proj(attn_output_v), self.out_l_proj(attn_output_l)


class BiAttentionBlock(nn.Module):
    def __init__(self, v_dim, l_dim, embed_dim, num_heads):
        super().__init__()
        self.layer_norm_v = nn.LayerNorm(v_dim)
        self.layer_norm_l = nn.LayerNorm(l_dim)
        self.attn = BiMultiHeadAttention(v_dim, l_dim, embed_dim, num_heads)
        self.gamma_v = nn.Parameter(torch.ones(v_dim))
        self.gamma_l = nn.Parameter(torch.ones(l_dim))

    def forward(self, v, l):
        v = self.layer_norm_v(v)
        l = self.layer_norm_l(l)
        delta_v, delta_l = self.attn(v, l)
        return v + self.gamma_v * delta_v, l + self.gamma_l * delta_l


# ---- deformable_detr.py VL_Align ----
class VLAlign(nn.Module):
    def __init__(self, hidden, lang):
        super().__init__()
        self.dot_product_projection_text = nn.Linear(lang, hidden, bias=True)
        self.log_scale = nn.Parameter(torch.zeros(1))
        self.bias_lang = nn.Parameter(torch.zeros(lang))
        self.bias0 = nn.Parameter(torch.zeros(1))

    def forward(self, x, embedding):
        embedding = F.normalize(embedding, p=2, dim=-1)
        tokens = self.dot_product_projection_text(embedding / 2.0)
        bias = (torch.matmul(embedding, self.bias_lang) + self.bias0).unsqueeze(1).repeat(1, x.shape[1], 1)
        logit = torch.matmul(x, tokens.transpose(-1, -2)) / self.log_scale.exp() + bias
        return torch.clamp(torch.clamp(logit, max=50000), min=-50000)


# ---- ddetrs_dn.py ----
class MaskHeadSmallConv(nn.Module):
    def __init__(self, dim):
        super().__init__()
        self.lay1 = nn.Conv2d(dim, dim // 4, 3, padding=1)
        self.lay2 = nn.Conv2d(dim // 4, dim // 32, 3, padding=1)
        self.lay3 = nn.Conv2d(dim, dim, 3, padding=1)
        self.lay4 = nn.Conv2d(dim, dim, 3, padding=1)
        self.jia_dcn = nn.Conv2d(dim, dim, 3, padding=1)

    def forward(self, x):
        fused_x = F.relu(self.lay3(x[-1]))
        fused_x = x[-2] + F.interpolate(fused_x, size=x[-2].shape[-2:], mode="nearest")
        fused_x = F.relu(self.lay4(fused_x))
        fused_x = x[-3] + F.interpolate(fused_x, size=x[-3].shape[-2:], mode="nearest")
        fused_x = F.relu(self.jia_dcn(fused_x))
        fused_x = F.relu(self.lay1(fused_x))
        return F.relu(self.lay2(fused_x))


class FeatureResizer(nn.Module):
    """MDETR's FeatureResizer as UNINEXT uses it (transformer.resizer and the dynamic denoising label encoder)."""

    def __init__(self, input_feat_size, output_feat_size, dropout=0.1):
        super().__init__()
        self.fc = nn.Linear(input_feat_size, output_feat_size, bias=True)
        self.layer_norm = nn.LayerNorm(output_feat_size, eps=1e-12)
        self.dropout = nn.Dropout(dropout)

    def forward(self, x):
        return self.dropout(self.layer_norm(self.fc(x)))


def count(module):
    return sum(p.numel() for p in module.parameters())


def parse_dynamic_params(params, channels, weight_nums, bias_nums):
    num_insts, num_layers = params.size(0), len(weight_nums)
    splits = list(torch.split_with_sizes(params, weight_nums + bias_nums, dim=1))
    weights, biases = splits[:num_layers], splits[num_layers:]
    for l in range(num_layers):
        if l < num_layers - 1:
            weights[l] = weights[l].reshape(num_insts * channels, -1, 1, 1)
            biases[l] = biases[l].reshape(num_insts * channels)
        else:
            weights[l] = weights[l].reshape(num_insts * 1, -1, 1, 1)
            biases[l] = biases[l].reshape(num_insts)
    return weights, biases


def aligned_bilinear(tensor, factor):
    h, w = tensor.size()[2:]
    tensor = F.pad(tensor, pad=(0, 1, 0, 1), mode="replicate")
    oh, ow = factor * h + 1, factor * w + 1
    tensor = F.interpolate(tensor, size=(oh, ow), mode="bilinear", align_corners=True)
    tensor = F.pad(tensor, pad=(factor // 2, 0, factor // 2, 0), mode="replicate")
    return tensor[:, :, :oh - 1, :ow - 1]


def compute_locations(h, w, stride):
    shifts_x = torch.arange(0, w * stride, step=stride, dtype=torch.float64)
    shifts_y = torch.arange(0, h * stride, step=stride, dtype=torch.float64)
    shift_y, shift_x = torch.meshgrid(shifts_y, shifts_x, indexing="ij")
    return torch.stack((shift_x.reshape(-1), shift_y.reshape(-1)), dim=1) + stride // 2


def dynamic_mask_with_coords(mask_feats, reference_points, mask_head_params, num_insts, weight_nums, bias_nums,
                             channels=8, mask_feat_stride=8, mask_out_stride=4):
    _, in_channels, H, W = mask_feats.size()
    num_insts_all = reference_points.shape[1]
    locations = compute_locations(H, W, mask_feat_stride)
    relative_coords = reference_points.reshape(1, num_insts_all, 1, 1, 2) - locations.reshape(1, 1, H, W, 2)
    relative_coords = relative_coords.permute(0, 1, 4, 2, 3).flatten(-2, -1)
    inputs, st = [], 0
    for i, n in enumerate(num_insts):
        rel = relative_coords[:, st: st + n]
        feats = mask_feats[i].reshape(1, in_channels, H * W).unsqueeze(1).repeat(1, n, 1, 1)
        inputs.append(torch.cat([rel, feats], dim=2))
        st += n
    x = torch.cat(inputs, dim=1).reshape(1, -1, H, W)
    params = torch.flatten(mask_head_params, 0, 1)
    weights, biases = parse_dynamic_params(params, channels, weight_nums, bias_nums)
    for i, (w, b) in enumerate(zip(weights, biases)):
        x = F.conv2d(x, w, bias=b, stride=1, padding=0, groups=params.shape[0])
        if i < len(weights) - 1:
            x = F.relu(x)
    x = aligned_bilinear(x.reshape(-1, 1, H, W), mask_feat_stride // mask_out_stride)
    return x.reshape(1, -1, x.shape[-2], x.shape[-1])


# ---- matcher.py HungarianMatcherVL.forward_ota (one image) ----
def box_cxcywh_to_xyxy(x):
    cx, cy, w, h = x.unbind(-1)
    return torch.stack([cx - 0.5 * w, cy - 0.5 * h, cx + 0.5 * w, cy + 0.5 * h], dim=-1)


def box_iou(a, b):
    area1 = (a[:, 2] - a[:, 0]) * (a[:, 3] - a[:, 1])
    area2 = (b[:, 2] - b[:, 0]) * (b[:, 3] - b[:, 1])
    lt = torch.max(a[:, None, :2], b[:, :2])
    rb = torch.min(a[:, None, 2:], b[:, 2:])
    wh = (rb - lt).clamp(min=0)
    inter = wh[:, :, 0] * wh[:, :, 1]
    union = area1[:, None] + area2 - inter
    return inter / union, union


def generalized_box_iou(a, b):
    iou, union = box_iou(a, b)
    lt = torch.min(a[:, None, :2], b[:, :2])
    rb = torch.max(a[:, None, 2:], b[:, 2:])
    wh = (rb - lt).clamp(min=0)
    area = wh[:, :, 0] * wh[:, :, 1]
    return iou - (area - union) / area


def get_in_boxes_info(boxes, target_gts, expanded_strides):
    xy = box_cxcywh_to_xyxy(target_gts)
    ax, ay = boxes[:, 0].unsqueeze(1), boxes[:, 1].unsqueeze(1)
    is_in_boxes = ((ax > xy[:, 0].unsqueeze(0)).long() + (ax < xy[:, 2].unsqueeze(0)).long()
                   + (ay > xy[:, 1].unsqueeze(0)).long() + (ay < xy[:, 3].unsqueeze(0)).long()) == 4
    r = 2.5 / expanded_strides
    is_in_centers = ((ax > (target_gts[:, 0] - r).unsqueeze(0)).long() + (ax < (target_gts[:, 0] + r).unsqueeze(0)).long()
                     + (ay > (target_gts[:, 1] - r).unsqueeze(0)).long() + (ay < (target_gts[:, 1] + r).unsqueeze(0)).long()) == 4
    return (is_in_boxes.sum(1) > 0) | (is_in_centers.sum(1) > 0), is_in_boxes & is_in_centers


def dynamic_k_matching(cost, pair_wise_ious, num_gt):
    matching_matrix = torch.zeros_like(cost)
    n_candidate_k = min(len(pair_wise_ious), 10)
    topk_ious, _ = torch.topk(pair_wise_ious, n_candidate_k, dim=0)
    dynamic_ks = torch.clamp(topk_ious.sum(0).int(), min=1)
    for gt_idx in range(num_gt):
        _, pos_idx = torch.topk(cost[:, gt_idx], k=dynamic_ks[gt_idx].item(), largest=False)
        matching_matrix[:, gt_idx][pos_idx] = 1.0
    anchor_matching_gt = matching_matrix.sum(1)
    if (anchor_matching_gt > 1).sum() > 0:
        _, cost_argmin = torch.min(cost[anchor_matching_gt > 1], dim=1)
        matching_matrix[anchor_matching_gt > 1] *= 0
        matching_matrix[anchor_matching_gt > 1, cost_argmin] = 1
    while (matching_matrix.sum(0) == 0).any():
        matched_query_id = matching_matrix.sum(1) > 0
        cost[matched_query_id] += 100000.0
        unmatch_id = torch.nonzero(matching_matrix.sum(0) == 0, as_tuple=False).squeeze(1)
        for gt_idx in unmatch_id:
            pos_idx = torch.argmin(cost[:, gt_idx])
            matching_matrix[:, gt_idx][pos_idx] = 1.0
        if (matching_matrix.sum(1) > 1).sum() > 0:
            _, cost_argmin = torch.min(cost[anchor_matching_gt > 1], dim=1)
            matching_matrix[anchor_matching_gt > 1] *= 0
            matching_matrix[anchor_matching_gt > 1, cost_argmin] = 1
    selected_query = matching_matrix.sum(1) > 0
    gt_indices = matching_matrix[selected_query].max(1)[1]
    return torch.arange(len(matching_matrix))[selected_query], gt_indices


def simota(logits, boxes, labels, gt_boxes):
    prob = logits.sigmoid()
    fg_mask, in_both = get_in_boxes_info(boxes, gt_boxes, expanded_strides=32)
    ious, _ = box_iou(box_cxcywh_to_xyxy(boxes), box_cxcywh_to_xyxy(gt_boxes))
    alpha, gamma = 0.25, 2.0
    neg = (1 - alpha) * (prob ** gamma) * (-(1 - prob + 1e-8).log())
    pos = alpha * ((1 - prob) ** gamma) * (-(prob + 1e-8).log())
    cost_class = pos[:, labels] - neg[:, labels]
    cost_giou = -generalized_box_iou(box_cxcywh_to_xyxy(boxes), box_cxcywh_to_xyxy(gt_boxes))
    cost = cost_class + 3.0 * cost_giou + 100.0 * (~in_both)
    cost[~fg_mask] = cost[~fg_mask] + 10000.0
    return dynamic_k_matching(cost, ious, len(labels))


def simota_case(g, n, m, k):
    gt = torch.cat([torch.rand(m, 2, generator=g) * 0.6 + 0.2, torch.rand(m, 2, generator=g) * 0.3 + 0.1], 1)
    near = gt[torch.arange(n) % m] + torch.randn(n, 4, generator=g) * 0.03
    boxes = torch.where(torch.arange(n).unsqueeze(1) < n - 1, near, torch.tensor([[0.95, 0.95, 0.05, 0.05]]))
    boxes = boxes.clamp(0.01, 0.99)
    logits = randn(g, n, k)
    labels = torch.randint(0, k, (m,), generator=g)
    q, s = simota(logits, boxes, labels, gt)
    return {"queries": n, "classes": k, "logits": logits.flatten().tolist(), "boxes": boxes.flatten().tolist(),
            "labels": labels.tolist(), "targets": gt.flatten().tolist(), "matched_queries": q.tolist(), "matched_objects": s.tolist()}


# ---- ddetrs_dn.py prepare_for_cdn (DYNAMIC_LABEL_ENC, explicit randomness) ----
def prepare_for_cdn_boxes(targets, dn_number, box_noise_scale, num_queries, rand_sign_bits, rand_part):
    dn_number = dn_number * 2
    known = [torch.ones_like(t["labels"]) for t in targets]
    batch_size = len(known)
    known_num = [sum(k) for k in known]
    dn_number = dn_number // (int(max(known_num) * 2))
    if dn_number == 0:
        dn_number = 1
    boxes = torch.cat([t["boxes"] for t in targets])
    batch_idx = torch.cat([torch.full_like(t["labels"].long(), i) for i, t in enumerate(targets)])
    known_bid = batch_idx.repeat(2 * dn_number, 1).view(-1)
    known_bboxs = boxes.repeat(2 * dn_number, 1)
    known_bbox_expand = known_bboxs.clone()
    single_padding = int(max(known_num))
    pad_size = int(single_padding * 2 * dn_number)
    positive_idx = torch.tensor(range(len(boxes))).long().unsqueeze(0).repeat(dn_number, 1)
    positive_idx += (torch.tensor(range(dn_number)) * len(boxes) * 2).long().unsqueeze(1)
    positive_idx = positive_idx.flatten()
    negative_idx = positive_idx + len(boxes)
    known_bbox_ = torch.zeros_like(known_bboxs)
    known_bbox_[:, :2] = known_bboxs[:, :2] - known_bboxs[:, 2:] / 2
    known_bbox_[:, 2:] = known_bboxs[:, :2] + known_bboxs[:, 2:] / 2
    diff = torch.zeros_like(known_bboxs)
    diff[:, :2] = known_bboxs[:, 2:] / 2
    diff[:, 2:] = known_bboxs[:, 2:] / 2
    rand_sign = rand_sign_bits.reshape(known_bboxs.shape).to(known_bboxs.dtype) * 2.0 - 1.0
    rand_part = rand_part.reshape(known_bboxs.shape).clone()
    rand_part[negative_idx] += 1.0
    rand_part *= rand_sign
    known_bbox_ = known_bbox_ + torch.mul(rand_part, diff) * box_noise_scale
    known_bbox_ = known_bbox_.clamp(min=0.0, max=1.0)
    known_bbox_expand[:, :2] = (known_bbox_[:, :2] + known_bbox_[:, 2:]) / 2
    known_bbox_expand[:, 2:] = known_bbox_[:, 2:] - known_bbox_[:, :2]
    input_bbox_embed = inverse_sigmoid(known_bbox_expand)
    input_query_bbox = torch.zeros(pad_size, 4).repeat(batch_size, 1, 1)
    map_known_indice = torch.cat([torch.tensor(range(num)) for num in known_num])
    map_known_indice = torch.cat([map_known_indice + single_padding * i for i in range(2 * dn_number)]).long()
    input_query_bbox[(known_bid.long(), map_known_indice)] = input_bbox_embed
    tgt_size = pad_size + num_queries
    attn_mask = torch.ones(tgt_size, tgt_size) < 0
    attn_mask[pad_size:, :pad_size] = True
    for i in range(dn_number):
        if i == 0:
            attn_mask[single_padding * 2 * i: single_padding * 2 * (i + 1), single_padding * 2 * (i + 1): pad_size] = True
        if i == dn_number - 1:
            attn_mask[single_padding * 2 * i: single_padding * 2 * (i + 1), : single_padding * i * 2] = True
        else:
            attn_mask[single_padding * 2 * i: single_padding * 2 * (i + 1), single_padding * 2 * (i + 1): pad_size] = True
            attn_mask[single_padding * 2 * i: single_padding * 2 * (i + 1), : single_padding * 2 * i] = True
    return input_query_bbox, attn_mask, {"single_padding": single_padding * 2, "dn_num": dn_number}


def inverse_sigmoid(x, eps=1e-5):
    x = x.clamp(min=0, max=1)
    return torch.log(x.clamp(min=eps) / (1 - x).clamp(min=eps))


def randn(g, *shape, scale=1.0):
    return torch.randn(*shape, generator=g) * scale


def fill(module, g, scale):
    with torch.no_grad():
        for p in module.parameters():
            p.copy_(randn(g, *p.shape, scale=scale))


def compute():
    g = torch.Generator().manual_seed(3064)
    # Fusion block.
    B, S, DV, L, DL, E, HEADS = 2, 5, 8, 3, 6, 8, 2
    fusion = BiAttentionBlock(DV, DL, E, HEADS).eval()
    fill(fusion, g, 0.4)
    v, l = randn(g, B, S, DV), randn(g, B, L, DL)
    fv, fl = fusion(v, l)
    # Retrieval head.
    N, D = 4, 8
    align = VLAlign(D, DL)
    fill(align, g, 0.4)
    queries, prompts = randn(g, B, N, D), randn(g, B, L, DL)
    logits = align(queries, prompts)
    # CondInst.
    DIM, Q, IMG = 32, 3, 64
    head = MaskHeadSmallConv(DIM)
    fill(head, g, 0.08)
    s32, s16, s8 = randn(g, B, DIM, 2, 2), randn(g, B, DIM, 4, 4), randn(g, B, DIM, 8, 8)
    feats = head([s8, s16, s32])
    in_ch = DIM // 32
    weight_nums, bias_nums = [(in_ch + 2) * 8, 64, 8], [8, 8, 1]
    params = randn(g, B, Q, sum(weight_nums) + sum(bias_nums), scale=0.3)
    centers = torch.rand(B, Q, 2, generator=g)
    points = (centers * torch.tensor([IMG, IMG], dtype=torch.float64)).reshape(1, B * Q, 2)
    masks = dynamic_mask_with_coords(feats, points, params.reshape(1, B * Q, -1), [Q] * B, weight_nums, bias_nums)
    masks = masks.reshape(B, Q, masks.shape[-2], masks.shape[-1])
    # SimOTA.
    ota = [simota_case(g, 12, 3, 4), simota_case(g, 5, 4, 4)]
    # Contrastive denoising.
    counts, dn_number, matching = [2, 1], 5, 3
    targets = [{"labels": torch.randint(0, 4, (c,), generator=g),
                "boxes": torch.cat([torch.rand(c, 2, generator=g) * 0.6 + 0.2, torch.rand(c, 2, generator=g) * 0.5 + 0.1], 1)}
               for c in counts]
    groups = max(1, 2 * dn_number // (2 * max(counts)))
    known = 2 * groups * sum(counts)
    signs = torch.randint(0, 2, (known, 4), generator=g)
    parts = torch.rand(known, 4, generator=g)
    cdn_boxes, cdn_mask, cdn_meta = prepare_for_cdn_boxes(targets, dn_number, 1.0, matching, signs, parts)

    def state(module):
        return {k: v.detach().flatten().tolist() for k, v in module.state_dict().items()}

    return {
        "fusion": {"batch": B, "visual_tokens": S, "visual_dim": DV, "text_tokens": L, "text_dim": DL, "embed_dim": E,
                   "heads": HEADS, "weights": state(fusion), "visual": v.flatten().tolist(), "text": l.flatten().tolist(),
                   "fused_visual": fv.detach().flatten().tolist(), "fused_text": fl.detach().flatten().tolist()},
        "retrieval": {"queries_count": N, "dim": D, "text_dim": DL, "weights": state(align), "queries": queries.flatten().tolist(),
                      "prompts": prompts.flatten().tolist(), "logits": logits.detach().flatten().tolist()},
        "condinst": {"dim": DIM, "queries": Q, "image": IMG, "weights": state(head), "stride32": s32.flatten().tolist(),
                     "stride16": s16.flatten().tolist(), "stride8": s8.flatten().tolist(), "features": feats.detach().flatten().tolist(),
                     "parameters": params.flatten().tolist(), "centers": centers.flatten().tolist(),
                     "mask_height": masks.shape[-2], "mask_width": masks.shape[-1], "masks": masks.detach().flatten().tolist()},
        # image_joint_r50 (LANG_DIM 768, HIDDEN_DIM 256, VL_HIDDEN_DIM 2048, 8 fusion heads, DEC_LAYERS 6) per component.
        "parameter_counts": {"fusion": count(BiAttentionBlock(256, 768, 2048, 8)),
                             "retrieval_heads": count(nn.ModuleList([VLAlign(256, 768) for _ in range(6)])),
                             "mask_head": count(MaskHeadSmallConv(256)),
                             "feature_resizer": count(FeatureResizer(768, 256)),
                             "iou_branch": count(nn.ModuleList([nn.Linear(256, 1) for _ in range(6)]))},
        "simota": ota,
        "denoising": {"counts": counts, "labels": [t["labels"].tolist() for t in targets],
                      "boxes": [t["boxes"].flatten().tolist() for t in targets], "dn_number": dn_number, "matching_queries": matching,
                      "signs": signs.flatten().tolist(), "parts": parts.flatten().tolist(),
                      "query_boxes": cdn_boxes.flatten().tolist(), "blocked": cdn_mask.flatten().int().tolist(),
                      "single_padding": cdn_meta["single_padding"], "dn_num": cdn_meta["dn_num"]},
    }, (fusion, align, head, v, l, queries, prompts, (s8, s16, s32), feats, points, params, weight_nums, bias_nums, fv, fl, logits, masks, ota,
        (targets, dn_number, matching, signs, parts, cdn_boxes, cdn_mask, cdn_meta))


def check_official(path, objects):
    """Runs the official UNINEXT classes on the same weights and inputs (their detectron2 / CUDA imports stubbed)."""
    import importlib.util
    import types
    fusion, align, head, v, l, queries, prompts, levels, feats, points, params, weight_nums, bias_nums, fv, fl, logits, masks, ota, cdn = objects

    def stub(name, **attrs):
        m = types.ModuleType(name)
        m.__path__ = []
        m.__dict__.update(attrs)
        sys.modules[name] = m

    for name in ("detectron2", "detectron2.structures", "detectron2.layers", "detectron2.layers.batch_norm", "detectron2.data",
                 "detectron2.data.datasets", "detectron2.data.datasets.builtin_meta", "fvcore", "fvcore.nn",
                 "MultiScaleDeformableAttention", "uninext.models.deformable_detr.modeling_bert"):
        stub(name, Instances=object, Conv2d=nn.Conv2d, get_norm=None, COCO_CATEGORIES=[], giou_loss=None, smooth_l1_loss=None,
             BertAttention=object, BertIntermediate=object, BertOutput=object)
    import transformers.modeling_utils as modeling_utils
    if not hasattr(modeling_utils, "apply_chunking_to_forward"):  # moved in newer transformers; only the unused BERT layer reads it
        from transformers.pytorch_utils import apply_chunking_to_forward
        modeling_utils.apply_chunking_to_forward = apply_chunking_to_forward
    for pkg, rel in (("uninext", "uninext"), ("uninext.util", "uninext/util"), ("uninext.models", "uninext/models"),
                     ("uninext.models.deformable_detr", "uninext/models/deformable_detr")):
        m = types.ModuleType(pkg)
        m.__path__ = [os.path.join(path, rel)]
        sys.modules[pkg] = m

    def load(name):
        spec = importlib.util.spec_from_file_location(name, os.path.join(path, name.replace(".", "/") + ".py"))
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
        return module

    load("uninext.util.misc")
    fh = load("uninext.models.deformable_detr.fuse_helper")

    class Cfg(dict):
        def __getattr__(self, k):
            if k.startswith("__"):
                raise AttributeError(k)
            return self.setdefault(k, Cfg())

    cfg = Cfg()
    fc = cfg.MODEL.DYHEAD.FUSE_CONFIG
    fc["STABLE_SOFTMAX_2D"], fc["CLAMP_MIN_FOR_UNDERFLOW"], fc["CLAMP_MAX_FOR_OVERFLOW"], fc["CLAMP_DOT_PRODUCT"] = False, True, True, True
    cfg.MODEL.DYHEAD["PRIOR_PROB"], cfg.MODEL.DYHEAD["LOG_SCALE"] = 0.01, 0.0
    cfg.MODEL.LANGUAGE_BACKBONE["LANG_DIM"], cfg.MODEL.DDETRS["HIDDEN_DIM"] = prompts.shape[-1], queries.shape[-1]
    official = fh.BiAttentionBlockForCheckpoint(v.shape[-1], l.shape[-1], fusion.attn.embed_dim, fusion.attn.num_heads, cfg=cfg).eval()
    official.load_state_dict(fusion.state_dict())
    ov, ol = official(v, l)
    assert torch.allclose(ov, fv, atol=1e-12) and torch.allclose(ol, fl, atol=1e-12), "fusion differs from the official block"
    dd = load("uninext.models.deformable_detr.deformable_detr")
    off_align = dd.VL_Align(cfg)
    off_align.load_state_dict(align.state_dict())
    assert torch.allclose(off_align(queries, prompts), logits, atol=1e-12), "retrieval differs from the official VL_Align"
    seg = load("uninext.models.ddetrs_dn")
    off_head = seg.MaskHeadSmallConv(head.lay3.in_channels, None, head.lay3.in_channels)
    off_head.load_state_dict(head.state_dict())
    assert torch.allclose(off_head(list(levels), None), feats, atol=1e-12), "the mask branch differs from MaskHeadSmallConv"
    this = types.SimpleNamespace(dynamic_mask_channels=8, weight_nums=weight_nums, bias_nums=bias_nums, mask_out_stride=4,
                                 use_raft=False)
    this.mask_heads_forward = lambda *a: seg.DDETRSegmUniDN.mask_heads_forward(this, *a)
    b, q = masks.shape[:2]
    out = seg.DDETRSegmUniDN.dynamic_mask_with_coords(this, feats, points, params.reshape(1, b * q, -1), [q] * b, mask_feat_stride=8,
                                                      rel_coord=True)
    # The official code casts the relative coordinates to float32 (compute_locations, relative_coords.float()).
    assert torch.allclose(out.reshape(masks.shape), masks, rtol=1e-5, atol=1e-5), \
        f"CondInst differs from the official dynamic_mask_with_coords by {(out.reshape(masks.shape) - masks).abs().max()}"
    # SimOTA: HungarianMatcherVL.forward_ota with one-hot positive maps.
    load("uninext.util.box_ops")
    matcher = load("uninext.models.deformable_detr.matcher").HungarianMatcherVL(cost_class=2, cost_bbox=5, cost_giou=2)
    for case in ota:
        n, k = case["queries"], case["classes"]
        outputs = {"pred_logits": torch.tensor(case["logits"]).reshape(1, n, k), "pred_boxes": torch.tensor(case["boxes"]).reshape(1, n, 4)}
        labels = torch.tensor(case["labels"])
        positive = torch.zeros(len(labels), k, dtype=torch.bool)
        positive[torch.arange(len(labels)), labels] = True
        q, s = matcher.forward_ota(outputs, [{"positive_map": positive, "boxes": torch.tensor(case["targets"]).reshape(-1, 4)}])[0][0]
        assert q.tolist() == case["matched_queries"] and s.tolist() == case["matched_objects"], "SimOTA differs from forward_ota"
    # prepare_for_cdn on the CPU, its random draws replaced by the fixture's.
    targets, dn_number, matching, signs, parts, cdn_boxes, cdn_mask, cdn_meta = cdn
    this = types.SimpleNamespace(dynamic_label_enc=True)
    saved = (torch.Tensor.cuda, torch.Tensor.to, torch.randint_like, torch.rand_like)
    torch.Tensor.cuda = lambda self, *a, **k: self
    torch.Tensor.to = lambda self, *a, **k: self if a and a[0] == "cuda" else saved[1](self, *a, **k)
    torch.randint_like = lambda x, *a, **k: signs.to(x.dtype)
    torch.rand_like = lambda x, *a, **k: parts.clone()
    try:
        label_enc = torch.zeros(len(targets), 7)
        q_label, q_bbox, mask, meta = seg.DDETRSegmUniDN.prepare_for_cdn(this, targets, dn_number, 0.5, 1.0, matching, None, 7, label_enc)
    finally:
        torch.Tensor.cuda, torch.Tensor.to, torch.randint_like, torch.rand_like = saved
    assert torch.allclose(q_bbox, cdn_boxes, atol=1e-12) and torch.equal(mask, cdn_mask) and meta == cdn_meta, \
        "contrastive denoising differs from prepare_for_cdn"
    print("official UNINEXT: fusion, VL_Align, dynamic_mask_with_coords, forward_ota and prepare_for_cdn match")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--official", help="a UNINEXT checkout's projects/UNINEXT, to check against the official code")
    args = parser.parse_args()
    result, objects = compute()
    if args.official:
        check_official(args.official, objects)
    _fixture.write_or_verify(_fixture.fixture_path(FIXTURE), result, args.write, relative_tolerance=1e-12)


if __name__ == "__main__":
    main()
