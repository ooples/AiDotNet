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
    mask_heads_forward; dynamic_mask_channels 8, CTRL_LAYERS 3) and aligned_bilinear (factor 2).
With --official PATH (a UNINEXT checkout's projects/UNINEXT) the script also checks the re-implementation against the
official classes and functions (stubbing their detectron2 / CUDA imports).

Fixture: random float64 weights and inputs; the fusion block (Dv 8, Dl 6, embed 8, 2 heads) on [2, 5, 8] visual and
[2, 3, 6] prompt tokens; the retrieval head (D 8, Dl 6) on [2, 4, 8] queries and [2, 3, 6] prompts; the CondInst head at
D 32 on stride-32/16/8 maps of a 64 x 64 image ([2, 32, 2, 2], [2, 32, 4, 4], [2, 32, 8, 8]) with 3 queries per image,
their controller outputs (D / 32 + 2 = 3 dynamic inputs: 24 + 64 + 8 weights and 8 + 8 + 1 biases, 113 per query) and
normalized centres, giving [2, 3, 16, 16] mask logits.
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
    }, (fusion, align, head, v, l, queries, prompts, (s8, s16, s32), feats, points, params, weight_nums, bias_nums, fv, fl, logits, masks)


def check_official(path, objects):
    """Runs the official UNINEXT classes on the same weights and inputs (their detectron2 / CUDA imports stubbed)."""
    import importlib.util
    import types
    fusion, align, head, v, l, queries, prompts, levels, feats, points, params, weight_nums, bias_nums, fv, fl, logits, masks = objects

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
    print("official UNINEXT: fusion, VL_Align and dynamic_mask_with_coords match")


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
