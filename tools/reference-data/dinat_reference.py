"""DiNAT reference (Mask2FormerFamilyReferenceTests): the DiNAT backbone of SHI-Labs/OneFormer
(oneformer/modeling/backbone/dinat.py, Hassani & Shi, "Dilated Neighborhood Attention Transformer", 2022) with NATTEN's
NeighborhoodAttention2D (SHI-Labs/NATTEN v0.14.6, the version OneFormer pins).

NATTEN is a compiled extension, so its module and kernels are re-implemented here line for line: the module
(src/natten/natten2d.py) zero-pads the bottom/right of a map smaller than kernel_size * dilation, runs qkv, scales the
queries by head_dim^-0.5, adds the relative positional bias, softmaxes over the neighborhood, aggregates the values and
crops the padding before the output projection; the neighborhoods (src/natten/csrc/cpu/natten_cpu_commons.h
get_window_start / get_pb_start, natten2dqkrpb_cpu_kernel.cpp) clamp at the borders instead of padding, and with a
dilation d each query attends within its own residue class mod d. The DiNAT classes below are OneFormer's dinat.py
verbatim (minus detectron2's registry wrapper).

The paper count: D2DiNAT with OneFormer's configs/ade20k/dinat/oneformer_dinat_large_bs16_160k.yaml (embed 192, depths
3-4-18-5, heads 6-12-24-48, kernel 11, MLP ratio 2, no layer scale), built on the meta device.

The tiny cases: embed 8, depths 2-2-1-1, heads 1-2-2-4, kernel 3, dilations [[1, 2], [2, 1], [1], [1]], MLP ratio 2,
a [2, 3, 28, 36] input (token grids 7x9, 4x5, 2x3, 1x2: dilated windows clamped at uneven borders and padded maps),
once without and once with layer scale. Every parameter is filled from the formula below, which the C# test regenerates
by name, and the model runs in float64 eval mode. Inputs are 0.5 + 0.5 sin(0.1 i + 0.3).

Run with torch installed: python tools/reference-data/dinat_reference.py
"""
import math
import os
import sys

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _fixture  # noqa: E402  (beside this script)

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
OUT = os.path.join(REPO, "tests", "AiDotNet.Tests", "ComputerVision", "ReferenceData", "dinat_reference.json")
SAMPLE_STRIDE = 5


# ---------------------------------------------------------------- NATTEN v0.14.6, re-implemented

def get_window_start(index, length, kernel_size, neighborhood_size, dilation):
    if dilation <= 1:
        return max(index - neighborhood_size, 0) + (index + neighborhood_size >= length) * (length - index - neighborhood_size - 1)
    ni = index - neighborhood_size * dilation
    if ni < 0:
        return index % dilation
    if index + neighborhood_size * dilation >= length:
        imodd = index % dilation
        a = int(length / dilation) * dilation
        b = length - a
        if imodd < b:
            return length - b + imodd - 2 * neighborhood_size * dilation
        return a + imodd - kernel_size * dilation
    return ni


def get_pb_start(index, length, kernel_size, neighborhood_size, dilation):
    if dilation <= 1:
        return neighborhood_size + (index < neighborhood_size) * (neighborhood_size - index) \
            + (index + neighborhood_size >= length) * (length - index - 1 - neighborhood_size)
    if index - neighborhood_size * dilation < 0:
        return kernel_size - 1 - (index // dilation)
    if index + neighborhood_size * dilation >= length:
        return (length - index - 1) // dilation
    return neighborhood_size


def natten2dqkrpb(q, k, rpb, kernel_size, dilation):
    """natten2dqkrpb_cpu_kernel: attn[b, h, i, j, ki * K + kj] = rpb[h, pi + ki, pj + kj] + q[i, j] . k[ni + ki d, nj + kj d]."""
    b, heads, height, width, _ = q.shape
    ns = kernel_size // 2
    attn = q.new_zeros(b, heads, height, width, kernel_size * kernel_size)
    for i in range(height):
        ni, pi = get_window_start(i, height, kernel_size, ns, dilation), get_pb_start(i, height, kernel_size, ns, dilation)
        for j in range(width):
            nj, pj = get_window_start(j, width, kernel_size, ns, dilation), get_pb_start(j, width, kernel_size, ns, dilation)
            for ki in range(kernel_size):
                for kj in range(kernel_size):
                    dot = (q[:, :, i, j] * k[:, :, ni + ki * dilation, nj + kj * dilation]).sum(-1)
                    attn[:, :, i, j, ki * kernel_size + kj] = rpb[:, pi + ki, pj + kj].unsqueeze(0) + dot
    return attn


def natten2dav(attn, v, kernel_size, dilation):
    b, heads, height, width, _ = attn.shape
    ns = kernel_size // 2
    out = v.new_zeros(v.shape)
    for i in range(height):
        ni = get_window_start(i, height, kernel_size, ns, dilation)
        for j in range(width):
            nj = get_window_start(j, width, kernel_size, ns, dilation)
            for ki in range(kernel_size):
                for kj in range(kernel_size):
                    w = attn[:, :, i, j, ki * kernel_size + kj].unsqueeze(-1)
                    out[:, :, i, j] = out[:, :, i, j] + w * v[:, :, ni + ki * dilation, nj + kj * dilation]
    return out


class NeighborhoodAttention(nn.Module):
    """natten.NeighborhoodAttention2D (src/natten/natten2d.py, v0.14.6)."""

    def __init__(self, dim, num_heads, kernel_size, dilation=1, bias=True, qkv_bias=True, qk_scale=None, attn_drop=0.0,
                 proj_drop=0.0):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = dim // self.num_heads
        self.scale = qk_scale or self.head_dim ** -0.5
        self.kernel_size = kernel_size
        self.dilation = dilation or 1
        self.window_size = self.kernel_size * self.dilation
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.rpb = nn.Parameter(torch.zeros(num_heads, (2 * kernel_size - 1), (2 * kernel_size - 1))) if bias else None
        self.attn_drop = nn.Dropout(attn_drop)
        self.proj = nn.Linear(dim, dim)
        self.proj_drop = nn.Dropout(proj_drop)

    def forward(self, x):
        B, Hp, Wp, C = x.shape
        H, W = int(Hp), int(Wp)
        pad_l = pad_t = pad_r = pad_b = 0
        if H < self.window_size or W < self.window_size:
            pad_l = pad_t = 0
            pad_r = max(0, self.window_size - W)
            pad_b = max(0, self.window_size - H)
            x = F.pad(x, (0, 0, pad_l, pad_r, pad_t, pad_b))
            _, H, W, _ = x.shape
        qkv = self.qkv(x).reshape(B, H, W, 3, self.num_heads, self.head_dim).permute(3, 0, 4, 1, 2, 5)
        q, k, v = qkv[0], qkv[1], qkv[2]
        q = q * self.scale
        attn = natten2dqkrpb(q, k, self.rpb, self.kernel_size, self.dilation)
        attn = attn.softmax(dim=-1)
        attn = self.attn_drop(attn)
        x = natten2dav(attn, v, self.kernel_size, self.dilation)
        x = x.permute(0, 2, 3, 1, 4).reshape(B, H, W, C)
        if pad_r or pad_b:
            x = x[:, :Hp, :Wp, :]
        return self.proj_drop(self.proj(x))


# ---------------------------------------------------------------- SHI-Labs/OneFormer oneformer/modeling/backbone/dinat.py

class ConvTokenizer(nn.Module):
    def __init__(self, in_chans=3, embed_dim=96, norm_layer=None):
        super().__init__()
        self.proj = nn.Sequential(
            nn.Conv2d(in_chans, embed_dim // 2, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1)),
            nn.Conv2d(embed_dim // 2, embed_dim, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1)),
        )
        self.norm = norm_layer(embed_dim) if norm_layer is not None else None

    def forward(self, x):
        x = self.proj(x).permute(0, 2, 3, 1)
        if self.norm is not None:
            x = self.norm(x)
        return x


class ConvDownsampler(nn.Module):
    def __init__(self, dim, norm_layer=nn.LayerNorm):
        super().__init__()
        self.reduction = nn.Conv2d(dim, 2 * dim, kernel_size=(3, 3), stride=(2, 2), padding=(1, 1), bias=False)
        self.norm = norm_layer(2 * dim)

    def forward(self, x):
        x = self.reduction(x.permute(0, 3, 1, 2)).permute(0, 2, 3, 1)
        return self.norm(x)


class Mlp(nn.Module):
    def __init__(self, in_features, hidden_features=None, out_features=None, act_layer=nn.GELU, drop=0.):
        super().__init__()
        out_features = out_features or in_features
        hidden_features = hidden_features or in_features
        self.fc1 = nn.Linear(in_features, hidden_features)
        self.act = act_layer()
        self.fc2 = nn.Linear(hidden_features, out_features)
        self.drop = nn.Dropout(drop)

    def forward(self, x):
        return self.drop(self.fc2(self.drop(self.act(self.fc1(x)))))


class NATLayer(nn.Module):
    def __init__(self, dim, num_heads, kernel_size=7, dilation=None, mlp_ratio=4., qkv_bias=True, qk_scale=None, drop=0.,
                 attn_drop=0., drop_path=0., act_layer=nn.GELU, norm_layer=nn.LayerNorm, layer_scale=None):
        super().__init__()
        self.norm1 = norm_layer(dim)
        self.attn = NeighborhoodAttention(dim, kernel_size=kernel_size, dilation=dilation, num_heads=num_heads,
                                          qkv_bias=qkv_bias, qk_scale=qk_scale, attn_drop=attn_drop, proj_drop=drop)
        self.drop_path = nn.Identity()  # DropPath(drop_path): the identity in eval mode
        self.norm2 = norm_layer(dim)
        self.mlp = Mlp(in_features=dim, hidden_features=int(dim * mlp_ratio), act_layer=act_layer, drop=drop)
        self.layer_scale = False
        if layer_scale is not None and type(layer_scale) in [int, float]:
            self.layer_scale = True
            self.gamma1 = nn.Parameter(layer_scale * torch.ones(dim), requires_grad=True)
            self.gamma2 = nn.Parameter(layer_scale * torch.ones(dim), requires_grad=True)

    def forward(self, x):
        if not self.layer_scale:
            shortcut = x
            x = self.attn(self.norm1(x))
            x = shortcut + self.drop_path(x)
            return x + self.drop_path(self.mlp(self.norm2(x)))
        shortcut = x
        x = self.attn(self.norm1(x))
        x = shortcut + self.drop_path(self.gamma1 * x)
        return x + self.drop_path(self.gamma2 * self.mlp(self.norm2(x)))


class NATBlock(nn.Module):
    def __init__(self, dim, depth, num_heads, kernel_size, dilations=None, downsample=True, mlp_ratio=4., qkv_bias=True,
                 qk_scale=None, drop=0., attn_drop=0., drop_path=0., norm_layer=nn.LayerNorm, layer_scale=None):
        super().__init__()
        self.blocks = nn.ModuleList([
            NATLayer(dim=dim, num_heads=num_heads, kernel_size=kernel_size,
                     dilation=None if dilations is None else dilations[i], mlp_ratio=mlp_ratio, qkv_bias=qkv_bias,
                     qk_scale=qk_scale, drop=drop, attn_drop=attn_drop,
                     drop_path=drop_path[i] if isinstance(drop_path, list) else drop_path, norm_layer=norm_layer,
                     layer_scale=layer_scale)
            for i in range(depth)])
        self.downsample = None if not downsample else ConvDownsampler(dim=dim, norm_layer=norm_layer)

    def forward(self, x):
        for blk in self.blocks:
            x = blk(x)
        if self.downsample is None:
            return x, x
        return self.downsample(x), x


class DiNAT(nn.Module):
    def __init__(self, embed_dim, mlp_ratio, depths, num_heads, drop_path_rate=0.2, in_chans=3, kernel_size=7,
                 dilations=None, out_indices=(0, 1, 2, 3), qkv_bias=True, qk_scale=None, drop_rate=0.,
                 attn_drop_rate=0., norm_layer=nn.LayerNorm, layer_scale=None):
        super().__init__()
        self.num_levels = len(depths)
        self.num_features = [int(embed_dim * 2 ** i) for i in range(self.num_levels)]
        self.patch_embed = ConvTokenizer(in_chans=in_chans, embed_dim=embed_dim, norm_layer=norm_layer)
        self.pos_drop = nn.Dropout(p=drop_rate)
        dpr = [x.item() for x in torch.linspace(0, drop_path_rate, sum(depths), device="cpu")]  # cpu: buildable on meta
        self.levels = nn.ModuleList()
        for i in range(self.num_levels):
            self.levels.append(NATBlock(dim=int(embed_dim * 2 ** i), depth=depths[i], num_heads=num_heads[i],
                                        kernel_size=kernel_size, dilations=None if dilations is None else dilations[i],
                                        mlp_ratio=mlp_ratio, qkv_bias=qkv_bias, qk_scale=qk_scale, drop=drop_rate,
                                        attn_drop=attn_drop_rate, drop_path=dpr[sum(depths[:i]):sum(depths[:i + 1])],
                                        norm_layer=norm_layer, downsample=(i < self.num_levels - 1),
                                        layer_scale=layer_scale))
        self.out_indices = out_indices
        for i_layer in self.out_indices:
            self.add_module(f'norm{i_layer}', norm_layer(self.num_features[i_layer]))

    def forward(self, x):
        x = self.patch_embed(x)
        outs = []
        for idx, level in enumerate(self.levels):
            x, xo = level(x)
            outs.append(getattr(self, f'norm{idx}')(xo).permute(0, 3, 1, 2).contiguous())
        return outs


# ---------------------------------------------------------------- deterministic weights (as seggpt_reference.py)

def name_hash(name):
    return sum((i + 1) * ord(ch) for i, ch in enumerate(name)) % 9973


def uniform(name, count):
    """A 32-bit integer hash of (name, flat index) mapped to [-1, 1): exact in any language."""
    mask = np.uint64(0xFFFFFFFF)
    x = (np.arange(count, dtype=np.uint64) * np.uint64(0x9E3779B1) + np.uint64(name_hash(name)) * np.uint64(0x85EBCA77)) & mask
    x ^= x >> np.uint64(16)
    x = (x * np.uint64(0x85EBCA6B)) & mask
    x ^= x >> np.uint64(13)
    x = (x * np.uint64(0xC2B2AE35)) & mask
    x ^= x >> np.uint64(16)
    return torch.from_numpy(x.astype(np.float64) / 2147483648.0 - 1.0)


def value(name, shape):
    """Norm scales near 1, biases small, other tensors uniform with variance 1 / fan_in."""
    u = uniform(name, math.prod(shape))
    if name.endswith(".weight") and len(shape) == 1:
        v = 1.0 + 0.2 * u
    elif name.endswith(".bias"):
        v = 0.1 * u
    else:
        fan_in = math.prod(shape[1:]) if len(shape) > 1 else 1
        v = math.sqrt(3.0 / fan_in) * u
    return v.reshape(shape)


def sample(shape, f):
    i = torch.arange(math.prod(shape), dtype=torch.float64)
    return f(i).reshape(shape)


def record(output):
    flat = output.reshape(-1)
    return {"shape": list(output.shape), "sum": float(flat.sum()), "abs_sum": float(flat.abs().sum()),
            "samples": [float(v) for v in flat[::SAMPLE_STRIDE]]}


TINY = dict(embed_dim=8, mlp_ratio=2.0, depths=[2, 2, 1, 1], num_heads=[1, 2, 2, 4], kernel_size=3,
            dilations=[[1, 2], [2, 1], [1], [1]], drop_path_rate=0.0)
INPUT = [2, 3, 28, 36]

# configs/ade20k/dinat/oneformer_dinat_large_bs16_160k.yaml
LARGE = dict(embed_dim=192, mlp_ratio=2.0, depths=[3, 4, 18, 5], num_heads=[6, 12, 24, 48], kernel_size=11,
             drop_path_rate=0.3,
             dilations=[[1, 20, 1], [1, 5, 1, 10], [1, 2, 1, 3, 1, 4, 1, 5, 1, 2, 1, 3, 1, 4, 1, 5, 1, 5], [1, 2, 1, 2, 1]])


def main():
    torch.set_default_dtype(torch.float64)
    data = {"generator": "tools/reference-data/dinat_reference.py", "torch": torch.__version__,
            "sample_stride": SAMPLE_STRIDE, "input_shape": INPUT, "cases": {}}
    with torch.device("meta"):
        data["paper_parameter_count"] = sum(p.numel() for p in DiNAT(**LARGE).parameters())
    for name, layer_scale in (("Plain", None), ("LayerScale", 0.5)):
        model = DiNAT(**TINY, layer_scale=layer_scale).double().eval()
        with torch.no_grad():
            for key, tensor in model.named_parameters():
                tensor.copy_(value(key, list(tensor.shape)))
            outputs = model(sample(INPUT, lambda i: 0.5 + 0.5 * torch.sin(0.1 * i + 0.3)))
        data["cases"][name] = {"parameter_count": sum(p.numel() for p in model.parameters()),
                               "outputs": [record(o) for o in outputs]}
        print(name, [list(o.shape) for o in outputs], [float(o.abs().sum()) for o in outputs])
    print("paper parameter count", data["paper_parameter_count"])
    _fixture.write_json(OUT, data)


if __name__ == "__main__":
    main()
