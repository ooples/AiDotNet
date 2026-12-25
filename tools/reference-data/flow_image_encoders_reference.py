"""Regenerate FlowRebuildPaperTests encoder checks with PyTorch and timm (float64, CPU)."""
import math
import torch
from torch import nn
from timm.models.twins import Twins

torch.set_num_threads(2)
torch.set_default_dtype(torch.float64)


def load(layers):
    # OpticalFlowReferenceFixture's deterministic flat parameters, in order of execution.
    with torch.no_grad():
        for k, layer in enumerate(layers):
            w, b = layer.weight, layer.bias
            data = .1 * torch.sin(.37 * torch.arange(w.numel() + b.numel(), dtype=torch.float64) + 1.3 * k + .2)
            weight = data[:w.numel()]
            if isinstance(layer, nn.Linear):
                weight = weight.reshape(w.shape[1], w.shape[0]).T
            w.copy_(weight.reshape(w.shape))
            b.copy_(data[w.numel():])


def twins(x):
    # VideoFlow/core/Networks/encoders.py and FlowFormerPlusPlus/core/FlowFormer/encoders.py
    # stop after the first two stages, before the classifier's final norm.
    model = Twins(img_size=32, patch_size=4, embed_dims=[8, 16], num_heads=[4, 8], depths=[2, 2],
                  mlp_ratios=[4, 4], wss=[7, 7], sr_ratios=[8, 4]).eval()
    layers = []
    for patch, (local, glob), pos in zip(model.patch_embeds, model.blocks, model.pos_block):
        layers.extend([patch.proj, patch.norm, local.norm1, local.attn.qkv, local.attn.proj,
                       local.norm2, local.mlp.fc1, local.mlp.fc2, pos.proj[0], glob.norm1,
                       glob.attn.q, glob.attn.sr, glob.attn.norm, glob.attn.kv, glob.attn.proj,
                       glob.norm2, glob.mlp.fc1, glob.mlp.fc2])
    load(layers)
    for patch, (local, glob), pos in zip(model.patch_embeds, model.blocks, model.pos_block):
        tokens, size = patch(x)
        tokens = glob(pos(local(tokens, size), size), size)
        x = tokens.transpose(1, 2).reshape(x.shape[0], -1, *size)
    return x


def memflow(x, context):
    # DQiaole/MemFlow core/Networks/MemFlowNet/cnn.py BasicEncoder
    layers = []

    def unit(source, target, kernel, stride):
        conv = nn.Conv2d(source, target, kernel, stride=stride, padding=kernel // 2)
        layers.append(conv)
        norm = nn.BatchNorm2d(target).eval() if context else nn.InstanceNorm2d(target)
        if context:
            layers.append(norm)
        return nn.Sequential(conv, norm)

    stem = unit(3, 64, 7, 2)
    blocks = []
    width = 64
    for target in (64, 64, 96, 96, 128, 128):
        stride = 2 if target != width else 1
        blocks.append((unit(width, target, 3, stride), unit(target, target, 3, 1),
                       unit(width, target, 1, stride) if stride == 2 else nn.Identity()))
        width = target
    out = nn.Conv2d(width, 16, 1)
    layers.append(out)
    load(layers)
    x = stem(x).relu()
    for first, second, skip in blocks:
        x = (skip(x) + second(first(x).relu()).relu()).relu()
    return out(x)


if __name__ == "__main__":
    frame = torch.tensor([math.sin(.3 * c + .2 * y - .15 * x) + .5 * math.cos(.11 * x * y + c)
                          for c in range(3) for y in range(32) for x in range(40)]).reshape(1, 3, 32, 40)
    with torch.no_grad():
        for encoded in (twins(frame), memflow(frame, False), memflow(frame, True)):
            values = encoded.flatten()
            print(values.sum().item(), values.square().sum().item(), *values[[0, 124, 319]].tolist())
