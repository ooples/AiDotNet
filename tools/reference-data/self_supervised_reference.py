"""Reference values for the self-supervised methods.

Usage: python self_supervised_reference.py <facebookresearch/dino> <bytedance/ibot> <facebookresearch/barlowtwins> <output file>

DINO, iBOT and Barlow Twins run the authors' classes (Apache 2.0 and MIT licences), and MAE runs the ViTMAEForPreTraining
of transformers. SimCLR and BYOL follow the authors' Apache 2.0 code, which needs TensorFlow and JAX, line by line in
PyTorch. MoCo, MoCo v2, MoCo v3 and SimSiam are written from their papers.
The augmentations are those of torchvision.

Everything is float64, on small random networks and views. For each method the file has the starting weights, the views of
every step, and the loss, learning rate and weights of every step. Weights of linear layers are stored [inputs, outputs].
"""

import ast
import copy
import json
import math
import sys
import types
from functools import partial

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

dino_root, ibot_root, barlow_root, target = sys.argv[1:5]
torch.set_default_dtype(torch.float64)
torch.set_num_threads(2)
B, EPOCHS, STEPS = 6, 4, 2


def definitions(path, names, **scope):
    """Runs only the named classes and functions of an official file, so its training script's imports are not needed."""
    tree = ast.parse(open(path, encoding="utf-8").read())
    tree.body = [node for node in tree.body if getattr(node, "name", None) in names]
    for node in tree.body:
        node.decorator_list = []
    single = types.SimpleNamespace(all_reduce=lambda value: None, get_world_size=lambda: 1)
    space = dict(torch=torch, nn=nn, F=F, np=np, math=math, partial=partial, dist=single, optim=torch.optim, **scope)
    exec(compile(tree, path, "exec"), space)
    return types.SimpleNamespace(**{name: space[name] for name in names})


truncated = partial(nn.init.trunc_normal_)
dino_utils = definitions(f"{dino_root}/utils.py", ["clip_gradients", "cancel_gradients_last_layer", "cosine_scheduler"])
dino_vit = definitions(f"{dino_root}/vision_transformer.py",
                       ["drop_path", "DropPath", "Mlp", "Attention", "Block", "PatchEmbed", "VisionTransformer", "DINOHead"],
                       trunc_normal_=truncated)
dino_loss = definitions(f"{dino_root}/main_dino.py", ["DINOLoss"])
ibot_vit = definitions(f"{ibot_root}/models/vision_transformer.py",
                       ["drop_path", "DropPath", "Mlp", "Attention", "Block", "PatchEmbed", "VisionTransformer"],
                       trunc_normal_=truncated)
ibot_head = definitions(f"{ibot_root}/models/head.py", ["CustomSequential", "DINOHead", "iBOTHead"], trunc_normal_=truncated)
ibot_loss = definitions(f"{ibot_root}/main_ibot.py", ["iBOTLoss"])
barlow = definitions(f"{barlow_root}/main.py", ["LARS", "off_diagonal"])


def stored(tensor, transpose=False):
    value = tensor.detach()
    if transpose:
        value = value.t()
    return dict(shape=list(value.shape), values=value.reshape(-1).tolist())


def randomize(module, scale=0.3):
    """Weights of ordinary size, so that no part of the network is close to doing nothing."""
    with torch.no_grad():
        for name, p in module.named_parameters():
            if "weight_g" not in name:
                p.copy_(torch.randn_like(p) * scale + (1.0 if "norm" in name and name.endswith("weight") else 0.0))


# ---- methods on a small multilayer perceptron -------------------------------------------------------------------------

class Head(nn.Module):
    """A projector or predictor; norm: '' none, 'bn' affine, 'scale' without offset, 'plain' without weights."""

    def __init__(self, sizes, bias, norm, last_bias, last_norm):
        super().__init__()
        self.linear, self.norms = nn.ModuleList(), nn.ModuleList()
        for i, (a, b) in enumerate(zip(sizes, sizes[1:])):
            last = i == len(sizes) - 2
            self.linear.append(nn.Linear(a, b, bias=last_bias if last else bias))
            kind = last_norm if last else norm
            self.norms.append(nn.Identity() if not kind else nn.BatchNorm1d(b, affine=kind != "plain"))
            if kind == "scale":
                self.norms[-1].bias.requires_grad = False

    def forward(self, x):
        for i, (linear, norm) in enumerate(zip(self.linear, self.norms)):
            x = norm(linear(x))
            if i < len(self.linear) - 1:
                x = F.relu(x)
        return x

    def trained(self):
        for linear, norm in zip(self.linear, self.norms):
            yield linear.weight, True
            if linear.bias is not None:
                yield linear.bias, False
            for p in norm.parameters():
                if p.requires_grad:
                    yield p, False


def encoder():
    return Head([5, 10, 8], True, "", True, "")


def parts_state(parts):
    return [stored(p, turn) for part in parts for p, turn in part.trained()]


def ema(teacher, student, m):
    with torch.no_grad():
        for a, b in zip(teacher.parameters(), student.parameters()):
            a.copy_(a * m + b * (1 - m))


def sgd_step(parameters, state, rate, decay, momentum=0.9, lars=False, rate_inside=False, bias_factor=1.0):
    """SGD with momentum. With lars: the trust ratio 0.001 |w| / |g|, and no decay or ratio on vectors."""
    with torch.no_grad():
        for p in parameters:
            g = p.grad
            matrix = p.ndim > 1
            if matrix or not lars:
                g = g + decay * p
            trust = 0.001 * p.norm() / g.norm() if lars and matrix else 1.0
            lr = rate * (1.0 if matrix else bias_factor)
            step = trust * g * (lr if rate_inside else 1.0)
            mu = state.get(p)
            state[p] = mu = step if mu is None else momentum * mu + step
            p.sub_(mu if rate_inside else lr * mu)


def warm_cosine(peak, position, warmup, epochs, end=0.0):
    if position < warmup:
        return peak * position / warmup
    return end + (peak - end) * 0.5 * (1 + math.cos(math.pi * (position - warmup) / (epochs - warmup)))


def normalized(x):
    return F.normalize(x, dim=1)


def cross(q, k, t):
    return F.cross_entropy(q @ k.t() / t, torch.arange(len(q)))


def simclr(net, v1, v2, t=0.1):
    # objective.py: hidden is normalized; both directions are averaged over the batch and added.
    f, g = net
    h1, h2 = normalized(g(f(torch.cat([v1, v2])))).chunk(2)
    eye = torch.eye(B) * 1e9
    labels = torch.arange(B)
    a = F.cross_entropy(torch.cat([h1 @ h2.t(), h1 @ h1.t() - eye * t], 1) / t, labels)
    b = F.cross_entropy(torch.cat([h2 @ h1.t(), h2 @ h2.t() - eye * t], 1) / t, labels)
    return a + b


def barlow_twins(net, v1, v2):
    f, g = net
    bn = nn.BatchNorm1d(8, affine=False)
    c = bn(g(f(v1))).T @ bn(g(f(v2))) / B
    return torch.diagonal(c).add(-1).pow(2).sum() + 0.0051 * barlow.off_diagonal(c).pow(2).sum()


def simsiam(net, v1, v2):
    f, g, h = net
    z1, z2 = g(f(v1)), g(f(v2))
    return -(F.cosine_similarity(h(z1), z2.detach()).mean() + F.cosine_similarity(h(z2), z1.detach()).mean()) * 0.5


def byol(net, teacher, v1, v2):
    f, g, h = net
    with torch.no_grad():
        t1, t2 = teacher[1](teacher[0](v1)), teacher[1](teacher[0](v2))
    loss = lambda x, y: (normalized(x) - normalized(y)).pow(2).sum(-1)  # helpers.regression_loss
    return (loss(h(g(f(v1))), t2) + loss(h(g(f(v2))), t1)).mean()


def mocov3(net, teacher, v1, v2, t=0.2):
    f, g, h = net
    with torch.no_grad():
        k2, k1 = teacher[1](teacher[0](v2)), teacher[1](teacher[0](v1))
    q1, q2 = h(g(f(v1))), h(g(f(v2)))
    return 2 * t * (cross(normalized(q1), normalized(k2), t) + cross(normalized(q2), normalized(k1), t))


def moco(net, teacher, queue, v1, v2, t):
    q = normalized(net[1](net[0](v1)))
    with torch.no_grad():
        k = normalized(teacher[1](teacher[0](v2)))
    logits = torch.cat([(q * k).sum(1, keepdim=True), q @ queue.t()], 1) / t
    return F.cross_entropy(logits, torch.zeros(B, dtype=torch.long)), k


def vector_method(name, seed):
    torch.manual_seed(seed)
    f = encoder()
    head = {
        "SimCLR": lambda: [Head([8, 8, 8, 8], False, "bn", False, "scale")],
        "BarlowTwins": lambda: [Head([8, 12, 12, 8], False, "bn", False, "")],
        "SimSiam": lambda: [Head([8, 8, 8, 8], False, "bn", False, "plain"), Head([8, 4, 8], False, "bn", True, "")],
        "BYOL": lambda: [Head([8, 12, 8], True, "bn", False, ""), Head([8, 12, 8], True, "bn", False, "")],
        "MoCo": lambda: [Head([8, 8], True, "", True, "")],
        "MoCoV2": lambda: [Head([8, 8, 8], True, "", True, "")],
        "MoCoV3": lambda: [Head([8, 12, 12, 8], False, "bn", False, "plain"), Head([8, 12, 8], False, "bn", False, "plain")],
    }[name]()
    net = [f] + head
    for part in net:
        randomize(part)
        for linear, norm in zip(part.linear, part.norms):
            if isinstance(norm, nn.BatchNorm1d) and norm.affine:
                nn.init.ones_(norm.weight)
                nn.init.zeros_(norm.bias)
    teacher = [copy.deepcopy(part) for part in net[:2]]
    result = dict(start=parts_state(net), steps=[])
    queue, write = normalized(torch.randn(12, 8)), 0
    if name in ("MoCo", "MoCoV2"):
        result["queue"] = stored(queue)
    parameters = [p for part in net for p, _ in part.trained()]
    state = {}
    adamw = torch.optim.AdamW(parameters, weight_decay=0.1)
    # The configured rate is per 256 samples.
    peak = {"SimCLR": 20.0, "BarlowTwins": 20.0, "SimSiam": 4.0, "BYOL": 20.0, "MoCo": 4.0, "MoCoV2": 4.0, "MoCoV3": 2.0}[name]
    result["learningRate"], peak = peak, peak * B / 256
    epochs = 5 if name == "MoCo" else EPOCHS
    for epoch in range(epochs if name == "MoCo" else 3):
        for step in range(STEPS):
            position = epoch + step / STEPS
            v1, v2 = torch.randn(B, 5), torch.randn(B, 5)
            momentum = None
            if name in ("MoCo", "MoCoV2"):
                momentum = 0.9
            elif name == "MoCoV3":
                momentum = 1 - 0.5 * (1 + math.cos(math.pi * position / epochs)) * (1 - 0.9)
            elif name == "BYOL":
                momentum = 1 - (1 - 0.9) * (math.cos(math.pi * position / epochs) + 1) / 2
            if name.startswith("MoCo"):
                for a, b in zip(teacher, net):
                    ema(a, b, momentum)

            if name == "SimCLR":
                loss = simclr(net, v1, v2)
            elif name == "BarlowTwins":
                loss = barlow_twins(net, v1, v2)
            elif name == "SimSiam":
                loss = simsiam(net, v1, v2)
            elif name == "BYOL":
                loss = byol(net, teacher, v1, v2)
            elif name == "MoCoV3":
                loss = mocov3(net, teacher, v1, v2)
            else:
                loss, keys = moco(net, teacher, queue, v1, v2, 0.07 if name == "MoCo" else 0.2)
            for p in parameters:
                p.grad = None
            loss.backward()

            if name == "SimCLR":
                rate = warm_cosine(peak, position, 1, epochs)
                sgd_step(parameters, state, rate, 1e-4, lars=True, rate_inside=True)
            elif name == "BYOL":
                rate = warm_cosine(peak, position, 1, epochs)
                sgd_step(parameters, state, rate, 1.5e-6, lars=True)
            elif name == "BarlowTwins":
                # main.py: the decay ends at 0.001 of the peak, and vectors have a rate of their own.
                rate = warm_cosine(peak, position, 1, epochs, 0.001 * peak)
                if not state:
                    state = dict(own=barlow.LARS([dict(params=[p for p in parameters if p.ndim > 1]),
                                                  dict(params=[p for p in parameters if p.ndim == 1])], lr=0,
                                                 weight_decay=1e-6, weight_decay_filter=True, lars_adaptation_filter=True))
                state["own"].param_groups[0]["lr"], state["own"].param_groups[1]["lr"] = rate, rate * 0.0048 / 0.2
                state["own"].step()
            elif name == "MoCoV3":
                rate = warm_cosine(peak, position, 1, epochs)
                adamw.param_groups[0]["lr"] = rate
                adamw.step()
            else:
                rate = peak * 0.1 ** sum(epoch >= share * epochs for share in (0.6, 0.8)) if name == "MoCo" \
                    else peak * 0.5 * (1 + math.cos(math.pi * epoch / epochs))
                sgd_step(parameters, state, rate, 1e-4)

            if name == "BYOL":
                for a, b in zip(teacher, net):
                    ema(a, b, momentum)
            if name in ("MoCo", "MoCoV2"):
                queue = queue.clone()
                queue[write:write + B] = keys
                write = (write + B) % len(queue)
            entry = dict(epoch=epoch, view1=stored(v1), view2=stored(v2), loss=loss.item(), learningRate=rate)
            if step == STEPS - 1:
                entry["parameters"] = parts_state(net)
                if name in ("BYOL", "MoCoV3", "MoCo", "MoCoV2"):
                    entry["teacher"] = parts_state(teacher)
            result["steps"].append(entry)
    probe = torch.randn(3, 5)
    result.update(epochs=epochs, probe=stored(probe), encoded=stored(net[0](probe)))
    return result


# ---- methods on a small vision transformer ----------------------------------------------------------------------------

def vit_state(vit):
    s = vit.state_dict()
    out = {"class": stored(s["cls_token"].reshape(1, -1)), "positions": stored(s["pos_embed"].reshape(1, -1)),
           "patch.weight": stored(s["patch_embed.proj.weight"].flatten(1), True), "patch.bias": stored(s["patch_embed.proj.bias"]),
           "norm.weight": stored(s["norm.weight"]), "norm.bias": stored(s["norm.bias"])}
    for i in range(len(vit.blocks)):
        for ours, theirs in (("out", "attn.proj"), ("fc1", "mlp.fc1"), ("fc2", "mlp.fc2")):
            out[f"{i}.{ours}.weight"] = stored(s[f"blocks.{i}.{theirs}.weight"], True)
            out[f"{i}.{ours}.bias"] = stored(s[f"blocks.{i}.{theirs}.bias"])
        for kind in ("weight", "bias"):
            for ours, part in zip("qkv", s[f"blocks.{i}.attn.qkv.{kind}"].chunk(3)):
                out[f"{i}.{ours}.{kind}"] = stored(part, kind == "weight")
        for norm in ("norm1", "norm2"):
            out[f"{i}.{norm}.weight"] = stored(s[f"blocks.{i}.{norm}.weight"])
            out[f"{i}.{norm}.bias"] = stored(s[f"blocks.{i}.{norm}.bias"])
    return out


def head_state(head, second=False):
    out = []
    for layer in head.mlp:
        if isinstance(layer, nn.Linear):
            out += [stored(layer.weight, True), stored(layer.bias)]
    out.append(stored(head.last_layer.weight_v, True))
    if second:
        out.append(stored(head.last_layer2.weight_v, True))
    return out


def groups(*modules):
    # utils.get_params_groups: no decay for biases and vectors.
    named = [(n, p) for m in modules for n, p in m.named_parameters() if p.requires_grad]
    plain = [p for n, p in named if n.endswith(".bias") or p.ndim == 1]
    return [dict(params=[p for n, p in named if not (n.endswith(".bias") or p.ndim == 1)]), dict(params=plain, weight_decay=0.0)]


class Whole(nn.Module):
    """Names the parts as MultiCropWrapper does, which the freezing of the last layer relies on."""

    def __init__(self, backbone, head):
        super().__init__()
        self.backbone, self.head = backbone, head


def distillation(name, seed):
    torch.manual_seed(seed)
    ibot = name == "iBOT"
    make = (ibot_vit if ibot else dino_vit).VisionTransformer
    sizes = dict(patch_size=2, in_chans=2, embed_dim=8, depth=2, num_heads=2, mlp_ratio=4, qkv_bias=True,
                 norm_layer=partial(nn.LayerNorm, eps=1e-6))
    extra = dict(return_all_tokens=True) if ibot else {}
    student = make(img_size=[8], **sizes, **extra, **(dict(masked_im_modeling=True) if ibot else {}))
    randomize(student, 0.2)
    if ibot:
        nn.init.zeros_(student.masked_embed)
    teacher = make(img_size=[8], **sizes, **extra)
    teacher.load_state_dict(student.state_dict(), strict=False)
    if ibot:
        head = ibot_head.iBOTHead(8, 10, patch_out_dim=10, hidden_dim=12, bottleneck_dim=6, norm_last_layer=True, shared_head=False)
        teacher_head = ibot_head.iBOTHead(8, 10, patch_out_dim=10, hidden_dim=12, bottleneck_dim=6, shared_head=True)
    else:
        head = dino_vit.DINOHead(8, 10, hidden_dim=12, bottleneck_dim=6)
        teacher_head = dino_vit.DINOHead(8, 10, hidden_dim=12, bottleneck_dim=6)
    randomize(head, 0.4)
    teacher_head.load_state_dict(head.state_dict(), strict=not ibot)
    if ibot:
        teacher_head.last_layer.load_state_dict(head.last_layer.state_dict())
    whole, whole_teacher = Whole(student, head), Whole(teacher, teacher_head)
    optimizer = torch.optim.AdamW(groups(student, head))
    local, per_epoch, batch = 2, 2, 3
    peak = 1.0 * batch / 256
    rates = dino_utils.cosine_scheduler(peak, 1e-6, EPOCHS, per_epoch, warmup_epochs=1)
    decays = dino_utils.cosine_scheduler(0.04, 0.4, EPOCHS, per_epoch)
    momenta = dino_utils.cosine_scheduler(0.9, 1, EPOCHS, per_epoch)
    criterion = ibot_loss.iBOTLoss(10, 10, 2, local, 0.04, 0.07, 0.04, 0.07, 3, EPOCHS) if ibot \
        else dino_loss.DINOLoss(10, 2 + local, 0.04, 0.07, 3, EPOCHS)

    result = dict(learningRate=1.0, epochs=EPOCHS, start=vit_state(student), head=head_state(head, ibot), steps=[])
    for epoch in range(3):
        for step in range(per_epoch):
            i = epoch * per_epoch + step
            large = [torch.randn(batch, 2, 8, 8) for _ in range(2)]
            small = [torch.randn(batch, 2, 4, 4) for _ in range(local)]
            optimizer.param_groups[0]["lr"] = optimizer.param_groups[1]["lr"] = rates[i]
            optimizer.param_groups[0]["weight_decay"] = decays[i]
            entry = dict(epoch=epoch, view1=stored(large[0]), view2=stored(large[1]), local=[stored(x) for x in small], learningRate=rates[i])
            if ibot:
                masks = [torch.zeros(batch, 4, 4, dtype=torch.bool) for _ in range(2)]
                for mask in masks:
                    for k in range(batch):  # the third image hides nothing in one of the steps
                        count = 0 if (step == 1 and k == 2) else 3 + k
                        mask[k].view(-1)[torch.randperm(16)[:count]] = True
                entry["hidden"] = [torch.nonzero(m[k].view(-1)).view(-1).tolist() for m in masks for k in range(batch)]
                with torch.no_grad():
                    guide = teacher_head(teacher(torch.cat(large)))
                seen = head(student(torch.cat(large), mask=torch.cat(masks)))
                student.masked_im_modeling = False
                crops = head(student(torch.cat(small)))[0]
                student.masked_im_modeling = True
                loss = criterion(seen, guide, crops, masks, epoch)["loss"]
            else:
                with torch.no_grad():
                    guide = teacher_head(teacher(torch.cat(large)))
                loss = criterion(head(torch.cat([student(torch.cat(large)), student(torch.cat(small))])), guide, epoch)
            optimizer.zero_grad()
            loss.backward()
            dino_utils.clip_gradients(whole, 0.5)
            dino_utils.cancel_gradients_last_layer(epoch, whole, 1)
            optimizer.step()
            with torch.no_grad():
                m = momenta[i]
                ours = dict(whole.named_parameters())
                for key, p in whole_teacher.named_parameters():
                    p.data.mul_(m).add_((1 - m) * ours[key].detach().data)
            entry["loss"] = loss.item()
            if step == per_epoch - 1:
                entry.update(parameters=vit_state(student), head=head_state(head, ibot), teacher=vit_state(teacher),
                             teacherHead=head_state(teacher_head))
                if ibot:
                    entry["maskToken"] = stored(student.masked_embed)
            result["steps"].append(entry)
    return result


def vision_transformer(seed):
    """DINO's encoder alone, on images of its own size and on smaller ones, whose positions it interpolates."""
    torch.manual_seed(seed)
    vit = dino_vit.VisionTransformer(img_size=[8], patch_size=2, in_chans=2, embed_dim=8, depth=2, num_heads=2, mlp_ratio=4,
                                     qkv_bias=True, norm_layer=partial(nn.LayerNorm, eps=1e-6))
    randomize(vit, 0.3)
    result = dict(start=vit_state(vit), images=[])
    for size in (8, 6, 12):
        images = torch.randn(2, 2, size, size)
        tokens = vit.get_intermediate_layers(images, 1)[0]
        result["images"].append(dict(images=stored(images), tokens=stored(tokens), classes=stored(vit(images)),
                                     mean=stored(tokens[:, 1:].mean(1))))
    return result


def prototype_head(seed):
    """DINO's head alone, with and without batch normalization, and its loss gradient."""
    cases = []
    for normalized in (False, True):
        torch.manual_seed(seed)
        head = dino_vit.DINOHead(8, 10, use_bn=normalized, hidden_dim=12, bottleneck_dim=6)
        randomize(head, 0.3)
        with torch.no_grad():
            head.last_layer.weight_g.fill_(1)
        start = []
        for module in head.mlp:
            if isinstance(module, (nn.Linear, nn.BatchNorm1d)):
                start += [stored(module.weight, isinstance(module, nn.Linear)), stored(module.bias)]
        start.append(stored(head.last_layer.weight_v, True))
        rows = torch.randn(5, 8, requires_grad=True)
        output = head(rows)
        slope = torch.randn(5, 10)
        (output * slope).sum().backward()
        cases.append(dict(normalized=normalized, start=start, rows=stored(rows), output=stored(output), slope=stored(slope),
                          gradient=stored(rows.grad)))
    return cases


def masked_autoencoder(seed, normalize):
    from transformers import ViTMAEConfig, ViTMAEForPreTraining
    torch.manual_seed(seed)
    model = ViTMAEForPreTraining(ViTMAEConfig(
        hidden_size=8, num_hidden_layers=2, num_attention_heads=2, intermediate_size=32, image_size=8, patch_size=2, num_channels=2,
        decoder_num_attention_heads=2, decoder_hidden_size=8, decoder_num_hidden_layers=1, decoder_intermediate_size=32,
        layer_norm_eps=1e-6, mask_ratio=0.75, norm_pix_loss=normalize)).double()
    fixed = {n: p.detach().clone() for n, p in model.named_parameters() if not p.requires_grad}
    with torch.no_grad():
        for n, p in model.named_parameters():
            if p.requires_grad:
                p.copy_(torch.randn_like(p) * 0.2 + (1.0 if "norm" in n and n.endswith("weight") else 0.0))
    # The tables of positions are made in float32, and a model that is built instead of loaded gets zeros; both hold the
    # double precision table here.
    from transformers.models.vit_mae.modeling_vit_mae import get_2d_sincos_pos_embed
    table = lambda width: torch.from_numpy(np.asarray(get_2d_sincos_pos_embed(width, 4, add_cls_token=True), dtype=np.float64))[None]
    model.vit.embeddings.position_embeddings.data = table(8)
    model.decoder.decoder_pos_embed.data = table(8)
    for n, v in fixed.items():
        gap = float((dict(model.named_parameters())[n] - v).abs().max())
        assert not v.any() or gap < 1e-6, f"{n} differs by {gap}"

    def block(out, prefix, name, layer):
        a = layer.attention
        q, k, v = a.attention.query, a.attention.key, a.attention.value
        for ours, part in (("q", q), ("k", k), ("v", v)):
            out[f"{prefix}{name}.{ours}.weight"] = stored(part.weight, True)
            out[f"{prefix}{name}.{ours}.bias"] = stored(part.bias)
        for ours, m in (("out", a.output.dense), ("fc1", layer.intermediate.dense), ("fc2", layer.output.dense)):
            out[f"{prefix}{name}.{ours}.weight"], out[f"{prefix}{name}.{ours}.bias"] = stored(m.weight, True), stored(m.bias)
        for ours, m in (("norm1", layer.layernorm_before), ("norm2", layer.layernorm_after)):
            out[f"{prefix}{name}.{ours}.weight"], out[f"{prefix}{name}.{ours}.bias"] = stored(m.weight), stored(m.bias)

    def state():
        e, d = model.vit, model.decoder
        out = {"class": stored(e.embeddings.cls_token.reshape(1, -1)),
               "patch.weight": stored(e.embeddings.patch_embeddings.projection.weight.flatten(1), True),
               "patch.bias": stored(e.embeddings.patch_embeddings.projection.bias),
               "norm.weight": stored(e.layernorm.weight), "norm.bias": stored(e.layernorm.bias)}
        for i, layer in enumerate(e.encoder.layer):
            block(out, "", i, layer)
        dec = {"mask": stored(d.mask_token[0]), "narrow.weight": stored(d.decoder_embed.weight, True), "narrow.bias": stored(d.decoder_embed.bias),
               "norm.weight": stored(d.decoder_norm.weight), "norm.bias": stored(d.decoder_norm.bias),
               "predict.weight": stored(d.decoder_pred.weight, True), "predict.bias": stored(d.decoder_pred.bias)}
        for i, layer in enumerate(d.decoder_layers):
            block(dec, "", i, layer)
        return out, dec

    trained = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW([dict(params=[p for p in trained if p.ndim > 1]),
                                   dict(params=[p for p in trained if p.ndim <= 1], weight_decay=0.0)], betas=(0.9, 0.95), weight_decay=0.05)
    start, decoder = state()
    result = dict(learningRate=1.0, epochs=EPOCHS, normalize=normalize, start=start, decoder=decoder, steps=[])
    peak = 1.0 * 4 / 256
    for epoch in range(3):
        for step in range(STEPS):
            images, noise = torch.randn(4, 2, 8, 8), torch.rand(4, 16)
            output = model(images, noise=noise)
            optimizer.zero_grad()
            output.loss.backward()
            rate = warm_cosine(peak, epoch + step / STEPS, 1, EPOCHS)
            for group in optimizer.param_groups:
                group["lr"] = rate
            optimizer.step()
            entry = dict(epoch=epoch, view1=stored(images), hidden=[torch.nonzero(m).view(-1).tolist() for m in output.mask],
                         loss=output.loss.item(), learningRate=rate)
            if step == STEPS - 1:
                entry["parameters"], entry["decoder"] = state()
            result["steps"].append(entry)
    return result


def augmentation(seed):
    """One operation at a time. Grey values use the weights of Pillow, which the published recipes run on."""
    from torchvision.transforms.v2.functional import adjust_brightness, adjust_hue, solarize
    torch.manual_seed(seed)
    image = torch.rand(1, 3, 24, 30)
    grey = (image * torch.tensor([0.299, 0.587, 0.114]).view(1, 3, 1, 1)).sum(1, keepdim=True)
    crop = image[:, :, 3:20, 5:27]
    resized = {f"{mode}{size}": stored(F.interpolate(crop, size=(size, size), mode=mode, antialias=True, align_corners=False))
               for mode in ("bicubic", "bilinear") for size in (8, 40)}
    line = torch.arange(-1, 2, dtype=torch.float64)
    kernel = torch.exp(-line ** 2 / (2 * 1.3 ** 2))
    kernel = torch.outer(kernel, kernel) / kernel.sum() ** 2
    blurred = F.conv2d(F.pad(image, (1, 1, 1, 1), mode="replicate"), kernel.expand(3, 1, 3, 3), groups=3)
    return dict(image=stored(image), crop=[3, 5, 17, 22], resized=resized, blur=stored(blurred),
                brightness=stored(adjust_brightness(image, 1.6)), contrast=stored((image * 1.7 - 0.7 * grey.mean()).clamp(0, 1)),
                saturation=stored((image * 0.4 + 0.6 * grey).clamp(0, 1)), hue=stored(adjust_hue(image, 0.17)),
                hueBack=stored(adjust_hue(image, -0.4)), solarize=stored(solarize(image, 0.5)))


cases = {name: vector_method(name, 11 + i) for i, name in enumerate(
    ["SimCLR", "BarlowTwins", "SimSiam", "BYOL", "MoCo", "MoCoV2", "MoCoV3"])}
cases["DINO"] = distillation("DINO", 31)
cases["iBOT"] = distillation("iBOT", 32)
cases["MAE"] = masked_autoencoder(41, True)
cases["MAEPixels"] = masked_autoencoder(42, False)
cases["VisionTransformer"] = vision_transformer(43)
cases["PrototypeHead"] = prototype_head(44)
cases["Augmentation"] = augmentation(51)
with open(target, "w", encoding="utf-8", newline="\n") as handle:
    json.dump(dict(generator="tools/reference-data/self_supervised_reference.py", torch=torch.__version__, cases=cases), handle)
for name, case in cases.items():
    print(name, [round(step["loss"], 6) for step in case.get("steps", [])] if isinstance(case, dict) else len(case))
