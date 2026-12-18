"""PyTorch reference for NTMPaperTests.MetaTrain_MatchesPyTorchWithTheMetaModelAsController (issue #3000, item 6).

One NTM meta-training step (Graves et al. 2014; Santoro et al. 2016) whose controller is the meta-model (a linear
embedding phi(x) = W x + b) followed by the two-layer ReLU MLP core over [phi(x_t), y_{t-1}, r_{t-1}]. Heads use
content addressing, interpolation, a circular shift over -1..1 and sharpening (eq. 5-9); each step reads before it
writes (erase then add, eq. 3-4). The loss is the cross-entropy of the query scores W_o [h, r] + b_o, and the step is
plain SGD on the meta-model and controller together. The guard floors are the ones the C# memory applies.
"""
import math

import torch

torch.set_default_dtype(torch.float64)

N, M, R, C, H = 4, 3, 1, 2, 5  # memory slots, slot width, read heads, classes, controller hidden size
LR = 0.1

Xs = torch.tensor([[0.5, -1.0], [1.0, 0.5], [-0.5, 0.25]]); ys = [0, 1, 0]
Xq = torch.tensor([[0.75, -0.5], [0.9, 0.4]]); yq = [0, 1]

meta0 = torch.tensor([0.3, -0.2, 0.1, 0.4, 0.05, -0.1])  # W (2 x 2, row e holds embedding e's weights), then b

IN = 2 + C + R * M  # features, presented label, read vector
BLOCK = 3 + 2 * 1 + 1  # beta, g, gamma and three shift logits per head
shapes = [
    (H, IN), (H,), (H, H), (H,),            # MLP layers
    (R * M, H), (R * M,),                   # read keys
    (M, H), (M,),                           # write key
    (M, H), (M,),                           # erase
    (M, H), (M,),                           # add
    (C, H + R * M), (C,),                   # output
    ((R + 1) * BLOCK, H), ((R + 1) * BLOCK,),  # addressing
]
count = sum(math.prod(s) for s in shapes)
ctrl0 = torch.tensor([0.4 * math.sin(0.37 * i + 0.2) for i in range(count)])


def unpack(vec):
    out, off = [], 0
    for s in shapes:
        n = math.prod(s)
        out.append(vec[off:off + n].reshape(s))
        off += n
    return out


def row_norms(rows):
    scale = torch.clamp_min(rows.abs().amax(dim=1, keepdim=True), 1e-12)
    scaled = rows * (1.0 / scale)
    ss = (scaled * scaled).sum(dim=1)
    return scale.reshape(-1) * torch.sqrt(torch.clamp_min(ss, 1e-24))


def unit_rows(rows):
    norms = torch.clamp_min(row_norms(rows), 1e-4)
    return rows * (1.0 / norms).reshape(-1, 1)


def address(memory, key, beta, g, shift, gamma, prev):
    sim = unit_rows(memory) @ unit_rows(key.reshape(1, M)).reshape(M, 1)
    content = torch.softmax(sim.reshape(N) * beta, dim=-1)
    gated = content * g + prev * (1 - g)
    shifted = sum(shift[k] * torch.roll(gated, k - 1, 0) for k in range(3))
    peak = torch.clamp_min(shifted.max(), 1e-16)
    powered = torch.exp(torch.log(torch.clamp_min(shifted / peak, 1e-16)) * gamma)
    return powered / powered.sum()


def head(proj, h_index):
    o = h_index * BLOCK
    beta = torch.nn.functional.softplus(proj[o])
    g = torch.sigmoid(proj[o + 1])
    gamma = 1 + torch.nn.functional.softplus(proj[o + 2])
    shift = torch.softmax(proj[o + 3:o + 6], dim=-1)
    return beta, g, shift, gamma


def episode(meta, ctrl):
    W = meta[:4].reshape(2, 2); b = meta[4:]
    phi = torch.cat([Xs, Xq]) @ W.T + b
    W1, b1, W2, b2, Wrk, brk, Wwk, bwk, We, be, Wa, ba, Wo, bo, Wad, bad = unpack(ctrl)
    memory = torch.zeros(N, M)
    read = torch.zeros(M)
    prev_r = torch.zeros(N); prev_r[0] = 1.0
    prev_w = torch.zeros(N); prev_w[0] = 1.0
    pending = torch.zeros(C)
    labels = [torch.nn.functional.one_hot(torch.tensor(y), C).double() for y in ys]
    scores = []
    for t in range(phi.shape[0]):
        u = torch.cat([phi[t], pending, read])
        pending = labels[t] if t < len(ys) else torch.zeros(C)
        h = torch.relu(W2 @ torch.relu(W1 @ u + b1) + b2)
        proj = Wad @ h + bad
        rkey = Wrk @ h + brk
        wkey = Wwk @ h + bwk
        erase = torch.sigmoid(We @ h + be)
        add = torch.tanh(Wa @ h + ba)
        beta, g, shift, gamma = head(proj, 0)
        wr = address(memory, rkey, beta, g, shift, gamma, prev_r)
        prev_r = wr
        read = wr @ memory
        beta, g, shift, gamma = head(proj, R)
        ww = address(memory, wkey, beta, g, shift, gamma, prev_w)
        prev_w = ww
        memory = memory * (1 - torch.outer(ww, erase)) + torch.outer(ww, add)
        out = Wo @ torch.cat([h, read]) + bo
        if t >= len(ys):
            scores.append(out)
    logits = torch.stack(scores)
    return torch.nn.functional.cross_entropy(logits, torch.tensor(yq))


meta = meta0.clone().requires_grad_(True)
ctrl = ctrl0.clone().requires_grad_(True)
loss = episode(meta, ctrl)
gm, gc = torch.autograd.grad(loss, [meta, ctrl])
print("controller parameters:", count)
print("loss", repr(loss.item()))
print("meta", [repr(v) for v in (meta0 - LR * gm).tolist()])
indices = [0, 17, 39, 44, 66, 71, 84, 101, 124, 140, 160, 175, 195, 218, 231]
print("indices", indices)
print("controller", [repr((ctrl0 - LR * gc)[i].item()) for i in indices])
