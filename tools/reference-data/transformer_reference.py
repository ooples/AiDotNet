"""Transformer (encoder-decoder and single stream) references: torch.nn's TransformerEncoder and TransformerDecoder, float64 on CPU.

Four small random models:
  pre      pre-norm, ReLU, norms behind both stacks, no projection biases, source and target embeddings of their own
  post     post-norm, tanh GELU, epsilon 1e-6, no norms behind the stacks, query and value biases, one embedding for source,
           target and output layer (Vaswani et al. 2017, section 3.4)
  numbers  pre-norm over continuous features on both sides, squared error
  stream   an encoder alone that classifies every step, with a pair mask [batch, steps, steps]
Embeddings are scaled by sqrt(d) and get the sinusoids of section 3.5.

Weights are recorded per leaf layer in AiDotNet's parameter order (attention: Q, K, V, output, output bias, Q bias, V bias;
dense: weight, bias; norm: gamma, beta), linear weights as [in, out]. torch's key bias stays 0: it cancels in the softmax.
Each token model records the scores under padding on both sides, one SGD step (lr 0.05) of label-smoothed cross-entropy (0.1)
that ignores padding, and the greedy target. Default: verify; --write regenerates the fixture.
"""
import argparse
import json
import math
import sys

import torch
from torch import nn

FIXTURE = "tests/AiDotNet.Tests/NeuralNetworks/ReferenceData/transformer_reference.json"
LEARNING_RATE = 0.05
WIDTH, HEADS, INNER = 8, 2, 12
PAD, START, END = 0, 1, 2


def positions(steps):
    table = torch.zeros(steps, WIDTH, dtype=torch.float64)
    at = torch.arange(steps, dtype=torch.float64)[:, None]
    rate = torch.exp(torch.arange(0, WIDTH, 2, dtype=torch.float64) * -(math.log(10000.0) / WIDTH))
    table[:, 0::2] = torch.sin(at * rate)
    table[:, 1::2] = torch.cos(at * rate)
    return table


class Model(nn.Module):
    def __init__(self, source, target, pre, activation, eps, final, bias, shared, encoders=2, decoders=2, tokens=True):
        super().__init__()
        common = dict(d_model=WIDTH, nhead=HEADS, dim_feedforward=INNER, dropout=0.0, activation=activation,
                      layer_norm_eps=eps, batch_first=True, norm_first=pre)
        self.tokens, self.bias = tokens, bias
        self.source = nn.Embedding(source, WIDTH) if tokens else nn.Linear(source, WIDTH)
        self.encoder = nn.TransformerEncoder(nn.TransformerEncoderLayer(**common), encoders,
                                             nn.LayerNorm(WIDTH, eps) if final else None, enable_nested_tensor=False)
        self.target = self.decoder = None
        if decoders:
            self.target = self.source if shared else nn.Embedding(target, WIDTH) if tokens else nn.Linear(target, WIDTH)
            self.decoder = nn.TransformerDecoder(nn.TransformerDecoderLayer(**common), decoders,
                                                 nn.LayerNorm(WIDTH, eps) if final else None)
        self.head = nn.Linear(WIDTH, target)
        if shared:
            self.head = nn.Linear(WIDTH, target, bias=False)
            self.head.weight = self.source.weight

    def embed(self, layer, x):
        return layer(x) * (math.sqrt(WIDTH) if self.tokens else 1.0) + positions(x.shape[1])

    def forward(self, source, target=None, padding=None, pairs=None):
        hidden = None if padding is None else padding == 0
        if pairs is not None:
            pairs = (pairs == 0).repeat_interleave(HEADS, 0)
        memory = self.encoder(self.embed(self.source, source), mask=pairs, src_key_padding_mask=hidden)
        if self.decoder is None:
            return self.head(memory)
        future = torch.triu(torch.ones(target.shape[1], target.shape[1], dtype=torch.bool), 1)
        return self.head(self.decoder(self.embed(self.target, target), memory, tgt_mask=future, memory_key_padding_mask=hidden))


def attention(module, bias):
    q, k, v = module.in_proj_weight.chunk(3)
    parts = [q.T, k.T, v.T, module.out_proj.weight.T, module.out_proj.bias]
    if bias:
        parts += [module.in_proj_bias[:WIDTH], module.in_proj_bias[2 * WIDTH:]]
    return parts


def leaves(model):
    """The parameters of every leaf layer, in the order of the C# model's layers."""
    def dense(layer):
        return [layer.weight.T] + ([] if layer.bias is None else [layer.bias])

    def norm(layer):
        return [layer.weight, layer.bias]

    def embedding(layer):
        return [layer.weight] if model.tokens else dense(layer)

    out = {"source": embedding(model.source)}
    for i, block in enumerate(model.encoder.layers):
        out.update({f"encoder.{i}.attention": attention(block.self_attn, model.bias), f"encoder.{i}.up": dense(block.linear1),
                    f"encoder.{i}.down": dense(block.linear2), f"encoder.{i}.norm1": norm(block.norm1), f"encoder.{i}.norm2": norm(block.norm2)})
    if model.encoder.norm is not None:
        out["encoder.norm"] = norm(model.encoder.norm)
    if model.decoder is not None:
        if model.target is not model.source:
            out["target"] = embedding(model.target)
        for i, block in enumerate(model.decoder.layers):
            out.update({f"decoder.{i}.self": attention(block.self_attn, model.bias), f"decoder.{i}.cross": attention(block.multihead_attn, model.bias),
                        f"decoder.{i}.up": dense(block.linear1), f"decoder.{i}.down": dense(block.linear2),
                        f"decoder.{i}.norm1": norm(block.norm1), f"decoder.{i}.norm2": norm(block.norm2), f"decoder.{i}.norm3": norm(block.norm3)})
        if model.decoder.norm is not None:
            out["decoder.norm"] = norm(model.decoder.norm)
    if model.head.weight is not model.source.weight:
        out["head"] = dense(model.head)
    return {name: torch.cat([p.detach().reshape(-1) for p in parts]).tolist() for name, parts in out.items()}


def flat(t):
    return t.detach().reshape(-1).tolist()


def prepare(model, generator):
    with torch.no_grad():
        for name, p in model.named_parameters():
            if "norm" in name:
                p.copy_((1.0 if name.endswith("weight") else 0.0) + 0.1 * torch.randn(p.shape, generator=generator, dtype=p.dtype))
            else:
                p.copy_(0.5 * torch.randn(p.shape, generator=generator, dtype=p.dtype))
            if name.endswith("in_proj_bias"):
                if model.bias:
                    p[WIDTH:2 * WIDTH] = 0
                else:
                    p.zero_()
                    p.requires_grad_(False)


def step(model, loss):
    model.zero_grad()
    loss.backward()
    with torch.no_grad():
        for p in model.parameters():
            if p.grad is not None:
                p -= LEARNING_RATE * p.grad


def write(model, source, padding):
    """The greedy target of each source, at most 6 tokens, without the end token."""
    written = []
    for row in range(len(source)):
        ids = [START]
        while len(ids) <= 6 and (len(ids) == 1 or ids[-1] != END):
            ids.append(int(model(source[row:row + 1], torch.tensor([ids]), padding[row:row + 1])[0, -1].argmax()))
        written.append([i for i in ids[1:] if i != END])
    return written


def token_case(generator, **settings):
    model = Model(11, 11 if settings["shared"] else 9, **settings).double()
    vocabulary = model.head.weight.shape[0]
    source = torch.tensor([[3, 7, 4, 10, 2], [5, 6, 2, PAD, PAD]])
    target = torch.tensor([[4, 8, 3, 5, END], [7, 3, END, PAD, PAD]])
    padding = (source != PAD).long()
    given = torch.cat([torch.full((2, 1), START), target[:, :-1]], 1)
    # Weights whose greedy targets say something: more than one token, and a source that ends before the limit.
    while True:
        prepare(model, generator)
        written = write(model, source, padding)
        if max(len(set(w)) for w in written) > 1 and 0 < min(map(len, written)) < 6:
            break
    weights = leaves(model)
    scores = model(source, given, padding)
    loss = nn.functional.cross_entropy(scores.reshape(-1, vocabulary), target.reshape(-1), ignore_index=PAD, label_smoothing=0.1)
    step(model, loss)
    return dict(source=source.tolist(), target=target.tolist(), given=given.tolist(), weights=weights, loss=loss.item(),
                probabilities=flat(scores.softmax(-1)), greedy=written, updated=leaves(model), vocabulary=vocabulary)


def numbers_case(generator):
    model = Model(3, 2, True, "relu", 1e-5, True, False, False, encoders=1, decoders=2, tokens=False).double()
    prepare(model, generator)
    source, target = torch.randn(2, 5, 3, generator=generator, dtype=torch.float64), torch.randn(2, 4, 2, generator=generator, dtype=torch.float64)
    given = torch.cat([torch.zeros(2, 1, 2, dtype=torch.float64), target[:, :-1]], 1)
    weights = leaves(model)
    values = model(source, given)
    loss = ((values - target) ** 2).mean()
    written = torch.zeros(2, 1, 2, dtype=torch.float64)
    with torch.no_grad():
        for _ in range(6):
            written = torch.cat([written, model(source, written)[:, -1:]], 1)
    step(model, loss)
    return dict(source=flat(source), target=flat(target), weights=weights, values=flat(values), loss=loss.item(),
                written=flat(written[:, 1:]), updated=leaves(model))


def stream_case(generator):
    model = Model(11, 5, True, "relu", 1e-5, True, False, False, encoders=2, decoders=0).double()
    prepare(model, generator)
    source = torch.tensor([[3, 7, 4, 10], [5, 6, 2, 1]])
    pairs = torch.tensor([[[1, 0, 1, 0], [1, 1, 0, 0], [0, 1, 1, 1], [1, 0, 0, 1]], [[1, 1, 1, 1], [0, 1, 0, 1], [1, 0, 1, 0], [0, 0, 1, 1]]])
    padding = torch.tensor([[1, 1, 1, 1], [1, 1, 0, 0]])
    # The class of a sequence is read from its last step.
    return dict(source=source.tolist(), pairs=pairs.tolist(), padding=padding.tolist(), weights=leaves(model),
                free=flat(model(source)[:, -1].softmax(-1)), paired=flat(model(source, pairs=pairs)[:, -1].softmax(-1)),
                padded=flat(model(source, padding=padding)[:, -1].softmax(-1)))


def build():
    torch.set_num_threads(4)
    generator = torch.Generator().manual_seed(1706)
    gelu = lambda x: nn.functional.gelu(x, approximate="tanh")
    return {
        "learning_rate": LEARNING_RATE,
        "pre": token_case(generator, pre=True, activation="relu", eps=1e-5, final=True, bias=False, shared=False),
        "post": token_case(generator, pre=False, activation=gelu, eps=1e-6, final=False, bias=True, shared=True),
        "numbers": numbers_case(generator),
        "stream": stream_case(generator),
    }


def same(a, b):
    if isinstance(a, dict):
        return a.keys() == b.keys() and all(same(a[k], b[k]) for k in a)
    if isinstance(a, list):
        return len(a) == len(b) and all(same(x, y) for x, y in zip(a, b))
    return abs(a - b) <= 1e-12 * max(1.0, abs(a))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    built = json.loads(json.dumps(build()))
    if parser.parse_args().write:
        with open(FIXTURE, "w", newline="\n") as f:
            json.dump(built, f, separators=(",", ":"))
            f.write("\n")
    else:
        with open(FIXTURE) as f:
            sys.exit(0 if same(json.load(f), built) else "the fixture differs")
