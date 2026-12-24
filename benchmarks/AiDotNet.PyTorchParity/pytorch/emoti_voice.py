"""EmotiVoice SimBERT style stage only. Inputs are token IDs and class labels."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from pilot_weights import values


class _Embeddings(nn.Module):
    def __init__(self, vocab, width):
        super().__init__()
        self.word_embeddings = nn.Embedding(vocab, width)
        self.position_embeddings = nn.Embedding(512, width)
        self.token_type_embeddings = nn.Embedding(2, width)
        self.LayerNorm = nn.LayerNorm(width, eps=1e-12)

    def forward(self, ids):
        position = torch.arange(ids.shape[1], device=ids.device)
        x = self.word_embeddings(ids) + self.token_type_embeddings(torch.zeros_like(ids))
        return self.LayerNorm(x + self.position_embeddings(position))


class _BertLayer(nn.Module):
    def __init__(self, width, heads, intermediate):
        super().__init__()
        self.heads = heads
        projections = nn.ModuleDict({k: nn.Linear(width, width) for k in ("query", "key", "value")})
        self.attention = nn.ModuleDict({
            "self": projections,
            "output": nn.ModuleDict({"dense": nn.Linear(width, width), "LayerNorm": nn.LayerNorm(width, eps=1e-12)}),
        })
        self.intermediate = nn.ModuleDict({"dense": nn.Linear(width, intermediate)})
        self.output = nn.ModuleDict({"dense": nn.Linear(intermediate, width), "LayerNorm": nn.LayerNorm(width, eps=1e-12)})

    def forward(self, x):
        def split(name):
            return self.attention["self"][name](x).view(*x.shape[:2], self.heads, -1).transpose(1, 2)

        q, k, v = split("query"), split("key"), split("value")
        scores = q @ k.transpose(-1, -2) * (1.0 / math.sqrt(q.size(-1)))
        context = (F.softmax(scores, dim=-1) @ v).transpose(1, 2).reshape_as(x)
        out = self.attention["output"]
        x = out["LayerNorm"](out["dense"](context) + x)
        hidden = F.gelu(self.intermediate["dense"](x), approximate="none")
        return self.output["LayerNorm"](self.output["dense"](hidden) + x)


class EmotiVoiceBench(nn.Module):
    gradient_clip_norm = None
    tokens, vocab, classes = 64, 13685, (3, 3, 3, 7)

    def __init__(self, seed: int):
        super().__init__()
        self.seed, self.batch = seed, 0
        width, layers, heads, intermediate = 768, 12, 12, 3072
        self.embeddings = _Embeddings(self.vocab, width)
        self.encoder = nn.ModuleDict({"layer": nn.ModuleList(_BertLayer(width, heads, intermediate) for _ in range(layers))})
        self.pooler = nn.Linear(width, width)
        self.heads = nn.ModuleList(nn.Linear(width, n) for n in self.classes)
        self.optimizer = None
        # Deterministic replay: no encoder dropout, one shared fixed inverted mask at the classifier input.
        mask = values(seed, "pooled-mask", (1, width), 1.0 / 65536)
        self.register_buffer("classifier_mask", torch.where(mask < -0.4, 0.0, 1 / 0.9))
        with torch.no_grad():
            for name, parameter in self.named_parameters():
                if name.endswith(".bias"):
                    parameter.zero_()
                elif name.endswith("LayerNorm.weight"):
                    parameter.fill_(1.0)
                else:
                    parameter.copy_(values(seed, name, parameter.shape))

    def make_batch(self, batch_size: int, device):
        if batch_size != 1:
            raise ValueError("StyleEmbedding accepts one sequence.")
        raw = values(self.seed, f"style/{self.batch}", (self.tokens + 4,), 1.0)
        self.batch += 1
        ids = 103 + raw[:self.tokens].abs() % (self.vocab - 103)
        ids[0], ids[-1] = 101, 102
        labels = raw[self.tokens:].abs() % torch.tensor(self.classes)
        return ids.unsqueeze(0).to(device), labels.unsqueeze(0).to(device)

    def forward(self, x):
        states = self.embeddings(x.long())
        for layer in self.encoder["layer"]:
            states = layer(states)
        return torch.tanh(self.pooler(states[:, 0]))

    def training_loss(self, x, y):
        pooled = self(x) * self.classifier_mask
        labels = y.long()
        p, s, e, m = [F.cross_entropy(head(pooled), labels[:, i]) for i, head in enumerate(self.heads)]
        return (p + s) + (e + m)

    def train_step(self, x, y):
        if self.optimizer is None:
            self.optimizer = torch.optim.Adam(self.parameters(), lr=1.25e-5, betas=(0.5, 0.9), eps=1e-8)
        self.optimizer.zero_grad(set_to_none=True)
        loss = self.training_loss(x, y)
        loss.backward()
        self.optimizer.step()
        return loss.detach()
