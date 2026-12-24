"""MaskGCT duration-stage pilot. No semantic model, acoustic model or waveform."""
import math

import torch
from torch import nn
from torch.nn import functional as F

from pilot_weights import values


class _Block(nn.Module):
    def __init__(self, width, heads):
        super().__init__()
        self.heads = heads
        self.input_layernorm = nn.ModuleDict({"to_weight": nn.Linear(width, width)})
        self.post_attention_layernorm = nn.ModuleDict({"to_weight": nn.Linear(width, width)})
        self.self_attn = nn.ModuleDict({f"{k}_proj": nn.Linear(width, width, bias=False) for k in "qkvo"})
        self.mlp = nn.ModuleDict({
            "gate_proj": nn.Linear(width, 4 * width, bias=False),
            "up_proj": nn.Linear(width, 4 * width, bias=False),
            "down_proj": nn.Linear(4 * width, width, bias=False),
        })

    @staticmethod
    def _norm(x, step, scale):
        return F.rms_norm(x, (x.size(-1),), eps=1e-6) * scale["to_weight"](step)

    def forward(self, x, step, cos, sin):
        rows = self._norm(x, step, self.input_layernorm)

        def split(key):
            return self.self_attn[key](rows).view(len(rows), self.heads, -1).transpose(0, 1)

        def rotate(v):
            left, right = v.chunk(2, dim=-1)
            return v * cos + torch.cat((-right, left), dim=-1) * sin

        q, k, v = rotate(split("q_proj")), rotate(split("k_proj")), split("v_proj")
        scores = q @ k.transpose(-1, -2) * (1.0 / math.sqrt(q.size(-1)))
        context = F.softmax(scores, dim=-1) @ v
        x = x + self.self_attn["o_proj"](context.transpose(0, 1).reshape_as(x))
        post = self._norm(x, step, self.post_attention_layernorm)
        return x + self.mlp["down_proj"](F.silu(self.mlp["gate_proj"](post)) * self.mlp["up_proj"](post))


class _Backbone(nn.Module):
    def __init__(self, width, layers, heads):
        super().__init__()
        self.width, self.head_dim = width, width // heads
        self.layers = nn.ModuleList(_Block(width, heads) for _ in range(layers))
        self.norm = nn.ModuleDict({"to_weight": nn.Linear(width, width)})
        self.diff_step_mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.SiLU(), nn.Linear(4 * width, width))
        self.cond_mlp = nn.Sequential(nn.Linear(width, 4 * width), nn.SiLU(), nn.Linear(4 * width, width))

    def forward(self, x, t, condition):
        x = x + self.cond_mlp(condition)
        half = self.width // 2
        angle = t * torch.exp(torch.arange(half, device=x.device, dtype=torch.float64)
                              * (-math.log(10000) / (half - 1)))
        step = self.diff_step_mlp(torch.cat((angle.sin(), angle.cos())).reshape(1, -1).to(x.dtype))
        positions = torch.arange(len(x), device=x.device, dtype=torch.float64)
        power = torch.arange(0, self.head_dim, 2, device=x.device, dtype=torch.float64) / self.head_dim
        rotary = (positions[:, None] / (10000.0 ** power)).repeat(1, 2)
        cos, sin = rotary.cos().to(x.dtype), rotary.sin().to(x.dtype)
        for layer in self.layers:
            x = layer(x, step, cos, sin)
        return _Block._norm(x, step, self.norm)


class MaskGctBench(nn.Module):
    gradient_clip_norm = None
    phones, prompt, vocab = 64, 16, 1024

    def __init__(self, seed: int):
        super().__init__()
        self.seed, self.batch = seed, 0
        width, layers, heads = 768, 12, 12
        self.phone = nn.Embedding(self.vocab, width)
        self.input, self.output = nn.Linear(1, width), nn.Linear(width, 1)
        self.backbone = _Backbone(width, layers, heads)
        self.optimizer = None
        with torch.no_grad():
            for name, parameter in self.named_parameters():
                if name.endswith(".bias"):
                    parameter.zero_()
                else:
                    parameter.copy_(values(seed, name, parameter.shape))
            self.phone.weight[-1].zero_()

    def make_batch(self, batch_size: int, device):
        if batch_size != 1:
            raise ValueError("The duration predictor accepts one sequence.")
        raw = values(self.seed, f"duration/{self.batch}", (self.phones, 4), 1.0)
        self.batch += 1
        ids = raw[:, 0].abs() % (self.vocab - 1)
        durations = 1 + raw[:, 1].abs() % 15
        known = durations.clone()
        known[self.prompt:] = 0
        u, v = ((raw[:, 2:].double() + 32768.5) / 65536).unbind(-1)
        noise = ((-2 * u.log()).sqrt() * (2 * math.pi * v).cos()).float()
        x = torch.stack((ids, known, noise), dim=-1).unsqueeze(0)
        return x.to(device), durations.unsqueeze(0).to(device)

    def _velocity(self, ids, state, t):
        x = self.input(state.float().unsqueeze(-1))
        return self.output(self.backbone(x, t, self.phone(ids.long()))).squeeze(-1)

    def forward(self, x):
        # Four midpoint steps. MaskGctDurationPredictor keeps the integrator in double.
        ids, known, noise = x[0].unbind(-1)
        prompt = known[:self.prompt].double().log1p()
        current = noise[self.prompt:].double()

        def velocity(at, t):
            return self._velocity(ids, torch.cat((prompt, at)), t)[self.prompt:].double()

        for s in range(4):
            t = s * 0.25
            mid = current + 0.125 * velocity(current, t)
            current = current + 0.25 * velocity(mid, t + 0.125)
        return (current.exp() - 1).clamp_min(0)

    def training_loss(self, x, y):
        ids, _, noise = x[0].unbind(-1)
        x1 = y[0].double().log1p()
        xt = torch.cat((x1[:self.prompt], (x1[self.prompt:] + noise[self.prompt:]) * 0.5))
        predicted = self._velocity(ids, xt, 0.5)[self.prompt:]
        return F.mse_loss(predicted, (x1 - noise)[self.prompt:].float())

    def train_step(self, x, y):
        if self.optimizer is None:
            self.optimizer = torch.optim.AdamW(self.parameters(), lr=1e-4, betas=(0.9, 0.999), eps=1e-8,
                                               weight_decay=0.01)
        self.optimizer.zero_grad(set_to_none=True)
        loss = self.training_loss(x, y)
        loss.backward()
        self.optimizer.step()
        return loss.detach()
