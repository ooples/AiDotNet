"""PyTorch twins of the rows in PilotRows.cs. benchmark.py's make_model builds them."""

import math

import torch
import torch.nn.functional as F
from torch import nn

from medical_sam2_twin import MedicalSam2


class DeepCoral(nn.Module):
    """The "deep-coral" row: Sun and Saenko (2016) at the size of the layer the paper adapts, 4096 features, 4096 hidden ReLU
    units and Office-31's 31 classes, with AiDotNet's default settings (DeepCoralClassifierOptions).

    AiDotNet's classifier has no single-step call: Train starts from new weights and runs the whole fit. So one training
    step of this row is one fit of 2,000 updates, and the batch is the number of source rows per update. The first loss is
    the objective one update after the start, the last loss the objective after the last fit, both without dropout.
    Inference is the class probabilities of a batch.

    The data stays on the device and the update is compiled as a whole, with PyTorch's fused SGD on CUDA."""

    LEARNING_RATE, MOMENTUM, WEIGHT_DECAY = 1e-3, 0.9, 5e-4
    OUTPUT_RATE, BIAS_RATE = 10.0, 2.0
    DECAY, DECAY_EVERY = 0.1, 500
    DROPOUT, DEVIATION, ALIGNMENT = 0.5, 0.005, 1.0
    UPDATES = 2000
    SOURCE_BATCHES, TARGET_ROWS = 22, 795  # Office-31: 2,817 Amazon images in whole batches of 128, and 795 of Webcam

    def __init__(self, features: int = 4096, hidden: int = 4096, classes: int = 31) -> None:
        super().__init__()
        self.hidden, self.output = nn.Linear(features, hidden), nn.Linear(hidden, classes)
        self._objective, self._cuda_graphs = self.objective, False
        self._starting_loss: torch.Tensor | None = None
        self.start()

    @torch.no_grad()
    def start(self) -> None:
        for layer in (self.hidden, self.output):
            layer.weight.normal_(0.0, self.DEVIATION)
            layer.bias.zero_()

    def logits(self, x: torch.Tensor) -> torch.Tensor:
        return self.output(self.drop(F.relu(self.hidden(x))))

    def drop(self, hidden: torch.Tensor) -> torch.Tensor:
        return F.dropout(hidden, self.DROPOUT, self.training)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.softmax(self.output(F.relu(self.hidden(x))), 1)

    @staticmethod
    def covariance(activations: torch.Tensor) -> torch.Tensor:
        centered = activations - activations.mean(0, keepdim=True)
        return centered.T @ centered / (activations.shape[0] - 1)

    def objective(self, source: torch.Tensor, labels: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        logits = self.logits(source)
        difference = self.covariance(logits) - self.covariance(self.logits(target))
        return F.cross_entropy(logits, labels) + self.ALIGNMENT * difference.square().sum() / (4 * logits.shape[1] ** 2)

    def compile_parts(self, **compile_options: object) -> None:
        self._objective = torch.compile(self.objective, **compile_options)
        self._cuda_graphs = compile_options["mode"] == "reduce-overhead" and self.hidden.weight.is_cuda

    def make_optimizer(self) -> torch.optim.Optimizer:
        """SGD with a rate per tensor; biases have no weight decay."""
        rates = [(self.hidden.weight, 1.0), (self.hidden.bias, self.BIAS_RATE), (self.output.weight, self.OUTPUT_RATE),
                 (self.output.bias, self.OUTPUT_RATE * self.BIAS_RATE)]
        return torch.optim.SGD([{"params": [p], "lr": self.LEARNING_RATE * scale, "weight_decay": self.WEIGHT_DECAY if p.dim() == 2 else 0.0}
                                for p, scale in rates], lr=self.LEARNING_RATE, momentum=self.MOMENTUM, fused=self.hidden.weight.is_cuda)

    def update(self, optimizer: torch.optim.Optimizer, step: int, source: torch.Tensor, labels: torch.Tensor, target: torch.Tensor) -> None:
        if step and step % self.DECAY_EVERY == 0:
            for group in optimizer.param_groups:
                group["lr"] *= self.DECAY
                # AiDotNet's (and Caffe's) velocity contains the rate it was gathered at; PyTorch applies the new rate to it.
                for parameter in group["params"]:
                    optimizer.state[parameter]["momentum_buffer"].div_(self.DECAY)
        if self._cuda_graphs:
            torch.compiler.cudagraph_mark_step_begin()
        optimizer.zero_grad(set_to_none=True)
        self._objective(source, labels, target).backward()
        optimizer.step()

    def fit(self, data: tuple[torch.Tensor, torch.Tensor, torch.Tensor], batch: int, updates: int) -> None:
        source, labels, target = data
        self.start()
        self.train()
        optimizer = self.make_optimizer()
        wanted, step = torch.randperm(target.shape[0], device=target.device), 0
        while step < updates:
            for rows in torch.randperm(source.shape[0], device=source.device).split(batch):
                if step == updates:
                    break
                while wanted.shape[0] < rows.shape[0]:
                    wanted = torch.cat([wanted, torch.randperm(target.shape[0], device=target.device)])
                self.update(optimizer, step, source[rows], labels[rows], target[wanted[:rows.shape[0]]])
                wanted, step = wanted[rows.shape[0]:], step + 1

    @torch.no_grad()
    def loss_of(self, data: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
        self.eval()
        try:
            return self.objective(*data)
        finally:
            self.train()

    def train_step(self, x: torch.Tensor, data: tuple[torch.Tensor, torch.Tensor, torch.Tensor]) -> torch.Tensor:
        if self._starting_loss is None:  # once, in the first epoch, which is not measured
            self.fit(data, x.shape[0], 1)
            self._starting_loss = self.loss_of(data)
        self.fit(data, x.shape[0], self.UPDATES)
        self._last = data
        return self._starting_loss

    def final_loss(self) -> torch.Tensor:
        """The last fit's objective. benchmark_training asks for it after the timed epochs."""
        return self.loss_of(self._last)

    def make_batch(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, torch.Tensor]]:
        """The rows inference classifies, and the data of a fit. Features are ReLU outputs around a center per class; the
        target domain has the same classes, shifted and noisier."""
        classes, features = self.output.out_features, self.hidden.in_features
        centers = torch.randn(classes, features)

        def domain(rows: int, shift: float, noise: float) -> tuple[torch.Tensor, torch.Tensor]:
            labels = torch.arange(rows) % classes
            return F.relu(centers[labels] + shift + noise * torch.randn(rows, features)).to(device), labels.to(device)

        source, labels = domain(self.SOURCE_BATCHES * batch_size, 0.0, 1.0)
        target, _ = domain(self.TARGET_ROWS, 0.3, 1.2)
        return source[:batch_size], (source, labels, target)


FRAMES, PHONES = 500, 120  # ten seconds of speech at 50 frames per second, and its phones
IGNORED = -100
REPERTOIRE = 32


def speech_codes(shape: tuple[int, ...], codes: int, level: int = 0) -> torch.Tensor:
    """Codes from a repertoire of 32 per level. Uniformly random codes have nothing to learn: Pheme's own training code and
    these twins then stay at the loss of a guess, so a falling loss could not show that the measured step trains."""
    return (torch.randint(0, REPERTOIRE, shape) * 31 + level) % codes


class PhemeText(nn.Module):
    """The "pheme-t2s" row: Pheme's text-to-semantic T5 (transformers, the paper's small size: width 512, 6 + 6 layers) on one
    ten-second utterance. The optimizer is the paper's, without its 10,000 warm-up updates: with them the few updates
    measured here would hardly move the weights. Inference is the same objective in evaluation mode."""

    optimizer_settings = {"lr": 5e-4, "betas": (0.9, 0.98), "weight_decay": 0.0}
    SYMBOLS, CODES = 5 + 90, 1024
    PAD, BEGIN, END, SPEAKER = 0, 1, 2, 3

    def __init__(self, vocabulary: int = SYMBOLS + CODES, width: int = 512, feed_forward: int = 2048, head: int = 64, heads: int = 8,
                 layers: int = 6, dropout: float = 0.1) -> None:
        super().__init__()
        from transformers import T5Config, T5ForConditionalGeneration

        self.model = T5ForConditionalGeneration(T5Config(
            vocab_size=vocabulary, d_model=width, d_ff=feed_forward, d_kv=head, num_heads=heads, num_layers=layers,
            num_decoder_layers=layers, dropout_rate=dropout, decoder_start_token_id=self.PAD, pad_token_id=self.PAD,
            eos_token_id=self.END, use_cache=False))

    def training_loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids=x, labels=y).loss

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.training_loss(*x.split([PHONES + 3, FRAMES + 3], 1))

    def make_batch(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        def framed(ids: torch.Tensor) -> torch.Tensor:
            ids[:, 0], ids[:, 1], ids[:, -1] = self.BEGIN, self.SPEAKER, self.END
            return ids.to(device)

        return (framed(torch.randint(5, self.SYMBOLS, (batch_size, PHONES + 3))),
                framed(self.SYMBOLS + speech_codes((batch_size, FRAMES + 3), self.CODES)))

    def inference_input(self, batch: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        return torch.cat(batch, 1)


class ChannelNorm(nn.Module):
    def __init__(self, channels: int) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.ones(1, channels, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        centered = x - x.mean(1, keepdim=True)
        return centered * centered.square().mean(1, keepdim=True).clamp(min=1e-6).rsqrt() * self.gamma


def rotate(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    first, second = x.chunk(2, -1)
    return x * cos + torch.cat([-second, first], -1) * sin


def rotary_angles(length: int, dim: int, like: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    frequencies = 10000.0 ** (-torch.arange(0, dim, 2, device=like.device, dtype=like.dtype) / dim)
    angles = torch.outer(torch.arange(length, device=like.device, dtype=like.dtype), frequencies).repeat(1, 2)
    return angles.cos(), angles.sin()


class ConformerBlock(nn.Module):
    def __init__(self, width: int, heads: int, head: int, kernel: int, dropout: float) -> None:
        super().__init__()
        inner, wide = heads * head, 2 * width
        self.heads, self.dropout, self.padding = heads, dropout, (kernel // 2, kernel // 2 - (kernel + 1) % 2)

        def feed_forward() -> nn.Sequential:
            return nn.Sequential(nn.LayerNorm(width), nn.Linear(width, 4 * width), nn.SiLU(), nn.Dropout(dropout),
                                 nn.Linear(4 * width, width), nn.Dropout(dropout))

        self.first, self.second = feed_forward(), feed_forward()
        self.attention_norm, self.convolution_norm, self.last_norm = nn.LayerNorm(width), nn.LayerNorm(width), nn.LayerNorm(width)
        self.query, self.key_value = nn.Linear(width, inner, bias=False), nn.Linear(width, 2 * inner, bias=False)
        self.out = nn.Linear(inner, width)
        self.widen, self.narrow = nn.Conv1d(width, 2 * wide, 1), nn.Conv1d(wide, width, 1)
        self.depthwise, self.channel_norm = nn.Conv1d(wide, wide, kernel, groups=wide), ChannelNorm(wide)

    def attend(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        batch, time, _ = x.shape
        q, k, v = (t.view(batch, time, self.heads, -1).transpose(1, 2) for t in (self.query(x), *self.key_value(x).chunk(2, -1)))
        mixed = F.scaled_dot_product_attention(rotate(q, cos, sin), rotate(k, cos, sin), v, dropout_p=self.dropout if self.training else 0.0)
        return self.out(mixed.transpose(1, 2).reshape(batch, time, -1))

    def convolve(self, x: torch.Tensor) -> torch.Tensor:
        h = F.glu(self.widen(self.convolution_norm(x).transpose(1, 2)), 1)
        h = self.channel_norm(F.silu(self.depthwise(F.pad(h, self.padding))))
        return F.dropout(self.narrow(h).transpose(1, 2), self.dropout, self.training)

    def forward(self, x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        x = x + 0.5 * self.first(x)
        x = x + self.attend(self.attention_norm(x), cos, sin)
        x = x + self.convolve(x)
        return self.last_norm(x + 0.5 * self.second(x))


class PhemeAcoustic(nn.Module):
    """The "pheme-s2a" row: Pheme's semantic-to-acoustic SoundStorm conformer (width 1024, 3 layers, 7 levels) on one
    ten-second utterance: one level's masked codes from the semantic codes, the coarser levels and the speaker. The optimizer
    is the paper's without its warm-up, and nothing is clipped, as in the release. Inference is the same objective in
    evaluation mode.

    This side gets the speaker's embedding ready made. AiDotNet computes it from the recording with its frozen speaker
    encoder in every step, so its times include that extra work."""

    optimizer_settings = {"lr": 5e-4, "betas": (0.9, 0.98), "weight_decay": 0.01}
    max_gradient_norm = None
    SPEAKER_WIDTH, RECORDING = 512, 160_000

    def __init__(self, width: int = 1024, layers: int = 3, heads: int = 8, head: int = 64, kernel: int = 5, codes: int = 1024,
                 levels: int = 7, dropout: float = 0.1, speaker_dropout: float = 0.05) -> None:
        super().__init__()
        self.codes, self.head, self.speaker_dropout = codes, head, speaker_dropout
        self.embedding = nn.ModuleList(nn.Embedding(codes + 3, width, padding_idx=codes) for _ in range(levels))
        self.semantic = nn.Embedding(codes + 3, width, padding_idx=codes)
        self.speaker = nn.Linear(self.SPEAKER_WIDTH, width)
        self.blocks = nn.ModuleList(ConformerBlock(width, heads, head, kernel, dropout) for _ in range(layers))
        self.heads = nn.ModuleList(nn.Linear(width, codes + 3) for _ in range(levels))
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Conv1d, nn.Embedding)):
                nn.init.normal_(module.weight, 0.0, 0.02)
                if getattr(module, "bias", None) is not None:
                    nn.init.zeros_(module.bias)
        with torch.no_grad():
            for table in (*self.embedding, self.semantic):
                table.weight[codes].zero_()

    def loss(self, acoustic: torch.Tensor, semantic: torch.Tensor, speaker: torch.Tensor, level: int, masked: torch.Tensor) -> torch.Tensor:
        """acoustic [B, levels, T], semantic [B, T], masked [B, T]: the positions of LEVEL to predict."""
        x = self.semantic(semantic) + self.speaker(F.dropout(speaker, self.speaker_dropout)).unsqueeze(1)
        for index in range(level):
            x = x + self.embedding[index](acoustic[:, index])
        x = x + self.embedding[level](acoustic[:, level].masked_fill(masked, self.codes))
        cos, sin = rotary_angles(x.shape[1], self.head, x)
        for block in self.blocks:
            x = block(x, cos, sin)
        wanted = acoustic[:, level].masked_fill(~masked | (acoustic[:, level] == self.codes), IGNORED)
        return F.cross_entropy(self.heads[level](x).flatten(0, 1), wanted.flatten(), ignore_index=IGNORED)

    def training_loss(self, x: torch.Tensor, y: tuple[torch.Tensor, torch.Tensor, int]) -> torch.Tensor:
        semantic, speaker, level = y
        time = semantic.shape[1]
        position = torch.arange(time, device=x.device)
        start = torch.randint(1, time - 1, (1,), device=x.device)
        ratio = torch.cos(torch.rand(1, device=x.device) * torch.pi / 2)
        masked = (position >= start) & (torch.rand(time, device=x.device) < ratio)
        chosen = start + (torch.rand(1, device=x.device) * (time - start)).long()
        masked = masked | (~masked.any() & (position == chosen))
        return self.loss(x, semantic, speaker, level, masked.expand(x.shape[0], -1))

    def forward(self, batch: tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, int]]) -> torch.Tensor:
        return self.training_loss(*batch)

    def make_batch(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, tuple[torch.Tensor, torch.Tensor, int]]:
        """The level belongs to the batch, so that the first epoch meets, and compiles, every level the later ones use."""
        levels = len(self.embedding)
        codes = torch.stack([speech_codes((batch_size, FRAMES + 1), self.codes, level) for level in range(levels + 1)], 1)
        codes[:, :, 0] = self.codes + 1
        speaker = F.normalize(torch.randn(batch_size, self.SPEAKER_WIDTH), dim=1)
        return codes[:, 1:].to(device), (codes[:, 0].to(device), speaker.to(device), int(torch.randint(0, levels, (1,))))

    def inference_input(self, batch):
        return batch


class VevoStyle(nn.Module):
    """The "vevo-ar" row: Vevo-TTS's autoregressive transformer (a Llama of width 1920 and 12 layers, transformers with its
    scaled_dot_product_attention) on one ten-second utterance: phones, then the content-style tokens it predicts. AdamW as
    the release trains it, without the 32,000 warm-up updates. Inference is the same objective in evaluation mode.

    Both sides start from the utterance's tokens: AiDotNet computes a recording's tokens once and keeps them."""

    optimizer_settings = {"lr": 2e-4, "betas": (0.9, 0.999), "weight_decay": 0.01}

    def __init__(self, phones: int = 1024, codes: int = 8192, width: int = 1920, feed_forward: int = 7680, layers: int = 12,
                 heads: int = 16) -> None:
        super().__init__()
        from transformers import LlamaConfig, LlamaForCausalLM

        self.phones, self.codes = phones, codes
        self.model = LlamaForCausalLM(LlamaConfig(
            vocab_size=phones + codes + 20, hidden_size=width, intermediate_size=feed_forward, num_hidden_layers=layers,
            num_attention_heads=heads, num_key_value_heads=heads, rms_norm_eps=1e-6, rope_theta=10000.0,
            pad_token_id=phones + codes, use_cache=False))

    def training_loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        return self.model(input_ids=x, labels=y).loss

    def forward(self, batch: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        return self.training_loss(*batch)

    def join(self, phones: torch.Tensor, codes: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        pad = self.phones + self.codes

        def token(offset: int) -> torch.Tensor:
            return phones.new_full((phones.shape[0], 1), pad + offset)

        prefix = torch.cat([token(1), phones + self.codes, token(2)], 1)
        output = torch.cat([token(3), codes, token(4)], 1)
        return torch.cat([prefix, output], 1), torch.cat([torch.full_like(prefix, IGNORED), output], 1)

    def make_batch(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        x, y = self.join(torch.randint(0, self.phones, (batch_size, PHONES)), speech_codes((batch_size, FRAMES - 1), self.codes))
        return x.to(device), y.to(device)

    def inference_input(self, batch):
        return batch


class AdaptiveNorm(nn.Module):
    def __init__(self, width: int) -> None:
        super().__init__()
        self.to_weight = nn.Linear(width, width)

    def forward(self, x: torch.Tensor, step: torch.Tensor) -> torch.Tensor:
        return x * torch.rsqrt(x.square().mean(-1, keepdim=True) + 1e-6) * self.to_weight(step).unsqueeze(1)


class FlowLayer(nn.Module):
    def __init__(self, width: int, heads: int) -> None:
        super().__init__()
        self.heads = heads
        self.self_attn = nn.ModuleDict({name: nn.Linear(width, width, bias=False) for name in ("q_proj", "k_proj", "v_proj", "o_proj")})
        self.mlp = nn.ModuleDict({"gate_proj": nn.Linear(width, 4 * width, bias=False), "up_proj": nn.Linear(width, 4 * width, bias=False),
                                  "down_proj": nn.Linear(4 * width, width, bias=False)})
        self.input_layernorm, self.post_attention_layernorm = AdaptiveNorm(width), AdaptiveNorm(width)

    def forward(self, x: torch.Tensor, step: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
        batch, time, width = x.shape
        h = self.input_layernorm(x, step)
        q, k, v = (self.self_attn[name](h).view(batch, time, self.heads, -1).transpose(1, 2) for name in ("q_proj", "k_proj", "v_proj"))
        mixed = F.scaled_dot_product_attention(rotate(q, cos, sin), rotate(k, cos, sin), v)
        x = x + self.self_attn["o_proj"](mixed.transpose(1, 2).reshape(batch, time, width))
        h = self.post_attention_layernorm(x, step)
        return x + self.mlp["down_proj"](F.silu(self.mlp["gate_proj"](h)) * self.mlp["up_proj"](h))


class FlowTransformer(nn.Module):
    def __init__(self, mel: int, width: int, layers: int, heads: int) -> None:
        super().__init__()

        def mlp(inputs: int, outputs: int) -> nn.Sequential:
            return nn.Sequential(nn.Linear(inputs, 4 * width), nn.SiLU(), nn.Linear(4 * width, outputs))

        self.width, self.heads = width, heads
        self.layers = nn.ModuleList(FlowLayer(width, heads) for _ in range(layers))
        self.norm = AdaptiveNorm(width)
        self.diff_step_mlp, self.cond_mlp = mlp(width, width), mlp(width, width)
        self.mel_mlp, self.mel_out_mlp = mlp(mel, width), mlp(width, mel)

    def forward(self, x: torch.Tensor, t: torch.Tensor, condition: torch.Tensor) -> torch.Tensor:
        half = self.width // 2
        angles = t.unsqueeze(1) * torch.exp(torch.arange(half, device=x.device, dtype=x.dtype) * (-math.log(10000) / (half - 1)))
        step = self.diff_step_mlp(torch.cat([angles.sin(), angles.cos()], 1))
        x = self.mel_mlp(x) + self.cond_mlp(condition)
        cos, sin = rotary_angles(x.shape[1], self.width // self.heads, x)
        for layer in self.layers:
            x = layer(x, step, cos, sin)
        return self.mel_out_mlp(self.norm(x, step))


class VevoFlow(nn.Module):
    """The "vevo-flow" row: Vevo's flow-matching transformer (width 1024, 16 layers) on one ten-second utterance: the velocity
    of its mel spectrogram given the content-style tokens, with a random prompt that a fifth of the steps drop. AdamW at
    7.5e-5 and a gradient norm of 0.2 as in the release, without the warm-up. Inference is the same objective in evaluation
    mode. Both sides start from the utterance's mel and tokens, as in VevoStyle."""

    optimizer_settings = {"lr": 7.5e-5, "betas": (0.9, 0.999), "weight_decay": 0.01}
    max_gradient_norm = 0.2
    SIGMA, DROP = 1e-5, 0.2

    def __init__(self, codes: int = 8192, mel: int = 128, width: int = 1024, layers: int = 16, heads: int = 16) -> None:
        super().__init__()
        self.codes, self.mel = codes, mel
        self.cond_emb, self.diff_estimator = nn.Embedding(codes, width), FlowTransformer(mel, width, layers, heads)
        for module in self.modules():
            if isinstance(module, (nn.Linear, nn.Embedding)):
                nn.init.normal_(module.weight, 0.0, 0.02)
                if getattr(module, "bias", None) is not None:
                    nn.init.zeros_(module.bias)

    def loss(self, mel: torch.Tensor, codes: torch.Tensor, t: torch.Tensor, prompt: torch.Tensor, noise: torch.Tensor) -> torch.Tensor:
        """PROMPT is the number of given frames; without any, the condition is dropped too."""
        t = 1 - torch.cos(t.clamp(1e-5, 1.0) * torch.pi / 2)
        wanted = (torch.arange(mel.shape[1], device=mel.device) >= prompt).to(mel.dtype)[None, :, None]
        noised = (1 - (1 - self.SIGMA) * t) * noise + t * mel
        condition = self.cond_emb(codes) * (prompt > 0)
        velocity = self.diff_estimator(noised * wanted + mel * (1 - wanted), t.expand(mel.shape[0]), condition)
        error = (velocity - (mel - (1 - self.SIGMA) * noise)).abs() * wanted
        return error.sum() / (wanted.sum() * mel.shape[0] * mel.shape[2])

    def training_loss(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        frames = x.shape[1]
        low, high = min(frames // 4, 5), int(frames * 0.4)
        prompt = torch.randint(low, high, (1,), device=x.device) * (torch.rand(1, device=x.device) > self.DROP)
        return self.loss(x, y, torch.rand(1, device=x.device), prompt, torch.randn_like(x))

    def forward(self, batch: tuple[torch.Tensor, torch.Tensor]) -> torch.Tensor:
        return self.training_loss(*batch)

    def make_batch(self, batch_size: int, device: torch.device) -> tuple[torch.Tensor, torch.Tensor]:
        """A standard-normal mel, the scale of Vevo's normalized one."""
        return torch.randn(batch_size, FRAMES - 1, self.mel).to(device), torch.randint(0, self.codes, (batch_size, FRAMES - 1)).to(device)

    def inference_input(self, batch):
        return batch


ROWS = {"medical-sam2": MedicalSam2, "medical-sam2-volume": lambda: MedicalSam2(bank=False),
        "deep-coral": DeepCoral, "pheme-t2s": PhemeText, "pheme-s2a": PhemeAcoustic, "vevo-ar": VevoStyle, "vevo-flow": VevoFlow}
