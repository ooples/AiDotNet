"""Pheme text-to-semantic token stage. This row supplies no full-model timing evidence."""

import torch
from torch import nn
from torch.nn import functional as F
from transformers import T5Config, T5ForConditionalGeneration

from pilot_weights import values


class PhemeBench(nn.Module):
    """Teacher-forced T5 with Pheme's vocabulary and tied embedding. No acoustic or codec stages."""

    length = 16
    vocab_size = 5 + 90 + 1024  # reserved tokens, LibriTTS phoneme table, semantic codes

    def __init__(self, seed: int, *, _test_dimensions=None):
        super().__init__()
        self._seed = seed
        self._batch = 0
        width, ffn, kv, heads, enc, dec = _test_dimensions or (512, 2048, 64, 8, 6, 6)
        config = T5Config(
            vocab_size=self.vocab_size,
            d_model=width,
            d_ff=ffn,
            d_kv=kv,
            num_heads=heads,
            num_layers=enc,
            num_decoder_layers=dec,
            decoder_start_token_id=0,
            eos_token_id=2,
            pad_token_id=0,
            feed_forward_proj="relu",
            tie_word_embeddings=True,
            dropout_rate=0.0,
            layer_norm_epsilon=1e-6,
            use_cache=False,
            attn_implementation="eager",
        )
        self.model = T5ForConditionalGeneration(config)
        with torch.no_grad():
            for name, parameter in self.model.named_parameters():
                if name.endswith("layer_norm.weight"):
                    parameter.fill_(1)
                else:
                    parameter.copy_(values(seed, name, parameter.shape))

    def make_batch(self, batch_size, device):
        if batch_size != 1:
            raise ValueError("Pheme scores one sequence per call.")
        offset = (self._seed & 0xFFFF) + 29 * self._batch
        self._batch += 1
        positions = range(2, self.length - 1)
        text = [1, 3] + [self.vocab_size - 1 - (offset + 7 * i) % 64 for i in positions] + [2]
        labels = [1, 3] + [11 + (offset + 37 * i) % 1024 for i in positions] + [2]
        packed = text + [0] + labels[:-1]
        return (torch.tensor([packed], device=device, dtype=torch.long),
                torch.tensor([labels], device=device, dtype=torch.long))

    def forward(self, x):
        return self.model(input_ids=x[:, :self.length], decoder_input_ids=x[:, self.length:],
                          use_cache=False).logits

    def training_loss(self, x, y):
        logits = self(x)
        return F.cross_entropy(logits.flatten(0, 1), y.flatten())

    def make_optimizer(self, *, fused=None):
        return torch.optim.SGD(self.parameters(), lr=1e-4, fused=fused)
