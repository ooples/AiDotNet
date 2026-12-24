"""Vevo text-to-content-style stage: numerical teacher-forced tokens, never waveform generation."""

import torch
from torch import nn
from torch.nn import functional as F

from pilot_weights import values

TOKENS = 16


class VevoBench(nn.Module):
    def __init__(self, seed, *, phones=1024, codes=8192, hidden=1920, intermediate=7680, layers=12, heads=16):
        super().__init__()
        from transformers import LlamaConfig, LlamaForCausalLM

        self.phones, self.codes = phones, codes
        pad = phones + codes
        self.input_bos, self.input_eos, self.output_bos, self.output_eos = range(pad + 1, pad + 5)
        config = LlamaConfig(
            vocab_size=pad + 20, hidden_size=hidden, intermediate_size=intermediate,
            num_hidden_layers=layers, num_attention_heads=heads, num_key_value_heads=heads,
            rms_norm_eps=1e-6, pad_token_id=pad, bos_token_id=self.input_bos, eos_token_id=self.output_eos,
            attention_dropout=0.0, tie_word_embeddings=False, use_cache=False,
            rope_parameters={"rope_type": "default", "rope_theta": 10000.0},
        )
        self.network = LlamaForCausalLM(config)
        with torch.no_grad():
            for key, parameter in self.network.named_parameters():
                if key.endswith("norm.weight"):
                    parameter.fill_(1)
                else:
                    parameter.copy_(values(seed, "model." + key, parameter.shape))

    def make_batch(self, batch_size, device):
        if batch_size != 1:
            raise ValueError("Vevo reads one sequence at a time")
        offsets = torch.arange(TOKENS, device=device).reshape(1, -1)
        source = (73 * offsets + 11) % self.phones
        target = (481 * offsets + 7) % self.codes
        return torch.cat((source, target), dim=-1), target

    def _sequence(self, source, target):
        def marker(token):
            return torch.full_like(source[:, :1], token)
        return torch.cat((marker(self.input_bos), source + self.codes, marker(self.input_eos),
                          marker(self.output_bos), target, marker(self.output_eos)), dim=1)

    def forward(self, packed):
        ids = self._sequence(packed[:, :TOKENS], packed[:, TOKENS:])
        return self.network(input_ids=ids).logits

    def training_loss(self, packed, target):
        ids = self._sequence(packed[:, :TOKENS], target)
        logits = self.network(input_ids=ids).logits
        # The final input marker predicts BOS_out, followed by 16 targets and EOS_out.
        labels = ids[:, TOKENS + 2:]
        scores = logits[:, TOKENS + 1:-1]
        return F.cross_entropy(scores.reshape(-1, scores.shape[-1]), labels.reshape(-1))

    def make_optimizer(self, *, fused=None):
        return torch.optim.SGD(self.parameters(), lr=1e-4, fused=fused)
