"""torch.nn.functional.scaled_dot_product_attention written out, for generators that run the authors' code in float64.

PyTorch 2.5.1 on the CPU returns NaN or wrong values for many float64 inputs of its own kernel; in float32 the two agree.
"""
import math

import torch


def attention(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False, scale=None):
    """The kernel's documented formula, for calls without dropout. A boolean mask is true where attention is allowed; as in the
    kernel, a query that may attend to nothing gets zeros."""
    if dropout_p:
        raise ValueError("dropout is not expected here")
    scores = query @ key.transpose(-1, -2) * (1.0 / math.sqrt(query.shape[-1]) if scale is None else scale)
    if is_causal:
        scores = scores.masked_fill(torch.ones(scores.shape[-2:], dtype=torch.bool).triu(1), -math.inf)
    if attn_mask is not None:
        scores = scores.masked_fill(~attn_mask, -math.inf) if attn_mask.dtype == torch.bool else scores + attn_mask
    weights = torch.softmax(scores, dim=-1)
    return torch.where((scores == -math.inf).all(dim=-1, keepdim=True), torch.zeros_like(weights), weights) @ value
