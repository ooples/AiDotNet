"""Time-MoE reference: the official TimeMoeForPrediction (Time-MoE, time_moe/models/modeling_time_moe.py).

A tiny model (hidden 8, 2 layers, 2 heads, feed-forward 16, 3 experts of which 2 run, tokens of one value, horizons 1, 8, 32
and 64) runs in float64; the float32 casts of the official code are lifted. Recorded for two series of 14 + 6 values: the
normalized context's continuation (README.md: mean and unbiased standard deviation of the context) over 6 and over 11
steps, the training loss on the joined series with its last value's successors masked (time_moe_window_dataset.py), the
gradients, and the weights and losses of steps of AdamW (rate 1e-3, betas 0.9 and 0.95, weight decay 0.1 on everything but
biases, gradient norm limit 1), as hf_trainer.py builds it. The generation loop of ts_generation_mixin.py is restated
without its cache, which only saves time. The same weights are not used for tokens of 4 values: a second, smaller set
records the loss and the continuation for input_size 4.
The code targets transformers 4.40; names that later versions dropped are supplied here and are not used by the model.
Pass a Time-MoE checkout with --timemoe. Default: verify; --write: regenerate
tests/AiDotNet.Tests/UnitTests/Finance/ReferenceData/timemoe_reference.json.
"""
import argparse
import os
import sys
import types

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _fixture import fixture_path, float64_kept, write_or_verify  # noqa: E402

FIXTURE = "tests/AiDotNet.Tests/UnitTests/Finance/ReferenceData/timemoe_reference.json"
CONFIG = dict(context=14, horizon=6, width=8, heads=2, layers=2, feed_forward=16, experts=3, active=2)
RATE, STEPS = 1e-3, 3


def load_official(source):
    import torch
    import transformers
    import transformers.utils
    import transformers.generation

    for module, names in ((transformers.utils, ("is_flash_attn_greater_or_equal_2_10",)),
                          (transformers.generation, ("validate_stopping_criteria", "EosTokenCriteria"))):
        for name in names:
            if not hasattr(module, name):
                setattr(module, name, lambda *a, **k: False)
    try:
        import transformers.modeling_attn_mask_utils  # noqa: F401
    except ImportError:
        module = types.ModuleType("transformers.modeling_attn_mask_utils")

        def causal(mask, shape, embeds, past, sliding_window=None):
            n = shape[1]
            bias = torch.full((n, n), torch.finfo(embeds.dtype).min, dtype=embeds.dtype).triu(1)
            return bias[None, None].expand(shape[0], 1, n, n)

        module._prepare_4d_causal_attention_mask = causal
        sys.modules[module.__name__] = module
    sys.path.insert(0, source)
    from time_moe.models.configuration_time_moe import TimeMoeConfig
    from time_moe.models.modeling_time_moe import TimeMoeForPrediction
    return TimeMoeConfig, TimeMoeForPrediction


def compute(source):
    import torch
    torch.set_default_dtype(torch.float64)
    to, softmax = torch.Tensor.to, torch.nn.functional.softmax
    torch.Tensor.to = lambda self, *a, **k: (
        self if self.dtype == torch.float64 and torch.float32 in (*(x for x in a if isinstance(x, torch.dtype)), k.get("dtype"))
        else to(self, *a, **k))
    torch.nn.functional.softmax = lambda x, dim=None, dtype=None, **k: softmax(x, dim=dim)
    config_class, model_class = load_official(source)
    # Later transformers versions put a property in the way of the loss that __init__ assigns.
    model_class.loss_function = staticmethod(torch.nn.HuberLoss(reduction="none", delta=2.0))

    def build(seed, input_size, c):
        config = config_class(input_size=input_size, hidden_size=c["width"], intermediate_size=c["feed_forward"],
                              horizon_lengths=[1, 8, 32, 64], num_hidden_layers=c["layers"], num_attention_heads=c["heads"],
                              num_key_value_heads=c["heads"], hidden_act="silu", num_experts_per_tok=c["active"],
                              num_experts=c["experts"], max_position_embeddings=128, initializer_range=0.02, rms_norm_eps=1e-6,
                              use_cache=False, use_dense=False, rope_theta=10000, attention_dropout=0.0, apply_aux_loss=True,
                              router_aux_loss_factor=0.02, tie_word_embeddings=False)
        config._attn_implementation = "eager"
        model = model_class(config).double()
        g = torch.Generator().manual_seed(seed)
        with torch.no_grad():
            for name, p in model.named_parameters():
                p.copy_(torch.randn(p.shape, generator=g, dtype=torch.float64) * 0.4 + (1.0 if "norm" in name else 0.0))
            for name, b in model.named_buffers():  # the rotary tables were built from a float32 frequency
                if name.endswith("inv_freq"):
                    b.copy_(1.0 / 10000 ** (torch.arange(0, b.numel() * 2, 2, dtype=torch.float64) / (b.numel() * 2)))
        for m in model.modules():
            if type(m).__name__ == "TimeMoeRotaryEmbedding":
                m._set_cos_sin_cache(128, "cpu", torch.float64)
        return model.eval(), g

    def dump(tensors):
        return {k: [float(f"{x:.13g}") for x in v.detach().reshape(-1).tolist()] for k, v in tensors.items()}

    def flat(t):
        return t.detach().reshape(-1).tolist()

    def generate(model, context, steps, input_size):
        mean, std = context.mean(-1, keepdim=True), context.std(-1, keepdim=True)
        ids = ((context - mean) / std).reshape(len(context), -1, input_size)
        start = ids.shape[1]
        end = start + -(-steps // input_size)
        with torch.no_grad():
            while ids.shape[1] < end:
                out = model(input_ids=ids.clone(), max_horizon_length=end - ids.shape[1], return_dict=True).logits[:, -1]
                ids = torch.cat([ids, out.reshape(len(ids), -1, input_size)], 1)
        return ids[:, start:].reshape(len(ids), -1)[:, :steps] * std + mean

    def loss_of(model, context, target, input_size):
        mean, std = context.mean(-1, keepdim=True), context.std(-1, keepdim=True)
        series = (torch.cat([context, target], 1) - mean) / std
        tokens = series.reshape(len(series), -1, input_size)
        labels = tokens[:, 1:].clone()
        return model(input_ids=tokens[:, :-1].clone(), labels=labels, loss_masks=torch.ones_like(labels), return_dict=True).loss

    c = CONFIG
    model, g = build(16040, 1, c)
    series = 5 + torch.randn(2, c["context"] + c["horizon"], generator=g, dtype=torch.float64).cumsum(1)
    context, target = series[:, :c["context"]], series[:, c["context"]:]
    parameters = dict(model.named_parameters())
    data = dict(config=c, weights=dump(parameters), window=flat(context), target=flat(target),
                output=flat(generate(model, context, c["horizon"], 1)), long_output=flat(generate(model, context, 11, 1)))
    loss = loss_of(model, context, target, 1)
    data["loss"] = loss.item()
    loss.backward()
    data["gradients"] = dump({k: p.grad for k, p in parameters.items()})
    optimizer = torch.optim.AdamW([dict(params=[p for n, p in parameters.items() if "bias" not in n], weight_decay=0.1),
                                   dict(params=[p for n, p in parameters.items() if "bias" in n], weight_decay=0.0)],
                                  lr=RATE, betas=(0.9, 0.95))
    losses = []
    for step in range(STEPS):
        optimizer.zero_grad()
        loss = loss_of(model, context, target, 1)
        losses.append(loss.item())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        if step == 0:
            data["stepped"] = dump(parameters)
    data["losses"] = losses

    small = dict(context=16, horizon=8, width=4, heads=2, layers=1, feed_forward=4, experts=2, active=1, patch=4)
    model, g = build(7, 4, small)
    series = torch.randn(2, 24, generator=g, dtype=torch.float64).cumsum(1)
    data["patched"] = dict(config=small, weights=dump(dict(model.named_parameters())), window=flat(series[:, :16]),
                           target=flat(series[:, 16:]), output=flat(generate(model, series[:, :16], 8, 4)),
                           loss=loss_of(model, series[:, :16], series[:, 16:], 4).item())
    data["generator"] = "tools/reference-data/timemoe_reference.py"
    data["torch"] = torch.__version__
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--timemoe", required=True, help="a Time-MoE checkout")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    with float64_kept():
        result = compute(os.path.abspath(args.timemoe))
    write_or_verify(fixture_path(FIXTURE), result, args.write, relative_tolerance=1e-9)
