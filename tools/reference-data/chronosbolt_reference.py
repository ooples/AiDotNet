"""Chronos-Bolt reference: the official ChronosBoltModelForForecasting and ChronosBoltPipeline
(amazon-science/chronos-forecasting, src/chronos/chronos_bolt.py) with Hugging Face transformers' T5 stacks.

A tiny model (d_model 8, d_ff 32, d_kv 4, 2 heads, 2 encoder layers, 1 decoder layer, patches of 4, context 16, horizon 3,
3 quantiles, [REG] token, no dropout) runs in float64. The official code computes the instance normalization, the layer
norms and one factor of the loss in float32 even then; those casts are lifted. Recorded: the weights, the quantiles and
the loss of two contexts of full length, the gradients, the weights after one step of the training recipe (AdamW with
weight decay 0.01 on the weights Hugging Face's Trainer decays, gradient norm limit 1, rate falling linearly from 1e-3 to 0),
the losses of the first steps, the quantiles of a shorter context (padded on the left), a longer one (cut) and a constant
one, and the pipeline's quantile levels and its forecast beyond the horizon.
Pass a chronos-forecasting checkout with --chronos. Default: verify; --write: regenerate
tests/AiDotNet.Tests/UnitTests/Finance/ReferenceData/chronosbolt_reference.json.
"""
import argparse
import os
import sys

sys.dont_write_bytecode = True
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _fixture import fixture_path, float64_kept, write_or_verify  # noqa: E402

FIXTURE = "tests/AiDotNet.Tests/UnitTests/Finance/ReferenceData/chronosbolt_reference.json"
CONFIG = dict(context=16, horizon=3, patch=4, width=8, heads=2, encoder_layers=2, decoder_layers=1, quantiles=3)
RATE, TOTAL_STEPS, STEPS = 1e-3, 10, 4


def compute(source):
    sys.path.insert(0, source)
    import torch
    import transformers.models.t5.modeling_t5 as modeling_t5
    from transformers import T5Config
    from transformers.trainer_pt_utils import get_parameter_names
    from chronos.chronos_bolt import ChronosBoltModelForForecasting, ChronosBoltPipeline

    torch.set_default_dtype(torch.float64)
    to = torch.Tensor.to
    torch.Tensor.to = lambda self, *a, **k: (
        self if self.dtype == torch.float64 and torch.float32 in (*(x for x in a if isinstance(x, torch.dtype)), k.get("dtype"))
        else to(self, *a, **k))
    modeling_t5.T5LayerNorm.forward = lambda self, x: self.weight * (
        x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon))

    torch.manual_seed(20241126)
    c = CONFIG
    config = T5Config(d_model=c["width"], d_ff=4 * c["width"], d_kv=c["width"] // c["heads"], num_heads=c["heads"],
                      num_layers=c["encoder_layers"], num_decoder_layers=c["decoder_layers"], dropout_rate=0.0,
                      feed_forward_proj="relu", layer_norm_epsilon=1e-6, relative_attention_num_buckets=32,
                      relative_attention_max_distance=128, initializer_factor=0.05, decoder_start_token_id=0,
                      pad_token_id=0, eos_token_id=1, vocab_size=2)
    config.chronos_config = dict(context_length=c["context"], prediction_length=c["horizon"], input_patch_size=c["patch"],
                                 input_patch_stride=c["patch"], quantiles=[0.25, 0.5, 0.75], use_reg_token=True)
    model = ChronosBoltModelForForecasting(config).double()
    model.quantiles = torch.tensor([0.25, 0.5, 0.75], dtype=torch.float64)
    # Larger weights than the initial ones, so that every term of the network is visible in the output.
    g = torch.Generator().manual_seed(7)
    with torch.no_grad():
        for name, p in model.named_parameters():
            p.copy_(torch.randn(p.shape, generator=g, dtype=torch.float64) * 0.3 + (1.0 if "layer_norm" in name else 0.0))
    model.eval()

    series = 5 + torch.randn(2, 23, generator=g, dtype=torch.float64).cumsum(1)
    window, target = series[:, 4:20], series[:, 20:]

    def dump(tensors):
        return {k: [float(f"{x:.14g}") for x in v.detach().reshape(-1).tolist()] for k, v in tensors.items()}

    def flat(t):
        return t.detach().reshape(-1).tolist()

    parameters = dict(model.named_parameters())
    data = dict(config=c, weights=dump(parameters), window=flat(window), target=flat(target), history=flat(series[:, :20]))
    out = model(context=window, target=target.clone())
    data["loss"] = out.loss.item()
    # [batch, quantiles, horizon] -> AiDotNet's [batch, horizon, quantiles]
    data["output"] = flat(out.quantile_preds.transpose(1, 2))
    with torch.no_grad():
        data["short_output"] = flat(model(context=window[:, -10:]).quantile_preds.transpose(1, 2))
        data["long_output"] = flat(model(context=series[:, :20]).quantile_preds.transpose(1, 2))
        data["constant_output"] = flat(model(context=torch.full((1, 16), 3.0, dtype=torch.float64)).quantile_preds.transpose(1, 2))

    pipeline = ChronosBoltPipeline(model)
    captured = []
    # The pipeline returns float32: keep the double values it joins.
    cat = torch.cat

    def keep(tensors, dim=0, **kw):
        result = cat(tensors, dim=dim, **kw)
        captured.append(result)
        return result

    pipeline._prepare_and_validate_context = lambda context=None, **kw: context if context is not None else kw["context"]
    torch.cat = keep
    try:
        pipeline.predict(window, prediction_length=8)
    finally:
        torch.cat = cat
    rollout = captured[-1]
    assert rollout.shape == (2, 3, 9), rollout.shape
    data["rollout_median"] = flat(rollout[..., :8].sort(dim=1).values[:, 1])
    sorted_quantiles = out.quantile_preds.detach().transpose(1, 2).sort(dim=-1).values
    augmented = cat([sorted_quantiles[..., :1], sorted_quantiles, sorted_quantiles[..., -1:]], dim=-1)
    data["levels"] = [0.1, 0.4, 0.5, 0.9]
    data["level_forecast"] = flat(torch.quantile(augmented, torch.tensor(data["levels"], dtype=torch.float64), dim=-1).permute(1, 2, 0))

    out.loss.backward()
    data["gradients"] = dump({k: p.grad for k, p in parameters.items()})
    decayed = [n for n in get_parameter_names(model, [modeling_t5.T5LayerNorm]) if "bias" not in n]
    groups = [dict(params=[p for n, p in parameters.items() if n in decayed], weight_decay=0.01),
              dict(params=[p for n, p in parameters.items() if n not in decayed], weight_decay=0.0)]
    optimizer = torch.optim.AdamW(groups, lr=RATE)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: max(0.0, 1 - s / TOTAL_STEPS))
    losses = []
    for step in range(STEPS):
        optimizer.zero_grad()
        loss = model(context=window, target=target.clone()).loss
        losses.append(loss.item())
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        optimizer.step()
        schedule.step()
        if step == 0:
            data["stepped"] = dump(parameters)
    data["losses"] = losses
    data["generator"] = "tools/reference-data/chronosbolt_reference.py"
    data["torch"] = torch.__version__
    return data


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--chronos", required=True, help="the src folder of a chronos-forecasting checkout")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    with float64_kept():
        result = compute(os.path.abspath(args.chronos))
    write_or_verify(fixture_path(FIXTURE), result, args.write, relative_tolerance=1e-9)
