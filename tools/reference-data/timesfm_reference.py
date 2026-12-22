"""Reference values for TimesFM 2.5 and 1.0/2.0 from google-research/timesfm (Apache-2.0), in float64 with small random weights.

--timesfm is a checkout (made with commit ea457bd): src/timesfm holds 2.5, v1/src/timesfm the archived 1.0 and 2.0, whose
networks differ only in the position table that 1.0 adds. 2.5 has no released training code; its loss here is the released
fine-tuning loss of 1.0/2.0 (v1/src/finetuning/finetuning_torch.py), computed on the last patch.
Default: verify; --write: regenerate ReferenceData/timesfm{,_v1,_v2}_reference.{json,safetensors}.
"""
import dataclasses
import importlib.util
import os
import sys

import numpy as np
import torch

from _official import randomize, run, snapshot, step, values

PATCH, OUTPUT, SPREAD, WIDTH = 4, 8, 32, 8
LEVELS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9]


def finetuning_loss(last_patch, future):
    """[batch, steps, 1 + levels] predictions: squared error of the first column plus twice the pinball loss of each level."""
    loss = torch.nn.functional.mse_loss(last_patch[..., 0], future)
    for i, level in enumerate(LEVELS):
        error = future - last_patch[..., i + 1]
        loss = loss + torch.mean(2 * torch.where(error * level >= 0, error * level, -error * (1.0 - level)))
    return loss


def version_2p5(directory, series):
    sys.path.insert(0, os.path.join(directory, "src"))
    from timesfm import configs
    from timesfm.timesfm_2p5 import timesfm_2p5_torch as code
    released = code.TimesFM_2p5_200M_torch_module.config

    def block(config, inputs, outputs):
        return dataclasses.replace(config, input_dims=inputs, hidden_dims=WIDTH, output_dims=outputs)

    class Small(code.TimesFM_2p5_200M_torch_module):
        config = dataclasses.replace(
            released, input_patch_len=PATCH, output_patch_len=OUTPUT, output_quantile_len=SPREAD,
            tokenizer=block(released.tokenizer, 2 * PATCH, WIDTH),
            stacked_transformers=dataclasses.replace(
                released.stacked_transformers, num_layers=2, transformer=dataclasses.replace(
                    released.stacked_transformers.transformer, model_dims=WIDTH, hidden_dims=12, num_heads=2)),
            output_projection_point=block(released.output_projection_point, WIDTH, OUTPUT * 10),
            output_projection_quantiles=block(released.output_projection_quantiles, WIDTH, SPREAD * 10))

    code.TimesFM_2p5_200M_torch_module = Small
    forecaster = code.TimesFM_2p5_200M_torch(torch_compile=False)
    model = forecaster.model.double().eval()
    randomize(model)
    weights = snapshot(model.state_dict())
    out = {}

    # One call of the network. The first series starts with a masked patch.
    inputs = series[:, :16].reshape(2, 4, PATCH)
    masks = torch.zeros(2, 4, PATCH, dtype=torch.bool)
    masks[0, 0] = True
    with torch.no_grad():
        (embedded, hidden, points, spread), _ = model(torch.where(masks, 0.0, inputs), masks)
    # The masked position itself reads nothing; only the others are used.
    out.update(embedded=values(embedded), hidden=values(hidden[:, 1:]), points=values(points[:, 1:]), spread=values(spread[:, 1:]))

    # Forecasts with the released switches one by one: 22 steps take three passes. The last history is short, so it is padded.
    histories = [series[0, :16].numpy(), series[1, :16].numpy() + 9.0, series[0, 3:13].numpy()]
    cases = {
        "released": {}, "plain": dict(force_flip_invariance=False, infer_is_positive=False),
        "spread": dict(use_continuous_quantile_head=True), "ordered": dict(fix_quantile_crossing=True),
        "both": dict(use_continuous_quantile_head=True, fix_quantile_crossing=True), "normalized": dict(normalize_inputs=True),
    }
    out["forecasts"] = {}
    for name, switches in cases.items():
        forecaster.compile(configs.ForecastConfig(max_context=16, max_horizon=24, per_core_batch_size=3, **switches))
        point, levels = forecaster.forecast(22, [h.copy() for h in histories])
        np.testing.assert_array_equal(point, levels[..., 5])
        out["forecasts"][name] = levels.reshape(-1).tolist()

    # Training: every patch is normalized by the running statistics up to it, as when forecasting.
    history, future = series[:, :16].reshape(2, 4, PATCH), series[:, 16:24]
    none = torch.zeros(2, 4, PATCH, dtype=torch.bool)
    n = mean = deviation = torch.zeros(2)
    means, deviations = [], []
    for i in range(4):
        (n, mean, deviation), _ = code.util.update_running_stats(n, mean, deviation, history[:, i], none[:, i])
        means.append(mean)
        deviations.append(deviation)
    means, deviations = torch.stack(means, 1), torch.stack(deviations, 1)
    out.update(running_mean=values(means), running_deviation=values(deviations))

    def loss():
        (_, _, normed, _), _ = model(code.revin(history, means, deviations), none)
        return finetuning_loss(code.revin(normed, means, deviations, reverse=True).reshape(2, 4, OUTPUT, 10)[:, -1], future)

    out["loss"], out["loss_after_sgd"] = step(model, loss, 0.002)
    return out, weights


def version_1(directory, series, positions):
    path = os.path.join(directory, "v1", "src", "timesfm", "pytorch_patched_decoder.py")
    spec = importlib.util.spec_from_file_location("official_timesfm_v1", path)
    code = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = code
    spec.loader.exec_module(code)
    model = code.PatchedTimeSeriesDecoder(code.TimesFMConfig(
        num_layers=2, num_heads=2, num_kv_heads=2, hidden_size=WIDTH, intermediate_size=12, head_dim=4, patch_len=PATCH,
        horizon_len=OUTPUT, use_positional_embedding=positions)).double().eval()
    randomize(model)
    weights = snapshot(model.state_dict())
    frequency = torch.tensor([[0], [2]])
    history, future = series[:, :16], series[:, 16:24]
    # The first series starts with 6 padded values: one whole patch and a half.
    padding = torch.zeros(2, 16 + 22)
    padding[0, :6] = 1.0
    out = {}
    with torch.no_grad():
        # Outputs at a padded patch are not used.
        out["predictions"] = values(model(history, padding[:, :16], frequency)[:, 1:])
        # 22 steps take three passes, and every pass after the first drops the oldest 8 values.
        out["forecast"] = values(model.decode(history, padding, frequency, 22, max_len=16)[1])
    out["loss"], out["loss_after_sgd"] = step(
        model, lambda: finetuning_loss(model(history, torch.zeros(2, 16), frequency)[:, -1], future), 0.002)
    return out, weights


def compute(args):
    t = torch.arange(24.0)
    series = 2.0 * torch.stack([torch.sin(0.7 * t) + 0.1 * t, torch.cos(0.4 * t) - 0.05 * t])
    out, checkpoints = {"series": values(series)}, {}
    out["v2_5"], checkpoints[""] = version_2p5(args.timesfm, series)
    out["v1"], checkpoints["_v1"] = version_1(args.timesfm, series, True)
    out["v2"], checkpoints["_v2"] = version_1(args.timesfm, series, False)
    return out, checkpoints


if __name__ == "__main__":
    run(__doc__, "timesfm", compute, ("--timesfm", "checkout of google-research/timesfm"))
