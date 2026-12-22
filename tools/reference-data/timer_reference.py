"""Reference values for Timer from the code released with thuml/timer-base-84m, in float64 with small random weights.

--timer is a directory with configuration_timer.py, modeling_timer.py and ts_generation_mixin.py of that repository
(commit 70077a71ac). The released generate normalizes in every pass, and with its cache a later pass reads only the newest
patch, so that patch is normalized by its own statistics; "forecast" is that, "forecast_without_cache" rereads everything.
Needs torch and transformers 4.40.1. Default: verify; --write: regenerate ReferenceData/timer_reference.{json,safetensors}.
"""
import torch

from _official import package, randomize, run, snapshot, step, values

PATCH = 4


def compute(args):
    configuration, modeling = package("official_timer", args.timer, "configuration_timer", "modeling_timer")
    config = configuration.TimerConfig(
        input_token_len=PATCH, hidden_size=8, intermediate_size=12, output_token_lens=[PATCH], num_hidden_layers=2,
        num_attention_heads=2, max_position_embeddings=64)
    config._attn_implementation = "eager"
    model = modeling.TimerForPrediction(config).double().eval()
    randomize(model)
    weights = snapshot(model.state_dict())
    t = torch.arange(20.0)
    series = torch.stack([torch.sin(0.7 * t) + 0.1 * t, torch.cos(0.4 * t) - 0.05 * t])
    with torch.no_grad():
        hidden = model.model(input_ids=series[:, :16], return_dict=True).last_hidden_state
        out = {"series": values(series), "hidden": values(hidden), "predictions": values(model.lm_heads[0](hidden))}
        history = 5.0 + 3.0 * series[:, :12]
        for name, cached in (("forecast", True), ("forecast_without_cache", False)):
            generated = model.generate(history, max_new_tokens=10, use_cache=cached)
            assert tuple(generated.shape) == (2, 10), generated.shape
            out[name] = values(generated)
    out["history"] = values(history)
    # Every patch predicts the one after it.
    out["loss"], out["loss_after_sgd"] = step(
        model, lambda: model(input_ids=series[:, :16], labels=series[:, PATCH:], return_dict=True).loss, 0.1)
    return out, {"": weights}


if __name__ == "__main__":
    run(__doc__, "timer", compute, ("--timer", "directory with the released Timer files"))
