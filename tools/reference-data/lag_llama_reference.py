"""Reference values for Lag-Llama from time-series-foundation-models/lag-llama, in float64 with small random weights.

--lag-llama is a checkout (made with commit df7531a). The checkpoint uses the names of the model.safetensors released on
Hugging Face, which stores the joint key/value projection of the code as two. Draws are replaced: a path's value at a step is
location + scale * noise, with the noise stored here, so that the paths do not depend on a random number generator.
Also stores the lags and the calendar features that the released configuration takes from GluonTS.
Needs torch, gluonts 0.14.4, lightning, scipy and pandas.
Default: verify; --write: regenerate ReferenceData/lag_llama_reference.{json,safetensors}.
"""
import os
import sys
import types

import numpy as np
import torch

from _official import randomize, run, step, values

CONTEXT, HORIZON, SAMPLES, LAGS = 6, 5, 2, [0, 1, 3]


class Draws:
    """The released distribution with its draws replaced; it also records the parameters of every step."""

    def __init__(self, output, noise):
        self.output, self.noise, self.parameters, self.pairs = output, noise, [], False

    def __getattr__(self, name):
        return getattr(self.output, name)

    def distribution(self, arguments, loc=None, scale=None):
        base = self.output.distribution(arguments, loc=loc, scale=scale)
        drawn = arguments[1] + arguments[2] * self.noise[len(self.parameters) // (2 if self.pairs else 1)][: len(loc), None]
        self.parameters.append([values(a) for a in arguments])
        return types.SimpleNamespace(mean=base.mean, sample=lambda: drawn * scale + loc)


def released_names(state, width):
    """The code's tensors under the names of the released safetensors file."""
    renamed = {}
    parts = {"rms_1.scale": "input_layernorm.weight", "rms_2.scale": "post_attention_layernorm.weight",
             "attn.q_proj.weight": "self_attn.q_proj.weight", "attn.c_proj.weight": "self_attn.o_proj.weight",
             "mlp.c_fc1.weight": "mlp.gate_proj.weight", "mlp.c_fc2.weight": "mlp.up_proj.weight",
             "mlp.c_proj.weight": "mlp.down_proj.weight"}
    for name, tensor in state.items():
        tensor = tensor.detach().clone().contiguous()
        if name.startswith("transformer.h."):
            layer, part = name[len("transformer.h."):].split(".", 1)
            prefix = f"model.layers.{layer}."
            if part == "attn.kv_proj.weight":
                renamed[prefix + "self_attn.k_proj.weight"] = tensor[:width].clone()
                renamed[prefix + "self_attn.v_proj.weight"] = tensor[width:].clone()
            else:
                renamed[prefix + parts[part]] = tensor
        else:
            for old, new in (("transformer.wte.", "model.embed_inputs."), ("transformer.ln_f.scale", "model.norm.weight"),
                             ("param_proj.", "parameter_projection.")):
                if name.startswith(old):
                    renamed[new + name[len(old):]] = tensor
                    break
            else:
                raise KeyError(name)
    return renamed


def compute(args):
    sys.path.insert(0, os.path.abspath(args.lag_llama))
    from data.augmentations.freq_mask import freq_mask
    from data.augmentations.freq_mix import freq_mix
    from gluonts.time_feature import lag, time_features_from_frequency_str
    from gluonts.torch.distributions import StudentTOutput
    from gluonts.torch.modules.loss import NegativeLogLikelihood
    from lag_llama.gluon.lightning_module import LagLlamaLightningModule as Released
    from lag_llama.model.module import LagLlamaModel

    # pandas renamed some frequencies; GluonTS only needs their old names and a multiple of one.
    lag.to_offset = lambda name: types.SimpleNamespace(n=1, name=name)
    frequencies = ["Q", "M", "W", "D", "H", "T", "S"]
    released = sorted({i - 1 for f in frequencies for i in lag.get_lags_for_frequency(freq_str=f, num_default_lags=1)})
    import pandas
    from gluonts.time_feature import _base
    _base.to_offset = lambda name: pandas.tseries.frequencies.to_offset(name.lower())
    dates = pandas.DatetimeIndex(["2023-12-31 23:59:58", "2024-02-29 06:30:00", "2024-07-01 00:00:00"])
    features = [[float(v) for v in feature(dates)] for feature in time_features_from_frequency_str("S")]
    out = {"released_lags": released, "calendar_features": features}

    past_length = CONTEXT + max(LAGS)
    t = torch.arange(float(past_length + HORIZON))
    series = 5.0 + 3.0 * torch.stack([torch.sin(0.7 * t) + 0.1 * t, torch.cos(0.4 * t) - 0.05 * t])
    past, future = series[:, :past_length], series[:, past_length:]
    calendar = torch.stack([torch.sin(0.3 * t + k) / 2 for k in range(6)], dim=-1).expand(2, -1, -1)
    past_calendar, future_calendar = calendar[:, :past_length], calendar[:, past_length:]
    out.update(series=values(series), calendar=values(calendar[0]))

    def build(scaling, rope=None):
        torch.manual_seed(11)
        model = LagLlamaModel(
            context_length=CONTEXT, max_context_length=64, scaling=scaling, input_size=1, n_layer=2, n_embd_per_head=4, n_head=2,
            lags_seq=LAGS, distr_output=StudentTOutput(), rope_scaling=rope, num_parallel_samples=SAMPLES, time_feat=True).double()
        randomize(model, 0.2)
        return model.eval()

    checkpoint = released_names(build("robust").state_dict(), 8)
    out["cases"] = {}
    noise = torch.randn(HORIZON, 2 * SAMPLES)
    out["noise"] = values(noise)
    for name, scaling, rope, cached, single in (
            ("released", "robust", None, True, False), ("without_cache", "robust", None, False, False),
            ("single_pass", "robust", None, True, True), ("mean_scaling", "mean", None, True, False),
            ("standard_scaling", "std", None, True, False), ("no_scaling", None, None, True, False),
            ("linear_rope", "robust", {"type": "linear", "factor": 2.0}, True, False)):
        model = build(scaling, rope)
        draws = Draws(model.distr_output, noise)
        draws.pairs = single
        model.distr_output = draws
        module = types.SimpleNamespace(
            model=model, time_feat=True, use_single_pass_sampling=single, prediction_length=HORIZON, use_kv_cache=cached,
            nonnegative_pred_samples=False)
        with torch.no_grad():
            paths = Released.forward(
                module, past_target=past, past_observed_values=torch.ones_like(past), past_time_feat=past_calendar,
                future_time_feat=future_calendar)
        out["cases"][name] = {"paths": values(paths), "parameters": draws.parameters[:: 2 if single else 1]}

    # Training: every known value but the first and every future value is predicted from the values before it.
    model = build("robust")
    module = types.SimpleNamespace(model=model, time_feat=True, context_length=CONTEXT, loss=NegativeLogLikelihood())
    batch = dict(past_target=past, past_observed_values=torch.ones_like(past), future_target=future,
                 future_observed_values=torch.ones_like(future), past_time_feat=past_calendar, future_time_feat=future_calendar)
    with torch.no_grad():
        arguments, loc, scale = model(
            past_target=past, past_observed_values=torch.ones_like(past), past_time_feat=past_calendar,
            future_time_feat=future_calendar, future_target=future)
    out.update(training_parameters=[values(a) for a in arguments], location=values(loc), scale=values(scale))
    out["loss"], out["loss_after_sgd"] = step(model, lambda: Released._compute_loss(module, batch), 0.05)

    # The two frequency augmentations with their random draws replaced: a uniform value per frequency, and the shuffled order.
    length = past_length + HORIZON
    uniform = torch.rand(2, length // 2 + 1)
    rand_like, shuffle = torch.rand_like, np.random.shuffle
    torch.rand_like = lambda reference, dtype=None: uniform
    np.random.shuffle = lambda order: order.__setitem__(slice(None), order[::-1].copy())
    try:
        out["augmentation"] = {"uniform": values(uniform)}
        for name, function in (("masked", freq_mask), ("mixed", freq_mix)):
            out["augmentation"][name] = values(torch.cat(function(past, future, rate=0.5), dim=1))
    finally:
        torch.rand_like, np.random.shuffle = rand_like, shuffle
    return out, {"": checkpoint}


if __name__ == "__main__":
    run(__doc__, "lag_llama", compute, ("--lag-llama", "checkout of time-series-foundation-models/lag-llama"))
