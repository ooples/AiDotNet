"""Forecasts of the released Sundial, Kronos and Timer checkpoints by the authors' code, in float64 on synthetic series.

The fixture holds only the forecasts: the series, the calendar and Sundial's noise follow formulas that
testconsole/PublishedForecasterCheck.cs repeats, and the weights stay outside the repository. Kronos runs with top-k = 1, so
its forecast needs no random draws; one of its cases has a full context, which drops a candle at every step. Timer forecasts
three patches, with the cache of the released generate and without it.

Weights (Hugging Face, commit): thuml/sundial-base-128m 3212e42, NeoQuasar/Kronos-base 2b55474, NeoQuasar/Kronos-mini f4e6869,
NeoQuasar/Kronos-Tokenizer-base 0e01173, NeoQuasar/Kronos-Tokenizer-2k 26966d0, thuml/timer-base-84m 70077a7. Put config.json
and model.safetensors of each in sundial, kronos-base, kronos-mini, kronos-tokenizer-base, kronos-tokenizer-2k and timer under
--weights.
Default: verify; --write: regenerate tests/AiDotNet.Tests/UnitTests/Finance/ReferenceData/published_forecasters.json.
"""
import argparse
import json
import math
import os
import sys

import numpy as np
import torch
from safetensors.torch import load_file

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _attention import attention  # noqa: E402
from _fixture import fixture_path, load, write_json  # noqa: E402
from _official import double_precision, package  # noqa: E402
from sundial_reference import official  # noqa: E402

FIXTURE = "tests/AiDotNet.Tests/UnitTests/Finance/ReferenceData/published_forecasters.json"
KRONOS = [("kronos-base", "kronos-tokenizer-base", 512, 400, 24), ("kronos-base", "kronos-tokenizer-base", 512, 512, 6),
          ("kronos-mini", "kronos-tokenizer-2k", 2048, 600, 24)]


def series(t):
    return 20.0 + 3.0 * math.sin(0.13 * t) + 1.5 * math.cos(0.031 * t) + 0.002 * t


def candle(t):
    opened = 100.0 + 4.0 * math.sin(0.05 * t) + 0.8 * math.sin(0.7 * t)
    closed = 100.0 + 4.0 * math.sin(0.05 * (t + 1)) + 0.8 * math.sin(0.7 * (t + 1))
    volume = 1000.0 + 300.0 * math.cos(0.11 * t)
    return [opened, max(opened, closed) + 0.3, min(opened, closed) - 0.3, closed, volume, volume * 0.5 * (opened + closed)]


def stamp(t):
    day = 5 * t // 1440
    return [5 * t % 60, 5 * t // 60 % 24, day % 7, 1 + day % 28, 6]


def sundial(directory, weights):
    configuration, modeling = official(directory)
    with open(os.path.join(weights, "config.json"), encoding="utf-8") as handle:
        config = configuration.SundialConfig(**json.load(handle))
    config._attn_implementation = "eager"
    model = modeling.SundialForPrediction(config)
    model.load_state_dict({k: v.double() for k, v in load_file(os.path.join(weights, "model.safetensors")).items()}, strict=True)
    model.double().eval()
    noise = torch.tensor([[math.sqrt(2.0) * math.sin(1.0 + 12.9898 * s + 78.233 * i) for i in range(720)] for s in range(4)])
    float32, to_float, randn = torch.float32, torch.Tensor.float, torch.randn
    kernel, torch.nn.functional.scaled_dot_product_attention = torch.nn.functional.scaled_dot_product_attention, attention
    torch.float32, torch.Tensor.float, torch.randn = torch.float64, torch.Tensor.double, lambda rows, width: noise
    try:
        generated = model.generate(torch.tensor([[series(t) for t in range(2880)]]), max_new_tokens=96, num_samples=4)
    finally:
        torch.float32, torch.Tensor.float, torch.randn = float32, to_float, randn
        torch.nn.functional.scaled_dot_product_attention = kernel
    # The mean of the middle two paths, which is this library's point forecast.
    return np.median(generated.detach().numpy()[0], axis=0).tolist()


def timer(directory, weights):
    state = {k: v.double() for k, v in load_file(os.path.join(weights, "model.safetensors")).items()}
    configuration, modeling = package("official_timer", directory, "configuration_timer", "modeling_timer")
    with double_precision():
        with open(os.path.join(weights, "config.json"), encoding="utf-8") as handle:
            settings = json.load(handle)
        config = configuration.TimerConfig(**{k: v for k, v in settings.items() if k != "torch_dtype"})
        config._attn_implementation = "eager"
        model = modeling.TimerForPrediction(config)
        model.load_state_dict(state, strict=True)
        model.double().eval()
        history = torch.tensor([[series(t) for t in range(2880)]])
        return [model.generate(history, max_new_tokens=288, use_cache=cached).reshape(-1).tolist() for cached in (True, False)]


def kronos(directory, weights, case):
    if directory not in sys.path:
        sys.path.insert(0, directory)
    from model import kronos as code
    forecaster, tokenizer, context, history, horizon = case

    def build(kind, name):
        with open(os.path.join(weights, name, "config.json"), encoding="utf-8") as handle:
            model = kind(**json.load(handle))
        model.load_state_dict({k: v.double() if v.is_floating_point() else v
                               for k, v in load_file(os.path.join(weights, name, "model.safetensors")).items()}, strict=True)
        return model.double().eval()

    x = np.array([[candle(t) for t in range(history)]])
    mean, deviation = x.mean(axis=1, keepdims=True), x.std(axis=1, keepdims=True)
    stamps = torch.tensor([[stamp(t) for t in range(history + horizon)]])
    to_float, kernel = torch.Tensor.float, torch.nn.functional.scaled_dot_product_attention
    torch.Tensor.float, torch.nn.functional.scaled_dot_product_attention = torch.Tensor.double, attention
    try:
        paths = code.auto_regressive_inference(
            build(code.KronosTokenizer, tokenizer), build(code.Kronos, forecaster), torch.from_numpy((x - mean) / (deviation + 1e-5)),
            stamps[:, :history], stamps[:, history:], context, horizon, clip=5, T=1.0, top_k=1, top_p=1.0, sample_count=1)
    finally:
        torch.Tensor.float, torch.nn.functional.scaled_dot_product_attention = to_float, kernel
    return (paths[:, -horizon:] * (deviation + 1e-5) + mean).reshape(-1).tolist()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sundial", required=True, help="directory with the official Sundial files")
    parser.add_argument("--kronos", required=True, help="a checkout of shiyu-coder/Kronos")
    parser.add_argument("--timer", required=True, help="directory with the released Timer files")
    parser.add_argument("--weights", required=True)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(4)
    torch.set_default_dtype(torch.float64)
    data = {"sundial": sundial(os.path.abspath(args.sundial), os.path.join(args.weights, "sundial")),
            "kronos": [dict(zip(("forecaster", "tokenizer", "context", "history", "horizon"), case),
                            forecast=kronos(os.path.abspath(args.kronos), args.weights, case)) for case in KRONOS],
            "timer": timer(os.path.abspath(args.timer), os.path.join(args.weights, "timer"))}
    if not all(np.isfinite(values).all()
               for values in [data["sundial"], *data["timer"], *(case["forecast"] for case in data["kronos"])]):
        raise SystemExit("a reference forecast is not finite")
    if args.write:
        write_json(fixture_path(FIXTURE), data)
        print("wrote", FIXTURE)
        return
    committed = load(FIXTURE)
    np.testing.assert_allclose(data["sundial"], committed["sundial"], rtol=1e-7)
    np.testing.assert_allclose(data["timer"], committed["timer"], rtol=1e-7)
    for new, old in zip(data["kronos"], committed["kronos"]):
        np.testing.assert_allclose(new["forecast"], old["forecast"], rtol=1e-7)
    print("published forecasts match")


if __name__ == "__main__":
    main()
