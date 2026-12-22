"""Kronos reference: the official shiyu-coder/Kronos code (model/kronos.py and model/module.py) with a tiny random
configuration, in float64.

The fixture holds the weights (in the order and orientation of the C# layers' ReferenceParameters), and:
- the tokenizer's codes, both reconstructions and its training loss (finetune/train_tokenizer.py) on two series, and the loss
  after one plain SGD step (lr 0.001);
- the predictor's logits with calendar stamps, its training loss (DualHead.compute_loss) with recorded coarse codes for the
  dependency layer, and the loss after one plain SGD step (lr 0.1);
- the logits of decode_s1 and decode_s2 as sampling calls them;
- the sampling distribution of recorded logits for several temperatures, top-k and top-p;
- a whole forecast, KronosPredictor.predict_batch's normalization and auto_regressive_inference with top-k = 1, whose history
  is longer than the context, and again with contexts that hold part and all of it.
Also writes the weights as kronos_{tokenizer,forecaster}_reference.safetensors, under the released names.
Tensor.float is replaced by Tensor.double while the official code runs, which keeps its norms and codes in float64.
The attention kernel is replaced by its formula: in float64 on the CPU, PyTorch 2.5.1 returns NaN or wrong values for it.

Needs torch, einops, huggingface_hub, pandas and tqdm. Pass a Kronos checkout with --kronos. Default: verify; --write:
regenerate tests/AiDotNet.Tests/UnitTests/Finance/ReferenceData/kronos_reference.json.
"""
import argparse
import math
import os
import sys

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _fixture import fixture_path, load, write_json  # noqa: E402

CHECKPOINT = "tests/AiDotNet.Tests/UnitTests/Finance/ReferenceData/kronos_{}_reference.safetensors"

FIXTURE = "tests/AiDotNet.Tests/UnitTests/Finance/ReferenceData/kronos_reference.json"
FEATURES, BITS, CONTEXT, HORIZON = 3, 3, 5, 4


def values(tensor):
    return [float(v) for v in tensor.detach().reshape(-1).tolist()]


def block(prefix):
    names = []
    for part in ("q_proj", "k_proj", "v_proj", "out_proj"):
        names.extend([(f"{prefix}self_attn.{part}.weight", True), (f"{prefix}self_attn.{part}.bias", False)])
    # w1 is the gated side, w3 the other one, w2 the projection back.
    names.extend([(prefix + "ffn.w1.weight", True), (prefix + "ffn.w3.weight", True), (prefix + "ffn.w2.weight", True)])
    names.extend([(prefix + "norm1.weight", False), (prefix + "norm2.weight", False)])
    return names


def ordered(model, names):
    state = dict(model.named_parameters())
    assert sorted(n for n, _ in names) == sorted(state), set(state) ^ {n for n, _ in names}
    return [values((state[name].T if transposed else state[name]).contiguous()) for name, transposed in names]


def tokenizer_parameters(model):
    names = []
    for part in ("embed", "quant_embed", "post_quant_embed_pre", "post_quant_embed", "head"):
        names.extend([(part + ".weight", True), (part + ".bias", False)])
    for stack in ("encoder", "decoder"):
        for i in range(len(getattr(model, stack))):
            names.extend(block(f"{stack}.{i}."))
    return ordered(model, names)


def predictor_parameters(model):
    # Embedding tables and heads keep one row per code, which is PyTorch's orientation for both.
    names = [("embedding.emb_s1.weight", False), ("embedding.emb_s2.weight", False),
             ("embedding.fusion_proj.weight", True), ("embedding.fusion_proj.bias", False)]
    names.extend((f"time_emb.{part}_embed.weight", False) for part in ("minute", "hour", "weekday", "day", "month"))
    for i in range(len(model.transformer)):
        names.extend(block(f"transformer.{i}."))
    names.extend([("norm.weight", False), ("head.proj_s1.weight", False), ("head.proj_s1.bias", False)])
    for part in ("q_proj", "k_proj", "v_proj", "out_proj"):
        names.extend([(f"dep_layer.cross_attn.{part}.weight", True), (f"dep_layer.cross_attn.{part}.bias", False)])
    names.extend([("dep_layer.norm.weight", False), ("head.proj_s2.weight", False), ("head.proj_s2.bias", False)])
    return ordered(model, names)


def randomize(model, scale):
    with torch.no_grad():
        for name, p in model.named_parameters():
            p.copy_((1.0 if "norm" in name else 0.0)
                    + (0.2 if name.endswith("bias") else 1.0) * scale * torch.randn(p.shape))


def step(model, loss, rate):
    before = loss()
    before.backward()
    with torch.no_grad():
        for p in model.parameters():
            if p.grad is not None:
                p -= rate * p.grad
        after = loss()
    return float(before), float(after)


def attention(query, key, value, attn_mask=None, dropout_p=0.0, is_causal=False):
    """scaled_dot_product_attention as its documentation defines it, for the calls that Kronos makes without dropout."""
    if attn_mask is not None or dropout_p:
        raise ValueError("a mask or dropout is not expected here")
    scores = query @ key.transpose(-1, -2) / math.sqrt(query.shape[-1])
    if is_causal:
        scores = scores.masked_fill(torch.ones(scores.shape[-2:], dtype=torch.bool).triu(1), -math.inf)
    return torch.softmax(scores, dim=-1) @ value


def compute(directory, write=False):
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    sys.path.insert(0, directory)
    from model import kronos as official
    to_float, multinomial = torch.Tensor.float, torch.multinomial
    kernel = torch.nn.functional.scaled_dot_product_attention
    torch.Tensor.float, torch.nn.functional.scaled_dot_product_attention = torch.Tensor.double, attention
    try:
        torch.manual_seed(11)
        tokenizer = official.KronosTokenizer(FEATURES, 8, 2, 12, 2, 2, 0.0, 0.0, 0.0, BITS, BITS, 0.05, 1.0, 1.1, 0.05, 3)
        predictor = official.Kronos(BITS, BITS, 1, 8, 2, 12, 0.0, 0.0, 0.0, 0.0, True)
        randomize(tokenizer, 0.5)
        randomize(predictor, 0.5)
        out = {"tokenizer": tokenizer_parameters(tokenizer), "predictor": predictor_parameters(predictor)}

        if write:  # the same weights as checkpoints with the released names
            from safetensors.torch import save_file
            os.makedirs(os.path.dirname(fixture_path(CHECKPOINT)), exist_ok=True)
            for name, part in (("tokenizer", tokenizer), ("forecaster", predictor)):
                save_file({key: (value.to(torch.float32) if value.is_floating_point() else value).contiguous()
                           for key, value in part.state_dict().items()}, fixture_path(CHECKPOINT.format(name)))

        # A forecast first, before the steps below change the weights. Two series of 7 candles, a context of 5.
        t = torch.arange(7.0)
        candles = torch.stack([torch.stack([10 + torch.sin(0.8 * t + f) + 0.3 * f * t for f in range(FEATURES)], -1),
                               torch.stack([50 + 4 * torch.cos(0.5 * t + f) - f for f in range(FEATURES)], -1)])
        minutes = torch.arange(7 + HORIZON)
        stamps = torch.stack([(minutes * 15) % 60, 9 + minutes // 4, minutes % 7, 1 + minutes, 1 + minutes % 12], -1)
        stamps = torch.stack([stamps, stamps.flip(0)])
        history = candles.numpy()
        mean, deviation = history.mean(axis=1, keepdims=True), history.std(axis=1, keepdims=True)
        normalized = torch.from_numpy((history - mean) / (deviation + 1e-5))
        predictor.eval()
        tokenizer.eval()
        def forecast(context):
            paths = official.auto_regressive_inference(
                tokenizer, predictor, normalized, stamps[:, :7], stamps[:, 7:], context, HORIZON, clip=5, T=1.0, top_k=1,
                top_p=1.0, sample_count=2)[:, -HORIZON:]
            return values(torch.from_numpy(paths * (deviation + 1e-5) + mean))

        # With a context of 5 every step drops a candle; with 9 the first steps fit and the last drops one; with 16 all fit.
        out.update(candles=values(candles), stamps=values(stamps.double()), forecast=forecast(CONTEXT),
                   forecast_context_9=forecast(9), forecast_context_16=forecast(16))

        # The codes of a sequence and the tokenizer's training loss.
        x = torch.clip(normalized[:, :6], -5, 5)
        with torch.no_grad():
            coarse, fine = tokenizer.encode(x, half=True)
            (z_pre, z), code_loss, _, _ = tokenizer(x)
        out.update(x=values(x), coarse=values(coarse), fine=values(fine), coarse_reconstruction=values(z_pre),
                   reconstruction=values(z), code_loss=float(code_loss))

        def tokenizer_loss():
            (pre, full), code, _, _ = tokenizer(x)
            mse = torch.nn.functional.mse_loss
            return (mse(pre, x) + mse(full, x) + code) / 2

        tokenizer.train()
        out["tokenizer_loss"], out["tokenizer_loss_after_sgd"] = step(tokenizer, tokenizer_loss, 0.001)

        # The predictor on random codes: 5 in, 5 targets, and the coarse codes its dependency layer draws.
        ids = [torch.randint(0, 2 ** BITS, (2, 5)) for _ in range(5)]
        dates = stamps[:, :5]
        with torch.no_grad():
            s1, context = predictor.decode_s1(ids[0], ids[1], dates)
            s2 = predictor.decode_s2(context, ids[4][:, :1])[:, -1]
        out.update(ids=[values(i) for i in ids], coarse_logits=values(s1), next_fine_logits=values(s2))
        torch.multinomial = lambda probabilities, count: ids[4].reshape(-1, 1)

        def predictor_loss():
            logits = predictor(ids[0], ids[1], dates)
            return predictor.head.compute_loss(logits[0], logits[1], ids[2], ids[3])[0]

        predictor.train()
        with torch.no_grad():
            out["fine_logits"] = values(predictor(ids[0], ids[1], dates)[1])
        out["predictor_loss"], out["predictor_loss_after_sgd"] = step(predictor, predictor_loss, 0.1)
        torch.multinomial = multinomial

        # The sampling distribution. sample_from_logits filters, takes the softmax and draws; the draw is intercepted.
        logits = 2.0 * torch.randn(9)
        cases = [(1.0, 0, 1.0), (0.6, 0, 0.9), (0.6, 0, 0.3), (1.3, 3, 0.5), (0.8, 20, 1.0)]
        distributions = []
        torch.multinomial = lambda probabilities, num_samples: (distributions.append(values(probabilities)), torch.zeros(1, 1, dtype=torch.long))[1]
        for temperature, top_k, top_p in cases:
            official.sample_from_logits(logits.clone()[None], temperature=temperature, top_k=min(top_k, 9), top_p=top_p)
        out.update(logits=values(logits), sampling_cases=[list(map(float, c)) for c in cases], distributions=distributions)
        return out
    finally:
        torch.Tensor.float, torch.multinomial = to_float, multinomial
        torch.nn.functional.scaled_dot_product_attention = kernel


def leaves(value):
    if isinstance(value, list):
        return [leaf for item in value for leaf in leaves(item)]
    return [value]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kronos", required=True, help="a checkout of shiyu-coder/Kronos")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    data = compute(os.path.abspath(args.kronos), args.write)
    if args.write:
        os.makedirs(os.path.dirname(fixture_path(FIXTURE)), exist_ok=True)
        write_json(fixture_path(FIXTURE), data)
        print("wrote", FIXTURE, {k: v for k, v in data.items() if isinstance(v, float)})
        return
    committed = load(FIXTURE)
    assert committed.keys() == data.keys()
    for key in data:
        np.testing.assert_allclose(leaves(data[key]), leaves(committed[key]), rtol=1e-9, atol=1e-10, err_msg=key)
    print("kronos fixture matches")


if __name__ == "__main__":
    main()
