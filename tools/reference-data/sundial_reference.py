"""Sundial reference: the official thuml/sundial-base-128m code (modeling_sundial.py, flow_loss.py and
ts_generation_mixin.py on Hugging Face) with a tiny random configuration, in float64.

The fixture holds the weights (in the order and orientation of the C# layers' ReferenceParameters), and:
- the decoder states and the sampled paths of two series of 14 values (patch length 4, so the first patch is padded),
  from recorded noise;
- a 12-step forecast from a model that predicts 8 at a time: the official generate, which continues from the median path;
- the flow loss of two series of 12 values with 8 values to predict, from recorded noise and times, and the loss after one
  plain SGD step (lr 0.1). The windows and masks are laid out here, the network and the loss are the official ones.
The official code pins float32 in a few places (the 1/k weights, the attention softmax, the frequencies). Those are run in
float64 here, by replacing torch.float32 and Tensor.float while it runs.

Also writes the weights as sundial_reference.safetensors, under the released names.

Needs torch and transformers 4.40.1. Pass a directory with the official files with --sundial. Default: verify; --write:
regenerate tests/AiDotNet.Tests/UnitTests/Finance/ReferenceData/sundial_reference.json.
"""
import argparse
import importlib
import os
import sys
import types

import numpy as np
import torch

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from _attention import attention  # noqa: E402
from _fixture import fixture_path, load, write_json  # noqa: E402

CHECKPOINT = "tests/AiDotNet.Tests/UnitTests/Finance/ReferenceData/sundial_reference.safetensors"

FIXTURE = "tests/AiDotNet.Tests/UnitTests/Finance/ReferenceData/sundial_reference.json"
P, F, SAMPLES, MUL = 4, 8, 3, 2


def official(directory):
    package = types.ModuleType("official_sundial")
    package.__path__ = [directory]
    sys.modules["official_sundial"] = package
    return (importlib.import_module("official_sundial.configuration_sundial"),
            importlib.import_module("official_sundial.modeling_sundial"))


def values(tensor):
    return [float(v) for v in tensor.detach().reshape(-1).tolist()]


def parameters(model):
    """(name, transposed) in the order of the C# ReferenceParameters: each layer in turn."""
    names = []

    def linear(prefix, bias=True):
        names.append((prefix + ".weight", True))
        if bias:
            names.append((prefix + ".bias", False))

    for part in ("hidden_layer", "output_layer", "residual_layer"):
        linear("model.embed_layer." + part)
    for i in range(len(model.model.layers)):
        layer = f"model.layers.{i}."
        for part in ("q_proj", "k_proj", "v_proj"):
            linear(layer + "self_attn." + part)
        linear(layer + "self_attn.o_proj", bias=False)
        for part in ("gate_proj", "up_proj", "down_proj"):
            linear(layer + "ffn_layer." + part, bias=False)
        for part in ("norm1", "norm2"):
            names.extend([(layer + part + ".weight", False), (layer + part + ".bias", False)])
    names.extend([("model.norm.weight", False), ("model.norm.bias", False)])
    net = "flow_loss.net."
    for part in ("time_embed.mlp.0", "time_embed.mlp.2", "cond_embed", "input_proj"):
        linear(net + part)
    blocks = len(model.flow_loss.net.res_blocks)
    for i in range(blocks):
        for part in ("mlp.0", "mlp.2", "adaLN_modulation.1"):
            linear(f"{net}res_blocks.{i}.{part}")
    for part in ("linear", "adaLN_modulation.1"):
        linear(net + "final_layer." + part)
    for i in range(blocks):
        names.extend([(f"{net}res_blocks.{i}.in_ln.weight", False), (f"{net}res_blocks.{i}.in_ln.bias", False)])
    state = dict(model.named_parameters())
    assert sorted(n for n, _ in names) == sorted(state), set(state) ^ {n for n, _ in names}
    return [state[name].T if transposed else state[name] for name, transposed in names]


def compute(directory, write=False):
    torch.set_num_threads(1)
    torch.set_default_dtype(torch.float64)
    configuration, modeling = official(directory)
    float32, to_float = torch.float32, torch.Tensor.float
    kernel = torch.nn.functional.scaled_dot_product_attention
    torch.float32, torch.Tensor.float = torch.float64, torch.Tensor.double
    torch.nn.functional.scaled_dot_product_attention = attention
    randn, randn_like, rand = torch.randn, torch.randn_like, torch.rand
    try:
        torch.manual_seed(7)
        config = configuration.SundialConfig(
            input_token_len=P, hidden_size=8, intermediate_size=12, output_token_lens=[F], num_hidden_layers=2,
            num_attention_heads=2, dropout_rate=0.0, flow_loss_depth=2, num_sampling_steps=4, diffusion_batch_mul=MUL,
            max_position_embeddings=64)
        config._attn_implementation = "eager"
        model = modeling.SundialForPrediction(config).double().eval()
        # flow_loss.py starts these at zero; building the whole model draws them again from normal(0, 0.02).
        built = {name: float(p.std()) for name, p in model.named_parameters()
                 if name.endswith("weight") and ("adaLN" in name or "final_layer" in name)}
        with torch.no_grad():  # large enough weights for every path to matter
            for name, p in model.named_parameters():
                p.copy_((1.0 if name.endswith("weight") and ("norm" in name or "in_ln" in name) else 0.0) + 0.3 * randn(p.shape))
        out = {"parameters": [values(p.contiguous()) for p in parameters(model)],
               "built_weight_deviation": built}

        if write:  # the same weights as a checkpoint with the released names
            from safetensors.torch import save_file
            os.makedirs(os.path.dirname(fixture_path(CHECKPOINT)), exist_ok=True)
            save_file({name: p.detach().to(float32).contiguous() for name, p in model.state_dict().items()}, fixture_path(CHECKPOINT))

        # Sampling. The official noise is one row per (sample, series); every series gets the same rows here.
        t = torch.arange(14.0)
        context = torch.stack([torch.sin(0.7 * t) + 0.1 * t, torch.cos(0.4 * t) - 0.05 * t])
        noise = [randn(SAMPLES, F), randn(SAMPLES, F)]
        rounds = iter(noise)
        torch.randn = lambda rows, width: next(rounds).repeat_interleave(rows // SAMPLES, dim=0)
        with torch.no_grad():
            hidden = model.model(input_ids=context, return_dict=True).last_hidden_state
            paths = model(input_ids=context, num_samples=SAMPLES, return_dict=True, max_output_length=F).logits
        out.update(context=values(context), noise=[values(n) for n in noise], hidden=values(hidden),
                   paths=values(paths.transpose(1, 2)))

        # The official generate normalizes, samples 8 values, appends their median and samples again.
        history = 5.0 + 3.0 * torch.stack([torch.sin(0.5 * t[:12]), torch.cos(0.3 * t[:12]) + 0.2 * t[:12]])
        rounds = iter(noise)
        generated = model.generate(history, max_new_tokens=12, num_samples=SAMPLES)
        assert tuple(generated.shape) == (2, SAMPLES, 12), generated.shape
        out.update(history=values(history), forecast=values(generated.median(dim=1)[0]))
        torch.randn = randn

        # Training: 12 known values and 8 after them, normalized by the 12. Token i covers values 4i .. 4i+3 and predicts
        # the 8 after them; the fourth token (the first of the target) has only 4 of its 8.
        target = 5.0 + 3.0 * torch.stack([torch.sin(0.5 * (t[:8] + 12)), torch.cos(0.3 * (t[:8] + 12)) + 0.2 * (t[:8] + 12)])
        mean = history.mean(-1, keepdim=True)
        deviation = history.std(-1, keepdim=True, unbiased=False) + 1e-5
        known = (torch.cat([history, target], 1) - mean) / deviation
        tokens = 4
        padded = torch.cat([known, torch.zeros(2, F)], 1)
        labels = torch.stack([padded[:, (i + 1) * P:(i + 1) * P + F] for i in range(tokens)], 1).reshape(2 * tokens, F)
        mask = torch.tensor([[1.0 if (i + 1) * P + k < 20 else 0.0 for k in range(F)] for i in range(tokens)])
        flow_noise, flow_time = randn(MUL * 2 * tokens, F), rand(MUL * 2 * tokens)
        torch.randn_like = lambda target_rows: flow_noise
        torch.rand = lambda rows, device=None: flow_time

        def loss():
            states = model.model(input_ids=known[:, :tokens * P], return_dict=True).last_hidden_state
            return model.flow_loss(labels.repeat(MUL, 1), states.reshape(2 * tokens, -1).repeat(MUL, 1), None, mask.repeat(2 * MUL, 1))

        before = loss()
        before.backward()
        with torch.no_grad():
            for p in model.parameters():
                p -= 0.1 * p.grad
            after = loss()
        out.update(target=values(target), flow_noise=values(flow_noise), flow_time=values(flow_time),
                   loss=float(before), loss_after_sgd=float(after))
        return out
    finally:
        torch.randn, torch.randn_like, torch.rand = randn, randn_like, rand
        torch.float32, torch.Tensor.float = float32, to_float
        torch.nn.functional.scaled_dot_product_attention = kernel


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sundial", required=True, help="directory with the official Sundial files")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    data = compute(os.path.abspath(args.sundial), args.write)
    if args.write:
        os.makedirs(os.path.dirname(fixture_path(FIXTURE)), exist_ok=True)
        write_json(fixture_path(FIXTURE), data)
        print("wrote", FIXTURE, "loss", data["loss"], "after", data["loss_after_sgd"], data["built_weight_deviation"])
        return
    committed = load(FIXTURE)
    assert committed.keys() == data.keys()
    for key in data:
        want = np.concatenate([np.ravel(v) for v in committed[key]]) if key in ("parameters", "noise") else committed[key]
        got = np.concatenate([np.ravel(v) for v in data[key]]) if key in ("parameters", "noise") else data[key]
        if isinstance(want, dict):
            want, got = list(want.values()), list(got.values())
        np.testing.assert_allclose(got, want, rtol=1e-9, atol=1e-10, err_msg=key)
    print("sundial fixture matches")


if __name__ == "__main__":
    main()
