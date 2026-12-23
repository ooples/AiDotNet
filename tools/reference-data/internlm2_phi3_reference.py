"""InternLM2 and Phi-3 reference for the shared decoder: InternLM2ForCausalLM as InternLM publishes it (Apache-2.0,
modeling_internlm2.py and configuration_internlm2.py of https://huggingface.co/internlm/internlm2-chat-7b) and
transformers' Phi3ForCausalLM, run in float64 on CPU with eager attention.

Small random models with the published weight names and joint matrices: InternLM2 with dynamic NTK scaling (factor 2, a
context of 8, as InternVL 3 9B has with 32768), Phi-3 with LongRoPE (original context 8, extended to 32, as InternVL2-4B
has with 4096 and 131072). For a sequence within the original context and one beyond it, the fixture records the logits,
and the loss with its gradient on every parameter of the longer one. RMSNorm, softmax and the rotary tables are widened
from float32 to float64, as the C# side computes them; the inverse frequencies stay the reference's own.

The two InternLM2 files are not part of this repository: download them into an empty folder and pass it.
Default: verify; --write: regenerate tests/AiDotNet.Tests/NeuralNetworks/ReferenceData/internlm2_phi3_reference.json.
"""
import argparse
import importlib
import json
import pathlib
import sys

FIXTURE = pathlib.Path(__file__).resolve().parents[2] / "tests/AiDotNet.Tests/NeuralNetworks/ReferenceData/internlm2_phi3_reference.json"
SHORT = [1, 17, 45, 60, 3]
LONG = [1, 17, 45, 60, 3, 22, 9, 31, 58, 12, 40, 7]


def widen(module, prefix):
    import torch

    def rms(self, x):
        return self.weight * (x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon))

    getattr(module, prefix + "RMSNorm").forward = rms
    real = torch.nn.functional.softmax
    torch.nn.functional.softmax = lambda x, dim=-1, dtype=None: real(x, dim=dim)


def tables(inv_freq, position_ids, scale):
    import torch
    freqs = position_ids[:, :, None].double() * inv_freq.double()[None, None, :]
    emb = torch.cat((freqs, freqs), dim=-1)
    return emb.cos() * scale, emb.sin() * scale


def internlm2(folder):
    import torch
    sys.path.insert(0, str(pathlib.Path(folder).resolve().parent))
    package = pathlib.Path(folder).resolve().name
    modeling = importlib.import_module(package + ".modeling_internlm2")
    configuration = importlib.import_module(package + ".configuration_internlm2")
    widen(modeling, "InternLM2")

    def rotary(self, x, position_ids):
        # InternLM2DynamicNTKScalingRotaryEmbedding: the base grows once the sequence is longer than the context.
        length = int(position_ids.max()) + 1
        base = self.base
        if length > self.max_position_embeddings:
            base = base * ((self.scaling_factor * length / self.max_position_embeddings) - (self.scaling_factor - 1)) ** (self.dim / (self.dim - 2))
        inv = 1.0 / (base ** (torch.arange(0, self.dim, 2, dtype=torch.int64).float() / self.dim))
        # The file's own forward, at float32, agrees.
        cos, sin = original(self, x.float(), position_ids)
        mine = tables(inv, position_ids, 1.0)
        assert torch.allclose(cos.double(), mine[0], atol=2e-6) and torch.allclose(sin.double(), mine[1], atol=2e-6)
        return mine

    kind = modeling.InternLM2DynamicNTKScalingRotaryEmbedding
    original = kind.forward
    kind.forward = rotary
    config = dict(model_type="internlm2", architectures=["InternLM2ForCausalLM"], vocab_size=64, hidden_size=32, intermediate_size=48,
                  num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=8, rms_norm_eps=1e-5,
                  rope_theta=1000000, rope_scaling={"type": "dynamic", "factor": 2.0}, bias=False, hidden_act="silu", tie_word_embeddings=False)
    built = configuration.InternLM2Config(**{k: v for k, v in config.items() if k not in ("model_type", "architectures")}, attn_implementation="eager")
    built.rope_scaling = config["rope_scaling"]
    built.rope_theta = config["rope_theta"]
    torch.manual_seed(41)
    return config, modeling.InternLM2ForCausalLM(built)


def phi3():
    import torch
    import transformers.models.phi3.modeling_phi3 as modeling
    from transformers import Phi3Config
    widen(modeling, "Phi3")
    config = dict(model_type="phi3", architectures=["Phi3ForCausalLM"], vocab_size=64, hidden_size=32, intermediate_size=48,
                  num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=32,
                  original_max_position_embeddings=8, rms_norm_eps=1e-5, rope_theta=10000.0,
                  rope_scaling={"type": "longrope", "short_factor": [1.0, 1.05, 1.3, 1.7], "long_factor": [1.1, 2.0, 6.5, 19.0]},
                  sliding_window=32, attention_dropout=0.0, hidden_act="silu", tie_word_embeddings=False)
    original = modeling.Phi3RotaryEmbedding.forward

    def rotary(self, x, position_ids):
        cos, sin = original(self, x.float(), position_ids)
        mine = tables(self.inv_freq, position_ids, self.attention_scaling)
        assert torch.allclose(cos.double(), mine[0], atol=2e-6) and torch.allclose(sin.double(), mine[1], atol=2e-6)
        return mine

    modeling.Phi3RotaryEmbedding.forward = rotary
    built = Phi3Config(**{k: v for k, v in config.items() if k not in ("model_type", "architectures", "rope_scaling", "rope_theta")},
                       rope_parameters={"rope_type": "longrope", "rope_theta": 10000.0, "original_max_position_embeddings": 8,
                                        "short_factor": config["rope_scaling"]["short_factor"], "long_factor": config["rope_scaling"]["long_factor"]},
                       pad_token_id=0, bos_token_id=1, eos_token_id=2, attn_implementation="eager")
    torch.manual_seed(43)
    model = modeling.Phi3ForCausalLM(built)
    return config, model


def case(config, model):
    import torch
    model = model.double().eval()
    with torch.no_grad():  # unit norms would hide a missing weight
        for name, p in model.named_parameters():
            p.copy_(1 + 0.1 * torch.randn_like(p) if "norm" in name else 0.3 * torch.randn_like(p))
    out = {"config": config, "state": {k: v.detach().flatten().tolist() for k, v in model.state_dict().items() if "inv_freq" not in k}}

    def logits(ids):
        t = torch.tensor([ids])
        return model(input_ids=t, attention_mask=torch.ones_like(t), position_ids=torch.arange(len(ids))[None], use_cache=False).logits

    with torch.no_grad():
        out["short"] = logits(SHORT).flatten().tolist()
    long = logits(LONG)
    loss = torch.nn.functional.cross_entropy(long[0, :-1], torch.tensor(LONG[1:]))
    loss.backward()
    out["long"] = long.detach().flatten().tolist()
    out["loss"] = loss.item()
    out["gradients"] = {k: p.grad.flatten().tolist() for k, p in model.named_parameters()}
    return out


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("internlm2", help="the folder with InternLM's two files")
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    import torch
    torch.set_default_dtype(torch.float64)
    result = {"short_ids": SHORT, "long_ids": LONG, "internlm2": case(*internlm2(args.internlm2)), "phi3": case(*phi3())}
    losses = [result[k]["loss"] for k in ("internlm2", "phi3")]
    if args.write:
        FIXTURE.write_text(json.dumps(result), encoding="utf-8", newline="\n")
        print("wrote", losses)
        return
    stored = json.loads(FIXTURE.read_text(encoding="utf-8"))
    same = all(abs(stored[k]["loss"] - loss) < 1e-12 for k, loss in zip(("internlm2", "phi3"), losses))
    print("fixture matches" if same else "fixture differs", losses)
    sys.exit(0 if same else 1)


if __name__ == "__main__":
    main()
