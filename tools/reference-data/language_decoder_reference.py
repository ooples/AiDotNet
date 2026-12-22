"""Language decoder references: Hugging Face transformers (and diffusers' ChatGLM3), run in float64 on CPU.

Small random models over the same ids, one padded on the left and one on the right, state dicts recorded:
  llama         LlamaForCausalLM, fewer key/value heads
  llama_biased  attention_bias and mlp_bias on, a head size that is not hidden / heads
  mistral       MistralForCausalLM, a sliding window of 3 in every layer
  qwen2         Qwen2ForCausalLM, a sliding window of 3 from the second layer on
  gemma         GemmaForCausalLM, head size not hidden / heads, one key/value head, tied embeddings
  qwen2_text, gemma_text, chatglm3_text   the decoder without its head, as the text conditioners use it

The language models record their logits, those of cached generation (a prompt, then one token at a time), and one SGD step
(lr 0.05) on mean((logits - target)^2). The text encoders record the outputs without and with an attention mask (real
tokens only; what a padded position sees differs and is never read), the last position, and a step on
mean((output - target)^2) + mean(last position^2). A step is the loss, every gradient, every updated weight, the loss after.
transformers softmaxes attention and computes RMSNorm in float32 even in a float64 model; both are patched to float64.
Default: verify; --write: regenerate tests/AiDotNet.Tests/NeuralNetworks/ReferenceData/language_decoder_reference.json.
"""
import argparse
import json
import sys

from text_conditioner_reference import LEARNING_RATE, differs, flat, randomize

FIXTURE = "tests/AiDotNet.Tests/NeuralNetworks/ReferenceData/language_decoder_reference.json"


def patch_float64():
    import torch
    # Newer torch has no TorchScript, which diffusers' ChatGLM still asks for; its function runs the same unscripted.
    if not hasattr(torch.jit, "script"):
        torch.jit.script = lambda function: function
    from diffusers.pipelines.kolors import text_encoder as chatglm
    from transformers.models.gemma import modeling_gemma as gemma
    from transformers.models.llama import modeling_llama as llama
    from transformers.models.mistral import modeling_mistral as mistral
    from transformers.models.qwen2 import modeling_qwen2 as qwen2

    original = torch.nn.functional.softmax
    torch.nn.functional.softmax = lambda input, dim=None, dtype=None, **_: original(input, dim=dim)

    def norm(epsilon, offset):
        def forward(self, x):
            return (offset + self.weight) * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + getattr(self, epsilon))
        return forward

    llama.LlamaRMSNorm.forward = norm("variance_epsilon", 0)
    mistral.MistralRMSNorm.forward = norm("variance_epsilon", 0)
    qwen2.Qwen2RMSNorm.forward = norm("variance_epsilon", 0)
    gemma.GemmaRMSNorm.forward = norm("eps", 1)
    chatglm.RMSNorm.forward = norm("eps", 0)

    # The rotary tables are built in float32 as well.
    def rotary(self, x, position_ids, **_):
        c = self.config
        size = getattr(c, "head_dim", None) or c.hidden_size // c.num_attention_heads
        frequency = 1.0 / c.rope_parameters["rope_theta"] ** (torch.arange(0, size, 2).double() / size)
        angle = position_ids[:, :, None].double() * frequency
        angle = torch.cat((angle, angle), dim=-1)
        return angle.cos(), angle.sin()

    for cls in (llama.LlamaRotaryEmbedding, mistral.MistralRotaryEmbedding, qwen2.Qwen2RotaryEmbedding, gemma.GemmaRotaryEmbedding):
        cls.forward = rotary

    def glm_rotary(self, max_seq_len, offset=0):
        theta = 1.0 / 10000 ** (torch.arange(0, self.dim, 2).double() / self.dim)
        angle = torch.outer(torch.arange(max_seq_len).double(), theta)
        return torch.stack((angle.cos(), angle.sin()), dim=-1)

    chatglm.RotaryEmbedding.forward = glm_rotary


def record(model, ids, mask, encode, config, pools, masked):
    import torch
    generator = torch.Generator().manual_seed(31)
    state = {k: v for k, v in model.state_dict().items() if "inv_freq" not in k}
    # ChatGLM's class keeps the language model's head beside the decoder; nothing here runs it.
    names = [name for name, _ in model.named_parameters() if "output_layer" not in name]
    state = {k: v for k, v in state.items() if k in names}
    result = {"state": {k: flat(v) for k, v in state.items()}, "shapes": {k: list(v.shape) for k, v in state.items()},
              "config": config, "ids": ids.flatten().tolist(), "shape": list(ids.shape), "mask": mask.flatten().tolist()}
    with torch.no_grad():
        output = encode(ids, None)
        result["output"] = flat(output)
        if masked:
            result["masked"] = flat(encode(ids, mask) * mask[:, :, None])
        if pools:
            result["pooled"] = flat(output[:, -1])
    target = torch.randn(output.shape, generator=generator)
    result["target"] = flat(target)

    def loss_of():
        output = encode(ids, None)
        loss = ((output - target) ** 2).mean()
        return loss + (output[:, -1] ** 2).mean() if pools else loss

    model.zero_grad()
    loss = loss_of()
    loss.backward()
    gradients, updated = {}, {}
    with torch.no_grad():
        for name, p in model.named_parameters():
            if name not in names:
                continue
            gradients[name] = flat(p.grad)
            p -= LEARNING_RATE * p.grad
            updated[name] = flat(p)
        result.update(loss=loss.item(), gradients=gradients, updated=updated, loss_after=loss_of().item())
    return result


def cached_logits(model, ids, prompt):
    """The first row's last-position logits after the prompt and after each later token."""
    import torch
    steps = []
    with torch.no_grad():
        output = model(input_ids=ids[:1, :prompt], use_cache=True)
        steps.append(output.logits[0, -1])
        for i in range(prompt, ids.shape[1]):
            output = model(input_ids=ids[:1, i:i + 1], past_key_values=output.past_key_values, use_cache=True)
            steps.append(output.logits[0, -1])
    return flat(torch.stack(steps))


def compute():
    import torch
    import transformers as hf
    torch.set_default_dtype(torch.float64)
    torch.set_num_threads(4)
    patch_float64()
    from diffusers.pipelines.kolors.text_encoder import ChatGLMConfig, ChatGLMModel
    generator = torch.Generator().manual_seed(37)
    ids = torch.tensor([[0, 0, 14, 3, 7, 15, 9], [4, 5, 9, 2, 6, 0, 0]])
    mask = torch.tensor([[0, 0, 1, 1, 1, 1, 1], [1, 1, 1, 1, 1, 0, 0]])
    common = dict(vocab_size=16, hidden_size=12, intermediate_size=20, num_hidden_layers=2, max_position_embeddings=32)
    qwen = dict(common, num_attention_heads=3, num_key_value_heads=1, rms_norm_eps=1e-3, hidden_act="silu",
                use_sliding_window=True, sliding_window=3, max_window_layers=1, tie_word_embeddings=False)
    gemma = dict(common, num_attention_heads=2, num_key_value_heads=1, head_dim=8, rms_norm_eps=1e-6, tie_word_embeddings=True)
    cases = {
        "llama": ("Llama", dict(common, num_attention_heads=6, num_key_value_heads=2, rms_norm_eps=1e-5, hidden_act="silu", tie_word_embeddings=False), 500.0),
        "llama_biased": ("Llama", dict(common, num_attention_heads=2, num_key_value_heads=2, head_dim=8, rms_norm_eps=1e-6, hidden_act="silu",
                                       attention_bias=True, mlp_bias=True, tie_word_embeddings=False), 10000.0),
        "mistral": ("Mistral", dict(common, num_attention_heads=3, num_key_value_heads=1, rms_norm_eps=1e-5, hidden_act="silu",
                                    sliding_window=3, tie_word_embeddings=False), 10000.0),
        "qwen2": ("Qwen2", qwen, 1000000.0),
        "gemma": ("Gemma", gemma, 10000.0),
    }
    result = {}
    for name, (family, settings, theta) in cases.items():
        config = getattr(hf, family + "Config")(**settings, rope_parameters={"rope_type": "default", "rope_theta": theta},
                                                attn_implementation="eager")
        model = getattr(hf, family + "ForCausalLM")(config).double().eval()
        randomize(model, generator)
        if family == "Gemma":
            with torch.no_grad():
                for key, p in model.named_parameters():
                    if "norm" in key:
                        p -= 1
        # config.json as published: transformers' own names, with the older top-level rope_theta.
        published = dict(settings, rope_theta=theta, model_type=family.lower(), architectures=[family + "ForCausalLM"])
        if family == "Gemma":
            published["hidden_act"] = "gelu"
        logits = cached_logits(model, ids[1:], 4)
        for text in (False, True) if name in ("qwen2", "gemma") else (False,):
            module = model.model if text else model
            weights = {k: v.clone() for k, v in model.state_dict().items()}

            def encode(i, m, module=module, text=text):
                output = module(input_ids=i, attention_mask=m)
                return output.last_hidden_state if text else output.logits

            entry = record(module, ids, mask, encode, published, text, text)
            if not text:
                entry.update(cached_logits=logits, prompt=4)
            result[name + ("_text" if text else "")] = entry
            model.load_state_dict(weights)

    settings = dict(padded_vocab_size=16, hidden_size=12, ffn_hidden_size=20, num_layers=2, num_attention_heads=3, kv_channels=8,
                    multi_query_attention=True, multi_query_group_num=1, add_qkv_bias=True, original_rope=True, seq_length=32,
                    layernorm_epsilon=1e-5)
    model = ChatGLMModel(ChatGLMConfig(**settings), empty_init=False).double().eval()
    randomize(model, generator)
    glm_ids = torch.tensor([[0, 0, 14, 3, 7, 15, 9], [4, 5, 9, 2, 6, 8, 1]])
    glm_mask = (glm_ids != 0).long()

    def encode_glm(i, m):
        # ChatGLM's tokenizer puts padding at position 0 and counts the real tokens.
        positions = torch.arange(i.shape[1]).expand_as(i) if m is None else (m.cumsum(1) - 1).clamp(min=0)
        return model(input_ids=i, position_ids=positions, attention_mask=m).last_hidden_state.transpose(0, 1)

    entry = record(model, glm_ids, glm_mask, encode_glm, dict(settings, model_type="chatglm"), True, True)
    result["chatglm3_text"] = entry
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = compute()
    if args.write:
        with open(FIXTURE, "w", encoding="utf-8", newline="\n") as f:
            json.dump(result, f)
        print("wrote", {k: (v["loss"], v["loss_after"]) for k, v in result.items()})
        return
    with open(FIXTURE, encoding="utf-8") as f:
        bad = differs(json.load(f), result)
    print("fixture differs" if bad else "fixture matches")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
