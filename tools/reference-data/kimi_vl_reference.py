"""Kimi-VL reference: Moonshot AI's published vision tower, projector and image processor, and Hugging Face's
DeepseekV3ForCausalLM as the decoder (the published copy of it cannot train), with small random weights, in float64 on CPU.

Needs the code files of moonshotai/Kimi-VL-A3B-Instruct (MIT, parts Apache-2.0) in a directory:
modeling_kimi_vl.py, image_processing_kimi_vl.py, chat_template.jinja.

Records, with tensor names as in the published files:
- for 8-bit images of several shapes the patches and the visual tokens;
- the published chat template on a conversation with two images, and the greedy answer to it;
- the scores of the first answer token, the answer loss and one SGD step of every weight (lr 0.1, norm clipped at 1).
Default: verify; --write: regenerate tests/AiDotNet.Tests/NeuralNetworks/ReferenceData/kimi_vl_reference.json.
"""
import argparse
import ast
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
FIXTURE = "tests/AiDotNet.Tests/NeuralNetworks/ReferenceData/kimi_vl_reference.json"
PATCH, VISION, WIDTH, PATCH_LIMIT = 4, 16, 24, 48
EXPERTS, EXPERT_WIDTH = 5, 7
IMAGES = [(30, 41), (30, 41), (44, 27), (9, 11), (12, 80), (16, 16), (20, 28)]
SPECIAL = ["<unk>", "[EOS]", "<|im_end|>", "<|im_user|>", "<|im_assistant|>", "<|im_system|>", "<|im_middle|>", "<|media_start|>",
           "<|media_content|>", "<|media_end|>", "<|media_pad|>", "\n"]
VOCABULARY = SPECIAL + [chr(c) for c in range(32, 127)]
PAD, ENDS = VOCABULARY.index("<|media_pad|>"), (1, 2)
ANSWERS = [[40, 41, 42, 2], [50, 2, -100, -100]]
VISION_CODE = ["sdpa_attention", "_apply_rope_input_validation", "apply_rope", "Learnable2DInterpPosEmb", "MoonVisionPatchEmbed", "Rope2DPosEmb",
               "MLP2", "MoonVitEncoderLayer", "MoonVitEncoder", "patch_merger", "KimiVLMultiModalProjector"]


def encode(text):
    ids, i = [], 0
    while i < len(text):
        special = next((s for s in SPECIAL if text.startswith(s, i)), None)
        token = special or text[i]
        ids.append(VOCABULARY.index(token))
        i += len(token)
    return ids


def published_code(path, names, namespace):
    """Runs the named classes and functions of a published file, without the imports it does not need."""
    with open(path, encoding="utf-8") as file:
        tree = ast.parse(file.read())
    chosen = [n for n in tree.body if getattr(n, "name", None) in names]
    assert len(chosen) == len(names), path
    exec(compile(ast.Module(body=chosen, type_ignores=[]), path, "exec"), namespace)
    return namespace


def compute(directory):
    import collections.abc
    import copy
    import math
    import typing

    import jinja2
    import numpy
    import torch
    from PIL import Image
    from torchvision.transforms import functional as TF
    from transformers import DeepseekV3Config, DeepseekV3ForCausalLM
    from transformers.activations import GELUActivation, GELUTanh

    torch.set_default_dtype(torch.float64)
    # Both sources compute norms, softmax, router and rotary tables in float32, whatever the weights are: here in float64.
    torch.float32 = torch.float = torch.float64
    torch.complex64 = torch.complex128
    torch.Tensor.float = torch.Tensor.double
    torch.manual_seed(17)

    names = {"torch": torch, "nn": torch.nn, "F": torch.nn.functional, "math": math, "deepcopy": copy.deepcopy, "GELUActivation": GELUActivation,
             "Sequence": collections.abc.Sequence, "KimiVLConfig": object, "np": numpy, "Image": Image, "TF": TF,
             "BaseImageProcessor": object, "ImageInput": object, "TensorType": object, "BatchFeature": object,
             "OPENAI_DATASET_MEAN": None, "OPENAI_DATASET_STD": None}
    names.update({n: getattr(typing, n) for n in ("Optional", "Union", "List", "Tuple")})
    code = published_code(os.path.join(directory, "modeling_kimi_vl.py"), VISION_CODE, names)
    code["VL_VISION_ATTENTION_FUNCTIONS"] = {"sdpa": code["sdpa_attention"]}
    published_code(os.path.join(directory, "image_processing_kimi_vl.py"), ["KimiVLImageProcessor"], names)

    class Vision(torch.nn.Module):
        """MoonVitPretrainedModel's parts, put together as its __init__ and forward do."""

        def __init__(self):
            super().__init__()
            self.patch_embed = code["MoonVisionPatchEmbed"](out_dim=VISION, patch_size=PATCH, pos_emb_height=4, pos_emb_width=4)
            self.encoder = code["MoonVitEncoder"](hidden_dim=VISION, num_layers=2, block_cfg={
                "num_heads": 2, "hidden_dim": VISION, "mlp_dim": 20, "activation": GELUTanh(), "attn_bias": True, "attn_implementation": "sdpa"})

        def forward(self, pixels, grid):
            return code["patch_merger"](self.encoder(self.patch_embed(pixels, grid), grid), grid, merge_kernel_size=[2, 2])

    decoder = DeepseekV3Config(
        vocab_size=len(VOCABULARY), hidden_size=WIDTH, intermediate_size=20, moe_intermediate_size=EXPERT_WIDTH, num_hidden_layers=3,
        num_attention_heads=2, num_key_value_heads=2, n_shared_experts=2, n_routed_experts=EXPERTS, routed_scaling_factor=2.446,
        kv_lora_rank=10, q_lora_rank=None, qk_rope_head_dim=4, v_head_dim=5, qk_nope_head_dim=6, n_group=1, topk_group=1,
        num_experts_per_tok=2, first_k_dense_replace=1, norm_topk_prob=True, max_position_embeddings=1024, rms_norm_eps=1e-5,
        rope_parameters={"rope_type": "default", "rope_theta": 500.0}, attention_bias=False, tie_word_embeddings=False)
    decoder._attn_implementation = decoder._experts_implementation = "eager"
    configured = {
        "model_type": "kimi_vl", "vision_config": {"patch_size": PATCH, "num_attention_heads": 2, "num_hidden_layers": 2, "hidden_size": VISION,
                                                   "merge_kernel_size": [2, 2]},
        "text_config": {"num_attention_heads": 2, "num_hidden_layers": 3, "rope_theta": 500.0, "kv_lora_rank": 10,
                        "qk_nope_head_dim": 6, "qk_rope_head_dim": 4, "v_head_dim": 5, "n_routed_experts": EXPERTS, "n_shared_experts": 2,
                        "num_experts_per_tok": 2, "routed_scaling_factor": 2.446, "first_k_dense_replace": 1, "rms_norm_eps": 1e-5, "n_group": 1}}

    class Sizes:
        def __init__(self, **values):
            self.__dict__.update(values)

    model = torch.nn.Module()
    model.vision_tower = Vision()
    model.multi_modal_projector = code["KimiVLMultiModalProjector"](
        Sizes(vision_config=Sizes(hidden_size=VISION, merge_kernel_size=[2, 2]), text_config=Sizes(hidden_size=WIDTH)))
    model.language_model = DeepseekV3ForCausalLM(decoder)
    model.double().eval()
    with torch.no_grad():  # unit norms, zero biases and tiny embeddings would hide wiring mistakes
        for name, p in model.named_parameters():
            if name.endswith("bias"):
                p.copy_(0.05 * torch.randn_like(p))
            elif "norm" in name:
                p.copy_(1 + 0.1 * torch.randn_like(p))
            else:
                p.copy_(0.4 * torch.randn_like(p))
        for layer in model.language_model.model.layers[1:]:
            layer.mlp.gate.e_score_correction_bias.copy_(0.5 * torch.randn(EXPERTS))

    def record():
        """The weights by their published names, where every expert has matrices of its own."""
        state = {}
        for name, value in model.state_dict().items():
            if name.endswith("experts.gate_up_proj"):
                for e in range(EXPERTS):
                    for part, half in zip(("gate_proj", "up_proj"), value[e].chunk(2, dim=0)):
                        state[name.replace("gate_up_proj", f"{e}.{part}.weight")] = half
            elif name.endswith("experts.down_proj"):
                for e in range(EXPERTS):
                    state[name.replace("down_proj", f"{e}.down_proj.weight")] = value[e]
            else:
                state[name] = value
        return {k: v.detach().clone() for k, v in state.items()}

    processor = object.__new__(names["KimiVLImageProcessor"])  # its __init__ only stores these values
    processor.in_token_limit, processor.patch_size, processor.pad_input = PATCH_LIMIT, PATCH, True
    processor.image_mean, processor.image_std, processor.merge_kernel_size = [0.5] * 3, [0.5] * 3, [2, 2]
    generator = numpy.random.default_rng(5)
    images = [generator.integers(0, 256, (3, h, w), dtype=numpy.uint8) for h, w in IMAGES]

    def process(image):
        patches, grid = processor._preprocess(Image.fromarray(image.transpose(1, 2, 0), "RGB"))
        return patches.double(), torch.tensor([grid])

    def visual(image):
        return model.multi_modal_projector(model.vision_tower(*process(image)))

    def logits(ids, chosen):
        """The scores after `ids`, in which each image token is widened to its image's visual tokens."""
        ids = torch.tensor([ids])
        embeddings = model.language_model.get_input_embeddings()(ids)
        embeddings = embeddings.masked_scatter((ids == PAD)[..., None], torch.cat([visual(image) for image in chosen]))
        return model.language_model(inputs_embeds=embeddings, use_cache=False).logits[0]

    def widen(ids, counts):
        counts, result = iter(counts), []
        for i in ids:
            result += [i] * (next(counts) if i == PAD else 1)
        return result

    cases = []
    with torch.no_grad():
        for image in images:
            patches, grid = process(image)
            pixels = (patches * 0.5 + 0.5) * 255
            assert (pixels - pixels.round()).abs().max() < 1e-6
            cases.append({"shape": list(image.shape), "pixels": image.flatten().tolist(), "grid": grid[0].tolist(),
                          "patches": pixels.round().int().flatten().tolist(), "features": visual(image).flatten().tolist()})
    counts = [len(c["features"]) // WIDTH for c in cases]

    with open(os.path.join(directory, "chat_template.jinja"), encoding="utf-8") as file:
        template = jinja2.Environment(trim_blocks=True, lstrip_blocks=True).from_string(file.read())
    turns = [("user", [1, "What is\nthis? "]), ("assistant", ["A cat."]), ("user", ["Both: ", 2, 4, "same?"])]
    messages = [{"role": role, "content": [{"type": "text", "text": p} if isinstance(p, str) else {"type": "image"} for p in parts]}
                for role, parts in turns]
    prompt = template.render(messages=messages, add_generation_prompt=True)
    ids, answer = widen(encode(prompt), [counts[1], counts[2], counts[4]]), []
    with torch.no_grad():
        while len(answer) < 8 and not (answer and answer[-1] in ENDS):
            answer.append(int(logits(ids + answer, [images[1], images[2], images[4]])[-1].argmax()))

    # An image alone as the question, then the answer.
    alone = template.render(messages=[{"role": "user", "content": [{"type": "image"}]}], add_generation_prompt=True)
    question = widen(encode(alone), [counts[0]])

    def answer_loss():
        rows, labels = [], []
        for image, target in zip(images[:2], ANSWERS):
            target = [t for t in target if t >= 0]
            rows.append(logits(question + target[:-1], [image])[-len(target):])
            labels += target
        return torch.nn.functional.cross_entropy(torch.cat(rows), torch.tensor(labels))

    with torch.no_grad():
        first = torch.stack([logits(question, [image])[-1] for image in images[:2]])
        bare = logits([PAD] * counts[0], [images[0]])[-1]
    before = record()
    loss = answer_loss()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    with torch.no_grad():
        for p in model.parameters():
            if p.grad is not None:
                p -= 0.1 * p.grad
        after = answer_loss()
    return {
        "config": configured, "images": cases, "prompt": prompt, "alone": alone,
        "answer": "".join(VOCABULARY[i] for i in answer if i >= len(SPECIAL) - 1).strip(), "answer_ids": answer,
        "answers": ANSWERS, "logits": first.flatten().tolist(), "bare_logits": bare.tolist(), "loss": loss.item(),
        "loss_after": after.item(), "shapes": {k: list(v.shape) for k, v in before.items()},
        "state": {k: v.flatten().tolist() for k, v in before.items()}, "updated": {k: v.flatten().tolist() for k, v in record().items()},
    }


def main():
    from text_conditioner_reference import differs
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kimi", required=True, help="the directory with the published code files")
    parser.add_argument("--write", action="store_true")
    arguments = parser.parse_args()
    result = compute(arguments.kimi)
    if arguments.write:
        with open(FIXTURE, "w", encoding="utf-8", newline="\n") as file:
            json.dump(result, file)
            file.write("\n")
        return 0
    with open(FIXTURE, encoding="utf-8") as file:
        return 1 if differs(json.load(file), result) else 0


if __name__ == "__main__":
    sys.exit(main())
