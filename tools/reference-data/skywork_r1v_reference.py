"""Skywork R1V and R1V2 reference: the published SkyworkChatModel with its vision transformer, conversation templates and image tiling,
and Hugging Face's Qwen2ForCausalLM as the decoder, with small random weights, in float64 on CPU.

Needs the code files of Skywork (MIT) in a directory:
modeling_skywork_chat.py, modeling_skywork_vit.py, utils.py (inference/ of github.com/SkyworkAI/Skywork-R1V),
r1v/conversation.py (of Skywork/Skywork-R1V-38B) and r1v2/conversation.py (of Skywork/Skywork-R1V2-38B).

Records, with tensor names as in the published files:
- for 8-bit images of several shapes the tiles and the visual tokens;
- for each model the published chat's prompt for a conversation with three images, and its greedy answer;
- the scores of the first answer token, the answer loss, and one SGD step (lr 0.1, norm clipped at 1) of the projector and of every weight.
Default: verify; --write: regenerate tests/AiDotNet.Tests/NeuralNetworks/ReferenceData/skywork_r1v_reference.json.
"""
import argparse
import ast
import contextlib
import io
import json
import os
import runpy
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
FIXTURE = "tests/AiDotNet.Tests/NeuralNetworks/ReferenceData/skywork_r1v_reference.json"
PATCH, TILE, VISION, WIDTH, MOST_TILES = 4, 16, 12, 24, 12
# The last two are square: the larger one is cut into more tiles than the smaller one.
IMAGES = [(30, 41), (30, 41), (44, 27), (9, 11), (12, 80), (20, 20), (40, 40)]
BEGIN, END, CONTEXT = "<｜begin▁of▁sentence｜>", "<｜end▁of▁sentence｜>", "<IMG_CONTEXT>"
SPECIAL = ["<unk>", BEGIN, END, "<｜User｜>", "<｜Assistant｜>", "<|im_start|>", "<|im_end|>", "<img>", "</img>", CONTEXT, "\n"]
VOCABULARY = SPECIAL + [chr(c) for c in range(32, 127)]
MODELS = {"r1v": END, "r1v2": "<|im_end|>"}
ANSWERS = [[40, 41, 42, 2], [50, 2, -100, -100]]


def encode(text):
    ids, i = [], 0
    while i < len(text):
        token = next((s for s in SPECIAL if text.startswith(s, i)), text[i])
        ids.append(VOCABULARY.index(token) if token in VOCABULARY else 0)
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
    import types
    import typing

    import numpy
    import torch
    import torch.utils.checkpoint
    import transformers
    from PIL import Image
    from torchvision import transforms
    from torchvision.transforms.functional import InterpolationMode
    from transformers import GenerationConfig, Qwen2Config, Qwen2ForCausalLM
    from transformers.activations import ACT2FN
    from transformers.modeling_outputs import BaseModelOutput, BaseModelOutputWithPooling, CausalLMOutputWithPast

    torch.set_default_dtype(torch.float64)
    # The published code computes its norms in float32, whatever the weights are: here in float64.
    torch.float32 = torch.float = torch.float64
    torch.Tensor.float = torch.Tensor.double
    torch.manual_seed(23)

    class Base(torch.nn.Module):
        """What the published classes use of transformers' PreTrainedModel."""

        def __init__(self, config):
            super().__init__()
            self.config = config

        device = torch.device("cpu")

    names = {"torch": torch, "nn": torch.nn, "F": torch.nn.functional, "ACT2FN": ACT2FN, "PreTrainedModel": Base, "transformers": transformers,
             "BaseModelOutput": BaseModelOutput, "BaseModelOutputWithPooling": BaseModelOutputWithPooling, "CausalLMOutputWithPast": CausalLMOutputWithPast,
             "GenerationConfig": GenerationConfig, "Qwen2ForCausalLM": Qwen2ForCausalLM, "LlamaForCausalLM": None, "SkyworkVisionConfig": object,
             "SkyworkChatConfig": object, "has_flash_attn": False, "logger": types.SimpleNamespace(info=lambda *_: None, warning=lambda *_: None),
             "Image": Image, "T": transforms, "InterpolationMode": InterpolationMode,
             "IMAGENET_MEAN": (0.485, 0.456, 0.406), "IMAGENET_STD": (0.229, 0.224, 0.225)}
    names.update({n: getattr(typing, n) for n in ("Optional", "Union", "List", "Tuple")})
    published_code(os.path.join(directory, "modeling_skywork_vit.py"), ["SkyworkRMSNorm"], names)
    names["NORM2FN"] = {"rms_norm": names["SkyworkRMSNorm"]}
    published_code(os.path.join(directory, "modeling_skywork_vit.py"), [
        "SkyworkVisionEmbeddings", "SkyworkAttention", "SkyworkMLP", "SkyworkVisionEncoderLayer", "SkyworkVisionEncoder", "SkyworkVisionModel"], names)
    published_code(os.path.join(directory, "utils.py"), ["build_transform", "find_closest_aspect_ratio", "dynamic_preprocess", "load_image"], names)
    templates = {m: runpy.run_path(os.path.join(directory, m, "conversation.py"))["get_conv_template"] for m in MODELS}
    current = ["r1v"]
    names["get_conv_template"] = lambda name: templates[current[0]](name)
    published_code(os.path.join(directory, "modeling_skywork_chat.py"), ["version_cmp", "SkyworkChatModel"], names)

    decoder = {"architectures": ["Qwen2ForCausalLM"], "model_type": "qwen2", "vocab_size": len(VOCABULARY), "hidden_size": WIDTH, "intermediate_size": 20,
               "num_hidden_layers": 2, "num_attention_heads": 4, "num_key_value_heads": 2, "max_position_embeddings": 1024, "rms_norm_eps": 1e-5,
               "hidden_act": "silu", "tie_word_embeddings": False, "use_sliding_window": False, "attention_dropout": 0.0}
    vision = {"hidden_size": VISION, "num_hidden_layers": 3, "num_attention_heads": 2, "intermediate_size": 20, "patch_size": PATCH, "image_size": TILE,
              "norm_type": "rms_norm", "layer_norm_eps": 1e-6, "qk_normalization": True, "qkv_bias": False, "drop_path_rate": 0.0, "dropout": 0.0,
              "attention_dropout": 0.0, "initializer_factor": 0.1, "hidden_act": "gelu"}
    configured = {"model_type": "skywork_chat", "force_image_size": TILE, "downsample_ratio": 0.5, "select_layer": -1, "ps_version": "v2",
                  "template": "skywork-r1v-chat", "vision_config": vision, "llm_config": {**decoder, "rope_theta": 500.0}}
    chat_config = types.SimpleNamespace(**{k: v for k, v in configured.items() if not isinstance(v, dict)})
    chat_config.use_return_dict = True
    chat_config.vision_config = types.SimpleNamespace(**vision, use_flash_attn=False, output_hidden_states=False, use_return_dict=True)
    chat_config.llm_config = Qwen2Config(**decoder, rope_parameters={"rope_type": "default", "rope_theta": 500.0},
                                         bos_token_id=None, eos_token_id=None, pad_token_id=None)
    chat_config.llm_config._attn_implementation = "eager"
    model = names["SkyworkChatModel"](chat_config).double().eval()
    with torch.no_grad():  # unit norms and zero biases would hide wiring mistakes
        for name, p in model.named_parameters():
            if name.endswith("bias"):
                p.copy_(0.05 * torch.randn_like(p))
            elif "norm" in name or name.startswith("mlp1.0.") or name.endswith((".ls1", ".ls2")):
                p.copy_(1 + 0.1 * torch.randn_like(p))
            else:
                p.copy_(0.4 * torch.randn_like(p))
    start = {k: v.detach().clone() for k, v in model.state_dict().items()}

    generator = numpy.random.default_rng(5)
    images = [generator.integers(0, 256, (3, h, w), dtype=numpy.uint8) for h, w in IMAGES]

    def tiles(image):
        file = io.BytesIO()
        Image.fromarray(image.transpose(1, 2, 0), "RGB").save(file, "PNG")
        return names["load_image"](file, input_size=TILE, max_num=MOST_TILES).double()

    pixels = [tiles(image) for image in images]
    mean, deviation = (torch.tensor(names[n])[:, None, None] for n in ("IMAGENET_MEAN", "IMAGENET_STD"))
    cases = []
    with torch.no_grad():
        for image, parts in zip(images, pixels):
            whole = (parts * deviation + mean) * 255
            assert (whole - whole.round()).abs().max() < 1e-4
            cases.append({"shape": list(image.shape), "pixels": image.flatten().tolist(), "tiles": len(parts),
                          "tile_pixels": whole.round().int().flatten().tolist(), "features": model.extract_feature(
                              ((whole.round() / 255) - mean) / deviation).flatten().tolist()})
    pixels = [((((p * deviation + mean) * 255).round() / 255) - mean) / deviation for p in pixels]

    class Tokenizer:
        """One token per character. The published R1V tokenizer adds the begin token; R1V2's adds nothing."""

        def __init__(self, begins):
            self.begins, self.text = begins, None

        def convert_tokens_to_ids(self, token):
            return VOCABULARY.index(token)

        def __call__(self, text, return_tensors):
            self.text = (BEGIN if self.begins else "") + text
            ids = torch.tensor([encode(self.text)])
            return {"input_ids": ids, "attention_mask": torch.ones_like(ids)}

        def batch_decode(self, sequences, skip_special_tokens):
            return ["".join(VOCABULARY[int(i)] for i in s if int(i) >= len(SPECIAL) - 1) for s in sequences]

    def collapsed(prompt):
        """The prompt with one image token for each image."""
        while CONTEXT + CONTEXT in prompt:
            prompt = prompt.replace(CONTEXT + CONTEXT, CONTEXT)
        return prompt

    def chat(which, name, question, chosen, history=None):
        current[0], tokenizer = name, Tokenizer(name == "r1v")
        model.conv_template = templates[name]("skywork-r1v-chat")
        model.system_message = model.conv_template.system_message
        asked = {}
        generate = model.language_model.generate

        def recorded(**arguments):
            asked["ids"] = generate(**arguments)
            return asked["ids"]
        model.language_model.generate = recorded
        with contextlib.redirect_stdout(io.StringIO()):
            answer = model.chat(tokenizer, torch.cat([which[i] for i in chosen]), question, dict(max_new_tokens=8, do_sample=False, repetition_penalty=1.05),
                                history=history, num_patches_list=[len(which[i]) for i in chosen])
        del model.language_model.generate
        return {"prompt": collapsed(tokenizer.text), "ids": encode(tokenizer.text), "answer": answer, "answer_ids": asked["ids"][0].tolist()}

    def logits(ids, chosen):
        ids = torch.tensor([ids])
        embeddings = model.language_model.get_input_embeddings()(ids)
        seen = torch.cat([model.extract_feature(pixels[i]).reshape(-1, WIDTH) for i in chosen])
        embeddings = embeddings.masked_scatter((ids == VOCABULARY.index(CONTEXT))[..., None], seen)
        return model.language_model(inputs_embeds=embeddings, use_cache=False).logits[0]

    def answer_loss(questions):
        rows, labels = [], []
        for i, (question, target) in enumerate(zip(questions, ANSWERS)):
            target = [t for t in target if t >= 0]
            rows.append(logits(question + target[:-1], [i])[-len(target):])
            labels += target
        return torch.nn.functional.cross_entropy(torch.cat(rows), torch.tensor(labels))

    def step(questions, trained):
        """One SGD step on the weights whose names `trained` accepts, from the starting weights."""
        model.load_state_dict(start)
        for name, p in model.named_parameters():
            p.requires_grad_(trained(name))
            p.grad = None
        loss = answer_loss(questions)
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.grad is not None], 1.0)
        with torch.no_grad():
            for p in model.parameters():
                if p.grad is not None:
                    p -= 0.1 * p.grad
            after = answer_loss(questions).item()
        updated = {k: v.detach().clone() for k, v in model.state_dict().items() if trained(k)}
        model.load_state_dict(start)
        return {"loss": loss.item(), "loss_after": after, "state": {k: v.flatten().tolist() for k, v in updated.items()}}

    result = {"config": configured, "images": cases, "answers": ANSWERS}
    for name in MODELS:
        result[name] = chat(pixels, name, "Both: <image>\n<image>\nsame?", [1, 2, 4], history=[("<image>\nWhat is\nthis? ", "A cat.")])
        # An image alone as the question: the published code writes a line break after it.
        questions = [chat(pixels, name, "<image>\n", [i])["ids"] for i in range(2)]
        with torch.no_grad():
            result[name]["logits"] = torch.stack([logits(q, [i])[-1] for i, q in enumerate(questions)]).flatten().tolist()
        if name == "r1v":
            result["projector_step"] = step(questions, lambda n: n.startswith("mlp1."))
            result["whole_step"] = step(questions, lambda n: True)
    result["shapes"] = {k: list(v.shape) for k, v in start.items()}
    result["state"] = {k: v.flatten().tolist() for k, v in start.items()}
    return result


def main():
    from text_conditioner_reference import differs
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skywork", required=True, help="the directory with the published code files")
    parser.add_argument("--write", action="store_true")
    arguments = parser.parse_args()
    result = compute(arguments.skywork)
    if arguments.write:
        with open(FIXTURE, "w", encoding="utf-8", newline="\n") as file:
            json.dump(result, file)
            file.write("\n")
        return 0
    with open(FIXTURE, encoding="utf-8") as file:
        return 1 if differs(json.load(file), result) else 0


if __name__ == "__main__":
    sys.exit(main())
