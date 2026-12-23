"""Qwen2-VL reference: Hugging Face's Qwen2VLForConditionalGeneration with small random weights, in float64 on CPU.

Records, with tensor names as in Qwen/Qwen2-VL-7B-Instruct:
- for 8-bit images of several shapes the patches of Qwen2VLImageProcessorPil and the merged visual tokens;
- the published chat template on a conversation with two images, and the greedy answer to it;
- the scores of the first answer token, the answer loss and one SGD step of every weight (lr 0.1, norm clipped at 1).
Attention, normalization and rotary tables run in float64 instead of the float32 the classes fix.
Default: verify; --write: regenerate tests/AiDotNet.Tests/NeuralNetworks/ReferenceData/qwen2_vl_reference.json.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
FIXTURE = "tests/AiDotNet.Tests/NeuralNetworks/ReferenceData/qwen2_vl_reference.json"
PATCH, VISION, WIDTH, MIN_PIXELS, MAX_PIXELS = 4, 16, 24, 256, 1600
IMAGES = [(30, 41), (30, 41), (44, 27), (9, 11), (12, 80), (70, 66), (32, 32), (20, 28)]
SPECIAL = ["<unk>", "<|im_start|>", "<|im_end|>", "<|endoftext|>", "<|vision_start|>", "<|vision_end|>", "<|image_pad|>", "<|video_pad|>", "\n"]
VOCABULARY = SPECIAL + [chr(c) for c in range(32, 127)]
ANSWERS = [[40, 41, 42, 2], [50, 2, -100, -100]]
# chat_template.json of Qwen/Qwen2-VL-7B-Instruct
TEMPLATE = (
    "{% set image_count = namespace(value=0) %}{% set video_count = namespace(value=0) %}{% for message in messages %}"
    "{% if loop.first and message['role'] != 'system' %}<|im_start|>system\nYou are a helpful assistant.<|im_end|>\n{% endif %}"
    "<|im_start|>{{ message['role'] }}\n{% if message['content'] is string %}{{ message['content'] }}<|im_end|>\n{% else %}"
    "{% for content in message['content'] %}{% if content['type'] == 'image' or 'image' in content or 'image_url' in content %}"
    "{% set image_count.value = image_count.value + 1 %}{% if add_vision_id %}Picture {{ image_count.value }}: {% endif %}"
    "<|vision_start|><|image_pad|><|vision_end|>{% elif content['type'] == 'video' or 'video' in content %}"
    "{% set video_count.value = video_count.value + 1 %}{% if add_vision_id %}Video {{ video_count.value }}: {% endif %}"
    "<|vision_start|><|video_pad|><|vision_end|>{% elif 'text' in content %}{{ content['text'] }}{% endif %}{% endfor %}<|im_end|>\n"
    "{% endif %}{% endfor %}{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")


def encode(text):
    ids, i = [], 0
    while i < len(text):
        special = next((s for s in SPECIAL if text.startswith(s, i)), None)
        token = special or text[i]
        ids.append(VOCABULARY.index(token))
        i += len(token)
    return ids


def patch_float64():
    import torch
    from transformers.models.qwen2_vl import modeling_qwen2_vl as qwen
    original = torch.nn.functional.softmax
    torch.nn.functional.softmax = lambda input, dim=None, dtype=None, **_: original(input, dim=dim)

    def norm(self, x):
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)

    def vision_rotary(q, k, cos, sin):
        cos, sin = cos.unsqueeze(-2), sin.unsqueeze(-2)
        return q * cos + qwen.rotate_half(q) * sin, k * cos + qwen.rotate_half(k) * sin

    def tables(size, theta, recompose):
        def forward(self, x, position_ids):
            if recompose == "text":
                position_ids = position_ids.expand(3, -1, -1)
            frequency = 1.0 / theta(self.config) ** (torch.arange(0, size(self.config), 2).double() / size(self.config))
            angle = position_ids[..., None].double() * frequency
            return self.recomposition_frequencies(angle.cos()), self.recomposition_frequencies(angle.sin())
        return forward

    qwen.Qwen2VLRMSNorm.forward = norm
    qwen.apply_rotary_pos_emb_vision = vision_rotary
    qwen.Qwen2VLRotaryEmbedding.forward = tables(
        lambda c: c.hidden_size // c.num_attention_heads, lambda c: c.rope_parameters["rope_theta"], "text")
    qwen.Qwen2VLVisionRotaryEmbedding.forward = tables(
        lambda c: c.embed_dim // c.num_heads // 2, lambda c: c.rope_parameters["rope_theta"], "vision")


def published(name):
    """The name a tensor has in the published files."""
    if name == "lm_head.weight":
        return name
    name = name.removeprefix("model.")
    return name if name.startswith("visual.") else "model." + name.removeprefix("language_model.")


def compute():
    import jinja2
    import numpy
    import torch
    from transformers import Qwen2VLConfig, Qwen2VLForConditionalGeneration
    from transformers.models.qwen2_vl.image_processing_pil_qwen2_vl import Qwen2VLImageProcessorPil
    torch.set_default_dtype(torch.float64)
    patch_float64()
    torch.manual_seed(17)
    config = Qwen2VLConfig(
        vision_config={"depth": 2, "embed_dim": VISION, "hidden_size": WIDTH, "num_heads": 2, "mlp_ratio": 2, "patch_size": PATCH,
                       "spatial_merge_size": 2, "temporal_patch_size": 2, "in_channels": 3},
        text_config={"vocab_size": len(VOCABULARY), "hidden_size": WIDTH, "intermediate_size": 20, "num_hidden_layers": 2,
                     "num_attention_heads": 2, "num_key_value_heads": 1, "max_position_embeddings": 1024, "rms_norm_eps": 1e-6,
                     "rope_parameters": {"rope_type": "default", "rope_theta": 500.0, "mrope_section": [2, 2, 2]}},
        image_token_id=VOCABULARY.index("<|image_pad|>"), video_token_id=VOCABULARY.index("<|video_pad|>"),
        vision_start_token_id=VOCABULARY.index("<|vision_start|>"), vision_end_token_id=VOCABULARY.index("<|vision_end|>"),
        tie_word_embeddings=False)
    config._attn_implementation = "eager"
    model = Qwen2VLForConditionalGeneration(config).double().eval()
    with torch.no_grad():  # unit norms, zero biases and tiny embeddings would hide wiring mistakes
        for name, p in model.named_parameters():
            if name.endswith("bias"):
                p.copy_(0.05 * torch.randn_like(p))
            elif "norm" in name or "ln_q" in name:
                p.copy_(1 + 0.1 * torch.randn_like(p))
            elif "language_model" in name or "lm_head" in name:
                p.copy_(0.4 * torch.randn_like(p))

    def record():
        return {published(k): v.detach().flatten().tolist() for k, v in model.named_parameters()}

    processor = Qwen2VLImageProcessorPil(size={"shortest_edge": MIN_PIXELS, "longest_edge": MAX_PIXELS}, patch_size=PATCH)
    generator = numpy.random.default_rng(5)
    images = [generator.integers(0, 256, (3, h, w), dtype=numpy.uint8) for h, w in IMAGES]

    mean, std = (torch.tensor(v).view(3, 1, 1, 1) for v in (processor.image_mean, processor.image_std))

    def process(image):
        """The patches normalized, the grid, and the patches as bytes; the processor's float32 arithmetic is redone in float64."""
        done = processor([image], input_data_format="channels_first", return_tensors="np")
        values = torch.tensor(numpy.asarray(done["pixel_values"], dtype=numpy.float64)).reshape(-1, 3, 2, PATCH, PATCH)
        values = (values * std + mean) * 255
        assert (values - values.round()).abs().max() < 1e-3
        values = values.round()
        return ((values / 255 - mean) / std).flatten(1), torch.tensor(numpy.asarray(done["image_grid_thw"])), values.int()

    def visual(image):
        pixels, grid, _ = process(image)
        return model.model.visual(pixels, grid_thw=grid).pooler_output

    def logits(ids, chosen):
        """The scores after `ids`, in which each image token is widened to its image's visual tokens."""
        parts = [process(image) for image in chosen]
        ids = torch.tensor([ids])
        return model(input_ids=ids, pixel_values=torch.cat([p for p, _, _ in parts]), image_grid_thw=torch.cat([g for _, g, _ in parts]),
                     mm_token_type_ids=(ids == VOCABULARY.index("<|image_pad|>")).int()).logits[0]

    def widen(ids, counts):
        counts, result = iter(counts), []
        for i in ids:
            result += [i] * (next(counts) if i == VOCABULARY.index("<|image_pad|>") else 1)
        return result

    cases = []
    with torch.no_grad():
        for image in images:
            cases.append({"shape": list(image.shape), "pixels": image.flatten().tolist(),
                          "grid": process(image)[1][0].tolist(), "patches": process(image)[2][:, :, 0].flatten().tolist(), "features": visual(image).flatten().tolist()})
    counts = [len(c["features"]) // WIDTH for c in cases]

    turns = [("system", ["Be brief."]), ("user", [1, "What is\nthis? "]), ("assistant", ["A cat."]), ("user", ["Both: ", 2, 4, "same?"])]
    messages = [{"role": role, "content": [{"type": "text", "text": p} if isinstance(p, str) else {"type": "image"} for p in parts]}
                for role, parts in turns]
    prompt = jinja2.Environment(trim_blocks=True, lstrip_blocks=True).from_string(TEMPLATE).render(messages=messages, add_generation_prompt=True)
    ids, answer = widen(encode(prompt), [counts[1], counts[2], counts[4]]), []
    with torch.no_grad():
        for _ in range(8):
            answer.append(int(logits(ids + answer, [images[1], images[2], images[4]])[-1].argmax()))

    image_token = [VOCABULARY.index("<|image_pad|>")]
    # An image alone as the question, then the answer.
    alone = "".join("<|im_start|>" + t for t in ("system\nYou are a helpful assistant.<|im_end|>\n",
                                                 "user\n<|vision_start|><|image_pad|><|vision_end|><|im_end|>\n", "assistant\n"))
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
        bare = logits(image_token * counts[0], [images[0]])[-1]
    state, shapes = record(), {published(k): list(v.shape) for k, v in model.named_parameters()}
    loss = answer_loss()
    loss.backward()
    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
    with torch.no_grad():
        for p in model.parameters():
            if p.grad is not None:
                p -= 0.1 * p.grad
        after = answer_loss()
    return {
        "config": {
            "model_type": "qwen2_vl", "num_attention_heads": 2, "num_key_value_heads": 1, "num_hidden_layers": 2, "rope_theta": 500.0,
            "rms_norm_eps": 1e-6, "tie_word_embeddings": False, "rope_scaling": {"type": "mrope", "mrope_section": [2, 2, 2]},
            "vision_config": {"depth": 2, "embed_dim": VISION, "num_heads": 2, "patch_size": PATCH, "spatial_merge_size": 2,
                              "temporal_patch_size": 2}},
        "images": cases, "prompt": prompt, "answer": "".join(VOCABULARY[i] for i in answer if i >= len(SPECIAL) - 1).strip(),
        "answers": ANSWERS, "logits": first.flatten().tolist(), "bare_logits": bare.tolist(), "loss": loss.item(),
        "loss_after": after.item(), "shapes": shapes, "state": state, "updated": record(),
    }


def main():
    from text_conditioner_reference import differs
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    write = parser.parse_args().write
    result = compute()
    if write:
        with open(FIXTURE, "w", encoding="utf-8", newline="\n") as file:
            json.dump(result, file)
            file.write("\n")
        return 0
    with open(FIXTURE, encoding="utf-8") as file:
        return 1 if differs(json.load(file), result) else 0


if __name__ == "__main__":
    sys.exit(main())
