"""LLaVA-NeXT reference: Hugging Face's LlavaNextForConditionalGeneration with small random weights, in float64 on CPU.

Records, with tensor names as in llava-hf/llava-v1.6-mistral-7b-hf:
- for 8-bit images of several shapes the tiles of LlavaNextImageProcessorPil and the projected, packed visual tokens;
- the published chat template on a conversation with two images, and the greedy answer to it;
- the scores of the first answer token, the answer loss and one SGD step of every weight (lr 0.1, norm clipped at 1).
Attention, normalization and rotary tables run in float64 instead of the float32 the classes fix.
Default: verify; --write: regenerate tests/AiDotNet.Tests/NeuralNetworks/ReferenceData/llava_next_reference.json.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
FIXTURE = "tests/AiDotNet.Tests/NeuralNetworks/ReferenceData/llava_next_reference.json"
SIZE, PATCH, VISION, WIDTH = 28, 7, 8, 12
GRID = [[28, 56], [56, 28], [56, 56], [84, 28], [28, 84]]
IMAGES = [(30, 44), (30, 44), (44, 30), (28, 28), (15, 90), (101, 23), (56, 56), (40, 41)]
SPECIAL = ["<unk>", "<s>", "</s>", "<image>", "\n"]
VOCABULARY = SPECIAL + [chr(c) for c in range(32, 127)]
ANSWERS = [[40, 41, 42, 2], [50, 2, -100, -100]]
# chat_template.json of llava-hf/llava-v1.6-mistral-7b-hf
TEMPLATE = (
    "{% for message in messages %}{% if message['role'] == 'system' %}{{ '<<SYS>>\n' + message['content'][0]['text'] + "
    "'\n<</SYS>>\n\n' }}{% elif message['role'] == 'user' %}{{ '[INST] ' }}{% for content in message['content'] | "
    "selectattr('type', 'equalto', 'image') %}{{ '<image>\n' }}{% endfor %}{% for content in message['content'] | "
    "selectattr('type', 'equalto', 'text') %}{{ content['text'] }}{% endfor %}{{' [/INST]' }}{% elif message['role'] == "
    "'assistant' %}{{ ' ' + message['content'][0]['text'] + '</s> '}}{% endif %}{% endfor %}")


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
    import clip_vision_reference
    from transformers.models.mistral import modeling_mistral as mistral
    clip_vision_reference.patch_float64()
    original = torch.nn.functional.softmax
    torch.nn.functional.softmax = lambda input, dim=None, dtype=None, **_: original(input, dim=dim)

    def norm(self, x):
        return self.weight * x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.variance_epsilon)

    def rotary(self, x, position_ids, **_):
        c = self.config
        size = c.hidden_size // c.num_attention_heads
        frequency = 1.0 / c.rope_parameters["rope_theta"] ** (torch.arange(0, size, 2).double() / size)
        angle = position_ids[:, :, None].double() * frequency
        angle = torch.cat((angle, angle), dim=-1)
        return angle.cos(), angle.sin()

    mistral.MistralRMSNorm.forward = norm
    mistral.MistralRotaryEmbedding.forward = rotary


def published(name):
    """The name a tensor has in the published files."""
    if name == "lm_head.weight":
        return "language_model.lm_head.weight"
    name = name.removeprefix("model.")
    if name.startswith("language_model."):
        return "language_model.model." + name.removeprefix("language_model.")
    if name.startswith("vision_tower.") and not name.startswith("vision_tower.vision_model."):
        return "vision_tower.vision_model." + name.removeprefix("vision_tower.")
    return name


def compute():
    import jinja2
    import numpy
    import torch
    from transformers import CLIPVisionConfig, LlavaNextConfig, LlavaNextForConditionalGeneration, MistralConfig
    from transformers.models.llava_next.image_processing_pil_llava_next import LlavaNextImageProcessorPil
    torch.set_default_dtype(torch.float64)
    patch_float64()
    torch.manual_seed(17)
    config = LlavaNextConfig(
        vision_config=CLIPVisionConfig(hidden_size=VISION, intermediate_size=16, num_hidden_layers=3, num_attention_heads=2,
                                       image_size=SIZE, patch_size=PATCH, hidden_act="quick_gelu"),
        text_config=MistralConfig(vocab_size=len(VOCABULARY), hidden_size=WIDTH, intermediate_size=20, num_hidden_layers=2,
                                  num_attention_heads=6, num_key_value_heads=2, max_position_embeddings=1024, rms_norm_eps=1e-5,
                                  rope_theta=500.0, sliding_window=None),
        image_token_index=VOCABULARY.index("<image>"), image_grid_pinpoints=GRID, vision_feature_layer=-2, tie_word_embeddings=False)
    config._attn_implementation = "eager"
    model = LlavaNextForConditionalGeneration(config).double().eval()
    with torch.no_grad():  # unit norms, zero biases and tiny embeddings would hide wiring mistakes
        for name, p in model.named_parameters():
            if name.endswith("bias"):
                p.copy_(0.05 * torch.randn_like(p))
            elif "norm" in name:
                p.copy_(1 + 0.1 * torch.randn_like(p))
            elif "language_model" in name or "lm_head" in name:
                p.copy_(0.4 * torch.randn_like(p))

    def record():
        return {published(k): v.detach().flatten().tolist() for k, v in model.named_parameters()}

    processor = LlavaNextImageProcessorPil(size={"shortest_edge": SIZE}, crop_size={"height": SIZE, "width": SIZE}, image_grid_pinpoints=GRID)
    generator = numpy.random.default_rng(5)
    images = [generator.integers(0, 256, (3, h, w), dtype=numpy.uint8) for h, w in IMAGES]

    mean, std = (torch.tensor(v).view(3, 1, 1) for v in (processor.image_mean, processor.image_std))

    def process(image):
        """The tiles as bytes and normalized; the processor's own float32 arithmetic is redone in float64."""
        done = processor([image], input_data_format="channels_first", return_tensors="np")
        values = (torch.tensor(numpy.asarray(done["pixel_values"], dtype=numpy.float64)) * std + mean) * 255
        assert (values - values.round()).abs().max() < 1e-3
        values = values.round()
        return (values / 255 - mean) / std, torch.tensor(numpy.asarray(done["image_sizes"])), values.int()

    def visual(image):
        pixels, sizes, _ = process(image)
        features = model.model.get_image_features(pixels, sizes)
        features = getattr(features, "pooler_output", features)
        return features[0]

    def logits(ids, chosen):
        """The scores after `ids`, in which each <image> is widened to its image's visual tokens."""
        parts = [process(image) for image in chosen]
        most = max(p.shape[1] for p, _, _ in parts)
        pixels = torch.cat([torch.cat([p, torch.zeros(1, most - p.shape[1], *p.shape[2:])], 1) for p, _, _ in parts])
        return model(input_ids=torch.tensor([ids]), pixel_values=pixels, image_sizes=torch.cat([s for _, s, _ in parts])).logits[0]

    def widen(ids, counts):
        counts, result = iter(counts), []
        for i in ids:
            result += [i] * (next(counts) if i == VOCABULARY.index("<image>") else 1)
        return result

    cases = []
    with torch.no_grad():
        for image in images:
            cases.append({"shape": list(image.shape), "pixels": image.flatten().tolist(),
                          "tiles": process(image)[2].flatten().tolist(), "features": visual(image).flatten().tolist()})
    counts = [len(c["features"]) // WIDTH for c in cases]

    turns = [("system", ["Be brief."]), ("user", [1, "What is\nthis? "]), ("assistant", ["A cat."]), ("user", ["Both: ", 2, 4, "same?"])]
    messages = [{"role": role, "content": [{"type": "text", "text": p} if isinstance(p, str) else {"type": "image"} for p in parts]}
                for role, parts in turns]
    prompt = "<s>" + jinja2.Environment(trim_blocks=True, lstrip_blocks=True).from_string(TEMPLATE).render(messages=messages)
    ids, answer = widen(encode(prompt), [counts[1], counts[2], counts[4]]), []
    with torch.no_grad():
        for _ in range(8):
            answer.append(int(logits(ids + answer, [images[1], images[2], images[4]])[-1].argmax()))

    image_token = [VOCABULARY.index("<image>")]
    # Trained on token ids alone: "<s>[INST] <image>\n [/INST]", then the answer.
    question = widen(encode("<s>[INST] <image>\n [/INST]"), [counts[0]])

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
            "model_type": "llava_next", "vision_feature_layer": -2,
            "text_config": {"model_type": "mistral", "num_attention_heads": 6, "num_key_value_heads": 2, "num_hidden_layers": 2,
                            "rope_theta": 500.0, "rms_norm_eps": 1e-5},
            "vision_config": {"num_attention_heads": 2, "num_hidden_layers": 3, "image_size": SIZE}},
        "images": cases, "prompt": prompt, "answer": "".join(VOCABULARY[i] for i in answer if i not in (1, 2)).strip(),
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
