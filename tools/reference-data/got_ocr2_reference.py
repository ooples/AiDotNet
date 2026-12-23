"""GOT-OCR2 reference: Hugging Face's GotOcr2ForConditionalGeneration with small random weights, in float64 on CPU.

Records, with tensor names as in stepfun-ai/GOT-OCR-2.0-hf:
- for 8-bit images of several shapes the pixels of GotOcr2ImageProcessorPil, whole and cut into patches, and the image tokens;
- the greedy answers to a page, to a page cut into patches and to a conversation with two images. The prompts are those of the
  authors' code; the processor's differ from them by a space before "OCR";
- the scores of the first answer token, the answer loss and one SGD step of every weight (lr 0.1, norm clipped at 1).
Attention, normalization and rotary tables run in float64 instead of the float32 the classes fix.
Default: verify; --write: regenerate tests/AiDotNet.Tests/NeuralNetworks/ReferenceData/got_ocr2_reference.json.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
FIXTURE = "tests/AiDotNet.Tests/NeuralNetworks/ReferenceData/got_ocr2_reference.json"
SIZE, PATCH, VISION, NECK, WIDTH = 32, 4, 8, 4, 12
IMAGES = [(30, 44), (30, 44), (44, 30), (32, 32), (20, 90), (101, 40)]
SPECIAL = ["<|endoftext|>", "<|im_start|>", "<|im_end|>", "<img>", "</img>", "<imgpad>", "\n"]
VOCABULARY = SPECIAL + [chr(c) for c in range(32, 127)]
ANSWERS = [[40, 41, 42, 2], [50, 2, -100, -100]]
SYSTEM = "You should follow the instructions carefully and explain your answers in detail."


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
    from transformers.models.qwen2 import modeling_qwen2 as qwen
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

    qwen.Qwen2RMSNorm.forward = norm
    qwen.Qwen2RotaryEmbedding.forward = rotary


def published(name):
    """The name a tensor has in the published file."""
    name = name.removeprefix("model.")
    return "language_model.model." + name.removeprefix("language_model.") if name.startswith("language_model.") else name


def compute():
    import numpy
    import torch
    from transformers import GotOcr2Config, GotOcr2ForConditionalGeneration, Qwen2Config
    from transformers.models.got_ocr2.configuration_got_ocr2 import GotOcr2VisionConfig
    from transformers.models.got_ocr2.image_processing_pil_got_ocr2 import GotOcr2ImageProcessorPil
    torch.set_default_dtype(torch.float64)
    patch_float64()
    torch.manual_seed(19)
    config = GotOcr2Config(
        vision_config=GotOcr2VisionConfig(hidden_size=VISION, output_channels=NECK, num_hidden_layers=4, num_attention_heads=2,
                                          image_size=SIZE, patch_size=PATCH, window_size=3, global_attn_indexes=[1, 3], mlp_dim=16),
        text_config=Qwen2Config(vocab_size=len(VOCABULARY), hidden_size=WIDTH, intermediate_size=20, num_hidden_layers=2,
                                num_attention_heads=6, num_key_value_heads=2, max_position_embeddings=1024, rms_norm_eps=1e-6,
                                rope_theta=500.0, tie_word_embeddings=True, bos_token_id=None, eos_token_id=None),
        image_token_index=VOCABULARY.index("<imgpad>"), tie_word_embeddings=True)
    config._attn_implementation = "eager"
    model = GotOcr2ForConditionalGeneration(config).double().eval()
    with torch.no_grad():  # zero position tables, unit norms and zero biases would hide wiring mistakes
        for name, p in model.named_parameters():
            if name.endswith("bias"):
                p.copy_(0.05 * torch.randn_like(p))
            elif "norm" in name:
                p.copy_(1 + 0.1 * torch.randn_like(p))
            elif "language_model" in name:
                p.copy_(0.4 * torch.randn_like(p))
            else:
                p.copy_((0.3 if "pos" in name else 0.25) * torch.randn_like(p))
    names = [k for k, _ in model.named_parameters()]
    assert "lm_head.weight" not in names

    def record():
        return {published(k): v.detach().flatten().tolist() for k, v in model.named_parameters()}

    processor = GotOcr2ImageProcessorPil(size={"height": SIZE, "width": SIZE})
    generator = numpy.random.default_rng(5)
    images = [generator.integers(0, 256, (3, h, w), dtype=numpy.uint8) for h, w in IMAGES]
    mean, std = (torch.tensor(v).view(3, 1, 1) for v in (processor.image_mean, processor.image_std))

    def process(image, **settings):
        """The pixels as bytes and normalized; the processor's own float32 arithmetic is redone in float64."""
        done = processor([image], input_data_format="channels_first", return_tensors="np", **settings)
        values = (torch.tensor(numpy.asarray(done["pixel_values"], dtype=numpy.float64)) * std + mean) * 255
        assert (values - values.round()).abs().max() < 1e-3
        values = values.round()
        return (values / 255 - mean) / std, values.int()

    def cut(image):
        return process(image, crop_to_patches=True, min_patches=1, max_patches=6)

    def tokens(pixels):
        features = model.model.get_image_features(pixels)
        return getattr(features, "pooler_output", features)

    count = (SIZE // PATCH // 4) ** 2

    def logits(prompt, written, pixels):
        """The scores after `written`, in which an <imgpad> is a token like any other, as in generate."""
        embeds = model.get_input_embeddings()(torch.tensor([prompt + written]))
        slots = torch.tensor([[i == VOCABULARY.index("<imgpad>") for i in prompt] + [False] * len(written)])
        embeds = embeds.masked_scatter(slots[..., None], tokens(pixels))
        return model(inputs_embeds=embeds).logits[0]

    def message(role, text, squares=0):
        block = "<img>" + "<imgpad>" * (count * squares) + "</img>\n" if squares else ""
        return f"<|im_start|>{role}\n{block}{text}<|im_end|>"

    def answer(prompt, pixels, ngram):
        ids, written = encode(prompt), []
        with torch.no_grad():
            for _ in range(40):
                scores = logits(ids, written, pixels)[-1]
                if ngram:  # no_repeat_ngram_size over prompt and answer, as generate counts it
                    text = ids + written
                    ending = text[len(text) - ngram + 1:]
                    for i in range(len(text) - ngram + 1):
                        if text[i:i + ngram - 1] == ending:
                            scores[text[i + ngram - 1]] = -torch.inf
                written.append(int(scores.argmax()))
                if written[-1] in (0, 2):
                    break
        # The repeated image token is one placeholder before the features are put in.
        return {"prompt": prompt.replace("<imgpad>" * count, "<imgpad>"),
                "text": "".join(VOCABULARY[i] for i in written if i >= 6).strip()}

    cases = []
    with torch.no_grad():
        for image in images:
            pixels, values = process(image)
            cases.append({"shape": list(image.shape), "pixels": image.flatten().tolist(), "whole": values.flatten().tolist(),
                          "patches": cut(image)[1].flatten().tolist(), "features": tokens(pixels).flatten().tolist()})

    start, end = message("system", SYSTEM), "<|im_start|>assistant\n"
    squares = cut(images[2])[0]
    pair = torch.cat([process(images[1])[0], process(images[3])[0]])
    answers = {
        "page": answer(start + message("user", "OCR: ", 1) + end, process(images[1])[0], 20),
        "region": answer(start + message("user", "[green] [45, 100, 909, 933] OCR with format: ", 1) + end, process(images[1])[0], 20),
        "cut": answer(start + message("user", "OCR upon the patch reference: ", len(squares)) + end, squares, 0),
        "pages": answer(start + message("user", "OCR across multi pages: ", 2) + end, pair, 0),
        "conversation": answer(message("system", "Be brief.") + message("user", "Read ", 1) + message("assistant", "A cat.")
                               + message("user", "and this", 1) + end, pair, 0),
    }

    # Trained on the default question with the default system message.
    question = encode(start + message("user", "OCR: ", 1) + end)

    def answer_loss():
        rows, labels = [], []
        for image, target in zip(images[:2], ANSWERS):
            target = [t for t in target if t >= 0]
            rows.append(logits(question, target[:-1], process(image)[0])[-len(target):])
            labels += target
        return torch.nn.functional.cross_entropy(torch.cat(rows), torch.tensor(labels))

    with torch.no_grad():
        first = torch.stack([logits(question, [], process(image)[0])[-1] for image in images[:2]])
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
            "model_type": "got_ocr2",
            "text_config": {"model_type": "qwen2", "num_attention_heads": 6, "num_key_value_heads": 2, "num_hidden_layers": 2,
                            "rope_theta": 500.0, "rms_norm_eps": 1e-6, "tie_word_embeddings": True},
            "vision_config": {"num_attention_heads": 2, "num_hidden_layers": 4, "image_size": SIZE, "window_size": 3,
                              "global_attn_indexes": [1, 3]}},
        "images": cases, "texts": answers, "answers": ANSWERS, "logits": first.flatten().tolist(), "loss": loss.item(),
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
        print({k: v["text"] for k, v in result["texts"].items()}, result["loss"], result["loss_after"])
        return 0
    with open(FIXTURE, encoding="utf-8") as file:
        return 1 if differs(json.load(file), result) else 0


if __name__ == "__main__":
    sys.exit(main())
