"""3D-LLM reference (Hong et al. 2023): losses, scores, a greedy answer and one training step.

The released code (https://github.com/UMass-Embodied-AGI/3D-LLM, MIT; its LAVIS parts BSD-3-Clause) loads the full BLIP-2 at
construction, so its forward passes are written here after blip2_t5.py with Hugging Face's Blip2QFormerModel and
T5ForConditionalGeneration, the latter with the exact GELU as there. Dropout is off. float64 on CPU.
Default: verify; --write: regenerate tests/AiDotNet.Tests/VisionLanguage/ReferenceData/three_d_llm_reference.json.
"""

import argparse
import json
import os
import re
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glamm_reference  # noqa: E402
import llama_reference  # noqa: E402
from gpt4point_reference import encode, released, step  # noqa: E402
from three_d_graph_llm_reference import compare, noise  # noqa: E402

FIXTURE = "tests/AiDotNet.Tests/VisionLanguage/ReferenceData/three_d_llm_reference.json"
POINTS, FILLED, GRID, FEATURES, QUERIES, HIDDEN = 9, 12, 16, 20, 4, 24
PIECES = ["<pad>", "</s>", "<unk>"]
LOCATIONS = ["<loc0>", "<loc1>", "<loc2>"]
VOCABULARY = len(PIECES) + 95 + len(LOCATIONS)


def ids_of(text):
    """The printable characters, with the location tokens as the last ids."""
    ids = []
    for part in re.split("(<loc[0-2]>)", text):
        ids += [VOCABULARY - len(LOCATIONS) + LOCATIONS.index(part)] if part in LOCATIONS else encode(part, PIECES)
    return ids


def question_ids(text):
    text = re.sub(r"([.!\"()*#:;~])", "", text.lower()).rstrip(" ")
    return ids_of(" ".join(text.split(" ")[:50])) + [1]


def build():
    import torch
    from transformers import Blip2QFormerConfig, Blip2QFormerModel, T5Config, T5ForConditionalGeneration
    text = T5Config(vocab_size=VOCABULARY, d_model=32, d_kv=8, d_ff=48, num_layers=2, num_decoder_layers=2, num_heads=4, dropout_rate=0.0,
                    feed_forward_proj="gated-gelu", tie_word_embeddings=False, decoder_start_token_id=0, eos_token_id=1, pad_token_id=0)
    text.dense_act_fn = "gelu"

    class Whole(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.query_tokens = torch.nn.Parameter(torch.zeros(1, QUERIES, HIDDEN))
            self.bert = Blip2QFormerModel(Blip2QFormerConfig(
                hidden_size=HIDDEN, num_hidden_layers=3, num_attention_heads=4, intermediate_size=32, cross_attention_frequency=2,
                encoder_hidden_size=FEATURES, attn_implementation="eager", hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0))
            self.t5_proj = torch.nn.Linear(HIDDEN, 32)
            self.t5_model = T5ForConditionalGeneration(text).requires_grad_(False)
            self.t5_model.shared.requires_grad_(True)
            self.t5_model.lm_head.requires_grad_(True)

        def read(self, scene, question):
            scene = torch.cat([scene, torch.zeros(FILLED - len(scene), 3 + FEATURES)])
            # The package positional_encodings, PositionalEncoding1D(FEATURES // 3).
            width = FEATURES // 3
            channels = 2 * ((width + 1) // 2)
            angles = torch.arange(GRID).double()[:, None] / 10000 ** (torch.arange(0, channels, 2).double() / channels)
            table = torch.stack([angles.sin(), angles.cos()], -1).flatten(1)[:, :width]
            places = torch.zeros(FILLED, FEATURES)
            places[:, :3 * width] = torch.cat([table[scene[:, axis].long()] for axis in range(3)], -1)
            features = (scene[:, 3:] + 0.01 * places)[None]
            rows = self.t5_proj(self.bert(query_embeds=self.query_tokens, query_length=QUERIES, encoder_hidden_states=features).last_hidden_state)
            return torch.cat([rows, self.t5_model.shared(torch.tensor([question_ids(question)]))], 1)

        def scores(self, scene, question, answer):
            labels = torch.tensor([ids_of(answer) + [1]])
            result = self.t5_model(inputs_embeds=self.read(scene, question), labels=labels)
            return result.loss, result.logits[0]

    model = Whole().double().eval()
    with torch.no_grad():
        for name, p in model.named_parameters():
            values = glamm_reference.synthetic(released(name), list(p.shape))
            p.copy_(torch.tensor(values, dtype=torch.float64).reshape(p.shape))
    return model


def compute():
    import torch
    torch.set_default_dtype(torch.float64)
    llama_reference.patch_float64()
    model = build()
    raw = noise("scene", POINTS, 3 + FEATURES)
    scene = torch.cat([(raw[:, :3].abs() * 7.9).clamp(max=GRID - 0.5), raw[:, 3:]], 1)
    question, answer = "Where is the Sofa (at <loc1>)?", "near <loc2> and me"
    with torch.no_grad():
        loss, logits = model.scores(scene, question, answer)
        dialogue = model.scores(scene, "Human: Hello! Robot: Hi. Human: What is this?", "a room")[0]
        written = model.t5_model.generate(inputs_embeds=model.read(scene, question), do_sample=False, num_beams=1, max_new_tokens=8,
                                          repetition_penalty=1.5, eos_token_id=1, pad_token_id=0, decoder_start_token_id=0)[0]
        beams = model.t5_model.generate(inputs_embeds=model.read(scene, question), do_sample=False, num_beams=3, max_new_tokens=8,
                                        repetition_penalty=1.0, length_penalty=1.0, eos_token_id=1, pad_token_id=0, decoder_start_token_id=0)[0]
    result = {"scene": scene.flatten().tolist(), "loss": loss.item(), "first_token": logits[0].tolist(), "dialogue_loss": dialogue.item(),
              "greedy": written[1:].tolist(), "beams": beams[1:].tolist()}
    result["loss_after"] = step(model, lambda: model.scores(scene, question, answer)[0])
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    write = parser.parse_args().write
    result = compute()
    if write:
        with open(FIXTURE, "w", encoding="utf-8", newline="\n") as f:
            json.dump(result, f)
            f.write("\n")
        print("wrote", {k: v for k, v in result.items() if k not in ("scene", "first_token")})
        return
    with open(FIXTURE, encoding="utf-8") as f:
        compare(json.load(f), result)
    print("The fixture matches.")


if __name__ == "__main__":
    main()
