"""VideoLLaMA2 reference: the authors' network with small random weights, run in float64 on CPU.

The vision tower and the language model are Hugging Face transformers' CLIPVisionModel and MistralForCausalLM, the RegStage
blocks are timm's, and the STC connector around them follows videollama2/model/projector.py of DAMO-NLP-SG/VideoLLaMA2 (the
"mlp2x_gelu" connector is nn.Sequential, fed the frames' mean, as in videollama2_arch.py). Tensor names are those of the
published VideoLLaMA2-7B.

Each case records the visual tokens of two videos, the scores of the first caption token, the caption loss (preprocess_plain:
visual tokens, then the caption, scored on the caption), one SGD step of the connector (lr 0.05) and the loss after it, and the
greedy answer to a prompt.
Default: verify; --write: regenerate tests/AiDotNet.Tests/NeuralNetworks/ReferenceData/videollama2_reference.json.
"""
import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
FIXTURE = "tests/AiDotNet.Tests/NeuralNetworks/ReferenceData/videollama2_reference.json"
VISION, WIDTH, VOCAB, FRAMES, SIDE, PATCH = 8, 12, 16, 3, 14, 7
MEAN, STD = (0.48145466, 0.4578275, 0.40821073), (0.26862954, 0.26130258, 0.27577711)
CAPTIONS = [[3, 5, 7], [4, 9, -100]]
BEFORE, AFTER = [1, 6, 2], [8, 11]


def connector(kind):
    import torch
    from torch import nn
    if kind == "mlp":
        return nn.Sequential(nn.Linear(VISION, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH))
    from timm.layers import LayerNorm2d
    from timm.models.regnet import RegStage

    class STCConnector(nn.Module):
        def __init__(self):
            super().__init__()
            stage = dict(depth=2, stride=1, dilation=1, act_layer=nn.SiLU, norm_layer=LayerNorm2d)
            self.s1 = RegStage(in_chs=VISION, out_chs=WIDTH, **stage)
            self.sampler = nn.Sequential(nn.Conv3d(WIDTH, WIDTH, kernel_size=2, stride=2, padding=1, bias=True), nn.SiLU())
            self.s2 = RegStage(in_chs=WIDTH, out_chs=WIDTH, **stage)
            self.readout = nn.Sequential(nn.Linear(WIDTH, WIDTH), nn.GELU(), nn.Linear(WIDTH, WIDTH))

        def forward(self, x):  # [b, t, l, d]
            b, t, l, d = x.shape
            side = int(l ** 0.5)
            x = self.s1(x.reshape(b * t, side, side, d).permute(0, 3, 1, 2))
            x = self.sampler(x.reshape(b, t, WIDTH, side, side).transpose(1, 2))
            t, h, w = x.shape[2:]
            x = self.s2(x.transpose(1, 2).reshape(b * t, WIDTH, h, w))
            return self.readout(x.reshape(b, t, WIDTH, h, w).permute(0, 1, 3, 4, 2).reshape(b, t * h * w, WIDTH))

    return STCConnector()


def compute(kind):
    import torch
    from transformers import CLIPVisionConfig, CLIPVisionModel, MistralConfig, MistralForCausalLM
    import clip_vision_reference
    import language_decoder_reference
    torch.set_default_dtype(torch.float64)
    clip_vision_reference.patch_float64()
    language_decoder_reference.patch_float64()
    torch.manual_seed(29)
    tower = CLIPVisionModel(CLIPVisionConfig(hidden_size=VISION, intermediate_size=16, num_hidden_layers=2, num_attention_heads=2,
                                             image_size=SIDE, patch_size=PATCH, hidden_act="quick_gelu", attn_implementation="eager"))
    config = MistralConfig(vocab_size=VOCAB, hidden_size=WIDTH, intermediate_size=20, num_hidden_layers=2, num_attention_heads=6,
                           num_key_value_heads=2, max_position_embeddings=64, rms_norm_eps=1e-5, rope_theta=500.0, sliding_window=None,
                           attn_implementation="eager")
    decoder, project = MistralForCausalLM(config), connector(kind)
    modules = [m.double().eval() for m in (tower, project, decoder)]
    with torch.no_grad():  # unit norms, zero biases and tiny embeddings would hide wiring mistakes
        for module in modules:
            for name, p in module.named_parameters():
                if name.endswith("bias"):
                    p.copy_(0.05 * torch.randn_like(p))
                elif p.dim() == 1:
                    p.copy_(1 + 0.1 * torch.randn_like(p))
                elif module is decoder:
                    p.copy_(0.4 * torch.randn_like(p))

    def tower_name(name):
        return "model.vision_tower.vision_tower." + (name if name.startswith("vision_model.") else "vision_model." + name)

    def tensors(which):
        named = {}
        for name, p in project.named_parameters():
            named["model.mm_projector." + name] = p.grad if which == "gradients" else p
        if which == "state":
            for module, rename in ((tower, tower_name), (decoder, str)):
                for name, p in module.named_parameters():
                    named[rename(name)] = p
        return named

    def record(which):
        return {k: v.detach().flatten().tolist() for k, v in tensors(which).items()}

    frames = torch.rand(2, FRAMES, 3, SIDE, SIDE)
    pixels = (frames - torch.tensor(MEAN).view(3, 1, 1)) / torch.tensor(STD).view(3, 1, 1)

    def encode():
        with torch.no_grad():
            states = tower(pixel_values=pixels.flatten(0, 1), output_hidden_states=True).hidden_states[-2][:, 1:]
        states = states.reshape(2, FRAMES, -1, VISION)
        return project(states.mean(1) if kind == "mlp" else states)

    embed = decoder.model.embed_tokens

    def loss():
        visual = encode()
        labels = torch.tensor(CAPTIONS)
        inputs = torch.cat([visual, embed(labels.clamp(min=0))], 1)
        ignored = torch.full(visual.shape[:2], -100)
        mask = torch.cat([torch.ones_like(ignored), (labels != -100).long()], 1)
        logits = decoder(inputs_embeds=inputs, attention_mask=mask).logits
        full = torch.cat([ignored, labels], 1)
        return torch.nn.functional.cross_entropy(logits[:, :-1].reshape(-1, VOCAB), full[:, 1:].reshape(-1), ignore_index=-100)

    state = record("state")
    shapes = {k: list(v.shape) for k, v in tensors("state").items()}
    visual = encode()
    first = decoder(inputs_embeds=visual).logits[:, -1]
    answer = []
    with torch.no_grad():
        for _ in range(6):
            sequence = torch.cat([embed(torch.tensor([BEFORE])), visual[:1], embed(torch.tensor([AFTER + answer]))], 1)
            answer.append(int(decoder(inputs_embeds=sequence).logits[0, -1].argmax()))
    value = loss()
    value.backward()
    gradients = record("gradients")
    with torch.no_grad():
        for p in project.parameters():
            p -= 0.05 * p.grad
    settings = {"num_attention_heads": 6, "num_key_value_heads": 2, "num_hidden_layers": 2, "rope_theta": 500.0, "rms_norm_eps": 1e-5,
                "mm_vision_select_layer": -2, "mm_projector_type": "mlp2x_gelu" if kind == "mlp" else "stc_connector"}
    return {
        "config": settings, "shape": [1, len(BEFORE)], "ids": BEFORE, "mask": [1] * len(BEFORE), "after": AFTER,
        "frames": frames.flatten().tolist(), "captions": [c for row in CAPTIONS for c in row], "shapes": shapes, "state": state,
        "visual": visual.detach().flatten().tolist(), "logits": first.detach().flatten().tolist(), "answer": answer,
        "loss": value.item(), "gradients": gradients, "updated": record("updated"), "loss_after": loss().item(),
    }


def main():
    from text_conditioner_reference import differs
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    write = parser.parse_args().write
    result = {"videollama2_" + kind: compute(kind) for kind in ("stc", "mlp")}
    if write:
        with open(FIXTURE, "w", encoding="utf-8", newline="\n") as file:
            json.dump(result, file)
            file.write("\n")
        return 0
    with open(FIXTURE, encoding="utf-8") as file:
        return 1 if differs(json.load(file), result) else 0


if __name__ == "__main__":
    sys.exit(main())
