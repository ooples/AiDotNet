"""PointLLM reference: one training sample through PointLLM (Xu et al. 2024) in float64 on CPU.

The authors' PointLLM code is under a non-commercial license and was not used. This reference is put together from the
paper's description and from published implementations of its parts:

- the point encoder: Point-BERT's PointTransformer, transcribed below from the official repository
  (https://github.com/lulutang0608/Point-BERT, models/Point_BERT.py and models/dvae.py; MIT, notice below),
  without its classification head. As the paper
  says, points carry a colour, so the first convolution reads six channels, and all output tokens are returned. Its GPU
  farthest-point sampling starts at point 0; that and the k-nearest-neighbour search are written out here;
- the projector: three linear layers with GELU between them (section 3.2);
- the language model: Hugging Face's LlamaForCausalLM;
- the prompt of the paper's table 1 with Vicuna v1.1's system prompt; the loss covers the answers and their </s>.

The added tokens are [PAD], <p_start> and <p_end>: the paper gives the vocabulary size (32003), not their order.
Small sizes keep the structure. Every parameter and buffer is generated from its name on both sides (synthetic()), so the
fixture stores no weights. It records the ids and labels, the encoder's output, the projected tokens, the loss, the loss
after one SGD step of each training stage, and the full vocabulary logits and selected token at each greedy step.
The prefixes point_encoder and projector are this library's own names.
Default: verify; --write: regenerate tests/AiDotNet.Tests/VisionLanguage/ReferenceData/pointllm_reference.json.
"""

# Notice of the transcribed Point-BERT classes:
#
# MIT License
#
# Copyright (c) 2021 Xumin Yu
#
# Permission is hereby granted, free of charge, to any person obtaining a copy
# of this software and associated documentation files (the "Software"), to deal
# in the Software without restriction, including without limitation the rights
# to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
# copies of the Software, and to permit persons to whom the Software is
# furnished to do so, subject to the following conditions:
#
# The above copyright notice and this permission notice shall be included in all
# copies or substantial portions of the Software.
#
# THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
# IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
# FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
# AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
# LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
# OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
# SOFTWARE.

import argparse
import base64
import json
import math
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glamm_reference  # noqa: E402
import glamm_tokenizer_reference  # noqa: E402
import llama_reference  # noqa: E402

FIXTURE = "tests/AiDotNet.Tests/VisionLanguage/ReferenceData/pointllm_reference.json"
ADDED = ["[PAD]", "<p_start>", "<p_end>"]
SYSTEM = ("A chat between a curious user and an artificial intelligence assistant. "
          "The assistant gives helpful, detailed, and polite answers to the user's questions.")
TURNS = [("What is this?", "A small red couch."), ("Is a dog on it?", "Sure, a dog sits on the couch.")]
POINTS, CHANNELS, GROUPS, GROUP_SIZE, GROUP_DIM, HIDDEN, LAYERS, HEADS = 40, 6, 8, 5, 48, 32, 2, 4
PROJECTOR, LLM_HIDDEN, LR, NEW_TOKENS = [24, 40], 32, 0.001, 6


def modules():
    import torch
    import torch.nn as nn

    class Mlp(nn.Module):
        def __init__(self, dim, hidden):
            super().__init__()
            self.fc1, self.act, self.fc2 = nn.Linear(dim, hidden), nn.GELU(), nn.Linear(hidden, dim)

        def forward(self, x):
            return self.fc2(self.act(self.fc1(x)))

    class Attention(nn.Module):
        def __init__(self, dim, num_heads):
            super().__init__()
            self.num_heads = num_heads
            self.scale = (dim // num_heads) ** -0.5
            self.qkv = nn.Linear(dim, dim * 3, bias=False)
            self.proj = nn.Linear(dim, dim)

        def forward(self, x):
            B, N, C = x.shape
            qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, C // self.num_heads).permute(2, 0, 3, 1, 4)
            q, k, v = qkv[0], qkv[1], qkv[2]
            attn = ((q @ k.transpose(-2, -1)) * self.scale).softmax(dim=-1)
            return self.proj((attn @ v).transpose(1, 2).reshape(B, N, C))

    class Block(nn.Module):
        def __init__(self, dim, num_heads):
            super().__init__()
            self.norm1, self.norm2 = nn.LayerNorm(dim), nn.LayerNorm(dim)
            self.mlp, self.attn = Mlp(dim, dim * 4), Attention(dim, num_heads)

        def forward(self, x):
            x = x + self.attn(self.norm1(x))
            return x + self.mlp(self.norm2(x))

    class TransformerEncoder(nn.Module):
        def __init__(self, dim, depth, num_heads):
            super().__init__()
            self.blocks = nn.ModuleList([Block(dim, num_heads) for _ in range(depth)])

        def forward(self, x, pos):
            for block in self.blocks:
                x = block(x + pos)
            return x

    class Encoder(nn.Module):
        def __init__(self, channels, encoder_channel):
            super().__init__()
            self.channels, self.encoder_channel = channels, encoder_channel
            self.first_conv = nn.Sequential(nn.Conv1d(channels, 128, 1), nn.BatchNorm1d(128), nn.ReLU(inplace=True), nn.Conv1d(128, 256, 1))
            self.second_conv = nn.Sequential(nn.Conv1d(512, 512, 1), nn.BatchNorm1d(512), nn.ReLU(inplace=True),
                                             nn.Conv1d(512, encoder_channel, 1))

        def forward(self, point_groups):
            bs, g, n, _ = point_groups.shape
            feature = self.first_conv(point_groups.reshape(bs * g, n, self.channels).transpose(2, 1))
            feature_global = torch.max(feature, dim=2, keepdim=True)[0]
            feature = self.second_conv(torch.cat([feature_global.expand(-1, -1, n), feature], dim=1))
            return torch.max(feature, dim=2, keepdim=False)[0].reshape(bs, g, self.encoder_channel)

    def group(points):
        """Farthest-point centres (from point 0) and each centre's nearest points, positions relative to the centre."""
        neighbourhoods, centres = [], []
        for cloud in points:
            xyz = cloud[:, :3]
            chosen, distance = [0], torch.full((xyz.shape[0],), float("inf"), dtype=xyz.dtype)
            while len(chosen) < GROUPS:
                distance = torch.minimum(distance, ((xyz - xyz[chosen[-1]]) ** 2).sum(-1))
                chosen.append(int(distance.argmax()))
            centre = xyz[chosen]
            near = torch.cdist(centre, xyz).topk(GROUP_SIZE, dim=-1, largest=False).indices
            neighbourhood = cloud[near].clone()
            neighbourhood[..., :3] -= centre[:, None]
            neighbourhoods.append(neighbourhood)
            centres.append(centre)
        return torch.stack(neighbourhoods), torch.stack(centres)

    class PointTransformer(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = Encoder(CHANNELS, GROUP_DIM)
            self.reduce_dim = nn.Linear(GROUP_DIM, HIDDEN)
            self.cls_token = nn.Parameter(torch.zeros(1, 1, HIDDEN))
            self.cls_pos = nn.Parameter(torch.randn(1, 1, HIDDEN))
            self.pos_embed = nn.Sequential(nn.Linear(3, 128), nn.GELU(), nn.Linear(128, HIDDEN))
            self.blocks = TransformerEncoder(HIDDEN, LAYERS, HEADS)
            self.norm = nn.LayerNorm(HIDDEN)

        def forward(self, pts):
            neighborhood, center = group(pts)
            tokens = self.reduce_dim(self.encoder(neighborhood))
            pos = torch.cat((self.cls_pos.expand(tokens.size(0), -1, -1), self.pos_embed(center)), dim=1)
            x = torch.cat((self.cls_token.expand(tokens.size(0), -1, -1), tokens), dim=1)
            return self.norm(self.blocks(x, pos))

    return PointTransformer


def build(pieces):
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
    encoder = modules()().double().eval()
    glamm_reference.assign(encoder, "point_encoder.", skip=("num_batches_tracked",))
    widths = [HIDDEN] + PROJECTOR + [LLM_HIDDEN]
    layers = []
    for i in range(len(widths) - 1):
        layers += [torch.nn.Linear(widths[i], widths[i + 1]), torch.nn.GELU()]
    projector = torch.nn.Sequential(*layers[:-1]).double()
    glamm_reference.assign(projector, "projector.")
    llm = LlamaForCausalLM(LlamaConfig(vocab_size=pieces + len(ADDED), hidden_size=LLM_HIDDEN, intermediate_size=64, num_hidden_layers=2,
                                       num_attention_heads=4, num_key_value_heads=4, rms_norm_eps=1e-5, rope_theta=10000.0,
                                       max_position_embeddings=512, tie_word_embeddings=False, attn_implementation="eager")).double()
    with torch.no_grad():
        for name, p in llm.named_parameters():
            p.copy_(torch.tensor(glamm_reference.synthetic(name, list(p.shape))).reshape(p.shape))
    return encoder, projector, llm


def tokenized():
    stored = json.load(open(glamm_reference.TOKENIZER, encoding="utf-8"))
    original = glamm_tokenizer_reference.ADDED
    glamm_tokenizer_reference.ADDED = ADDED
    try:
        sp, encode, image_token, _ = glamm_tokenizer_reference.wrap(base64.b64decode(stored["model"]))
        # Vicuna v1.1's template in FastChat (Apache-2.0): a space after the system prompt, none after </s>.
        conversation = SYSTEM + " "
        for i, (question, answer) in enumerate(TURNS):
            conversation += "USER: " + ("<p_start><image><p_end>" if i == 0 else "") + question + " ASSISTANT: " + answer + "</s>"
        prompt = SYSTEM + " USER: <p_start><image><p_end>" + TURNS[0][0] + " ASSISTANT:"
        ids, prompt_ids = image_token(conversation), image_token(prompt)
        labels, cur = [-100] * len(ids), 1
        for rou in conversation.split("</s>"):
            if not rou:
                break
            length = len(image_token(rou))
            instruction = len(image_token(rou.split(" ASSISTANT: ")[0] + " ASSISTANT: ")) - 2
            labels[cur + instruction:cur + length] = ids[cur + instruction:cur + length]
            cur += length
        assert cur == len(ids), (cur, len(ids))
        return conversation, ids, labels, prompt_ids, sp.get_piece_size()
    finally:
        glamm_tokenizer_reference.ADDED = original


def sequence(llm, ids, tokens):
    import torch
    embed, at = llm.get_input_embeddings(), ids.index(-200)
    return torch.cat([embed(torch.tensor(ids[:at])), tokens, embed(torch.tensor(ids[at + 1:]))])[None], at


def forward(parts, cloud, ids, labels):
    import torch
    import torch.nn.functional as F
    encoder, projector, llm = parts
    with torch.no_grad():
        features = encoder(cloud)
    tokens = projector(features)[0]
    embeds, at = sequence(llm, ids, tokens)
    full = torch.tensor(labels[:at] + [-100] * tokens.shape[0] + labels[at + 1:])
    return features, tokens, F.cross_entropy(llm(inputs_embeds=embeds).logits[0, :-1], full[1:], ignore_index=-100)


def compute():
    import torch
    torch.set_default_dtype(torch.float64)
    llama_reference.patch_float64()
    conversation, ids, labels, prompt_ids, pieces = tokenized()
    cloud = torch.tensor(glamm_reference.uniforms("points", POINTS * CHANNELS)).reshape(POINTS, CHANNELS)
    xyz = cloud[:, :3] - cloud[:, :3].mean(0)   # Point-BERT's pc_norm: centred, scaled to the unit sphere
    prepared = torch.cat([xyz / xyz.pow(2).sum(1).sqrt().max(), cloud[:, 3:]], dim=1)[None]
    parts = build(pieces)
    features, tokens, loss = forward(parts, prepared, ids, labels)

    answer, answer_logits = [], []
    with torch.no_grad():
        while len(answer) < NEW_TOKENS:
            logits = parts[2](inputs_embeds=sequence(parts[2], prompt_ids + answer, tokens)[0]).logits[0, -1]
            answer_logits.extend(logits.tolist())
            answer.append(int(logits.argmax()))
            if answer[-1] == 2:
                break

    def after(stage):
        parts = build(pieces)
        _, projector, llm = parts
        forward(parts, prepared, ids, labels)[2].backward()
        with torch.no_grad():
            for p in projector.parameters():
                p -= LR * p.grad
            if stage == "instruction":
                for p in llm.parameters():
                    p -= LR * p.grad
            else:   # only <p_start> and <p_end>, the last two rows
                table = llm.get_input_embeddings().weight
                table[-2:] -= LR * table.grad[-2:]
        return forward(parts, prepared, ids, labels)[2].item()

    return {"conversation": conversation, "ids": ids, "labels": labels, "features": features.flatten().tolist(),
            "tokens": tokens.flatten().tolist(), "loss": loss.item(), "loss_after_alignment_step": after("alignment"),
            "loss_after_instruction_step": after("instruction"), "answer": answer, "answer_logits": answer_logits}


def compare_fixture(stored, computed, path="fixture"):
    if isinstance(computed, dict):
        if not isinstance(stored, dict) or stored.keys() != computed.keys():
            raise SystemExit(f"{path}: different keys")
        for key, value in computed.items():
            compare_fixture(stored[key], value, f"{path}.{key}")
    elif isinstance(computed, (list, tuple)):
        if not isinstance(stored, list) or len(stored) != len(computed):
            raise SystemExit(f"{path}: different lengths")
        for i, value in enumerate(computed):
            compare_fixture(stored[i], value, f"{path}[{i}]")
    elif isinstance(computed, float):
        if type(stored) not in (int, float) or not math.isclose(stored, computed, rel_tol=1e-10, abs_tol=1e-10):
            raise SystemExit(f"{path}: recorded {stored}, computed {computed}")
    elif type(stored) is not type(computed) or stored != computed:
        raise SystemExit(f"{path}: recorded {stored}, computed {computed}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    result = compute()
    if parser.parse_args().write:
        with open(FIXTURE, "w", encoding="utf-8", newline="\n") as f:
            json.dump(result, f)
        print("wrote", {k: result[k] for k in ("loss", "loss_after_alignment_step", "loss_after_instruction_step", "answer")})
        return
    with open(FIXTURE, encoding="utf-8") as f:
        compare_fixture(json.load(f), result)
    print("The fixture matches.")


if __name__ == "__main__":
    main()
