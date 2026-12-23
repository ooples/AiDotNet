"""GPT4Point reference (Qi et al. 2024): captions, one second-stage training step, and the first stage's losses with one step.

The released code (https://github.com/Pointcept/GPT4Point, MIT; its LAVIS parts BSD-3-Clause) needs timm, omegaconf and CUDA-only
helpers at import, so the forward passes are written here after it: Point-BERT with torch, BLIP-2's querying transformer from Hugging
Face's Blip2QFormerModel (qformer_opt_reference shows how its masks map), and OPTForCausalLM. As released, the encoder's groups hold
the absolute position where the color was meant. Differences the library documents apply here too: the first farthest point is the
cloud's first, and the frozen encoder runs on its stored statistics. Dropout is off. float64 on CPU.
Default: verify; --write: regenerate tests/AiDotNet.Tests/VisionLanguage/ReferenceData/gpt4point_reference.json.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import glamm_reference  # noqa: E402
import llama_reference  # noqa: E402
from three_d_graph_llm_reference import compare, noise  # noqa: E402

FIXTURE = "tests/AiDotNet.Tests/VisionLanguage/ReferenceData/gpt4point_reference.json"
POINTS, GROUPS, SIZE, GROUP_DIM, TRANS, FEATURES, QUERIES, HIDDEN, EMBED = 40, 6, 4, 16, 24, 20, 4, 24, 12
OPT_PIECES = ["<s>", "<pad>", "</s>", "<unk>", "\n"]
BERT_PIECES = ["[PAD]", "[UNK]", "[CLS]", "[SEP]"]
CAPTIONS = ["a red chair", "two old lamps", "a boat"]
WRONG_CLOUDS, WRONG_TEXTS = [1, 2, 0], [2, 0, 1]


def encode(text, pieces):
    ids = []
    while text:
        whole = next((i for i, piece in enumerate(pieces) if text.startswith(piece)), None)
        ids.append(whole if whole is not None else len(pieces) + ord(text[0]) - 32)
        text = text[len(pieces[whole]) if whole is not None else 1:]
    return ids


def linear(inputs, outputs, bias=True):
    import torch
    return torch.nn.Linear(inputs, outputs, bias=bias)


def point_encoder():
    import torch
    nn = torch.nn

    class Block(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm1, self.norm2 = nn.LayerNorm(TRANS), nn.LayerNorm(TRANS)
            self.attn = nn.ModuleDict({"qkv": linear(TRANS, 3 * TRANS, False), "proj": linear(TRANS, TRANS)})
            self.mlp = nn.ModuleDict({"fc1": linear(TRANS, 4 * TRANS), "fc2": linear(4 * TRANS, TRANS)})

        def forward(self, x):
            b, n, _ = x.shape
            q, k, v = self.attn["qkv"](self.norm1(x)).reshape(b, n, 3, 2, TRANS // 2).permute(2, 0, 3, 1, 4)
            x = x + self.attn["proj"](nn.functional.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, TRANS))
            return x + self.mlp["fc2"](nn.functional.gelu(self.mlp["fc1"](self.norm2(x))))

    class Encoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.encoder = nn.ModuleDict({
                "first_conv": nn.Sequential(nn.Conv1d(6, 128, 1), nn.BatchNorm1d(128), nn.ReLU(), nn.Conv1d(128, 256, 1)),
                "second_conv": nn.Sequential(nn.Conv1d(512, 512, 1), nn.BatchNorm1d(512), nn.ReLU(), nn.Conv1d(512, GROUP_DIM, 1))})
            self.reduce_dim = linear(GROUP_DIM, TRANS)
            self.cls_token, self.cls_pos = nn.Parameter(torch.zeros(1, 1, TRANS)), nn.Parameter(torch.zeros(1, 1, TRANS))
            self.pos_embed = nn.Sequential(linear(3, 128), nn.GELU(), linear(128, TRANS))
            self.blocks = nn.ModuleDict({"blocks": nn.ModuleList([Block() for _ in range(2)])})
            self.norm = nn.LayerNorm(TRANS)

        def forward(self, cloud):
            xyz = cloud[:, :3] - cloud[:, :3].mean(0)
            xyz = xyz / xyz.norm(dim=1).max()
            chosen, distance = [0], torch.full((POINTS,), float("inf"))
            for _ in range(GROUPS - 1):
                distance = torch.minimum(distance, ((xyz - xyz[chosen[-1]]) ** 2).sum(1))
                chosen.append(distance.argmax().item())
            centers = xyz[chosen]
            near = torch.cdist(centers, xyz).topk(SIZE, largest=False).indices
            # The released Group: relative positions, then xyz[:, :, -3:] of what is already cut to the positions.
            groups = torch.cat([xyz[near] - centers[:, None], xyz[near]], 2)
            first = self.encoder["first_conv"](groups.transpose(1, 2))
            both = torch.cat([first.max(2, keepdim=True)[0].expand(-1, -1, SIZE), first], 1)
            tokens = self.reduce_dim(self.encoder["second_conv"](both).max(2)[0])
            x = torch.cat([self.cls_token[0], tokens])[None]
            position = torch.cat([self.cls_pos[0], self.pos_embed(centers)])[None]
            for block in self.blocks["blocks"]:
                x = block(x + position)
            return self.norm(x)[0, 1:]
    return Encoder()


class Model:
    def __new__(cls, aligns):
        import torch
        from transformers import Blip2QFormerConfig, Blip2QFormerModel, OPTConfig, OPTForCausalLM
        from transformers.models.blip_2.modeling_blip_2 import Blip2TextEmbeddings
        nn = torch.nn
        vocabulary = len(BERT_PIECES) + 95 + 1
        config = Blip2QFormerConfig(vocab_size=vocabulary, hidden_size=HIDDEN, num_hidden_layers=3, num_attention_heads=4, intermediate_size=32,
                                    max_position_embeddings=512, cross_attention_frequency=2, encoder_hidden_size=FEATURES,
                                    use_qformer_text_input=aligns, attn_implementation="eager", hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0)

        class Whole(nn.Module):
            def __init__(self):
                super().__init__()
                self.point_encoder = point_encoder().requires_grad_(False)
                self.pc_projection = nn.Parameter(torch.zeros(TRANS, FEATURES))
                self.query_tokens = nn.Parameter(torch.zeros(1, QUERIES, HIDDEN))
                self.bert = Blip2QFormerModel(config)
                if aligns:
                    self.embeddings = Blip2TextEmbeddings(config)
                    self.dense, self.norm = linear(HIDDEN, HIDDEN), nn.LayerNorm(HIDDEN, eps=1e-12)
                    self.bias = nn.Parameter(torch.zeros(vocabulary))
                    self.text_proj, self.point_proj, self.itm_head = linear(HIDDEN, EMBED), linear(HIDDEN, EMBED), linear(HIDDEN, 2)
                    self.temp = nn.Parameter(torch.tensor(0.0))
                else:
                    self.opt_proj = linear(HIDDEN, 32)
                    self.opt_model = OPTForCausalLM(OPTConfig(
                        vocab_size=len(OPT_PIECES) + 95, hidden_size=32, num_hidden_layers=2, num_attention_heads=4, ffn_dim=48,
                        max_position_embeddings=128, word_embed_proj_dim=32, dropout=0.0, attn_implementation="eager")).requires_grad_(False)

            def features(self, clouds):
                return torch.stack([self.point_encoder(cloud) for cloud in clouds]) @ self.pc_projection

            def read(self, features, ids=None, mask=None):
                x = None if features is None else self.query_tokens.expand(len(features), -1, -1)
                count = 0 if x is None else QUERIES
                if ids is not None:
                    x = self.embeddings(input_ids=ids, query_embeds=x)
                return self.bert(query_embeds=x, query_length=count, attention_mask=mask, encoder_hidden_states=features).last_hidden_state
        return Whole().double().eval()


def released(name):
    """Hugging Face's names as the released checkpoint has them."""
    for old, new in (("bert.layernorm.", "Qformer.bert.embeddings.LayerNorm."), ("embeddings.word", "Qformer.bert.embeddings.word"),
                     ("embeddings.position", "Qformer.bert.embeddings.position"), ("dense.", "Qformer.cls.predictions.transform.dense."),
                     ("norm.", "Qformer.cls.predictions.transform.LayerNorm.")):
        if name.startswith(old):
            return new + name[len(old):]
    if name == "bias":
        return "Qformer.cls.predictions.bias"
    if name.startswith("bert."):
        return "Qformer." + name.replace(".attention.attention.", ".attention.self.").replace(".crossattention.attention.", ".crossattention.self.")
    return name


def fill(model):
    import torch
    with torch.no_grad():
        for name, p in list(model.named_parameters()) + [(n, b) for n, b in model.named_buffers() if "running" in n]:
            if p.ndim == 0:
                continue  # the temperature
            values = torch.tensor(glamm_reference.synthetic(released(name), list(p.shape)), dtype=torch.float64).reshape(p.shape)
            p.copy_(values.abs() + 0.5 if "running_var" in name else values)
        if hasattr(model, "temp"):
            model.temp.fill_(0.07)
    return model


def step(model, loss):
    import torch
    named = [(n, p) for n, p in model.named_parameters() if p.requires_grad]
    # LAVIS: vectors and biases do not decay; the temperature, which is neither, does.
    plain = [p for n, p in named if p.ndim == 1 or n.endswith("bias")]
    others = [p for n, p in named if not (p.ndim == 1 or n.endswith("bias"))]
    optimizer = torch.optim.AdamW([{"params": others, "weight_decay": 0.05}, {"params": plain, "weight_decay": 0.0}], lr=1e-3)
    value = loss()
    value.backward()
    optimizer.step()
    with torch.no_grad():
        return loss().item()


def understanding(clouds):
    import torch
    model = fill(Model(False))
    table = model.opt_model.get_input_embeddings()

    def scores(text):
        ids = torch.tensor(encode(text, OPT_PIECES))
        rows = model.opt_proj(model.read(model.features(clouds[:1])))[0]
        logits = model.opt_model(inputs_embeds=torch.cat([rows, table(ids)])[None]).logits[0]
        return ids, torch.log_softmax(logits, -1)

    def loss(question, answer):
        given = len(encode("</s>" + question, OPT_PIECES)) if question else 0
        ids, logs = scores("</s>" + question + (" " if question else "") + answer + "\n")
        at = torch.arange(given, len(ids))
        return -logs[QUERIES - 1 + at, ids[at]].mean()

    with torch.no_grad():
        result = {"rows": model.opt_proj(model.read(model.features(clouds[:1])))[0].flatten().tolist(),
                  "caption_loss": loss("", "a red chair").item(), "answer_loss": loss("Is it red?", "yes it is").item(),
                  "first_token": scores("</s>a 3D point cloud of")[1][-1].tolist()}
    result["loss_after"] = step(model, lambda: loss("", "a red chair"))
    return result


def alignment(clouds):
    import torch
    from torch.nn.functional import cross_entropy, gelu, normalize
    model = fill(Model(True))
    rows = [[2] + encode(text, BERT_PIECES) + [3] for text in CAPTIONS]
    length = max(map(len, rows))
    ids = torch.tensor([row + [0] * (length - len(row)) for row in rows])
    mask = torch.tensor([[1] * len(row) + [0] * (length - len(row)) for row in rows])
    both = lambda m: torch.cat([torch.ones(len(m), QUERIES, dtype=torch.long), m], 1)

    def parts():
        features = model.features(clouds)
        points = normalize(model.point_proj(model.read(features)), dim=-1)
        texts = normalize(model.text_proj(model.read(None, ids, mask)[:, 0]), dim=-1)
        similarity = torch.einsum("cqe,te->ctq", points, texts).max(-1)[0]
        matches = lambda f, i, m: model.itm_head(model.read(f, i, both(m))[:, :QUERIES]).mean(1)
        return features, points, texts, similarity, matches

    def loss():
        features, _, _, similarity, matches = parts()
        own, scaled = torch.arange(len(ids)), similarity / model.temp
        contrast = (cross_entropy(scaled, own, label_smoothing=0.1) + cross_entropy(scaled.T, own, label_smoothing=0.1)) / 2
        matching = cross_entropy(matches(torch.cat([features, features[WRONG_CLOUDS], features]), torch.cat([ids, ids, ids[WRONG_TEXTS]]),
                                         torch.cat([mask, mask, mask[WRONG_TEXTS]])), torch.tensor([1] * 3 + [0] * 6))
        written = ids.clone()
        written[:, 0] = len(BERT_PIECES) + 95
        order = torch.arange(QUERIES + length)
        allowed = (order[None] < QUERIES) | ((order[:, None] >= QUERIES) & (order[None] <= order[:, None]))
        blocked = torch.where(allowed[None, None] & both(mask)[:, None, None].bool(), 0.0, torch.finfo(torch.float64).min)
        hidden = model.norm(gelu(model.dense(model.read(features, written, blocked)[:, QUERIES:])))
        logits = hidden @ model.embeddings.word_embeddings.weight.T + model.bias
        labels = written.masked_fill(mask == 0, -100)
        return contrast + matching + cross_entropy(logits[:, :-1].flatten(0, 1), labels[:, 1:].flatten(), label_smoothing=0.1)

    with torch.no_grad():
        features, points, texts, similarity, matches = parts()
        result = {"points": points[0].flatten().tolist(), "text": texts[0].tolist(), "similarity": similarity.flatten().tolist(),
                  "match": matches(features, ids, mask).softmax(1)[:, 1].tolist(), "loss": loss().item()}
    result["loss_after"] = step(model, loss)
    return result


def compute():
    import torch
    torch.set_default_dtype(torch.float64)
    llama_reference.patch_float64()
    clouds = [noise(f"cloud{i}", POINTS, 6) for i in range(3)]
    return {"understanding": understanding(clouds), "alignment": alignment(clouds)}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--write", action="store_true")
    write = parser.parse_args().write
    result = compute()
    if write:
        with open(FIXTURE, "w", encoding="utf-8", newline="\n") as f:
            json.dump(result, f)
            f.write("\n")
        print("wrote", {part: {k: v for k, v in values.items() if not isinstance(v, list)} for part, values in result.items()}, result["alignment"]["match"])
        return
    with open(FIXTURE, encoding="utf-8") as f:
        compare(json.load(f), result)
    print("The fixture matches.")


if __name__ == "__main__":
    main()
