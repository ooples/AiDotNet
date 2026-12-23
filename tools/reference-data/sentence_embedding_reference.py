"""Reference values for the sentence embedding models: embeddings, loss, and embeddings after one SGD step.

    python sentence_embedding_reference.py [--write]

What runs:
  * encoders: BertModel, BertForMaskedLM and GPTNeoModel of Hugging Face transformers 5.x (Apache-2.0);
  * Sentence-BERT, BGE, SGPT and Matryoshka losses: SoftmaxLoss, CosineSimilarityLoss, TripletLoss,
    MultipleNegativesRankingLoss and MatryoshkaLoss of sentence-transformers 5.2.0 (Apache-2.0);
  * SimCSE: Pooler, MLPLayer, Similarity and cl_forward of princeton-nlp/SimCSE (MIT), simcse/models.py, whose path the
    environment variable SIMCSE_MODELS names;
  * ColBERT: the score and loss of the paper (arXiv:2004.12832, Eq. 3 and Sec. 3.3);
  * SPLADE: Eqs. 1 and 4 to 7 of the paper (arXiv:2107.05720). The authors' code is under a non-commercial licence and was
    not read.

Everything runs on the CPU in float64 without dropout. Weights are small random numbers exact in float32.
"""
import ast
import os
import types

import torch
from torch import nn
from transformers import BertConfig, BertForMaskedLM, BertModel, GPTNeoConfig, GPTNeoModel

import _fixture

FOLDER = "tests/AiDotNet.Tests/UnitTests/NeuralNetworks/Embeddings/ReferenceData/"
VOCAB, WIDTH, LENGTH, RATE = 24, 8, 7, 0.05


def ids(batch, texts, seed, first=5):
    """Random ids with padding (0) at the end of some rows."""
    generator = torch.Generator().manual_seed(seed)
    values = torch.randint(first, VOCAB, (batch, texts, LENGTH), generator=generator)
    for row in range(batch):
        for text in range(texts):
            values[row, text, LENGTH - (row + text) % 4:] = 0
    return values


def bert(kind, **extra):
    config = BertConfig(vocab_size=VOCAB, hidden_size=WIDTH, num_hidden_layers=2, num_attention_heads=2, intermediate_size=12,
                        max_position_embeddings=10, hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0,
                        attn_implementation="eager", **extra)
    return settle(kind(config))


def settle(model, seed=0):
    """Weights drawn anew, exact in float32; the model in float64."""
    generator = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for name, p in model.named_parameters():
            noise = torch.randn(p.shape, generator=generator, dtype=torch.float32) * 0.3
            p.copy_(noise + 1 if ("LayerNorm.weight" in name or "ln_" in name and name.endswith("weight")) else noise)
    return model.double()


def weights(model, keep=lambda name: True):
    return {name: {"shape": list(p.shape), "values": [float(v) for v in p.detach().float().reshape(-1)]}
            for name, p in model.named_parameters() if keep(name)}


def mean(states, mask):
    mask = mask.unsqueeze(-1).to(states.dtype)
    return (states * mask).sum(1) / mask.sum(1)


def weighted_mean(states, mask):
    return mean_of(states, mask * torch.arange(1, mask.shape[1] + 1))


def mean_of(states, weight):
    weight = weight.unsqueeze(-1).to(states.dtype)
    return (states * weight).sum(1) / weight.sum(1)


class Sentences(nn.Module):
    """What the sentence-transformers losses ask of a model: a dictionary with the sentence embedding."""

    def __init__(self, encoder, pool):
        super().__init__()
        self.encoder, self.pool = encoder, pool

    def forward(self, features):
        rows = features["input_ids"]
        mask = (rows != 0).long()
        return {**features, "sentence_embedding": self.pool(self.encoder(input_ids=rows, attention_mask=mask).last_hidden_state, mask)}


def plain(value):
    return [float(v) for v in value.detach().reshape(-1)]


def case(embed, loss, parameters, inputs, target=None):
    """Embeddings of every text, the loss, and the embeddings after one step of plain gradient descent."""
    rows = inputs.reshape(-1, LENGTH)
    before = embed(rows)
    value = loss()
    parameters = list(parameters)
    for p in parameters:
        p.grad = None
    value.backward()
    with torch.no_grad():
        for p in parameters:
            if p.grad is not None:
                p -= RATE * p.grad
    after = embed(rows)
    return {"ids": inputs.reshape(-1).tolist(), "shape": list(inputs.shape), "target": target, "width": before.shape[-1],
            "embeddings": plain(before), "loss": float(value.detach()), "after": plain(after), "rate": RATE}


def sbert():
    from sentence_transformers.losses import CosineSimilarityLoss, SoftmaxLoss, TripletLoss
    out = {}
    for name in ["classification", "cosine", "triplet"]:
        model = Sentences(bert(lambda c: BertModel(c, add_pooling_layer=False)), mean)
        inputs = ids(3, 3 if name == "triplet" else 2, 11)
        features = [{"input_ids": inputs[:, i]} for i in range(inputs.shape[1])]
        stored = weights(model.encoder)
        head = None
        if name == "classification":
            target = torch.tensor([0, 2, 1])
            loss = SoftmaxLoss(model, sentence_embedding_dimension=WIDTH, num_labels=3)
            loss.classifier = nn.Linear(3 * WIDTH, 3, bias=False)
            settle(loss.classifier, 3)
            head = plain(loss.classifier.weight)
        elif name == "cosine":
            target = torch.tensor([0.9, 0.1, 0.4], dtype=torch.float64)
            loss = CosineSimilarityLoss(model)
        else:
            target = None
            loss = TripletLoss(model, triplet_margin=1.0)
        labels = target if target is not None else torch.zeros(3)
        run = lambda: loss([dict(f) for f in features], labels)
        out[name] = case(lambda rows: model({"input_ids": rows})["sentence_embedding"], run, loss.parameters(), inputs,
                         None if target is None else plain(target))
        out[name].update(weights=stored, head=head)
    return out


def ranking(encoder, pool, scale, nested=None, trained=None, first=5):
    from sentence_transformers.losses import MatryoshkaLoss, MultipleNegativesRankingLoss
    model = Sentences(encoder, pool)
    inputs = ids(3, 3, 12, first)
    loss = MultipleNegativesRankingLoss(model, scale=scale)
    if nested:
        loss = MatryoshkaLoss(model, loss, matryoshka_dims=nested)
    stored = weights(encoder)
    chosen = [p for n, p in encoder.named_parameters() if trained is None or trained(n)]
    result = case(lambda rows: model({"input_ids": rows})["sentence_embedding"],
                  lambda: loss([{"input_ids": inputs[:, i]} for i in range(3)], torch.zeros(3)), chosen, inputs)
    result["weights"] = stored
    return result


def simcse():
    path = os.environ["SIMCSE_MODELS"]
    wanted = {"MLPLayer", "Similarity", "Pooler", "cl_forward"}
    tree = ast.parse(open(path, encoding="utf-8").read())
    tree.body = [n for n in tree.body if getattr(n, "name", None) in wanted]
    from transformers.modeling_outputs import SequenceClassifierOutput
    space = {"torch": torch, "nn": nn, "dist": torch.distributed, "SequenceClassifierOutput": SequenceClassifierOutput}
    exec(compile(tree, path, "exec"), space)
    out = {}
    for name in ["supervised", "unsupervised"]:
        encoder = bert(lambda c: BertModel(c, add_pooling_layer=False))
        cls = types.SimpleNamespace(
            config=encoder.config, training=False, device=torch.device("cpu"), pooler_type="cls",
            model_args=types.SimpleNamespace(pooler_type="cls", temp=0.05, hard_negative_weight=0.7, do_mlm=False, mlm_weight=0.1),
            pooler=space["Pooler"]("cls"), sim=space["Similarity"](temp=0.05), mlp=settle(space["MLPLayer"](encoder.config), 4))
        groups = ids(3, 3, 13) if name == "supervised" else ids(3, 1, 13).repeat(1, 2, 1)

        def embed(rows, encoder=encoder, cls=cls, name=name):
            state = encoder(input_ids=rows, attention_mask=(rows != 0).long()).last_hidden_state[:, 0]
            return cls.mlp(state) if name == "supervised" else state

        def loss(encoder=encoder, cls=cls, groups=groups):
            return space["cl_forward"](cls, encoder, input_ids=groups, attention_mask=(groups != 0).long(), return_dict=True).loss

        stored = weights(encoder)
        stored.update({"mlp." + n: w for n, w in weights(cls.mlp).items()})
        shown = groups if name == "supervised" else groups[:, 0]
        out[name] = case(embed, loss, [*encoder.parameters(), *cls.mlp.parameters()], shown)
        out[name]["weights"] = stored
    return out


def colbert():
    encoder = bert(lambda c: BertModel(c, add_pooling_layer=False))
    linear = settle(nn.Linear(WIDTH, 4, bias=False), 5)
    # 1 = [Q], 2 = [D], 4 = [MASK]. Queries are filled up with [MASK], which no token attends to but which score.
    inputs = ids(3, 3, 14)
    inputs[:, 0, 1], inputs[:, 1:, 1] = 1, 2
    query = inputs[:, 0]
    query[query == 0] = 4

    def embed(rows):
        mask = ((rows != 0) & (rows != 4)).long()
        vectors = linear(encoder(input_ids=rows, attention_mask=mask).last_hidden_state)
        return nn.functional.normalize(vectors, dim=-1) * (rows != 0).unsqueeze(-1)

    def loss():
        q = embed(query)
        scores = []
        for text in (1, 2):
            similarity = q @ embed(inputs[:, text]).transpose(1, 2)
            similarity = similarity.masked_fill((inputs[:, text] == 0).unsqueeze(1), -9999)
            scores.append(similarity.max(-1).values.sum(-1))
        return nn.functional.cross_entropy(torch.stack(scores, 1), torch.zeros(3, dtype=torch.long))

    stored = {**{"bert." + n: w for n, w in weights(encoder).items()}, "linear.weight": weights(linear)["weight"]}
    result = case(embed, loss, [*encoder.parameters(), *linear.parameters()], inputs)
    result["weights"] = stored
    return result


def splade():
    out = {}
    for name in ["sum", "max"]:
        model = bert(BertForMaskedLM)

        def embed(rows, model=model, name=name):
            mask = (rows != 0).long()
            values = torch.log(1 + torch.relu(model(input_ids=rows, attention_mask=mask).logits)) * mask.unsqueeze(-1)
            return values.sum(1) if name == "sum" else values.max(1).values

        inputs = ids(3, 3, 15)

        def loss(embed=embed, inputs=inputs):
            q, positive, negative = (embed(inputs[:, i]) for i in range(3))
            total = 0
            for i in range(3):
                scores = torch.stack([q[i] @ positive[i], q[i] @ negative[i]] + [q[i] @ positive[j] for j in range(3) if j != i])
                total = total - (scores[0] - torch.logsumexp(scores, 0)) / 3
            flops = lambda x: (x.mean(0) ** 2).sum()
            return total + 0.01 * flops(q) + 0.02 * flops(torch.cat([positive, negative]))

        stored = weights(model)
        out[name] = case(embed, loss, model.parameters(), inputs)
        out[name]["weights"] = stored
    return out


def sgpt():
    config = GPTNeoConfig(vocab_size=VOCAB, hidden_size=WIDTH, num_layers=2, attention_types=[[["global", "local"], 1]], num_heads=2,
                          intermediate_size=12, window_size=3, max_position_embeddings=10, attention_dropout=0.0, embed_dropout=0.0,
                          resid_dropout=0.0, attn_implementation="eager")
    result = ranking(settle(GPTNeoModel(config)), weighted_mean, 20.0, trained=lambda n: n.endswith(".bias"))
    return result


def main():
    args = _fixture.parse_args(__doc__.splitlines()[0])
    encoder = lambda: bert(lambda c: BertModel(c, add_pooling_layer=False))
    first = lambda states, mask: states[:, 0]
    cases = {
        **{"sbert-" + k: v for k, v in sbert().items()},
        **{"simcse-" + k: v for k, v in simcse().items()},
        "bge": ranking(encoder(), first, 50.0),
        "matryoshka": ranking(encoder(), first, 20.0, nested=[2, 4, 8]),
        "colbert": colbert(),
        **{"splade-" + k: v for k, v in splade().items()},
        "sgpt": sgpt(),
    }
    comparison = _fixture.Comparison("sentence embeddings")
    for name, data in cases.items():
        path = FOLDER + name + ".json"
        if args.write:
            os.makedirs(os.path.dirname(_fixture.fixture_path(path)), exist_ok=True)
            _fixture.save(path, data, __file__)
            continue
        committed = _fixture.load(path)
        for key in ("embeddings", "after"):
            comparison.floats(f"{name} {key}", committed[key], data[key], 1e-9, dtype="float64")
        comparison.floats(f"{name} loss", [committed["loss"]], [data["loss"]], 1e-9, dtype="float64")
    if not args.write:
        comparison.report(exact=False)


if __name__ == "__main__":
    main()
