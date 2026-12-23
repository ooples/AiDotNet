"""Small random token classifiers of each BERT-like family, run by Hugging Face transformers 4.57.1 on the CPU.

For BERT, RoBERTa (also XLM-R's network), DistilBERT, ELECTRA with projected embeddings, and DeBERTa: the logits of a
padded batch, the loss with skipped labels, and the logits after one SGD step. Weights are rounded to float32 values
so the fixture reproduces them exactly.
"""
import torch
from transformers import (BertConfig, BertForTokenClassification, DebertaConfig, DebertaForTokenClassification,
                          DistilBertConfig, DistilBertForTokenClassification, ElectraConfig, ElectraForTokenClassification,
                          RobertaConfig, RobertaForTokenClassification)

from _fixture import Comparison, flat, load, parse_args, save

FIXTURE = "tests/AiDotNet.Tests/UnitTests/NER/ReferenceData/bert_ner_reference.json"
SHAPE = dict(vocab_size=13, hidden_size=8, num_hidden_layers=2, num_attention_heads=2, intermediate_size=12, num_labels=3,
             hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0)
MODELS = {
    "bert": lambda: BertForTokenClassification(BertConfig(max_position_embeddings=9, **SHAPE)),
    "roberta": lambda: RobertaForTokenClassification(RobertaConfig(max_position_embeddings=9, type_vocab_size=1, pad_token_id=1,
                                                                   layer_norm_eps=1e-5, **SHAPE)),
    "distilbert": lambda: DistilBertForTokenClassification(DistilBertConfig(
        vocab_size=13, dim=8, n_layers=2, n_heads=2, hidden_dim=12, max_position_embeddings=9, num_labels=3,
        dropout=0.0, attention_dropout=0.0)),
    "electra": lambda: ElectraForTokenClassification(ElectraConfig(embedding_size=6, max_position_embeddings=9, **SHAPE)),
    "deberta": lambda: DebertaForTokenClassification(DebertaConfig(
        max_position_embeddings=5, type_vocab_size=0, relative_attention=True, max_relative_positions=-1,
        position_biased_input=False, pos_att_type="c2p|p2c", layer_norm_eps=1e-7, **SHAPE)),
}
RATE = 0.5


def run(model, ids, padding, labels):
    mask = (ids != padding).long()
    before = model(input_ids=ids, attention_mask=mask).logits
    loss = torch.nn.functional.cross_entropy(before.reshape(-1, 3), labels.reshape(-1), ignore_index=-100)
    model.zero_grad()
    loss.backward()
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.grad is not None:
                parameter -= RATE * parameter.grad
    after = model(input_ids=ids, attention_mask=mask).logits
    return {"logits": flat(before), "loss": float(loss.detach()), "logits_after_step": flat(after)}


def main():
    args = parse_args(__doc__)
    torch.manual_seed(3188)
    data = {"rate": RATE, "models": {}} if args.write else load(FIXTURE)
    check = Comparison("bert_ner")
    for name, build in MODELS.items():
        model = build().to(torch.float64).eval()
        if args.write:
            padding = 1 if name == "roberta" else 0
            # Seven tokens: longer than DeBERTa's largest relative distance here (5), so distances are clipped too.
            ids = torch.tensor([[2, 5, 7, 3, 9, 12, 4], [2, 8, 11, 6, padding, padding, padding]])
            labels = torch.tensor([[-100, 0, 1, -100, 2, 1, 0], [-100, 2, 0, 1, -100, -100, -100]])
            with torch.no_grad():
                for parameter in model.parameters():
                    if parameter.dim() == 1 and parameter.abs().sum() == 0 or parameter.dim() == 2:
                        parameter.normal_(0.0, 0.3)
                    parameter.copy_(parameter.float().double())
            state = {k: v for k, v in model.state_dict().items() if v.is_floating_point()}
            entry = {"padding": padding, "ids": ids.tolist(), "labels": labels.tolist(),
                     "state": {k: {"shape": list(v.shape), "values": flat(v)} for k, v in state.items()}}
            entry.update(run(model, ids, padding, labels))
            data["models"][name] = entry
        else:
            entry = data["models"][name]
            model.load_state_dict({k: torch.tensor(v["values"], dtype=torch.float64).reshape(v["shape"])
                                   for k, v in entry["state"].items()}, strict=False)
            result = run(model, torch.tensor(entry["ids"]), entry["padding"], torch.tensor(entry["labels"]))
            for key, value in result.items():
                check.floats(f"{name}.{key}", entry[key], value, relative_tolerance=1e-6)
    if args.write:
        save(FIXTURE, data, __file__)
    else:
        check.report(exact=False)


if __name__ == "__main__":
    main()
