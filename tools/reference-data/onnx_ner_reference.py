"""A small random BERT token classifier, exported to ONNX by torch and run by Hugging Face transformers 4.57.1 on the CPU.

The fixture holds the graph (base64), the config.json that Hugging Face writes next to it, and the scores of a padded batch
from the PyTorch model. No published weights are used.
"""
import base64
import io
import json

import torch
from transformers import BertConfig, BertForTokenClassification

from _fixture import Comparison, load, parse_args, save

FIXTURE = "tests/AiDotNet.Tests/UnitTests/NER/ReferenceData/onnx_ner_reference.json"
LABELS = ["O", "B-GENE", "I-GENE", "B-DRUG"]


class Scores(torch.nn.Module):
    """The graph's inputs and output, named as Hugging Face's Optimum names them."""

    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, input_ids, attention_mask, token_type_ids):
        return self.model(input_ids=input_ids, attention_mask=attention_mask, token_type_ids=token_type_ids).logits


def run(state, ids):
    config = BertConfig(**state["config"], attn_implementation="eager")
    model = BertForTokenClassification(config).eval()
    model.load_state_dict({k: torch.tensor(v["values"]).reshape(v["shape"]) for k, v in state["weights"].items()}, strict=False)
    ids = torch.tensor(ids)
    inputs = (ids, (ids != config.pad_token_id).long(), torch.zeros_like(ids))
    with torch.no_grad():
        return model, inputs, model(*inputs).logits.reshape(-1).tolist()


def main():
    args = parse_args(__doc__)
    if not args.write:
        data = load(FIXTURE)
        check = Comparison("onnx_ner")
        check.floats("logits", data["logits"], run(data["state"], data["ids"])[2], relative_tolerance=1e-5)
        check.report(exact=False)
        return
    torch.manual_seed(3188)
    settings = dict(vocab_size=15, hidden_size=12, num_hidden_layers=2, num_attention_heads=2, intermediate_size=16,
                    max_position_embeddings=10, type_vocab_size=2, pad_token_id=0, hidden_dropout_prob=0.0,
                    attention_probs_dropout_prob=0.0, initializer_range=0.2,
                    id2label={str(i): label for i, label in enumerate(LABELS)}, label2id={label: i for i, label in enumerate(LABELS)})
    fresh = BertForTokenClassification(BertConfig(**settings)).state_dict()
    state = {"config": settings, "weights": {k: {"shape": list(v.shape), "values": v.reshape(-1).tolist()}
                                             for k, v in fresh.items() if v.is_floating_point()}}
    ids = [[1, 5, 7, 3, 9, 2], [1, 8, 11, 2, 0, 0]]
    model, inputs, logits = run(state, ids)
    names = ["input_ids", "attention_mask", "token_type_ids"]
    graph = io.BytesIO()
    torch.onnx.export(Scores(model), inputs, graph, input_names=names, output_names=["logits"], opset_version=17, dynamo=False,
                      dynamic_axes={name: {0: "batch", 1: "length"} for name in names + ["logits"]})
    save(FIXTURE, {"ids": ids, "logits": logits, "config_json": json.loads(model.config.to_json_string()),
                   "graph": base64.b64encode(graph.getvalue()).decode("ascii"), "state": state}, __file__)


if __name__ == "__main__":
    main()
