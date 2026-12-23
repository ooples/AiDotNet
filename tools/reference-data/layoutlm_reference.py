"""A small random LayoutLM, run by Hugging Face transformers 4.57.1 on the CPU.

Token classification, question answering and page classification: the logits of a padded batch, the loss, and the logits after
one SGD step. Weights are rounded to float32 values so the fixture reproduces them exactly.
"""
import torch
from transformers import (LayoutLMConfig, LayoutLMForQuestionAnswering, LayoutLMForSequenceClassification,
                          LayoutLMForTokenClassification)

from _fixture import Comparison, flat, load, parse_args, save

FIXTURE = "tests/AiDotNet.Tests/UnitTests/Document/ReferenceData/layoutlm_reference.json"
RATE = 0.1
CASES = {
    "tokens": (LayoutLMForTokenClassification, 3),
    "question": (LayoutLMForQuestionAnswering, 2),
    "page": (LayoutLMForSequenceClassification, 4),
}


def build(case):
    kind, labels = CASES[case]
    return kind(LayoutLMConfig(
        vocab_size=15, hidden_size=12, num_hidden_layers=2, num_attention_heads=2, intermediate_size=16,
        hidden_dropout_prob=0.0, attention_probs_dropout_prob=0.0, max_position_embeddings=8, type_vocab_size=2,
        layer_norm_eps=1e-12, pad_token_id=0, max_2d_position_embeddings=64, num_labels=labels)).to(torch.float64).eval()


def forward(model, case, data):
    ids = torch.tensor(data["ids"])
    out = model(input_ids=ids, bbox=torch.tensor(data["boxes"]), attention_mask=(ids != 0).long())
    return torch.stack([out.start_logits, out.end_logits], 1) if case == "question" else out.logits


def run(model, case, data):
    def loss_of(logits):
        targets = torch.tensor(data["targets"][case])
        return torch.nn.functional.cross_entropy(logits.reshape(-1, logits.shape[-1]), targets.reshape(-1), ignore_index=-100)

    before = forward(model, case, data)
    loss = loss_of(before)
    model.zero_grad()
    loss.backward()
    with torch.no_grad():
        for parameter in model.parameters():
            if parameter.grad is not None:
                parameter -= RATE * parameter.grad
    return {"logits": before.reshape(-1).tolist(), "loss": float(loss.detach()),
            "logits_after_step": forward(model, case, data).detach().reshape(-1).tolist()}


def main():
    args = parse_args(__doc__)
    torch.manual_seed(3188)
    if args.write:
        data = {
            "rate": RATE,
            "ids": [[1, 5, 7, 3, 9, 2], [1, 8, 11, 2, 0, 0]],
            "boxes": [[[0, 0, 0, 0], [3, 4, 20, 12], [22, 4, 40, 12], [3, 30, 18, 41], [20, 29, 63, 40], [0, 0, 0, 0]],
                      [[0, 0, 0, 0], [10, 50, 30, 60], [35, 51, 60, 61], [0, 0, 0, 0], [0, 0, 0, 0], [0, 0, 0, 0]]],
            "targets": {
                "tokens": [[-100, 0, 1, 2, -100, -100], [-100, 2, 0, -100, -100, -100]],
                "question": [[1, 3], [2, 2]],
                "page": [3, 1],
            },
            "cases": {},
        }
    else:
        data = load(FIXTURE)
    check = Comparison("layoutlm")
    shared = None
    for case in CASES:
        model = build(case)
        state = model.state_dict()
        if args.write:
            with torch.no_grad():
                for parameter in model.parameters():
                    if parameter.dim() > 1 or parameter.abs().sum() == 0:
                        parameter.normal_(0.0, 0.2)
                    parameter.copy_(parameter.float().double())
            if shared is None:
                shared = {k: v.clone() for k, v in state.items() if k.startswith("layoutlm.")}
                data["encoder"] = {k: {"shape": list(v.shape), "values": flat(v)} for k, v in shared.items()}
            model.load_state_dict(shared, strict=False)
            head = {k: v for k, v in model.state_dict().items() if not k.startswith("layoutlm.")}
            entry = {"head": {k: {"shape": list(v.shape), "values": flat(v)} for k, v in head.items()}}
            entry.update(run(model, case, data))
            data["cases"][case] = entry
        else:
            entry = data["cases"][case]
            tensors = {**data["encoder"], **entry["head"]}
            model.load_state_dict({k: torch.tensor(v["values"], dtype=torch.float64).reshape(v["shape"]) for k, v in tensors.items()},
                                  strict=False)
            for key, value in run(model, case, data).items():
                check.floats(f"{case}.{key}", entry[key], value, relative_tolerance=1e-6)
    if args.write:
        save(FIXTURE, data, __file__)
    else:
        check.report(exact=False)


if __name__ == "__main__":
    main()
