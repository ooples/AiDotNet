"""Reference for BertTextEncoder: Hugging Face BertModel(add_pooling_layer=False) last_hidden_state on a tiny config.

A seeded tiny BERT (hidden 32, 2 layers, 4 heads, intermediate 128, 512 positions) over the 40-token vocabulary
tests/AiDotNet.Tests/ComputerVision/ReferenceData/bert_text_encoder_vocab.txt. The weights are written as safetensors
(bert_text_encoder_reference.safetensors, Hugging Face names under the "bert." prefix of BertForMaskedLM-style
checkpoints); for each text the tokenizer runs as UNINEXT's does (padding="max_length", truncation, max_length 12:
[CLS] ... [SEP] then [PAD]) and the fixture records the ids, the attention mask and last_hidden_state.

Run: F:/refvenv/Scripts/python.exe -I tools/reference-data/bert_text_encoder_reference.py --write
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import _fixture  # noqa: E402
import torch  # noqa: E402
from safetensors.torch import save_file  # noqa: E402
from transformers import BertConfig, BertModel, BertTokenizer  # noqa: E402

DATA = "tests/AiDotNet.Tests/ComputerVision/ReferenceData"
MAX_LENGTH = 12
TEXTS = [
    "the man in the red shirt",                                                   # padding
    "person. bicycle. car",                                                       # a class-name caption
    "the man in the red shirt on the left along the band of the bottom object",   # truncated at 12
    "Zebra crossing, blue dogs",                                                  # unknown words, lowercasing, ##s
    "",                                                                           # [CLS] [SEP] only
]


def main():
    args = _fixture.parse_args(__doc__)
    torch.manual_seed(0)
    config = BertConfig(vocab_size=40, hidden_size=32, num_hidden_layers=2, num_attention_heads=4, intermediate_size=128,
                        max_position_embeddings=512, type_vocab_size=2, layer_norm_eps=1e-12)
    model = BertModel(config, add_pooling_layer=False).double().eval()
    with torch.no_grad():
        for p in model.parameters():
            p.add_(0.05 * torch.randn_like(p))   # move LayerNorms and biases off their initial values
            p.copy_(p.float().double())          # the stored float32 values, so the double reference reads the same weights
    tokenizer = BertTokenizer(_fixture.fixture_path(f"{DATA}/bert_text_encoder_vocab.txt"), do_lower_case=True)
    cases = []
    for text in TEXTS:
        encoded = tokenizer(text, padding="max_length", truncation=True, max_length=MAX_LENGTH, return_tensors="pt")
        with torch.no_grad():
            hidden = model(input_ids=encoded["input_ids"], attention_mask=encoded["attention_mask"]).last_hidden_state[0]
        cases.append({"text": text, "ids": encoded["input_ids"][0].tolist(), "mask": encoded["attention_mask"][0].tolist(),
                      "hidden": hidden.reshape(-1).tolist()})
    fixture = {"hidden": 32, "layers": 2, "heads": 4, "max_length": MAX_LENGTH, "cases": cases}
    path = _fixture.fixture_path(f"{DATA}/bert_text_encoder_reference.json")
    if args.write:
        state = {f"bert.{k}": v.float().contiguous() for k, v in model.state_dict().items()}
        save_file(state, _fixture.fixture_path(f"{DATA}/bert_text_encoder_reference.safetensors"))
        _fixture.write_json(path, fixture)
    else:
        old = _fixture.load(f"{DATA}/bert_text_encoder_reference.json")
        assert [c["ids"] for c in old["cases"]] == [c["ids"] for c in cases]
        print("verified")


if __name__ == "__main__":
    main()
