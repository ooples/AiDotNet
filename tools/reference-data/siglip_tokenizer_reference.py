"""Token ids of the published SigLIP and SigLIP 2 tokenizers, for SigLIPTokenizationTests.

    python siglip_tokenizer_reference.py --write     # regenerate the fixture
    python siglip_tokenizer_reference.py             # verify it

Needs transformers and huggingface_hub; it downloads two tokenizer files (2.4 MB and 34 MB), no weights.

The fixture holds a cut of each published tokenizer.json (Apache-2.0): every piece and merge that can take part in the
prompts below, with its score or its order. The script checks that the cut segments every prompt as the whole file does.
The ids are those of the cut. The prompts go through transformers' own tokenizer classes, padded and truncated to 64.
"""
import argparse
import json
import os
import sys
import tempfile

FIXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tests", "AiDotNet.Tests",
                       "NeuralNetworks", "ReferenceData", "siglip_tokenizer_reference.json")
REPOSITORIES = {
    "siglip": ("google/siglip-base-patch16-224", "7fd15f0689c79d79e38b1c2e2e2370a7bf2761ed"),
    "siglip2": ("google/siglip2-base-patch16-224", "75de2d55ec2d0b4efc50b3e9ad70dba96a7b2fa2"),
}
LENGTH = 64
PROMPTS = [
    "",
    "A photo of Z\u00fcrich, isn't it?",
    "Hello   World",
    "  a CAT.  ",
    "e\u0301t\u00e9 \uff21\uff22 \ufb01n",
    "\U0001f600\U0001f680 \u732b",
    "two dogs " * 40,
]


def cut_unigram(full, texts):
    model = full["model"]
    lowest = min(score for _, score in model["vocab"])
    kept, lowest_kept = [], False
    for index, (piece, score) in enumerate(model["vocab"]):
        special = index < 3 or (piece.startswith("<0x") and piece.endswith(">"))
        # The score of an unknown character depends on the lowest score of the vocabulary.
        lowest_piece = score == lowest and not lowest_kept
        if special or lowest_piece or any(piece in text for text in texts):
            kept.append([piece, score])
            lowest_kept |= score == lowest
    return dict(full, model=dict(model, vocab=kept))


def cut_bpe(full, texts):
    model = full["model"]
    merges = [m if isinstance(m, list) else m.split(" ", 1) for m in model["merges"]]
    merges = [m for m in merges if any("".join(m) in text for text in texts)]
    pieces = {"".join(m) for m in merges} | {part for m in merges for part in m} | {c for text in texts for c in text}
    specials = {"<pad>", "<eos>", "<bos>", "<unk>"}
    kept = [p for p, _ in sorted(model["vocab"].items(), key=lambda item: item[1])
            if p in pieces or p in specials or (p.startswith("<0x") and p.endswith(">"))]
    ids = {piece: index for index, piece in enumerate(kept)}
    added = [dict(token, id=ids[token["content"]]) for token in full["added_tokens"] if token["content"] in specials]
    full = dict(full, added_tokens=added, model=dict(model, vocab=ids, merges=merges))
    for special in full["post_processor"].get("special_tokens", {}).values():
        special["ids"] = [ids[token] for token in special["tokens"]]
    if full.get("padding"):
        full["padding"]["pad_id"] = ids[full["padding"]["pad_token"]]
    return full


def tokenizer(cls, tokenizer_json, config):
    with tempfile.TemporaryDirectory() as folder:
        for name, content in (("tokenizer.json", tokenizer_json), ("tokenizer_config.json", config)):
            with open(os.path.join(folder, name), "w", encoding="utf-8") as file:
                json.dump(content, file)
        return cls.from_pretrained(folder)


def compute():
    import transformers
    from huggingface_hub import hf_hub_download

    result = {"length": LENGTH, "prompts": PROMPTS}
    for name, (repository, revision) in REPOSITORIES.items():
        def read(file):
            with open(hf_hub_download(repository, file, revision=revision), encoding="utf-8") as stream:
                return json.load(stream)
        full, config = read("tokenizer.json"), read("tokenizer_config.json")
        cls = transformers.PreTrainedTokenizerFast if name == "siglip" else transformers.Siglip2Tokenizer
        config = {key: config[key] for key in ("tokenizer_class", "do_lower_case", "add_bos_token", "add_eos_token",
                                               "pad_token", "eos_token", "bos_token", "unk_token", "model_max_length")
                  if key in config}
        official = tokenizer(cls, full, config)
        texts = [official.backend_tokenizer.normalizer.normalize_str(prompt) for prompt in PROMPTS]
        texts = ["\u2581" + text.replace(" ", "\u2581") for text in texts]
        cut = cut_unigram(full, texts) if name == "siglip" else cut_bpe(full, texts)
        small = tokenizer(cls, cut, config)
        ids = []
        for prompt in PROMPTS:
            arguments = dict(padding="max_length", truncation=True, max_length=LENGTH)
            whole = official.convert_ids_to_tokens(official(prompt, **arguments)["input_ids"])
            row = small(prompt, **arguments)["input_ids"]
            if small.convert_ids_to_tokens(row) != whole or len(row) != LENGTH:
                raise SystemExit(f"{name}: the cut tokenizer splits {prompt!r} differently from the published one")
            ids.append(row)
        result[name] = {"source": f"{repository}@{revision}", "tokenizer.json": cut, "tokenizer_config.json": config, "ids": ids}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    result = compute()
    if args.write:
        with open(FIXTURE, "w", encoding="utf-8", newline="\n") as file:
            json.dump(result, file, separators=(",", ":"))
            file.write("\n")
        print("wrote", os.path.getsize(FIXTURE), "bytes")
        return
    with open(FIXTURE, encoding="utf-8") as file:
        if json.load(file) != json.loads(json.dumps(result)):
            sys.exit("the fixture does not match")
    print("fixture matches")


if __name__ == "__main__":
    main()
