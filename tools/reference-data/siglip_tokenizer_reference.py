"""Token ids of the published SigLIP and SigLIP 2 tokenizers, for SigLIPTokenizationTests, and of CLIP's, for ClipTokenizerReferenceTests.

    python siglip_tokenizer_reference.py --write     # regenerate the fixture
    python siglip_tokenizer_reference.py             # verify it
    python siglip_tokenizer_reference.py --clip FOLDER [--write]

FOLDER holds vocab.json, merges.txt, tokenizer.json and tokenizer_config.json of openai/clip-vit-base-patch32.

Needs transformers and huggingface_hub; it downloads two tokenizer files (2.4 MB and 34 MB), no weights.

The fixture holds a cut of each published tokenizer.json (Apache-2.0): every piece and merge that can take part in the
prompts below, with its score or its order. The script checks that the cut segments every prompt as the whole file does.
The ids are those of the cut. The prompts go through transformers' own tokenizer classes, padded and truncated to 64.
"""
import argparse
import json
import os
import pathlib
import re
import sys
import tempfile

FIXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tests", "AiDotNet.Tests",
                       "NeuralNetworks", "ReferenceData", "siglip_tokenizer_reference.json")
CLIP_FIXTURE = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "tests", "AiDotNet.Tests",
                            "Tokenization", "ReferenceData", "clip_tokenizer_reference.json")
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


CLIP_TEXTS = [
    "a photo of a cat", "a photo of a cat.", "A Photo Of A CAT", "itap of a remote control.", "a origami ping-pong ball.",
    "a {} in a video game.", "  leading and   double  spaces ", "tab\tand\nnewline", "", " ",
    "Hello, world!", "wait... what?!", "(parentheses) [brackets] {braces}", "a/b\\c|d", "\"quoted\" 'single'", "semi;colon:colon",
    "# hash ## double #tag", "@ user@example.com @", ":) ;-) :-(", "100% & more * stars ^ ~ `tick`", "-- dash \u2014 em \u2013 en \u2026", "$5.00 \u20ac7 \u00a39",
    "it's we'll they're I've I'm he'd don't", "IT'S WE'LL THEY'RE", "rock 'n' roll", "the dogs' bowls", "it\u2019s a curly apostrophe",
    "0 1 2 10 123 2024", "3.14159", "1,000,000", "4x4 mp3 b2b h2o", "iphone12pro", "2nd 3rd 21st", "\u00bd cup x\u00b2 \u2167",
    "caf\u00e9 na\u00efve r\u00e9sum\u00e9", "cafe\u0301 decomposed", "\u00c0\u00c9\u00ce\u00d5\u00dc \u00e7a", "Stra\u00dfe GRO\u00df", "\u0141\u00f3d\u017a \u010de\u0161tina", "\u0130stanbul \u0131\u015f\u0131k",
    "\u041f\u0440\u0438\u0432\u0435\u0442 \u043c\u0438\u0440", "\u0393\u03b5\u03b9\u03ac \u03c3\u03bf\u03c5", "\u65e5\u672c\u8a9e \u306e \u30c6\u30ad\u30b9\u30c8", "\u4e2d\u6587\u6587\u672c", "\ud55c\uad6d\uc5b4", "\u0645\u0631\u062d\u0628\u0627", "\u0939\u093f\u0928\u094d\u0926\u0940", "\uff21\uff22\uff23 full width",
    "\U0001F600", "cat \U0001F600\U0001F600 dog", "\U0001F468\u200d\U0001F469\u200d\U0001F467 family", "\u2764\ufe0f heart \U0001F1EB\U0001F1F7", "zero\u200bwidth non\u00a0breaking",
    "<|endoftext|> in the middle", "a <|startoftext|> marker <|endoftext|>", "supercalifragilisticexpialidocious", "antidisestablishmentarianism pneumonoultramicroscopic", "aaaaaaaaaaaaaaaaaaaaaaaa",
    "astronaut riding a horse, trending on artstation, 8k, ultra-detailed",
    ("a very long prompt about a castle on a hill at dawn, " * 9).strip(),
    " ".join(str(n) for n in range(60)),
    ("mixed 'quotes', caf\u00e9s & 12 emoji \U0001F600! " * 8).strip(),
]


def applied_merges(words, ranks):
    """The merges BPE picks for the byte-level words, and every symbol on the way."""
    used, symbols = set(), set()
    for word in words:
        parts = list(word[:-1]) + [word[-1] + "</w>"]
        symbols.update(parts)
        while len(parts) > 1:
            best = min(zip(parts, parts[1:]), key=lambda pair: ranks.get(pair, len(ranks)))
            if best not in ranks:
                break
            used.add(best)
            merged, i = [], 0
            while i < len(parts):
                if tuple(parts[i:i + 2]) == best:
                    merged.append("".join(best))
                    i += 2
                else:
                    merged.append(parts[i])
                    i += 1
            parts = merged
            symbols.update(parts)
    return used, symbols


def clip_cases(tokenizer):
    result = []
    for text in CLIP_TEXTS:
        ids = tokenizer(text)["input_ids"]
        fixed = tokenizer(text, padding="max_length", truncation=True, max_length=77)
        result.append({"text": text, "ids": ids, "decoded": tokenizer.decode(ids, skip_special_tokens=True),
                       "ids77": fixed["input_ids"], "mask77": fixed["attention_mask"]})
    return result


def compute_clip(folder):
    """OpenAI CLIP's published vocabulary (MIT) with Hugging Face's CLIPTokenizer. The cut keeps the merges the texts use and the
    tokens they form, with their published ids and order."""
    from transformers import CLIPTokenizer

    folder = pathlib.Path(folder)
    full = CLIPTokenizer.from_pretrained(folder)
    vocab = json.loads((folder / "vocab.json").read_text(encoding="utf-8"))
    lines = (folder / "merges.txt").read_text(encoding="utf-8").split("\n")[1:]
    ranks = {tuple(line.split(" ")): i for i, line in enumerate(l for l in lines if l)}
    backend = full.backend_tokenizer
    words = [word for text in CLIP_TEXTS for part in re.split(r"<\|startoftext\|>|<\|endoftext\|>", text)
             for word, _ in backend.pre_tokenizer.pre_tokenize_str(backend.normalizer.normalize_str(part))]
    used, symbols = applied_merges(words, ranks)
    small_vocab = {t: i for t, i in vocab.items() if t in symbols or t in ("<|startoftext|>", "<|endoftext|>")}
    small_merges = sorted(used, key=ranks.get)
    assert any(a.startswith("#") for a, _ in small_merges), "one merge must start with '#'"

    expected = clip_cases(full)
    small = CLIPTokenizer(vocab=small_vocab, merges=small_merges)
    assert clip_cases(small) == expected, "the reduced vocabulary changes a result"
    with tempfile.TemporaryDirectory() as out:
        small.save_pretrained(out)
        state = json.loads((pathlib.Path(out) / "tokenizer.json").read_text(encoding="utf-8"))
    state["truncation"] = state["padding"] = None
    return {"vocab": small_vocab, "merges": [" ".join(m) for m in small_merges], "tokenizer_json": state, "cases": expected}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true")
    parser.add_argument("--clip", metavar="FOLDER", help="the folder with CLIP's published tokenizer files")
    args = parser.parse_args()
    fixture = CLIP_FIXTURE if args.clip else FIXTURE
    result = compute_clip(args.clip) if args.clip else compute()
    if args.write:
        with open(fixture, "w", encoding="utf-8", newline="\n") as file:
            json.dump(result, file, separators=(",", ":"))
            file.write("\n")
        print("wrote", os.path.getsize(fixture), "bytes")
        return
    with open(fixture, encoding="utf-8") as file:
        if json.load(file) != json.loads(json.dumps(result)):
            sys.exit("the fixture does not match")
    print("fixture matches")


if __name__ == "__main__":
    main()
