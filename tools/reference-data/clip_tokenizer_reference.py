"""Token ids of Hugging Face's CLIPTokenizer (Apache-2.0, run only) with OpenAI CLIP's published vocabulary (MIT).

    python clip_tokenizer_reference.py FOLDER          rewrites tests/AiDotNet.Tests/Tokenization/ReferenceData/clip_tokenizer_reference.json
    python clip_tokenizer_reference.py FOLDER --check  compares it with a fresh run

FOLDER holds vocab.json, merges.txt, tokenizer.json and tokenizer_config.json of openai/clip-vit-base-patch32. Needs transformers.
The fixture keeps only the merges these texts use and the tokens they form, with their published ids and in their published
order. Leaving out merges that never apply changes no result, which the script verifies with Hugging Face's tokenizer.
"""
import json
import pathlib
import re
import sys
import tempfile

import tokenizers
from transformers import CLIPTokenizer

TEXTS = [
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


def cases(tokenizer):
    result = []
    for text in TEXTS:
        ids = tokenizer(text)["input_ids"]
        fixed = tokenizer(text, padding="max_length", truncation=True, max_length=77)
        result.append({"text": text, "ids": ids, "decoded": tokenizer.decode(ids, skip_special_tokens=True),
                       "ids77": fixed["input_ids"], "mask77": fixed["attention_mask"]})
    return result


def build(folder):
    full = CLIPTokenizer.from_pretrained(folder)
    vocab = json.loads((folder / "vocab.json").read_text(encoding="utf-8"))
    lines = (folder / "merges.txt").read_text(encoding="utf-8").split("\n")[1:]
    ranks = {tuple(line.split(" ")): i for i, line in enumerate(l for l in lines if l)}
    backend = full.backend_tokenizer
    words = [word for text in TEXTS for part in re.split(r"<\|startoftext\|>|<\|endoftext\|>", text)
             for word, _ in backend.pre_tokenizer.pre_tokenize_str(backend.normalizer.normalize_str(part))]
    used, symbols = applied_merges(words, ranks)
    small_vocab = {t: i for t, i in vocab.items() if t in symbols or t in ("<|startoftext|>", "<|endoftext|>")}
    small_merges = sorted(used, key=ranks.get)
    assert any(a.startswith("#") for a, _ in small_merges), "one merge must start with '#'"

    expected = cases(full)
    small = CLIPTokenizer(vocab=small_vocab, merges=small_merges)
    assert cases(small) == expected, "the reduced vocabulary changes a result"
    with tempfile.TemporaryDirectory() as out:
        small.save_pretrained(out)
        state = json.loads((pathlib.Path(out) / "tokenizer.json").read_text(encoding="utf-8"))
    state["truncation"] = state["padding"] = None
    return {"vocab": small_vocab, "merges": [" ".join(m) for m in small_merges], "tokenizer_json": state, "cases": expected}


if __name__ == "__main__":
    path = pathlib.Path(__file__).resolve().parents[2] / "tests/AiDotNet.Tests/Tokenization/ReferenceData/clip_tokenizer_reference.json"
    fresh = build(pathlib.Path(sys.argv[1]))
    if "--check" in sys.argv:
        same = json.loads(path.read_text(encoding="utf-8")) == fresh
        print("The fixture matches." if same else "The fixture differs.")
        sys.exit(0 if same else 1)
    path.write_text(json.dumps(fresh, ensure_ascii=True, separators=(",", ":")) + "\n", encoding="utf-8")
    print(len(TEXTS), "texts,", len(fresh["vocab"]), "tokens,", len(fresh["merges"]), "merges, tokenizers", tokenizers.__version__)
    print("longest:", max(len(c["ids"]) for c in fresh["cases"]))
