"""Kimi tokenizer reference: Moonshot AI's published TikTokenTokenizer (MIT) on texts in many scripts.

Needs tokenization_moonshot.py, tiktoken.model and tokenizer_config.json of moonshotai/Kimi-VL-A3B-Instruct in a directory. The
fixture holds a small vocabulary of the same kind: the 256 bytes and every published token inside the texts, in the published
order, with new ranks. Records the ids and the decoded text of each case with it.
Default: verify; --write: regenerate tests/AiDotNet.Tests/Tokenization/ReferenceData/kimi_tokenizer_reference.json.
"""
import argparse
import ast
import base64
import json
import os
import sys
import tempfile

FIXTURE = "tests/AiDotNet.Tests/Tokenization/ReferenceData/kimi_tokenizer_reference.json"
TEXTS = [
    "", " ", "\n", "Hello, world!", "What is\nthis? ", "It's they're WE'VE I'LL he'd 'tis don'T", "it\u2019s", "x'\u017f y'\u017fz",
    "camelCaseWord HTTPServer XMLHttpRequest iPhone McDonald's", "ABC abc Abc aBC ABc", "\u01c5ungla \u01c4 \u01c6",
    "\u4f60\u597d\uff0c\u4e16\u754c\uff01", "Kimi\u662f\u4e00\u4e2aAI\u52a9\u624b2025\u5e74", "\u3007\u3005\u3021 \u4eba\u3005", "\u2f00\u2e80\u4e00", "\U00020000\U0002a700a \U00030000",
    "\u3053\u3093\u306b\u3061\u306f\u6f22\u5b57\u30ab\u30bf\u30ab\u30ca", "\uc548\ub155\ud558\uc138\uc694 \uc138\uacc4", "\u041f\u0440\u0438\u0432\u0435\u0442 \u041c\u0418\u0420 \u043c\u0438\u0440",
    "\u0645\u0631\u062d\u0628\u0627 \u0628\u0627\u0644\u0639\u0627\u0644\u0645", "\u05e9\u05b8\u05c1\u05dc\u05d5\u05b9\u05dd", "\u0928\u092e\u0938\u094d\u0924\u0947 \u0926\u0941\u0928\u093f\u092f\u093e", "\u0e2a\u0e27\u0e31\u0e2a\u0e14\u0e35", "\u0395\u03bb\u03bb\u03b7\u03bd\u03b9\u03ba\u03ac",
    "e\u0301te\u0301 \u0301a !\u0301b \u0301", "caf\u00e9 na\u00efve \u00dcber stra\u00dfe", "ab\u0301C\u0301D A\u0301b", "\u02b0a\u02b0B \u02b0",
    "1 12 123 1234 12345678", "3.14 1,000,000 1e-5 \u00bd \u2167 \u0663\u0664\u0665\u0666", "a1b2c3 x\u00b2+y\u00b2=z\u00b2",
    "  two  spaces ", "tab\tand\t\ttabs", "a \n b\r\n\r\nc  \n  d", "\u00a0nbsp\u3000wide\u2028line\x85next", "line\n\n\n", "trailing   ", "   \n   x",
    "!!! ??? ... --- ***", " !hello (a) [b] {c}", "a,b;c:d", "...\n\nnext", "https://example.com/a_b?c=d&e=f#g", "user@example.com",
    "def f(x):\n    return x ** 2  # square\n", "\\frac{1}{2}\\sqrt{x}", "<b>bold</b>", "\U0001f600\U0001f44d\U0001f3fd ok", "\U0001f468\u200d\U0001f469\u200d\U0001f467 family", "\ufeffbom \x00\x01\x1c\x1f",
    "<|im_user|>user<|im_middle|><|media_start|>image<|media_content|><|media_pad|><|media_end|>What is x?<|im_end|>",
    "[BOS]text[EOS][UNK][PAD]", "<|reserved_token_163700|> <|im_end", "\u25c1think\u25b7Let me see.\u25c1/think\u25b7", "\ue000private \ud7a3",
]
# Runs longer than 25,000 characters are cut before they are split: (character, count, text after it).
RUNS = [("ab", 12600, " end"), (" ", 25003, "x"), ("\U00020001", 25002, "")]


def official(directory):
    import tiktoken
    from tiktoken.load import load_tiktoken_bpe
    from pathlib import Path
    import typing

    class Base:
        def __init__(self, **kwargs):
            self.all_special_ids = []

    with open(os.path.join(directory, "tokenization_moonshot.py"), encoding="utf-8") as file:
        tree = ast.parse(file.read())
    names = {n: getattr(typing, n) for n in ("cast", "Tuple", "Dict", "Iterator", "List", "Union", "Optional")}
    printable = [*range(33, 127), *range(161, 173), *range(174, 256)]
    unicode = {b: chr(b) for b in printable}
    unicode.update({b: chr(256 + i) for i, b in enumerate(b for b in range(256) if b not in printable)})
    names.update({"os": os, "tiktoken": tiktoken, "Path": Path, "load_tiktoken_bpe": load_tiktoken_bpe, "PreTrainedTokenizer": Base, "AddedToken": str,
                  "bytes_to_unicode": lambda: unicode, "VOCAB_FILES_NAMES": {}, "SPIECE_UNDERLINE": "\u2581", "to_py_obj": lambda x: x})
    exec(compile(ast.Module(body=[n for n in tree.body if isinstance(n, ast.ClassDef)], type_ignores=[]), "tokenization_moonshot.py", "exec"), names)
    return names["TikTokenTokenizer"]


def compute(directory):
    class Token:
        def __init__(self, content):
            self.content = content

    kind = official(directory)
    with open(os.path.join(directory, "tokenizer_config.json"), encoding="utf-8") as file:
        config = json.load(file)
    added = {int(i): t["content"] for i, t in config["added_tokens_decoder"].items()}

    def build(path, tokens):
        return kind(path, additional_special_tokens=config["additional_special_tokens"], added_tokens_decoder={i: Token(t) for i, t in tokens.items()})

    full = build(os.path.join(directory, "tiktoken.model"), added)
    base = min(added)
    ranks = {full.model.decode_single_token_bytes(i): i for i in range(base)}
    texts = TEXTS + [c * n + tail for c, n, tail in RUNS]
    kept = {bytes([b]) for b in range(256)}
    for text in {t[:200] for t in texts}:
        data = text.encode("utf-8")
        for start in range(len(data)):
            for end in range(start + 1, min(len(data), start + 64) + 1):
                if data[start:end] in ranks:
                    kept.add(data[start:end])
    model = "".join(f"{base64.b64encode(token).decode()} {rank}\n" for rank, token in enumerate(sorted(kept, key=ranks.get)))
    small_added = {i - base + len(kept): t for i, t in added.items()}
    with tempfile.TemporaryDirectory() as folder:
        path = os.path.join(folder, "tiktoken.model")
        with open(path, "w", encoding="ascii", newline="\n") as file:
            file.write(model)
        small = build(path, small_added)
    small_config = dict(config, added_tokens_decoder={str(i): config["added_tokens_decoder"][str(i + base - len(kept))] for i in small_added})
    small_config.pop("chat_template")
    cases = []
    for text in TEXTS:
        ids = small.encode(text)
        cases.append({"text": text, "ids": ids, "decoded": small.decode(ids)})
    runs = [{"piece": c, "count": n, "tail": tail, "ids": len(small.encode(c * n + tail)), "last": small.encode(c * n + tail)[-20:]} for c, n, tail in RUNS]
    return {"model": model, "config": small_config, "cases": cases, "runs": runs}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--kimi", required=True, help="the directory with the published files")
    parser.add_argument("--write", action="store_true")
    arguments = parser.parse_args()
    result = compute(arguments.kimi)
    if arguments.write:
        with open(FIXTURE, "w", encoding="utf-8", newline="\n") as file:
            json.dump(result, file)
            file.write("\n")
        return 0
    with open(FIXTURE, encoding="utf-8") as file:
        return 0 if json.load(file) == json.loads(json.dumps(result)) else 1


if __name__ == "__main__":
    sys.exit(main())
