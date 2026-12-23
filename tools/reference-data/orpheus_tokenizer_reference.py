"""The ids Orpheus's tokenizer (Llama 3's with added tokens) gives a set of strings, for OrpheusTTSModelTests.

The library embeds no Llama 3 tokenizer: models read their own tokenizer.json (LoadTokenizer), and the test runs where
AIDOTNET_TOKENIZER_DIR has Orpheus's as orpheus/tokenizer.json. The script checks the ids the model relies on.

Usage: python orpheus_tokenizer_reference.py ORPHEUS_TOKENIZER_JSON (canopylabs/orpheus-3b-0.1-ft). Needs the tokenizers
package. Writes tests/AiDotNet.Tests/TextToSpeech/ReferenceData/llama3_tokenizer_reference.json (encode with
add_special_tokens, so the <|begin_of_text|> prefix too).
"""
import json
import os
import sys

from tokenizers import Tokenizer

HERE = os.path.dirname(os.path.abspath(__file__))
REPO = os.path.join(HERE, "..", "..")

TEXTS = [
    "tara: Hello there, how are you doing today?",
    "leo: Man, the way social media has, um, completely changed how we interact is just wild, right? <laugh>",
    "Numbers 1234567 and 3.14159, dates 2025-03-18, and emails a.b@example.com.",
    "  leading spaces\tand tabs\nnew lines\r\n\r\nand trailing   ",
    "Ünïcödé façade, naïve café — “quotes” and ‘apostrophes’; I'm, you're, it's, WE'LL, they'D.",
    "日本語のテキストと中文文本, 한국어 텍스트, emoji 🎉👍🏽 and 𝔘𝔫𝔦𝔠𝔬𝔡𝔢.",
    "<custom_token_5>raw custom tokens<custom_token_28682> and <|eot_id|> specials inline",
    "zac: I went to the store <sigh> and they were out of everything <chuckle>.",
]


def main():
    orpheus_path = sys.argv[1]
    with open(orpheus_path, encoding="utf-8") as handle:
        orpheus = json.load(handle)
    model = orpheus["model"]
    assert model["type"] == "BPE" and model["ignore_merges"] and orpheus["normalizer"] is None
    assert [token["id"] for token in orpheus["added_tokens"]] == list(range(128000, 156940))
    extra = orpheus["added_tokens"][256:]
    assert [t["content"] for t in extra] == [f"<custom_token_{i}>" for i in range(28683)] + ["<|audio|>"]

    tokenizer = Tokenizer.from_file(orpheus_path)
    cases = [{"text": text, "ids": tokenizer.encode(text, add_special_tokens=True).ids} for text in TEXTS]
    out = os.path.join(REPO, "tests", "AiDotNet.Tests", "TextToSpeech", "ReferenceData", "llama3_tokenizer_reference.json")
    with open(out, "w", encoding="utf-8", newline="\n") as handle:
        json.dump({"cases": cases}, handle, ensure_ascii=False)
        handle.write("\n")
    print("cases", len(cases))


if __name__ == "__main__":
    main()
