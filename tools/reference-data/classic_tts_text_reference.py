"""Text to token ids through the official text code of the classic text-to-speech models. Records in
tests/AiDotNet.Tests/TextToSpeech/ReferenceData/classic_tts_text_reference.json, for each model, the ids of the same texts:
keithito/tacotron, r9y9/deepvoice3_pytorch, soobinseo/Transformer-TTS, NVIDIA/tacotron2, jaywalnut310/glow-tts (with and
without its dictionary), Speech-Backbones Grad-TTS, CoMoSpeech, jaywalnut310/vits, p0p4k/vits2_pytorch, Matcha-TTS,
ForwardTacotron, speedyspeech (its TextProcessor over g2p_en) and SWivid/F5-TTS's convert_char_to_pinyin with its vocabulary.

The phonemizer of the four phoneme models is replaced by `fake_phonemizer`, which the C# test repeats: it rewrites a few
letters, so the ids still show the text the official code hands to a phonemizer.
Default: verify; --write: regenerate. Pass --official, a directory with the checkouts named as in REPOSITORIES. Needs
Unidecode 1.3.8 (the embedded AsciiTransliterator table), inflect, pypinyin 0.55.0, rjieba, g2p_en 2.1.0.
"""
import argparse
import importlib
from importlib.metadata import version
import json
import os
import re
import sys
import types

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
FIXTURE = os.path.join(REPO, "tests", "AiDotNet.Tests", "TextToSpeech", "ReferenceData", "classic_tts_text_reference.json")
ENGLISH = [
    "Hello world.",
    "Dr. Smith paid $5.50 to Mrs. Jones,  on March 3rd, 1999!",
    "A na\u00efve caf\u00e9 owner said \u201cno\u201d \u2014 it\u2019s 20 past 7; who knows?",
    "Turn left on {HH AW1 S T AH0 N} Street, (please) then {S T AA1 P}",
    "Say {HH AH0 L OW1} to 1,234 friends: they're waiting in the abbreviated queue",
    "under_score ~ tilde & co. 2nd zxqwerty",
    "hello,world! don't stop...now",
]
# espeak reads digits and signs itself, and VITS's lookup raises for a symbol outside its table, so these texts have none.
PHONEME = [
    "Hello world.",
    "Dr. Smith met Mrs. Jones,  near St. Ives!",
    "A na\u00efve caf\u00e9 owner said \u201cno\u201d \u2014 it is past seven; who knows?",
]
BRACKETS = ["Read (this) {part} [here]."]
CHINESE = [
    "Hello world.",
    "\u4f60\u597d\uff0c\u4e16\u754c\u3002",
    "\u6211\u4e0d\u662f\u4e00\u4e2a\u4eba\uff0c\u4e5f\u4e0d\u60f3\u4e00\u8d77\u53bb\u3002",
    "\u8001\u9f20\u4fdd\u7ba1\u597d\u5c55\u89c8\u9986\u3002",
    "\u6211\u5728GitHub\u4e0a\u770b\u52302\u4e2a\u9879\u76ee; it\u2019s \u201cgood\u201d\u5427\uff1f",
    "\u8fd9\u662f\u94f6\u884c\u7684\u884c\u957f\u2026\u2026\u4e50\u5f97\u542c\u97f3\u4e50\uff01",
    "caf\u00e9 \u3053\u3093\u306b\u3061\u306f \u4e00\u4e8c\u4e09",
]


def fake_phonemizer(text):
    for a, b in (("a", "\u0250"), ("e", "\u025b"), ("o", "o\u028a"), ("r", "\u0279"), (" t", " \u02c8t"), ("-", "")):
        text = text.replace(a, b)
    return text


def phonemizer_module():
    class Backend:
        def __init__(self, *args, **kwargs):
            pass

        def phonemize(self, texts, strip=False, njobs=1):
            return [fake_phonemizer(t).strip() if strip else fake_phonemizer(t) for t in texts]
    module = types.ModuleType("phonemizer")
    module.phonemize = lambda text, **kwargs: fake_phonemizer(text).strip()
    module.backend = types.ModuleType("phonemizer.backend")
    module.backend.EspeakBackend = Backend
    return {"phonemizer": module, "phonemizer.backend": module.backend}


def load(root, *names):
    """Imports modules from one checkout, without those of another checkout with the same name."""
    for name in [n for n in sys.modules if n.split(".")[0] in ("text", "utils", "matcha", "functional", "hparams")]:
        del sys.modules[name]
    sys.modules.update(phonemizer_module())
    sys.path.insert(0, root)
    try:
        return [importlib.import_module(n) for n in names]
    finally:
        sys.path.remove(root)


def intersperse(ids, blank):
    result = [blank] * (len(ids) * 2 + 1)
    result[1::2] = ids
    return result


def source(path, start, end=None):
    """The text of a class or function whose module needs packages this script does not (torch models, audio libraries)."""
    with open(path, encoding="utf-8") as handle:
        text = handle.read()
    return text[text.index(start):text.index(end) if end else len(text)]


def compute(official):
    if version("Unidecode") != "1.3.8":
        raise RuntimeError("Use Unidecode 1.3.8 to match the embedded ASCII replacement table")
    out = {}
    english = ["english_cleaners"]
    for name, folder in (("Tacotron", "tacotron"), ("DeepVoice3", "deepvoice3/deepvoice3_pytorch/frontend"), ("TransformerTTS", "transformer-tts")):
        if name == "DeepVoice3":
            package = types.ModuleType("deepvoice3_pytorch"); package.__path__ = []
            frontend = types.ModuleType("deepvoice3_pytorch.frontend"); frontend.__path__ = [os.path.join(official, folder)]
            sys.modules.update({"deepvoice3_pytorch": package, "deepvoice3_pytorch.frontend": frontend})
            text = importlib.import_module("deepvoice3_pytorch.frontend.text")
        else:
            text, = load(os.path.join(official, folder), "text")
        out[name] = [text.text_to_sequence(t, english) for t in ENGLISH]
        if name == "Tacotron":
            out["TacotronBasic"] = [text.text_to_sequence(t, ["basic_cleaners"]) for t in ENGLISH]
            out["TacotronTransliteration"] = [text.text_to_sequence(t, ["transliteration_cleaners"]) for t in ENGLISH]
    text, = load(os.path.join(official, "tacotron2"), "text")
    out["Tacotron2"] = [text.text_to_sequence(t, english) for t in ENGLISH]
    for name, folder, dictionary in (("GlowTTS", "glow-tts", "data"), ("GradTTS", "speech-backbones/Grad-TTS", "resources"), ("CoMoSpeech", "comospeech", "resources")):
        root = os.path.join(official, folder)
        text, cmudict, symbols = load(root, "text", "text.cmudict", "text.symbols")
        cmu = cmudict.CMUDict(os.path.join(root, dictionary, "cmu_dictionary"))
        ids = [text.text_to_sequence(t, english, cmu) for t in ENGLISH]
        out[name] = ids if name == "GlowTTS" else [intersperse(i, len(symbols.symbols)) for i in ids]
        if name == "GlowTTS":
            out["GlowTTSBlank"] = [intersperse(i, len(symbols.symbols)) for i in ids]
    for name, folder in (("VITS", "vits"), ("VITS2", "vits2")):
        text, = load(os.path.join(official, folder), "text")
        ids = [text.text_to_sequence(t, ["english_cleaners2"]) for t in PHONEME]
        out[name] = [intersperse(i, 0) for i in ids] if name == "VITS" else ids
    text, = load(os.path.join(official, "matcha"), "matcha.text")
    out["MatchaTTS"] = [intersperse(text.text_to_sequence(t, ["english_cleaners2"])[0], 0) for t in PHONEME]
    out["MatchaTTSBrackets"] = [intersperse(text.text_to_sequence(t, ["english_cleaners2"])[0], 0) for t in BRACKETS]
    cleaners, tokenizer = load(os.path.join(official, "forwardtacotron"), "utils.text.cleaners", "utils.text.tokenizer")
    clean, tokens = cleaners.Cleaner("english_cleaners", True, "en-us"), tokenizer.Tokenizer()
    out["ForwardTacotron"] = [tokens(clean(t)) for t in ENGLISH]

    import g2p_en
    space = {"re": re, "G2p": g2p_en.G2p, "pad_batch": lambda ids: ids}
    exec(source(os.path.join(official, "speedyspeech", "code", "utils", "text.py"), "class TextProcessor"), space)
    out["SpeedySpeech"] = space["TextProcessor"](["<pad>", "<unk>"] + list("abcdefghijklmnopqrstuvwxyz ,.!?-"), phonemize=True)(ENGLISH)

    import pypinyin
    import rjieba
    space = {"rjieba": rjieba, "lazy_pinyin": pypinyin.lazy_pinyin, "Style": pypinyin.Style}
    exec(source(os.path.join(official, "f5-tts", "src", "f5_tts", "model", "utils.py"), "def convert_char_to_pinyin", "# filter func"), space)
    out["PinyinSymbols"] = space["convert_char_to_pinyin"](CHINESE)
    with open(os.path.join(official, "f5-tts", "data", "Emilia_ZH_EN_pinyin", "vocab.txt"), encoding="utf-8") as handle:
        vocabulary = {line[:-1]: i for i, line in enumerate(handle)}
    out["F5TTS"] = [[vocabulary.get(c, 0) for c in t] for t in out["PinyinSymbols"]]
    return {"generator": "tools/reference-data/classic_tts_text_reference.py", "English": ENGLISH, "Phoneme": PHONEME,
            "Brackets": BRACKETS, "Chinese": CHINESE, **out}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--official", required=True)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    data = json.loads(json.dumps(compute(os.path.abspath(args.official))))
    if args.write:
        with open(FIXTURE, "w", encoding="utf-8", newline="\n") as handle:
            json.dump(data, handle)
    with open(FIXTURE, encoding="utf-8") as handle:
        assert json.load(handle) == data, "the fixture does not match the official code"
    print("matches the official text code:", ", ".join(k for k in data if k not in ("generator", "English", "Phoneme", "Brackets", "Chinese")))


if __name__ == "__main__":
    main()
