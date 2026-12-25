"""The data files behind the classic models' text front ends, from the official repositories:
- f5tts_pinyin_vocabulary.txt.gz: SWivid/F5-TTS data/Emilia_ZH_EN_pinyin/vocab.txt (MIT), one symbol per line.
- cmudict_tacotron_changes.tsv.gz: the pronunciation dictionary of jaywalnut310/glow-tts data/cmu_dictionary (CMUdict 0.7b;
  the same file as in Grad-TTS and CoMoSpeech), as its differences from the library's cmudict.tsv.gz (a later CMUdict):
  "word<TAB>phones" for a word that is new or read differently (first pronunciation), "word<TAB>" for one it does not have.
Default: verify; --write: regenerate. Pass --glow and --f5 (checkouts).
"""
import argparse
import gzip
import io
import os
import sys

REPO = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
RESOURCES = os.path.join(REPO, "src", "TextToSpeech", "FrontEnd", "Resources")


def vocabulary(f5):
    with open(os.path.join(f5, "data", "Emilia_ZH_EN_pinyin", "vocab.txt"), encoding="utf-8", newline="") as handle:
        return handle.read().replace("\r\n", "\n")


def changes(glow):
    sys.path.insert(0, glow)
    from text import cmudict
    official = {w.lower(): p[0] for w, p in cmudict.CMUDict(os.path.join(glow, "data", "cmu_dictionary"))._entries.items()}
    with gzip.open(os.path.join(RESOURCES, "cmudict.tsv.gz"), "rt", encoding="utf-8") as handle:
        library = dict(line.rstrip("\n").split("\t") for line in handle)
    rows = [(w, p) for w, p in official.items() if library.get(w) != p] + [(w, "") for w in library if w not in official]
    return "".join(f"{w}\t{p}\n" for w, p in sorted(rows))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--glow", required=True)
    parser.add_argument("--f5", required=True)
    parser.add_argument("--write", action="store_true")
    args = parser.parse_args()
    for name, text in (("f5tts_pinyin_vocabulary.txt.gz", vocabulary(args.f5)), ("cmudict_tacotron_changes.tsv.gz", changes(args.glow))):
        path = os.path.join(RESOURCES, name)
        if args.write:
            buffer = io.BytesIO()
            with gzip.GzipFile(fileobj=buffer, mode="wb", mtime=0, filename="") as packed:
                packed.write(text.encode("utf-8"))
            with open(path, "wb") as handle:
                handle.write(buffer.getvalue())
        with gzip.open(path, "rb") as handle:
            assert handle.read().decode("utf-8") == text, name
        print(name, text.count("\n"), "lines,", os.path.getsize(path), "bytes")


if __name__ == "__main__":
    main()
