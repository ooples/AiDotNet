"""Writes mandarin_syllables.txt.gz: the numbered pinyin syllable of each Han character.

Usage: python mandarin_syllables_resources.py <Unihan_Readings.txt> <LICENSE of the Unicode data> <output directory>
Source: Unihan's kMandarin, the first value (the customary reading in mainland China, UAX #38), under the licence Unicode-3.0.
Tones: 1 to 4, and 0 for the neutral tone; "v" stands for "ü", as pinyin is typed.
Format: a notice (lines starting with ";"), then "<syllable> TAB <its characters>".
"""
import gzip
import pathlib
import sys
import unicodedata

TONES = {"\u0304": "1", "\u0301": "2", "\u030c": "3", "\u0300": "4"}


def numbered(syllable):
    """The syllable in ASCII with its tone as a digit at the end: lǜ -> lv4."""
    tone, letters = "0", ""
    for c in unicodedata.normalize("NFD", syllable):
        if c in TONES:
            tone = TONES[c]
        elif c == "\u0308":
            letters = letters[:-1] + "v"
        elif c == "\u0302":
            pass  # ê
        else:
            letters += c
    if not (letters.isascii() and letters.isalpha()):
        raise ValueError(f"unexpected syllable {syllable!r}")
    return letters + tone


readings, licence, output = map(pathlib.Path, sys.argv[1:4])
characters = {}
for line in readings.read_text("utf8").splitlines():
    fields = line.split("\t")
    if len(fields) == 3 and fields[1] == "kMandarin":
        characters.setdefault(numbered(fields[2].split()[0]), []).append(chr(int(fields[0][2:], 16)))
notice = licence.read_text("utf8").rstrip().splitlines()
lines = ["; Prepared from Unihan 17.0. Licence:"] + ["; " + n for n in notice]
lines += [f"{syllable}\t{''.join(sorted(chars))}" for syllable, chars in sorted(characters.items())]
data = ("\n".join(lines) + "\n").encode("utf8")
target = output / "mandarin_syllables.txt.gz"
target.write_bytes(gzip.compress(data, 9, mtime=0))
print(len(characters), "syllables,", sum(map(len, characters.values())), "characters,", target.stat().st_size, "bytes compressed")
