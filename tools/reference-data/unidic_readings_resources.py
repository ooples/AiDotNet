"""Writes unidic_readings.gz: the kana reading of every word in mecab_unidic_lite.gz.

Usage: python unidic_readings_resources.py <unidic-lite's dicdir> <output directory>
Source: UniDic 2.1.2 as packaged in unidic-lite 1.0.8. UniDic is offered under the GPL, the LGPL or the BSD licence; it is
used here under the BSD licence, whose text opens the file.

After the licence (UTF-8 lines, ended by an empty line) comes one line per token of sys.dic, in its order, which is also
the token order of mecab_unidic_lite.gz. The reading is the "kana" feature (field 17; "*" where a word has none). A line
is a letter for the number n of characters at the word's end that are kana and read as written ("A" is none), followed by
the reading without those; an empty line is a word whose whole reading is its own kana, and "*" a word without reading.
"""
import csv
import gzip
import pathlib
import struct
import sys

sys.path.insert(0, str(pathlib.Path(__file__).parent))
from mecab_unidic_reference import keys_of, read_dictionary  # noqa: E402

dicdir, output = map(pathlib.Path, sys.argv[1:3])


def katakana(text):
    return "".join(chr(ord(c) + 0x60) if "\u3041" <= c <= "\u3096" else c for c in text)


path = dicdir / "sys.dic"
units, tokens, size, _, _ = read_dictionary(str(path))
data = path.read_bytes()
dsize, tsize, fsize = struct.unpack("<3I", data[24:36])
features = data[72 + dsize + tsize:72 + dsize + tsize + fsize]
surfaces = [""] * size
for key, value in keys_of(units).items():
    for i in range(value >> 8, (value >> 8) + (value & 0xFF)):
        surfaces[i] = key.decode("utf8")

lines, missing = [], 0
for surface, offset in zip(surfaces, tokens["feature"]):
    fields = next(csv.reader([features[offset:features.index(b"\0", offset)].decode("utf8")]))
    reading = fields[17] if len(fields) > 17 else "*"
    plain = katakana(surface)
    if reading in ("*", ""):
        missing += 1
        lines.append("*")
    elif reading == plain:
        lines.append("")
    else:
        n = 0
        while n < min(len(plain), len(reading), 25) and plain[-1 - n] == reading[-1 - n] and "\u30a1" <= plain[-1 - n] <= "\u30fc":
            n += 1
        lines.append(chr(65 + n) + reading[:len(reading) - n])
licence = (dicdir / "BSD").read_text("utf8").strip().splitlines()
text = "UniDic 2.1.2 readings, prepared from unidic-lite 1.0.8, under the BSD licence:\n" + "\n".join(l or " " for l in licence) + "\n\n" + "\n".join(lines) + "\n"
blob = gzip.compress(text.encode("utf8"), 9, mtime=0)
(output / "unidic_readings.gz").write_bytes(blob)
print(size, "words,", missing, "without reading,", len(text.encode("utf8")), "bytes,", len(blob), "compressed")
