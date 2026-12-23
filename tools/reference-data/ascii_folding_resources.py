"""Writes ascii_folding.txt.gz: an ASCII spelling for the characters that Unicode's data can romanize.

Usage: ICU_BIN=<dir> python ascii_folding_resources.py <CLDR common directory> <UnicodeData.txt> <Scripts.txt>
       <Unihan_Readings.txt> <output directory>
Sources, all under the licence Unicode-3.0: CLDR 49's transliteration rules (run by ICU, or read from common/transforms
where ICU doesn't register them), its character fallbacks and English currency symbols; the Unicode Character Database's
decompositions and digit values; Unihan's kMandarin readings.

Format: a notice (lines starting with ";"), then records "<kind><first code point, hex>" followed by one TAB-separated
value per consecutive code point. Kinds:
  =  the spelling                       H  a Han syllable, set apart from its neighbours by spaces
  C  a consonant that is read with an inherent "a" unless a V follows
  O  the same with an inherent "o"
  V  a vowel sign or vowel killer       P  a vowel written before the consonant it follows
  N  a nasal sign: "n", or "m" before a lip sound and at the end of a word
  S  a consonant joined below another, read before that one's inherent vowel
  2  a pair: "2<hex>" of the first letter, then TAB-separated second letters and spellings, alternating
  3  the same for two characters that make one consonant with an inherent "a"
"""
import gzip
import pathlib
import re
import sys
import unicodedata as ud  # only for normalization of romanized Latin text
import xml.etree.ElementTree as ET

from icu_runtime import Transliterator

common, unicode_data, scripts_file, unihan, output = map(pathlib.Path, sys.argv[1:6])

names, category, digit, compat, lower = {}, {}, {}, {}, {}
first = None
for line in unicode_data.read_text("utf8").splitlines():
    f = line.split(";")
    cp = int(f[0], 16)
    if f[1].endswith(", First>"):
        first = cp
        continue
    for c in range(first if f[1].endswith(", Last>") else cp, cp + 1):
        names[c], category[c] = f[1], f[2]
        if f[6]:
            digit[c] = f[6]
        if f[13]:
            lower[c] = int(f[13], 16)
        if f[5]:
            compat[c] = [int(x, 16) for x in f[5].split() if not x.startswith("<")]
    first = None
script = {}
for m in re.finditer(r"^([0-9A-F]+)(?:\.\.([0-9A-F]+))?\s*;\s*(\w+)", scripts_file.read_text("utf8"), re.M):
    for c in range(int(m[1], 16), int(m[2] or m[1], 16) + 1):
        script[c] = m[3]


def rules(name):
    return "".join(ET.parse(common / f"transforms/{name}.xml").getroot().find("transforms/transform/tRule").itertext())


to_ascii = Transliterator("NFD; [:Mn:] Remove; NFC; Latin-ASCII")
any_latin = Transliterator("Any-Latin")
cyrillic, greek = Transliterator("Russian-Latin/BGN"), Transliterator("Greek-Latin/UNGEGN")
own = {s: Transliterator(f"x-{s}", rules(f)) for s, f in
       {"Khmer": "Khmer-Latin", "Lao": "Lao-Latin", "Sinhala": "Sinhala-Latin"}.items()}
# Letters that the romanizations keep and that have no ASCII form in Latin-ASCII: half rings, primes and the like.
MARKS = {0x2BE: "'", 0x2BF: "'", 0x2BC: "'", 0x2BB: "'", 0x2B9: "'", 0x2BA: '"', 0x2C0: "'", 0x2C1: "'", 0x2BD: "'",
         0x2C8: "'", 0x2CC: ",", 0x2D0: ":", 0x294: "'", 0x295: "'", 0x2032: "'", 0x2033: '"', 0x259: "e", 0x18F: "E"}


def plain(text):
    """The romanized text in ASCII, or None."""
    text = to_ascii(text).translate(MARKS)
    text = to_ascii(ud.normalize("NFKD", text)).translate(MARKS)
    return text if text.isascii() else None


def romanize(text, name):
    if name in own:
        return plain(own[name](text))
    if name == "Cyrillic":
        return plain(any_latin(cyrillic(text)))
    return plain(any_latin(text))


table = {}
symbols = {}
for c in ET.parse(common / "main/en.xml").getroot().iter("currency"):
    node = c.find("symbol")
    if node is not None and node.text and len(node.text) == 1 and ord(node.text) > 127:
        symbols[ord(node.text)] = c.get("type")
fallback = {}
for c in ET.parse(common / "supplemental/characters.xml").getroot().iter("character"):
    if len(c.get("value")) == 1:
        fallback[ord(c.get("value"))] = [s.text or "" for s in c.iter("substitute")]

# Abugidas: consonants are romanized with an inherent vowel, which a vowel sign or the vowel killer replaces.
ABUGIDAS = {"Devanagari": (0x915, 0x94D), "Bengali": (0x995, 0x9CD), "Gurmukhi": (0xA15, 0xA4D), "Gujarati": (0xA95, 0xACD),
            "Oriya": (0xB15, 0xB4D), "Tamil": (0xB95, 0xBCD), "Telugu": (0xC15, 0xC4D), "Kannada": (0xC95, 0xCCD),
            "Malayalam": (0xD15, 0xD4D), "Sinhala": (0xD9A, 0xDCA), "Myanmar": (0x1000, 0x103A)}
consonant_pairs = {}
for name, (ka, killer) in ABUGIDAS.items():
    killed = romanize(chr(ka) + chr(killer), name)
    for c in (c for c, s in script.items() if s == name):
        if category[c] == "Lo":
            alone, bare = romanize(chr(c), name), romanize(chr(c) + chr(killer), name)
            if alone and bare is not None and alone == bare + "a" and bare:
                table[c] = ("C", bare)
            elif alone:
                table[c] = ("=", alone)
        elif category[c] in ("Mn", "Mc"):
            joined = romanize(chr(ka) + chr(c), name)
            whole = romanize(chr(ka), name)
            if joined is None or not joined.startswith(killed):
                continue
            # What follows "ka" is an addition (nasal, visarga); what replaces its "a" is a vowel.
            adds = joined.startswith(whole) and (joined == whole or "VOWEL SIGN" not in names[c])
            table[c] = ("=", joined[len(whole):]) if adds else ("V", joined[len(killed):])
        if re.search("ANUSVARA|BINDI$|TIPPI$", names[c]):
            table[c] = ("N", "")
    table[killer] = ("V", "")
    nukta = ka + 0x27
    for c in [c for c, (kind, _) in table.items() if kind == "C" and script.get(c) == name and names.get(nukta, "").endswith("NUKTA")]:
        dotted = romanize(chr(c) + chr(nukta) + chr(killer), name)
        if dotted is not None and dotted != table[c][1]:
            consonant_pairs.setdefault(c, []).append((nukta, dotted))
    # ICU reads the two-part vowels by their halves; their names have the sound.
    for c in (c for c, n in names.items() if script.get(c) == name and re.search("VOWEL SIGN (O|OO|AU)$", n)):
        table[c] = ("V", names[c].split()[-1].lower().replace("oo", "o"))
# Burmese: every consonant has the inherent vowel, and the medials come before it.
for c in range(0x1000, 0x1021):
    if table.get(c, ("", ""))[0] == "=":
        table[c] = ("C", table[c][1].rstrip("a") or table[c][1])
for c, sound in ((0x103B, "y"), (0x103C, "r"), (0x103D, "w"), (0x103E, "h")):
    table[c] = ("S", sound)
table[0x1039] = ("V", "")
# Khmer: the inherent vowel is "a" or "o" by the consonant's series.
for c in (c for c, s in script.items() if s == "Khmer"):
    ka = "\u1780"
    if category[c] == "Lo":
        alone = romanize(chr(c), "Khmer")
        if alone and len(alone) > 1 and alone[-1] in "ao" and "LETTER" in names[c]:
            table[c] = ("C" if alone[-1] == "a" else "O", alone[:-1])
    elif "VOWEL SIGN" in names[c]:
        joined = romanize(ka + chr(c), "Khmer")
        if joined and joined[0] == "k":
            table[c] = ("V", joined[1:])
table[0x17D2] = ("V", "")   # joins the next consonant below this one
# Thai and Lao: vowels in front of the consonant they follow in speech.
for c in (0xE40, 0xE41, 0xE42, 0xE43, 0xE44, 0xEC0, 0xEC1, 0xEC2, 0xEC3, 0xEC4):
    name = script[c]
    ka = "\u0e01" if name == "Thai" else "\u0e81"
    joined = romanize(chr(c) + ka, name)
    if joined and joined[0] in "kg":
        table[c] = ("P", joined[1:])
    elif joined:
        table[c] = ("P", re.sub("[kg]", "", joined))
table[0xE44] = table[0xE43] = table[0xEC4] = table[0xEC3] = ("P", "ai")
table[0xE2D] = table[0xEAD] = ("=", "o")   # the silent carrier of vowels, and the vowel itself between consonants
for c, name in script.items():
    if c in table or c not in category:
        continue
    if name in ("Thai", "Lao") and category[c] in ("Lo", "Mn"):
        if category[c] == "Mn":
            ka = "\u0e01" if name == "Thai" else "\u0e81"
            joined = romanize(ka + chr(c), name)
            if joined and joined[0] in "kg":
                table[c] = ("=", joined[1:])
        else:
            alone = romanize(chr(c), name)
            if alone:
                table[c] = ("=", alone)

mandarin = {}
for line in unihan.read_text("utf8").splitlines():
    f = line.split("\t")
    if len(f) == 3 and f[1] == "kMandarin":
        mandarin[int(f[0][2:], 16)] = f[2].split()[0]
for c, reading in mandarin.items():
    table[c] = ("H", plain(reading))


# Common marks that none of the sources spells; chosen for this library.
OWN = {0xB0: " deg", 0xB7: ".", 0x2022: "*", 0x30FB: " ", 0x300C: '"', 0x300D: '"', 0x300E: '"', 0x300F: '"', 0xA7: "Section ",
       0xB6: "", 0x301C: "~"}


# Cyrillic letters outside the Russian alphabet, by the rules of a language that has them.
LETTERS = {"Ukrainian-Latin/BGN": "ҐґЄєІіЇї", "Serbian-Latin/BGN": "ЂђЈјЉљЊњЋћЏџ", "Macedonian-Latin/BGN": "ЃѓЅѕЌќ", "Belarusian-Latin/BGN": "Ўў"}
for identifier, letters in LETTERS.items():
    rule = Transliterator(identifier)
    for letter in letters:
        OWN[ord(letter)] = plain(rule(letter)).replace("'", "")


def single(c, depth=0):
    name, kind, text = script.get(c, "Common"), category[c], chr(c)
    if c in digit:
        return digit[c]
    if kind in ("Zs",):
        return " "
    if c in (0x85, 0x2028, 0x2029):
        return "\n"
    if kind in ("Cf", "Mn", "Me", "Cc") or c in range(0xFE00, 0xFE10):
        return ""          # accents, joiners and controls have no spelling of their own
    if c in OWN:
        return OWN[c]
    if c in symbols:
        return symbols[c]
    if name in ("Hiragana", "Katakana", "Hangul") and 0x3040 <= c <= 0xD7FF:
        return None        # read by rule
    if name == "Cyrillic":
        value = romanize("\u0431" + text + "\u0431", name)
        if value and value.startswith("b") and value.endswith("b"):
            # The hard and soft signs have no sound of their own; commas stand for descenders.
            return value[1:-1].translate({34: None, 39: None, 44: None})
    if name == "Greek":
        value = plain(greek(text))
        if value is not None:
            return value
    value = romanize(text, name)
    if value is not None:
        return value
    for option in fallback.get(c, ()):
        value = plain(option)
        if value is not None:
            return value
    if c in compat and depth < 4:
        parts = [chr(d) if d < 128 else (table[d][1] if d in table else single(d, depth + 1)) for d in compat[c]]
        if all(p is not None for p in parts):
            return "".join(parts)
    return None


for c in sorted(category):
    if c > 127 and c not in table and category[c] not in ("Cs", "Co"):
        value = single(c)
        if value is not None:
            table[c] = ("=", value)
table = {c: v for c, v in table.items() if v[1] is not None}

# A letter with a mark that Unicode doesn't decompose ("... WITH DESCENDER") is spelled like the letter without it.
by_name = {n: c for c, n in names.items()}
for c in sorted(category):
    if c not in table and category[c][0] == "L" and " WITH " in names[c]:
        base = by_name.get(names[c].split(" WITH ")[0])
        if base in table:
            table[c] = table[base]
        elif base is not None and base < 128:
            table[c] = ("=", chr(base))
# Capitals of alphabets whose rules only list the small letters.
for c, small in lower.items():
    if c not in table and small in table:
        table[c] = (table[small][0], table[small][1].capitalize())
# Phonetic and turned Latin letters: the Latin letter their name contains.
for c in sorted(category):
    m = re.match(r"(?:MODIFIER LETTER |LATIN )(CAPITAL|SMALL|LETTER SMALL CAPITAL).* ([A-Z]{1,2})(?: WITH .*)?$", names[c])
    if c not in table and script.get(c) == "Latin" and m:
        table[c] = ("=", m[2] if m[1] == "CAPITAL" else m[2].lower())
# Syllabic scripts without rules in CLDR, whose Unicode names are the romanized sounds ("CHEROKEE LETTER GV").
NAMED = {"Cherokee": "CHEROKEE", "Yi": "YI SYLLABLE", "Vai": "VAI SYLLABLE", "Canadian_Aboriginal": "CANADIAN SYLLABICS",
         "Linear_B": "LINEAR B SYLLABLE", "Cypriot": "CYPRIOT SYLLABLE", "Bopomofo": "BOPOMOFO", "Ethiopic": "ETHIOPIC SYLLABLE",
         "Mongolian": "MONGOLIAN", "Bamum": "BAMUM"}
NAMED_ABUGIDAS = ("Tibetan", "Javanese", "Balinese", "Sundanese", "Batak", "Buginese", "Tagalog", "Hanunoo", "Buhid", "Tagbanwa",
                  "Cham", "Chakma", "Rejang", "Limbu", "Lepcha", "Saurashtra", "Syloti_Nagri", "Brahmi", "Grantha", "Khojki",
                  "Khudawadi", "Tirhuta", "Siddham", "Modi", "Takri", "Newa", "Sharada", "Kaithi", "Nandinagari", "Kharoshthi")
KILLERS = r"VIRAMA|HALANTA?|PANGKON|PAMAAEH|PATAH|MAAYYAA|ADEG ADEG|PANGOLAT|PANONGONAN|HASANTA|PAMUDPOD|KILLER"
for c in sorted(category):
    name = script.get(c)
    if c in table or category[c][0] not in "LM":
        if not (name in NAMED_ABUGIDAS and category[c][0] == "M"):
            continue
    if name in NAMED and category[c][0] == "L" and names[c].startswith(NAMED[name]):
        word = names[c].split()[-1]
        if word.isalpha():
            table[c] = ("=", word if names[c].split()[-3:-1] == ["CAPITAL", "LETTER"] else word.lower())
    elif name in NAMED_ABUGIDAS:
        if m := re.search(r" LETTER (?:SUBJOINED |ARCHAIC )?([A-Z]+)$", names[c]) or re.search(r" SUBJOINED LETTER ([A-Z]+)$", names[c]):
            sound = m[1].lower()
            subjoined = category[c][0] == "M"
            table[c] = ("C", sound[:-1]) if len(sound) > 1 and sound.endswith("a") and not subjoined and sound[-2] not in "aeiou" else ("=", sound)
            if subjoined and sound.endswith("a"):
                table[c] = ("V", sound)     # joins the consonant before it and carries the vowel itself
        elif m := re.search(r" VOWEL SIGN ([A-Z]+)$", names[c]):
            table[c] = ("V", m[1].lower())
        elif re.search(KILLERS, names[c]):
            table[c] = ("V", "")

pairs = {}
for alphabet, rule in (("Greek", greek), ("Armenian", any_latin)):
    letters = [c for c, s in script.items() if s == alphabet and 0x370 <= c < 0x590 and category[c] in ("Lu", "Ll") and c in table]
    for a, b in ((a, b) for a in letters for b in letters):
        value = plain(rule(chr(a) + chr(b)))
        if value is not None and value != table[a][1] + table[b][1]:
            pairs.setdefault(a, []).append((b, value))

notice = (common.parent / "LICENSE").read_text("utf8").split("-----")[0].rstrip().splitlines()
lines = ["; Prepared from Unicode CLDR 49, the Unicode Character Database 17.0 and Unihan 17.0. Licence:"] + ["; " + n for n in notice]
run = None
for c in sorted(table):
    kind, value = table[c]
    if run and run[0] == kind and run[1] + len(run[2]) == c:
        run[2].append(value)
    else:
        if run:
            lines.append(f"{run[0]}{run[1]:X}\t" + "\t".join(run[2]))
        run = [kind, c, [value]]
lines.append(f"{run[0]}{run[1]:X}\t" + "\t".join(run[2]))
for mark, group in (("2", pairs), ("3", consonant_pairs)):
    for a, seconds in sorted(group.items()):
        lines.append(f"{mark}{a:X}\t" + "\t".join(f"{chr(b)}\t{v}" for b, v in seconds))
data = ("\n".join(v.replace("\n", "\\n") for v in lines) + "\n").encode("utf8")
(output / "ascii_folding.txt.gz").write_bytes(gzip.compress(data, 9, mtime=0))
print(len(table), "characters,", sum(map(len, pairs.values())), "pairs,", len(data), "bytes,",
      (output / "ascii_folding.txt.gz").stat().st_size, "compressed")
missing = {}
for c in category:
    if c > 127 and c not in table and category[c] not in ("Cs", "Co") and not (script.get(c) in ("Hiragana", "Katakana", "Hangul")):
        missing.setdefault(script.get(c, "Common"), []).append(c)
covered = {}
for c in table:
    covered[script.get(c, "Common")] = covered.get(script.get(c, "Common"), 0) + 1
print("not covered:", ", ".join(f"{s} {len(v)}/{len(v) + covered.get(s, 0)}" for s, v in sorted(missing.items())))
