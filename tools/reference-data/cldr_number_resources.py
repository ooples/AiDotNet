"""Writes cldr_numbers.txt.gz: CLDR's rule-based number formats and plural rules, as text.

Usage: python cldr_number_resources.py <CLDR common directory> <output directory>
Source: https://unicode.org/Public/cldr/49/core.zip, licence Unicode-3.0 (the notice opens the file).

Format, one record per line:
  @<locale>TAB<locale its rules come from>TAB<decimal separator>TAB<grouping separator>TAB<digit zero, hex>
  #<group>                          (SpelloutRules or OrdinalRules)
  %<rule set>: and rule lines, unchanged
  !<cardinal|ordinal>TAB<locales>TAB<category>TAB<condition>
"""
import gzip
import pathlib
import re
import sys
import xml.etree.ElementTree as ET

common, output = pathlib.Path(sys.argv[1]), pathlib.Path(sys.argv[2])
GROUPS = ("SpelloutRules", "OrdinalRules")


def rule_groups(locale):
    path = common / "rbnf" / f"{locale}.xml"
    if not path.exists():
        return {}
    return {g.get("type"): "".join(r.text or "" for r in g.iter("rbnfRules")).strip("\n")
            for g in ET.parse(path).getroot().iter("rulesetGrouping") if g.get("type") in GROUPS}


parents = {}
for block in ET.parse(common / "supplemental/supplementalData.xml").getroot().iter("parentLocales"):
    if block.get("component") is None:
        for entry in block.iter("parentLocale"):
            for locale in (entry.get("locales") or "").split():
                parents[locale] = entry.get("parent")


digits = {n.get("id"): n.get("digits") for n in ET.parse(common / "supplemental/numberingSystems.xml").getroot().iter("numberingSystem")
          if n.get("digits")}


def parent(locale):
    return parents.get(locale, locale.rpartition("_")[0] or "root")


def symbols(locale):
    """The decimal and grouping separators and the zero of the locale's default numbering system, inherited."""
    found = {}
    system = None
    current = locale
    chain = []
    while True:
        path = common / "main" / f"{current}.xml"
        if path.exists():
            root = ET.parse(path).getroot()
            chain.append(root)
            node = root.find("numbers/defaultNumberingSystem")
            if system is None and node is not None and node.text != "↑↑↑":
                system = node.text
        if current == "root":
            break
        current = parent(current)
    for root in chain:
        for name in ("decimal", "group"):
            node = root.find(f"numbers/symbols[@numberSystem='{system}']/{name}")
            if name not in found and node is not None and node.text != "↑↑↑":
                found[name] = node.text
    return found.get("decimal", "."), found.get("group", ","), f"{ord(digits.get(system or 'latn', '0')[0]):X}"


lines = ["Data from Unicode CLDR 49 (common/rbnf, common/supplemental), reformatted. Licence:"]
notice = (common.parent / "LICENSE").read_text("utf8")
lines += ["; " + line for line in notice.split("-----")[0].rstrip().splitlines()]
for path in sorted((common / "rbnf").glob("*.xml"), key=lambda p: (p.stem != "root", p.stem)):
    locale, source = path.stem, path.stem
    while not rule_groups(source).get("SpelloutRules") and source != "root":
        source = parent(source)
    own = rule_groups(locale)
    lines.append("\t".join(["@" + locale, source, *symbols(locale)]))
    for group in GROUPS:
        if group in own and own[group]:
            lines.append("#" + group)
            lines += [line.strip("\r") for line in own[group].splitlines() if line.strip()]
for kind, name in (("cardinal", "plurals"), ("ordinal", "ordinals")):
    for rules in ET.parse(common / f"supplemental/{name}.xml").getroot().iter("pluralRules"):
        for rule in rules:
            condition = re.sub(r"\s*@.*", "", rule.text or "", flags=re.S).strip()
            if rule.get("count") != "other":
                lines.append("\t".join(["!" + kind, rules.get("locales"), rule.get("count"), condition]))
data = ("\n".join(lines) + "\n").encode("utf8")
(output / "cldr_numbers.txt.gz").write_bytes(gzip.compress(data, 9, mtime=0))
print(len(data), "bytes of text,", (output / "cldr_numbers.txt.gz").stat().st_size, "compressed")
