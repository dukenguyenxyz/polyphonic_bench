"""Extract Middle Chinese readings and pronunciation groups from a Wiktionary dump.

The rime tables come from Module:zh/data/ltc-pron/* and the lookup tables in
Module:ltc-pron/{data,baxter}. The modern readings come from Chinese
pronunciation sections and retain their original zh-pron group boundaries.
Mandarin shorthand uses the regional Pinyin table from Module:zh/data/cmn-tag.
"""

import bz2
import re
import sys
import xml.etree.ElementTree as ET
from collections import defaultdict
from collections.abc import Iterator
from dataclasses import asdict
from pathlib import Path
from typing import TypeAlias, TypedDict

import mwparserfromhell

from sinitic.data.io import write_jsonl
from sinitic.data.reading_forms import is_mandarin_shorthand, parse_reading_forms
from sinitic.data.source_schema import (
    MCReading,
    PronunciationGroup,
    RawPronunciationGroup,
    MCReferenceStatus,
    SourceCounts,
    SourceEntry,
    count_source,
)
from sinitic.data.varieties import Variety

MODULE_PREFIX = "Module:zh/data/ltc-pron/"
LOOKUP_MODULES = {"Module:ltc-pron/data", "Module:ltc-pron/baxter"}
MANDARIN_LOOKUP_MODULE = "Module:zh/data/cmn-tag"
ASSIGNMENT = re.compile(r'\["([^"]+)"\]\s*=\s*\{([^{}]*)\}')
QUOTED = re.compile(r'"([^"]*)"')
NUMBERED = re.compile(r'\[(\d+)\]\s*=\s*"([^"]*)"')
KEYED = re.compile(r'\["([^"]+)"\]\s*=\s*(\d+)')
HEADING = re.compile(r"(?m)^(={2,6})\s*([^=\n]+?)\s*\1\s*$")
PRONUNCIATION = re.compile(r"^Pronunciation(?:\s+\d+)?$", re.I)
VARIETY_PARAMETERS: dict[Variety, str] = {
    "mandarin": "m",
    "cantonese": "c",
    "southern_min_hokkien": "mn",
    "northern_wu": "w",
}


# One XML page's title, namespace identifier, and revision text.
XmlPage: TypeAlias = tuple[str, str, str]
# Wikitext heading level, title, start offset, and end offset.
WikitextHeading: TypeAlias = tuple[int, str, int, int]
# Historical initial, final, division, openness, tone, and fanqie in that order.
RimeParts: TypeAlias = tuple[str, str, str, str, str, str]


class RimeMetadata(TypedDict):
    """Cross-reference historical initial and final IDs with Baxter spelling codes."""

    initial: dict[str, int]
    final_conversion: dict[str, str]
    final_maps: list[dict[str, int]]
    baxter_initial: dict[int, str]
    baxter_final: dict[int, str]
    baxter_reverse: dict[int, str]
    tone_symbol: dict[str, str]
    finals: set[str]


def extract(dump: Path, output: Path) -> SourceCounts:
    """Write character-indexed JSONL from a compressed XML dump and return its counts."""
    pronunciation_groups_by_character: dict[str, list[RawPronunciationGroup]] = {}
    rimes: defaultdict[str, list[list[str]]] = defaultdict(list)
    modules: dict[str, str] = {}
    for count, (title, namespace, text) in enumerate(_pages(dump), start=1):
        if count % 500_000 == 0:
            print(f"Read {count:,} Wiktionary pages", file=sys.stderr, flush=True)
        if namespace == "0" and len(title) == 1:
            raw_groups = _extract_raw_pronunciation_groups(text)
            if raw_groups:
                pronunciation_groups_by_character[title] = raw_groups
        elif title.startswith(MODULE_PREFIX):
            for character, rime_codes in _rime_entries(title, text):
                rimes[character].append(rime_codes)
        elif title in LOOKUP_MODULES or title == MANDARIN_LOOKUP_MODULE:
            modules[title] = text
    if missing := LOOKUP_MODULES.difference(modules):
        raise ValueError(f"Missing Wiktionary lookup modules: {', '.join(sorted(missing))}")

    meta = _build_meta(modules["Module:ltc-pron/data"], modules["Module:ltc-pron/baxter"])
    mandarin_lookup = _mandarin_lookup(modules.get(MANDARIN_LOOKUP_MODULE, ""))
    rows: list[SourceEntry] = []
    for character in sorted(rimes.keys() | pronunciation_groups_by_character.keys()):
        readings = _mc_readings(character, max(rimes.get(character, [[]]), key=len), meta)
        groups = _link_groups(pronunciation_groups_by_character.get(character, []), len(readings))
        _resolve_mandarin_groups(groups, mandarin_lookup)
        rows.append({"character": character, "mc_readings": readings, "pronunciation_groups": groups})
    write_jsonl(output, (
        {**row, "mc_readings": [asdict(reading) for reading in row["mc_readings"]]}
        for row in rows
    ))
    return count_source(rows)


def _pages(path: Path) -> Iterator[XmlPage]:
    """Stream titles, namespaces and revision text while clearing completed XML pages."""
    with bz2.open(path, "rb") as stream:
        events = ET.iterparse(stream, events=("start", "end"))
        _, root = next(events)
        for event, element in events:
            if event == "end" and element.tag.rsplit("}", 1)[-1] == "page":
                yield (
                    element.findtext("{*}title") or "",
                    element.findtext("{*}ns") or "",
                    element.findtext(".//{*}text") or "",
                )
                root.clear()


def _section_end(headings: list[WikitextHeading], index: int, limit: int) -> int:
    """Return the next peer or parent heading's offset, bounded by limit."""
    level = headings[index][0]
    return next((heading[2] for heading in headings[index + 1:] if heading[0] <= level), limit)


def _extract_raw_pronunciation_groups(text: str) -> list[RawPronunciationGroup]:
    """Read the first zh-pron template in each Chinese pronunciation section."""
    headings = [(len(match[1]), match[2].strip(), match.start(), match.end())
                for match in HEADING.finditer(text)]
    chinese = next((i for i, (level, title, _, _) in enumerate(headings)
                    if level == 2 and title == "Chinese"), None)
    if chinese is None:
        return []
    chinese_end = _section_end(headings, chinese, len(text))
    groups: list[RawPronunciationGroup] = []
    pronunciation_group_number = 0
    for index in range(chinese + 1, len(headings)):
        level, title, start, body = headings[index]
        if start >= chinese_end:
            break
        if not PRONUNCIATION.fullmatch(title):
            continue
        pronunciation_group_number += 1
        end = _section_end(headings, index, chinese_end)
        prefix_end = next(
            (child[2] for child in headings[index + 1:] if child[2] < end and child[0] == level + 1),
            end,
        )
        templates = mwparserfromhell.parse(text[body:prefix_end]).filter_templates(recursive=False)
        template = next((node for node in templates if str(node.name).strip().lower() == "zh-pron"), None)
        if template is None:
            continue
        parameters = {str(param.name).strip(): str(param.value).strip() for param in template.params}
        groups.append({
            "pronunciation_group_number": pronunciation_group_number,
            "mc_reference": parameters.get("mc", ""),
            "readings": {variety: parameters[key] for variety, key in VARIETY_PARAMETERS.items()
                         if parameters.get(key)},
        })
    return groups


def _link_groups(groups: list[RawPronunciationGroup], reading_count: int) -> list[PronunciationGroup]:
    """Classify indexed, unindexed and missing references without inferring links."""
    linked: list[PronunciationGroup] = []
    for group in groups:
        reference = re.sub(r"<!--.*?-->", "", group["mc_reference"], flags=re.S).strip()
        tokens = [value.strip() for value in re.split(r"[,+]", reference) if value.strip()]
        numbers = [int(value) for value in tokens if value.isdigit()]
        status: MCReferenceStatus
        if any(not value.isdigit() and value not in {"y", "n"} for value in tokens):
            status = "unparsed_mc"
        elif "y" in tokens:
            status = "unindexed_mc"
        elif not numbers:
            status = "no_mc_reference"
        elif any(not 1 <= number <= reading_count for number in numbers):
            status = "missing_rime"
        else:
            status = "linked"
        linked.append({
            "pronunciation_group_number": group["pronunciation_group_number"], "rime_link_status": status,
            "mc_reading_numbers": list(dict.fromkeys(map(str, numbers))),
            "readings": group["readings"],
        })
    return linked


def _mandarin_lookup(source: str) -> dict[str, tuple[str, ...]]:
    """Read Wiktionary's regional Pinyin table and standalone sandhi forms."""
    entries = {
        character: tuple(QUOTED.findall(readings))
        for character, readings in ASSIGNMENT.findall(_lua_block(source, "export.MT"))
    }
    return {**entries, "一": ("yī",), "不": ("bù",)}


def _resolve_mandarin_groups(groups: list[PronunciationGroup], lookup: dict[str, tuple[str, ...]]) -> None:
    """Attach resolved Pinyin alongside the raw Mandarin field of each affected group."""
    for group in groups:
        if not (raw := group["readings"].get("mandarin")):
            continue
        forms: list[str] = []
        needs_lookup = False
        for form in parse_reading_forms(raw, "mandarin"):
            if is_mandarin_shorthand(form.modern_spelling):
                needs_lookup = True
                forms.extend(lookup.get(form.modern_spelling, ()))
            else:
                forms.append(form.modern_spelling)
        if needs_lookup:
            group["mandarin_pinyin"] = ",".join(forms)


def _rime_entries(title: str, text: str) -> list[tuple[str, list[str]]]:
    """Read rime codes from the entry's one-character data module."""
    suffix = title[len(MODULE_PREFIX):]
    if len(suffix) != 1:
        return []
    entries = []
    for character, body in ASSIGNMENT.findall(text):
        if readings := QUOTED.findall(body):
            entries.append((character, readings))
    if not entries and (readings := QUOTED.findall(text)):
        entries.append((suffix, readings))
    return [(character, readings) for character, readings in entries if len(character) == 1]


def _mc_readings(character: str, codes: list[str], meta: RimeMetadata) -> list[MCReading]:
    """Convert a character's ordered rime codes into numbered Baxter readings."""
    readings: list[MCReading] = []
    for number, code in enumerate(codes, start=1):
        try:
            initial, final, division, openness, tone, _ = _split_rime(code, meta)
            initial_number = meta["initial"][initial]
            final_number = _final_number(final, division, openness, meta)
            spelling = _baxter(initial_number, final_number, meta["tone_symbol"][tone], meta)
        except (KeyError, ValueError, IndexError) as error:
            raise ValueError(f"Could not parse Wiktionary rime {character} #{number}: {code!r}") from error
        readings.append(MCReading(str(number), spelling))
    return readings


def _lua_block(source: str, name: str) -> str:
    """Locate a named Lua table and return the text inside its balanced braces."""
    match = re.search(r"(?:local\s+)?(?:data\.)?" + re.escape(name) + r"\s*=\s*\{", source)
    if not match:
        return ""
    start = match.end()
    depth = 1
    for i in range(start, len(source)):
        if source[i] == "{":
            depth += 1
        elif source[i] == "}":
            depth -= 1
            if not depth:
                return source[start:i]
    return ""


def _numbered(source: str, name: str) -> dict[int, str]:
    """Read numeric keys and string labels from a named Lua table."""
    return {int(k): v for k, v in NUMBERED.findall(_lua_block(source, name))}


def _keyed(source: str, name: str) -> dict[str, int]:
    """Read string keys and numeric values from a named Lua table."""
    return {k: int(v) for k, v in KEYED.findall(_lua_block(source, name))}


def _split_rime(code: str, meta: RimeMetadata) -> RimeParts:
    """Parse a rime code into initial, final, division, openness, tone and fanqie."""
    if " " not in code:
        raise ValueError(f"Unexpected rime code: {code!r}")
    shape, rest = code.split(" ", 1)
    initial = next((x for x in sorted(meta["initial"], key=len, reverse=True) if shape.startswith(x)), None)
    if not initial:
        raise ValueError(f"Unknown initial: {code!r}")
    shape = shape[len(initial):]
    final = next((x for x in sorted(meta["finals"], key=len, reverse=True) if shape.startswith(x)), None)
    if not final:
        raise ValueError(f"Unknown final: {code!r}")
    shape = shape[len(final):]
    if len(shape) != 2 or shape[0] not in "一二三四" or shape[1] not in "開合":
        raise ValueError(f"Unexpected division/openness: {code!r}")
    division, openness = shape[0], shape[1]
    tone = rest[0]
    fanqie = rest[1:].split("-", 1)[0].strip()
    if "-重鈕" in rest:
        division = "重鈕" + division
    if tone == "入":
        final = meta["final_conversion"].get(final, final)
    return initial, final, division, openness, tone, fanqie


def _final_number(final: str, division: str, openness: str, meta: RimeMetadata) -> int:
    """Resolve the historical final ID from the parsed rime components."""
    candidates = [final + division + openness, final + openness, final + division, final]
    if division == "重鈕三":
        candidates.extend([final + "重鈕四" + openness, final + "三" + openness])
    for key in candidates:
        for table in meta["final_maps"]:
            if key in table:
                return table[key]
    raise ValueError(f"No final number: {final}{division}{openness}")


def _baxter(initial_number: int, final_number_: int, tone_symbol: str, meta: RimeMetadata) -> str:
    """Construct the Baxter spelling from the parsed initial, final and tone information."""
    onset = meta["baxter_initial"][initial_number]
    final = meta["baxter_final"][final_number_]
    coronal = 5 <= initial_number <= 27 or 36 <= initial_number <= 38
    labial = 1 <= initial_number <= 4
    palatal = 23 <= initial_number <= 27 or initial_number in (36, 38)
    if coronal:
        final = meta["baxter_reverse"].get(final_number_, final)
    if palatal:
        final = re.sub(r"^j", "", final)
    elif labial and final_number_ not in (42, 55, 56):
        final = re.sub(r"^w", "", final)
        final = re.sub(r"^jw", "j", final)
    return (onset + final + tone_symbol).replace("ɛɨ", "ɛ").replace("ɛ", "ea").replace("æ", "ae").replace("ɨ", "+").replace("ʔ", "'")


def _build_meta(data: str, baxter_source: str) -> RimeMetadata:
    """Assemble the historical lookup tables from the source Lua module."""
    meta: RimeMetadata = {
        "initial": _keyed(data, "init_type"),
        "final_conversion": {k: v for k, v in re.findall(r'\["([^"]+)"\]\s*=\s*"([^"]+)"', _lua_block(data, "fin_conv"))},
        "final_maps": [_keyed(data, name) for name in ("fin_type", "fin_type_open", "fin_type_deng_open", "fin_deng", "final_deng", "final_openness")],
        "baxter_initial": _numbered(baxter_source, "baxter_initial"),
        "baxter_final": _numbered(baxter_source, "baxter_final"),
        "baxter_reverse": _numbered(baxter_source, "reverse_drjowngX_nrjuwX"),
        "tone_symbol": {k: v for k, v in re.findall(r'\["([^"]+)"\]\s*=\s*"([^"]*)"', _lua_block(data, "tone_symbol"))},
        "finals": set(),
    }
    meta["finals"] = set(meta["final_conversion"]) | set(meta["final_conversion"].values())
    for table in meta["final_maps"]:
        for key in table:
            match = re.match(r"(.+?)(?:重鈕)?[一二三四]?[開合]?$", key)
            if match:
                meta["finals"].add(match.group(1))
    return meta
