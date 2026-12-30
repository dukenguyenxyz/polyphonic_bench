"""Check the extracted Wiktionary JSONL before dataset assembly."""

from pathlib import Path
from typing import cast

from sinitic.data.io import read_jsonl
from sinitic.data.source_schema import (
    MCReading, MCReferenceStatus, PronunciationGroup, SourceCounts, SourceEntry, count_source,
)
from sinitic.data.varieties import TARGET_VARIETIES

LINK_STATUSES: set[MCReferenceStatus] = {"linked", "unindexed_mc", "unparsed_mc", "no_mc_reference", "missing_rime"}


def _reading_number(value: object) -> bool:
    """Return whether the value is a decimal reading number stored as ASCII text."""
    return isinstance(value, str) and value.isascii() and value.isdigit()


def validate_source(path: Path) -> SourceCounts:
    """Validate the source JSONL and return its record counts."""
    return count_source(read_source(path))


def read_source(path: Path) -> list[SourceEntry]:
    """Validate extracted Wiktionary JSONL and decode its MC reading records.

    Reject duplicate identifiers, invalid reading or group values, linked
    references outside the character's inventory, and invalid resolved Pinyin.
    """
    characters = set()
    entries: list[SourceEntry] = []
    for row in read_jsonl(path):
        character = row["character"]
        if not isinstance(character, str) or len(character) != 1:
            raise ValueError(f"Invalid Wiktionary character: {character!r}")
        if character in characters:
            raise ValueError(f"Duplicate Wiktionary character: {character}")
        characters.add(character)
        numbers = set()
        mc_readings: list[MCReading] = []
        for entry in row["mc_readings"]:
            number = entry["reading_number"]
            baxter = entry["baxter"]
            if not _reading_number(number) or number in numbers or not isinstance(baxter, str):
                raise ValueError(f"Invalid or duplicate MC reading for {character}: {number!r}")
            numbers.add(number)
            mc_readings.append(MCReading(number, baxter))

        pronunciation_group_numbers = set()
        pronunciation_groups: list[PronunciationGroup] = []
        for pronunciation_group in row["pronunciation_groups"]:
            legacy_number = pronunciation_group.pop("group_number", None)
            number = pronunciation_group.get("pronunciation_group_number", legacy_number)
            if type(number) is not int or number < 1 or number in pronunciation_group_numbers:
                raise ValueError(f"Invalid or duplicate pronunciation group for {character}: {number!r}")
            if legacy_number is not None and legacy_number != number:
                raise ValueError(f"Conflicting pronunciation group numbers for {character}: {number!r}")
            pronunciation_group_numbers.add(number)
            pronunciation_group["pronunciation_group_number"] = number
            status = pronunciation_group["rime_link_status"]
            references = pronunciation_group["mc_reading_numbers"]
            if status not in LINK_STATUSES or any(not _reading_number(ref) for ref in references):
                raise ValueError(f"Invalid MC reference for {character} group {number}")
            if status == "linked" and (not references or not numbers.issuperset(references)):
                raise ValueError(f"{character} group {number} names an unknown MC reading")
            for variety, reading in pronunciation_group["readings"].items():
                if variety not in TARGET_VARIETIES or not isinstance(reading, str):
                    raise ValueError(f"Invalid {variety} reading for {character} group {number}")
            if "mandarin_pinyin" in pronunciation_group and (
                "mandarin" not in pronunciation_group["readings"]
                or not isinstance(pronunciation_group["mandarin_pinyin"], str)
            ):
                raise ValueError(f"Invalid resolved Mandarin Pinyin for {character} group {number}")
            pronunciation_groups.append(cast(PronunciationGroup, pronunciation_group))
        entries.append({"character": character, "mc_readings": mc_readings,
                        "pronunciation_groups": pronunciation_groups})
    return entries
