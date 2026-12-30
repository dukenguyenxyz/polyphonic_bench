"""Typed records for pronunciation groups exported from Wiktionary."""

from collections.abc import Sequence
from dataclasses import dataclass
from typing import Literal, TypeAlias, TypedDict

from sinitic.data.varieties import Variety

# Whether a group names valid MC readings, gives an ambiguous reference, or lacks one.
MCReferenceStatus: TypeAlias = Literal[
    "linked", "unindexed_mc", "unparsed_mc", "no_mc_reference", "missing_rime"
]


class RawPronunciationGroup(TypedDict):
    """Store one pronunciation section's ordinal and raw Wiktionary fields."""

    pronunciation_group_number: int
    mc_reference: str
    readings: dict[Variety, str]


class _ResolvedMandarin(TypedDict, total=False):
    """Carry expanded Pinyin when a Mandarin field contains Han shorthand."""

    mandarin_pinyin: str


class PronunciationGroup(_ResolvedMandarin):
    """Record source pronunciations and the attestation status of their numbered links."""

    pronunciation_group_number: int
    rime_link_status: MCReferenceStatus
    mc_reading_numbers: list[str]
    readings: dict[Variety, str]


@dataclass(frozen=True)
class MCReading:
    """Store a numbered Middle Chinese reading and its Baxter 2014 spelling.

    An MCReading can be an entry in a character's source inventory or a
    candidate for linking one of that character's modern readings.
    """

    reading_number: str
    baxter: str


class SourceEntry(TypedDict):
    """Combine a character's Middle Chinese inventory and pronunciation groups."""

    character: str
    mc_readings: list[MCReading]
    pronunciation_groups: list[PronunciationGroup]


class SourceCounts(TypedDict):
    """Count the characters, Middle Chinese readings, and pronunciation groups."""

    characters: int
    mc_entries: int
    pronunciation_groups: int


def count_source(rows: Sequence[SourceEntry]) -> SourceCounts:
    """Count characters, MC readings, and pronunciation groups in source entries."""
    return {
        "characters": len(rows),
        "mc_entries": sum(len(row["mc_readings"]) for row in rows),
        "pronunciation_groups": sum(len(row["pronunciation_groups"]) for row in rows),
    }
