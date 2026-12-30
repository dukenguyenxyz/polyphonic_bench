"""Read the three prepared experiment CSVs."""

import json
from dataclasses import dataclass
from functools import lru_cache
from collections import defaultdict
from pathlib import Path
from typing import cast

from sinitic.data.io import read_csv
from sinitic.data.localities import is_locality_tag, source_localities
from sinitic.data.reading_forms import parse_reading_forms
from sinitic.data.source_schema import MCReading as MCReading
from sinitic.data.varieties import Variety

MONO_ITEM_FIELDS = (
    "item_id", "character", "variety", "modern_spelling", "mc_baxter", "locality",
)
LABELED_POLY_ITEM_FIELDS = (
    "item_id", "character", "variety", "modern_spelling", "candidate_mc_readings",
    "reference_mc_reading_numbers", "source_rank", "locality",
)


@dataclass(frozen=True)
class MonoItem:
    """Store a modern pronunciation paired with its sole Middle Chinese reading.

    The item ID identifies the character, variety, and modern spelling.
    ``mc_baxter`` holds the Middle Chinese spelling in Baxter 2014 notation.
    """

    item_id: str
    character: str
    variety: Variety
    modern_spelling: str
    mc_baxter: str
    locality: str = ""


@dataclass(frozen=True)
class PolyItem:
    """Store a blind pronunciation item and its candidate Middle Chinese readings.

    ``source_rank`` is one-based within the character and variety.
    """

    item_id: str
    character: str
    variety: Variety
    modern_spelling: str
    candidate_mc_readings: tuple[MCReading, ...]
    source_rank: int
    locality: str = ""


@dataclass(frozen=True)
class LabeledPolyItem:
    """Pair a blind item with the set of its attested reading numbers."""

    item: PolyItem
    reference_mc_reading_numbers: frozenset[str]


@lru_cache(maxsize=2)
def _source_localities(path: Path, mtime_ns: int) -> dict[tuple[str, str, str], str]:
    """Recover the region tags omitted by older pooled CSVs from their source snapshot."""
    tags = defaultdict(set)
    with path.open(encoding="utf-8") as source:
        for line in source:
            entry = json.loads(line)
            for group in entry["pronunciation_groups"]:
                for variety in ("northern_wu", "southern_min_hokkien"):
                    for form in parse_reading_forms(group["readings"].get(variety, ""), variety):
                        tags[entry["character"], variety, form.modern_spelling].update(
                            source_localities(variety, form.region_tags))
    return {key: ",".join(sorted(values)) for key, values in tags.items()}


def _row_locality(path: Path, row: dict[str, str]) -> str:
    if row.get("locality"):
        return row["locality"]
    tag = path.parent.name
    if path.parent.parent.name == "localities" and is_locality_tag(tag):
        return tag
    if row["variety"] in ("northern_wu", "southern_min_hokkien"):
        source = path.parent / "wiktionary" / "readings.jsonl"
        if source.is_file():
            key = row["character"], row["variety"], _column(row, "modern_spelling", "phonetic_item")
            return _source_localities(source, source.stat().st_mtime_ns).get(key, "")
    return ""


def read_mono_items(path: Path) -> list[MonoItem]:
    """Read mono items from a prepared training CSV in row order."""
    train_items = []
    for row in read_csv(path):
        train_items.append(MonoItem(
            item_id=row["item_id"],
            locality=_row_locality(path, row),
            character=row["character"],
            variety=cast(Variety, row["variety"]),
            modern_spelling=_column(row, "modern_spelling", "phonetic_item"),
            mc_baxter=row["mc_baxter"],
        ))
    return train_items


def read_labeled_poly_items(path: Path) -> list[LabeledPolyItem]:
    """Read an evaluation CSV at ``path`` and return labeled items in row order."""
    rows = []
    for row in read_csv(path):
        item = PolyItem(
            item_id=row["item_id"],
            locality=_row_locality(path, row),
            character=row["character"],
            variety=cast(Variety, row["variety"]),
            modern_spelling=_column(row, "modern_spelling", "phonetic_item"),
            candidate_mc_readings=tuple(
                MCReading(**candidate)
                for candidate in json.loads(_column(row, "candidate_mc_readings", "mc_candidates"))
            ),
            source_rank=int(row["source_rank"]),
        )
        references = frozenset(json.loads(row["reference_mc_reading_numbers"]))
        rows.append(LabeledPolyItem(item, references))
    return rows


def _column(row: dict[str, str], name: str, legacy: str) -> str:
    """Read a prepared column by its current or legacy header."""
    return row[name] if name in row else row[legacy]


def reference_links(rows: list[LabeledPolyItem]) -> dict[str, frozenset[str]]:
    """Extract the reference reading numbers from labeled rows, keyed by item ID."""
    return {row.item.item_id: row.reference_mc_reading_numbers for row in rows}
