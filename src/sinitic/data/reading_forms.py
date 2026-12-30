"""Parse ordered modern reading forms from Wiktionary variety fields."""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass

from sinitic.data.varieties import TARGET_VARIETIES, Variety

COMMENTS = re.compile(r"<!--.*?-->", re.DOTALL)
METADATA = re.compile(r"(?:\d+)?[a-z][a-z0-9_-]*=", re.IGNORECASE)
REGIONS = re.compile(r"[a-z][a-z0-9_-]*(?:,[a-z][a-z0-9_-]*)*", re.IGNORECASE)
SUPPORTED_VARIETIES = set(TARGET_VARIETIES)


def is_mandarin_shorthand(form: str) -> bool:
    """Identify a single Han character used as a Mandarin pronunciation lookup."""
    return len(form) == 1 and unicodedata.name(form, "").startswith(
        ("CJK UNIFIED IDEOGRAPH-", "CJK COMPATIBILITY IDEOGRAPH-"),
    )


@dataclass(frozen=True)
class SourceReadingForm:
    """Store one written form and its variety, position, and source metadata."""

    variety: Variety
    modern_spelling: str
    form_index: int
    source_segment: str
    region_tags: tuple[str, ...] = ()


def parse_reading_forms(value: str, variety: Variety) -> list[SourceReadingForm]:
    """Return forms in source order, without region labels or HTML comments.

    Hokkien uses slash-separated regional forms. Northern Wu separates
    regional groups with semicolons and forms within a group with commas.
    A region prefix such as ``ml,tw:tân`` or ``sh:6zan`` is retained in
    ``region_tags``. Mandarin readings precede the keyed usage notes.
    """
    if variety not in SUPPORTED_VARIETIES:
        raise ValueError(f"No ordered phonetic-item parser for {variety}")
    cleaned = COMMENTS.sub("", value or "")
    if variety == "southern_min_hokkien":
        separator = r"[/|]"
    elif variety == "northern_wu":
        separator = r"[;|]"
    else:
        separator = r"[,|]"

    items: list[SourceReadingForm] = []
    for segment in re.split(separator, cleaned):
        segment = segment.strip()
        if not segment:
            continue
        if METADATA.match(segment):
            if variety == "mandarin":
                break  # A usage note can itself contain commas or pipes.
            continue
        region_tags: tuple[str, ...] = ()
        form = segment
        if variety in {"southern_min_hokkien", "northern_wu"} and ":" in segment:
            prefix, candidate = segment.split(":", 1)
            if REGIONS.fullmatch(prefix.strip()) and candidate.strip():
                region_tags = tuple(prefix.strip().split(","))
                form = candidate.strip()
        forms = form.split(",") if variety == "northern_wu" else [form]
        for alternative in forms:
            if spelling := alternative.strip():
                normalized = unicodedata.normalize("NFC", spelling)
                items.append(SourceReadingForm(variety, normalized, len(items), segment, region_tags))
    return items
