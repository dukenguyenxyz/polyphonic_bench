"""Build the Variety-Level protoform reconstruction cohorts and score predictions."""

from __future__ import annotations

import json
import unicodedata
from collections import defaultdict
from collections.abc import Mapping, Sequence, Set
from dataclasses import asdict, dataclass
from functools import cache
from pathlib import Path

from sinitic.data.baxter_ipa import baxter_to_clts_components
from sinitic.data.dataset import LabeledPolyItem, MonoItem, PolyItem
from sinitic.data.io import read_jsonl, sha256_text, write_jsonl
from sinitic.data.varieties import TARGET_VARIETIES, Variety, is_variety
from sinitic.methods.clts_distance import clts_tokens

_TONE_SUPERSCRIPTS: dict[str, str] = {
    "level": "¹",
    "rising": "²",
    "departing": "³",
    "checked": "⁴",
}

ALIGNMENTS = ("reference", "pick-one", "copar")
COVERAGES = ("matched", "natural")
GroupId = tuple[str, str]


def character_key(character: str) -> str:
    """Normalize Unicode compatibility variants for the disjoint split check."""
    return unicodedata.normalize("NFKC", character)


@dataclass(frozen=True)
class Daughter:
    """A modern form and its provenance, with its rank within a character and variety."""

    item_id: str
    variety: Variety
    spelling: str
    rank: int
    multi_link: bool = False


@dataclass(frozen=True)
class ReconstructionGroup:
    """One MC entry and its input readings. An empty number denotes a monophonic anchor."""

    character: str
    reading_number: str
    baxter: str
    daughters: tuple[Daughter, ...]

    @property
    def key(self) -> GroupId:
        """Identify the entry independently of its spelling and observed readings."""
        return self.character, self.reading_number

    @property
    def varieties(self) -> set[Variety]:
        """Return the distinct modern varieties represented in this input."""
        return {daughter.variety for daughter in self.daughters}


def partition_dev(
    rows: Sequence[LabeledPolyItem], seed: int,
) -> tuple[list[LabeledPolyItem], list[LabeledPolyItem], list[LabeledPolyItem]]:
    """Split development characters 70:15:15 for grouping, CoPaR tuning, and reconstruction validation."""
    characters = sorted(
        {character_key(row.item.character) for row in rows},
        key=lambda character: (sha256_text(f"downstream:{seed}:{character}"), character),
    )
    boundary = len(characters) * 70 // 100
    calibration_end = len(characters) * 85 // 100
    fit = set(characters[:boundary])
    calibration = set(characters[boundary:calibration_end])
    validation = set(characters[calibration_end:])
    return (
        [row for row in rows if character_key(row.item.character) in fit],
        [row for row in rows if character_key(row.item.character) in calibration],
        [row for row in rows if character_key(row.item.character) in validation],
    )


def _groups(
    linked: Sequence[tuple[GroupId, str, Daughter]],
) -> list[ReconstructionGroup]:
    """Collect entries by identity and sort their daughter readings by variety and source rank."""
    daughters: dict[GroupId, dict[str, Daughter]] = defaultdict(dict)
    targets: dict[GroupId, str] = {}
    for key, baxter, daughter in linked:
        if targets.setdefault(key, baxter) != baxter:
            raise ValueError(f"Conflicting Baxter spellings for {key}")
        daughters[key][daughter.item_id] = daughter
    return [
        ReconstructionGroup(*key, targets[key], tuple(sorted(
            daughters[key].values(),
            key=lambda row: (TARGET_VARIETIES.index(row.variety), row.rank, row.item_id),
        )))
        for key in sorted(targets)
    ]


def monophonic_groups(rows: Sequence[MonoItem]) -> list[ReconstructionGroup]:
    """Group the same verified single-source anchors for every reconstruction arm."""
    return _groups([
        ((row.character, ""), row.mc_baxter, Daughter(row.item_id, row.variety, row.modern_spelling, rank))
        for rank, row in enumerate(rows)
    ])


def polyphonic_groups(
    items: Sequence[PolyItem], links: Mapping[str, Set[str]], *, multi_link_items: Set[str] = frozenset(),
) -> list[ReconstructionGroup]:
    """Group modern forms by selected numbered MC entry, preserving every supplied link."""
    item_ids = {item.item_id for item in items}
    if len(item_ids) != len(items) or links.keys() - item_ids:
        raise ValueError("Duplicate modern item IDs or links outside the supplied items")
    linked = []
    for item in items:
        daughter = Daughter(
            item.item_id, item.variety, item.modern_spelling, item.source_rank,
            item.item_id in multi_link_items,
        )
        candidates = {entry.reading_number: entry.baxter for entry in item.candidate_mc_readings}
        for number in links.get(item.item_id, ()):
            if number not in candidates:
                raise ValueError(f"Invalid MC candidate {number!r} for {item.item_id}")
            linked.append(((item.character, number), candidates[number], daughter))
    return _groups(linked)


def match_coverage(
    arms: Mapping[str, Sequence[ReconstructionGroup]], min_varieties: int,
) -> dict[str, list[ReconstructionGroup]]:
    """Hold entry and variety slots fixed and keep the first linked variant per slot in each arm."""
    indexed = {arm: {group.key: group for group in groups} for arm, groups in arms.items()}
    shared = set.intersection(*(set(groups) for groups in indexed.values()))
    matched: dict[str, list[ReconstructionGroup]] = {arm: [] for arm in arms}
    for key in sorted(shared):
        slots = set.intersection(*(groups[key].varieties for groups in indexed.values()))
        if len(slots) < min_varieties:
            continue
        for arm, groups in indexed.items():
            group = groups[key]
            daughters = tuple(
                next(daughter for daughter in group.daughters if daughter.variety == variety)
                for variety in TARGET_VARIETIES if variety in slots
            )
            matched[arm].append(ReconstructionGroup(*key, group.baxter, daughters))
    return matched


def coverage_counts(groups: Sequence[ReconstructionGroup]) -> dict[str, int]:
    """Count characters, entries, variety slots and supplied readings in a cohort."""
    return {
        "characters": len({group.character for group in groups}),
        "groups": len(groups),
        "variety_slots": sum(len(group.varieties) for group in groups),
        "daughter_readings": sum(len(group.daughters) for group in groups),
    }


def changed_groups(
    baseline: Sequence[ReconstructionGroup], comparison: Sequence[ReconstructionGroup],
) -> dict[str, int]:
    """Count common entries with identical or altered inputs and entries unique to either arm."""
    left, right = ({group.key: group.daughters for group in rows} for rows in (baseline, comparison))
    shared = left.keys() & right.keys()
    return {
        "common": len(shared),
        "changed_inputs": sum(left[key] != right[key] for key in shared),
        "baseline_only": len(left.keys() - right.keys()),
        "comparison_only": len(right.keys() - left.keys()),
    }


def write_groups(path: Path, groups: Sequence[ReconstructionGroup]) -> None:
    """Persist assembly evidence with explicit numbered entries and daughter IDs."""
    write_jsonl(path, (asdict(group) for group in groups))


def read_groups(path: Path) -> list[ReconstructionGroup]:
    """Read prepared groups and require stable unique entry IDs and valid variety labels."""
    groups = []
    for row in read_jsonl(path):
        daughters = tuple(Daughter(**daughter) for daughter in row["daughters"])
        if not daughters or any(not is_variety(daughter.variety) for daughter in daughters):
            raise ValueError(f"Invalid reconstruction input in {path}")
        groups.append(ReconstructionGroup(row["character"], row["reading_number"], row["baxter"], daughters))
    if len(groups) != len({group.key for group in groups}):
        raise ValueError(f"Duplicate reconstruction groups in {path}")
    return groups


@cache
def target_tokens(baxter: str) -> tuple[str, ...]:
    """Segment Baxter-derived IPA into canonical CLTS atomic tokens and retain MC tone."""
    segmental, tone = baxter_to_clts_components(baxter)
    segments = clts_tokens(segmental, profile="none")
    if not segments:
        raise ValueError(f"Unsegmentable MC pronunciation {baxter!r}: {segmental!r}")
    return (*segments, _TONE_SUPERSCRIPTS[tone])


def modern_tokens(spelling: str) -> tuple[str, ...]:
    """Keep source romanization characters together with any combining diacritics."""
    tokens: list[str] = []
    for char in unicodedata.normalize("NFD", spelling):
        if tokens and unicodedata.combining(char):
            tokens[-1] += char
        else:
            tokens.append(char)
    return tuple(tokens)


def edit_distance(predicted: Sequence[str], reference: Sequence[str]) -> int:
    """Count phoneme and tone insertions, deletions and substitutions at unit cost."""
    previous = list(range(len(reference) + 1))
    for index, left in enumerate(predicted, 1):
        current = [index]
        for offset, right in enumerate(reference, 1):
            current.append(min(current[-1] + 1, previous[offset] + 1, previous[offset - 1] + (left != right)))
        previous = current
    return previous[-1]


def prediction_record(group: ReconstructionGroup, prediction: Sequence[str]) -> dict[str, str | int | float]:
    """Record one held-out protoform prediction and its edit counts and scoring strata."""
    reference = target_tokens(group.baxter)
    distance = edit_distance(prediction, reference)
    return {
        "character": group.character, "reading_number": group.reading_number,
        "reference_baxter": group.baxter, "reference_tokens": json.dumps(reference, ensure_ascii=False),
        "predicted_tokens": json.dumps(list(prediction), ensure_ascii=False),
        "variety_count": len(group.varieties), "multi_link_input": int(any(d.multi_link for d in group.daughters)),
        "exact": int(distance == 0), "phoneme_edit_distance": distance,
        "normalized_phoneme_edit_distance": distance / len(reference),
    }
