"""Build the experiment CSVs from trusted Wiktionary JSONL."""

import hashlib
import json
import math
import random
from collections import defaultdict
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import TypeAlias, TypedDict

from sinitic.data.dataset import MONO_ITEM_FIELDS, LABELED_POLY_ITEM_FIELDS
from sinitic.data.io import write_csv
from sinitic.data.localities import LOCALITY_VARIETIES, LocalityTag, benchmark_localities, source_localities
from sinitic.data.modern_ipa import ipa_realizations
from sinitic.data.phonetic_normalization import Syllable, parse_modern
from sinitic.data.reading_forms import is_mandarin_shorthand, parse_reading_forms
from sinitic.data.source_schema import MCReading, SourceEntry
from sinitic.data.validate_source import read_source
from sinitic.data.varieties import TARGET_VARIETIES as VARIETIES
from sinitic.data.varieties import Variety


def item_id(character: str, variety: Variety, form: str) -> str:
    """Return the stable identifier for a character, its variety, and its spelling."""
    values = json.dumps(
        [character, variety, form], ensure_ascii=False, separators=(",", ":")
    )
    return hashlib.sha256(values.encode("utf-8")).hexdigest()


@dataclass
class SourceAttestations:
    """Collect source evidence for one modern spelling of a character in a variety.

    ``first_source_position`` is the earliest ``(pronunciation_group_number,
    form_index)`` for this spelling. The pronunciation group number is one-based
    within the character's Chinese section. The form index is zero-based among
    the parsed forms for this variety within that pronunciation group. For example,
    ``(2, 0)`` denotes the first parsed form for the variety in pronunciation group 2.

    ``attested_mc_reading_numbers`` collects the explicitly linked Middle Chinese
    reading numbers as strings. ``has_unindexed_attestation`` is true if any
    occurrence lacks a usable numbered link. ``has_scorable_references`` is true
    when the set is nonempty and every occurrence has a usable numbered link.
    """

    first_source_position: tuple[int, int]
    attested_mc_reading_numbers: set[str] = field(default_factory=set)
    has_unindexed_attestation: bool = False
    localities: set[str] = field(default_factory=set)

    @property
    def has_scorable_references(self) -> bool:
        """Check whether the form can supply reference readings for evaluation."""
        return bool(self.attested_mc_reading_numbers) and not self.has_unindexed_attestation


# Source attestations by character, variety, and exact pronunciation form.

AttestationsByForm: TypeAlias = dict[tuple[str, Variety], dict[str, SourceAttestations]]
# items: AttestationsByForm = {
#     ("長", "cantonese"): {
#         "coeng4": SourceAttestations(first_source_position=(2, 0), attested_mc_reading_numbers={"1", "2"}),
#     },
# }

SplitGroup: TypeAlias = Variety | LocalityTag
TEST_FRACTION = 0.2

# Row counts for one complete training, development, and test split.
SplitCounts = TypedDict(
    "SplitCounts", {"train-monophonic.csv": int, "dev.csv": int, "test.csv": int}
)


class BuildCounts(SplitCounts):
    """Report row counts for the pooled CSVs and each locality's CSVs."""

    localities: dict[LocalityTag, SplitCounts]


def _has_supported_ipa(
    spelling: str, variety: Variety, localities: tuple[str, ...]
) -> bool:
    """Return whether ``spelling`` parses as one syllable with Wiktionary Lua IPA."""
    syllable, reason = parse_modern(spelling, variety)
    if syllable is None or reason:
        return False
    return bool(ipa_realizations(syllable, variety, ",".join(sorted(localities))))


def _deduplicate_monophonic_forms(
    variety: Variety,
    ordered: list[tuple[str, SourceAttestations]],
) -> list[tuple[str, SourceAttestations]]:
    """Collapse redundant Cantonese changed-tone duplicates in monophonic training.

    When multiple Cantonese monophonic spellings for one character share the
    same parsed base syllable (e.g. ``jyun4-2`` alongside ``jyun4``), keep one
    canonical row—preferring the non-changed base-tone spelling when present,
    otherwise the earliest source position. Unique changed-tone items whose
    base form is absent are retained.
    """
    if variety != "cantonese":
        return ordered
    best_by_syllable: dict[Syllable, tuple[str, SourceAttestations]] = {}
    order_by_syllable: list[Syllable] = []
    for form, source in ordered:
        syllable, _ = parse_modern(form, variety)
        if syllable is None:
            continue
        existing = best_by_syllable.get(syllable)
        if existing is None:
            best_by_syllable[syllable] = (form, source)
            order_by_syllable.append(syllable)
        elif "-" in existing[0] and "-" not in form:
            best_by_syllable[syllable] = (form, source)
    return [best_by_syllable[syllable] for syllable in order_by_syllable]


def collect_attestations(
    characters: list[SourceEntry],
) -> tuple[AttestationsByForm, dict[LocalityTag, AttestationsByForm]]:
    """Group valid, Wiktionary-Lua-IPA-covered records into pooled and locality attestations."""
    pooled: AttestationsByForm = defaultdict(dict)
    localized: dict[LocalityTag, AttestationsByForm] = {
        tag: defaultdict(dict) for tag in LOCALITY_VARIETIES
    }
    for row in characters:
        character = row["character"]
        if not row["mc_readings"]:
            continue
        for pronunciation_group in row["pronunciation_groups"]:
            reading_numbers = (
                set(pronunciation_group["mc_reading_numbers"])
                if pronunciation_group["rime_link_status"] == "linked"
                else set()
            )
            for variety, value in pronunciation_group["readings"].items():
                key = character, variety
                if variety == "mandarin":
                    value = pronunciation_group.get("mandarin_pinyin", value)
                for parsed in parse_reading_forms(value, variety):
                    spelling = parsed.modern_spelling
                    if variety == "mandarin" and is_mandarin_shorthand(spelling):
                        continue
                    position = pronunciation_group["pronunciation_group_number"], parsed.form_index
                    pooled_localities = source_localities(variety, parsed.region_tags)
                    if _has_supported_ipa(spelling, variety, pooled_localities):
                        _record(
                            pooled[key], spelling, position, reading_numbers, pooled_localities
                        )
                    for tag in benchmark_localities(parsed.variety, parsed.region_tags):
                        if _has_supported_ipa(spelling, variety, (tag,)):
                            _record(localized[tag][key], spelling, position, reading_numbers, (tag,))
    return pooled, localized


def _record(
    forms: dict[str, SourceAttestations],
    form: str,
    position: tuple[int, int],
    attested_mc_reading_numbers: set[str],
    localities: tuple[str, ...],
) -> None:
    """Merge an authoritative source position and its references into a form entry."""
    source = forms.setdefault(form, SourceAttestations(position))
    source.localities.update(localities)
    source.first_source_position = min(source.first_source_position, position)
    source.attested_mc_reading_numbers.update(attested_mc_reading_numbers)
    source.has_unindexed_attestation |= not attested_mc_reading_numbers


def _choose_test_characters(coverage: dict[str, set[SplitGroup]], seed: int) -> set[str]:
    """Assign whole characters to test, targeting 20% overall and in each group."""
    shuffled = sorted(coverage)
    random.Random(seed).shuffle(shuffled)
    test_count = math.floor(len(shuffled) * TEST_FRACTION + 0.5)
    if len(shuffled) > 1:
        test_count = min(max(1, test_count), len(shuffled) - 1)
    test_chars = set(shuffled[:test_count])
    groups = (*VARIETIES, *LOCALITY_VARIETIES)
    targets = {
        group: math.floor(
            sum(group in memberships for memberships in coverage.values()) * TEST_FRACTION + 0.5
        )
        for group in groups
    }
    counts = {
        group: sum(group in coverage[char] for char in test_chars)
        for group in groups
    }

    def cost(values: dict[SplitGroup, int]) -> int:
        """Sum the deviations from targets across varieties and localities."""
        return sum(abs(values[group] - targets[group]) for group in groups)

    memberships = {char: frozenset(coverage[char]) for char in shuffled}
    while cost(counts):
        # Characters with the same coverage affect the quotas in the same way.
        test_by_coverage: dict[frozenset[SplitGroup], str] = {}
        dev_by_coverage: dict[frozenset[SplitGroup], str] = {}
        for char in shuffled:
            split = test_by_coverage if char in test_chars else dev_by_coverage
            split.setdefault(memberships[char], char)

        best = None
        best_cost = cost(counts)
        for removed_groups, removed in test_by_coverage.items():
            for added_groups, added in dev_by_coverage.items():
                candidate = {
                    group: counts[group] - (group in removed_groups) + (group in added_groups)
                    for group in groups
                }
                score = cost(candidate)
                if score < best_cost:
                    best = removed, added, candidate
                    best_cost = score
                    if score == 0:
                        break
            if best_cost == 0:
                break
        if best is None:
            break
        removed, added, counts = best
        test_chars.remove(removed)
        test_chars.add(added)
    return test_chars


def build(source: Path, output_dir: Path, *, seed: int = 42) -> BuildCounts:
    """Group attestations, assign character splits, and export the split CSVs."""
    characters = read_source(source)
    inventory = {
        row["character"]: {
            reading.reading_number: reading for reading in row["mc_readings"]
        }
        for row in characters
        if row["mc_readings"]
    }
    items, localized = collect_attestations(characters)
    coverage: defaultdict[str, set[SplitGroup]] = defaultdict(set)
    for locality, attestations in ((None, items), *localized.items()):
        for (character, variety), forms in attestations.items():
            if len(inventory[character]) > 1 and any(
                source.has_scorable_references for source in forms.values()
            ):
                coverage[character].add(variety if locality is None else locality)
    test_characters = _choose_test_characters(coverage, seed)

    sizes = _write_splits(items, inventory, test_characters, output_dir)
    localities = {
        tag: _write_splits(
            forms, inventory, test_characters, output_dir / "localities" / tag
        )
        for tag, forms in localized.items()
    }
    return {**sizes, "localities": localities}


def _write_splits(
    items: AttestationsByForm,
    inventory: dict[str, dict[str, MCReading]],
    test_characters: set[str],
    output_dir: Path,
) -> SplitCounts:
    """Write the splits from attestations, numbered readings, and test assignments.

    Return row counts keyed by CSV filename in ``output_dir``.
    """
    files: dict[str, list[dict[str, str | int]]] = {
        "train-monophonic.csv": [],
        "dev.csv": [],
        "test.csv": [],
    }
    for (character, variety), forms in sorted(
        items.items(), key=lambda pair: (pair[0][0], VARIETIES.index(pair[0][1]))
    ):
        inventory_rows = inventory[character]
        ordered = sorted(forms.items(), key=lambda pair: (pair[1].first_source_position, pair[0]))
        if len(inventory_rows) == 1:
            baxter = next(iter(inventory_rows.values())).baxter
            if baxter:
                for form, source in _deduplicate_monophonic_forms(variety, ordered):
                    files["train-monophonic.csv"].append(
                        {
                            "item_id": item_id(character, variety, form),
                            "character": character,
                            "variety": variety,
                            "modern_spelling": form,
                            "mc_baxter": baxter,
                            "locality": ",".join(sorted(source.localities)),
                        }
                    )
            continue

        candidates = json.dumps(
            [
                asdict(inventory_rows[number])
                for number in sorted(inventory_rows, key=int)
            ],
            ensure_ascii=False,
            separators=(",", ":"),
        )
        eligible = [(form, source) for form, source in ordered if source.has_scorable_references]
        eligible.sort(
            key=lambda pair: (pair[1].first_source_position, item_id(character, variety, pair[0]))
        )
        target = "test.csv" if character in test_characters else "dev.csv"
        for rank, (form, source) in enumerate(eligible, start=1):
            files[target].append(
                {
                    "item_id": item_id(character, variety, form),
                    "character": character,
                    "variety": variety,
                    "modern_spelling": form,
                    "candidate_mc_readings": candidates,
                    "reference_mc_reading_numbers": json.dumps(
                        sorted(source.attested_mc_reading_numbers, key=int)
                    ),
                    "source_rank": rank,
                    "locality": ",".join(sorted(source.localities)),
                }
            )

    output_dir.mkdir(parents=True, exist_ok=True)
    for name, rows in files.items():
        fields = MONO_ITEM_FIELDS if name == "train-monophonic.csv" else LABELED_POLY_ITEM_FIELDS
        write_csv(output_dir / name, fields, rows)
    return {
        "train-monophonic.csv": len(files["train-monophonic.csv"]),
        "dev.csv": len(files["dev.csv"]),
        "test.csv": len(files["test.csv"]),
    }
