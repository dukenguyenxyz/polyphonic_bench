"""Build offline, single-choice supervision for Liu-style reverse lookup."""

from __future__ import annotations

import argparse
import random
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from functools import lru_cache
from importlib.metadata import version
from pathlib import Path
from typing import Literal, TypeAlias, TypedDict

from sinitic.data.baxter_ipa import baxter_to_clts_components
from sinitic.data.dataset import MonoItem, read_mono_items
from sinitic.data.io import file_hash, sha256_text, write_json, write_jsonl
from sinitic.data.mono_holdout import is_mono_holdout_character
from sinitic.data.phonetic_normalization import Syllable, normalize_modern_spelling, parse_baxter
from sinitic.data.varieties import TARGET_VARIETIES, VARIETY_NAMES, Variety, is_variety
from sinitic.methods.clts_distance import (
    DEFAULT_WEIGHT_PROFILE,
    clts_catalog_metadata,
    clts_ipa_distance,
)

# The primary four-option protocol selects onset and rhyme contrasts.
Contrast: TypeAlias = Literal["onset", "rhyme"]
# Partition of the monophonic source dataset.
Fold: TypeAlias = Literal["train", "validation"]

CONTRAST_INDEX: dict[Contrast, int] = {"onset": 0, "rhyme": 1}
FOLDS: tuple[Fold, Fold] = ("train", "validation")
LETTERS = "ABCDEFGHIJKLMNOPQRSTUVWXYZ"
DISTRACTOR_COUNT = 3
METRIC = "baxter-2014-ipa-clts-bal40-v1"


class Message(TypedDict):
    """One role and its exact instruction or answer text."""

    role: Literal["user", "assistant"]
    content: str


class Choice(TypedDict):
    """An ordered Baxter choice and its normalized IPA distance from the gold form."""

    label: str
    baxter: str
    distance: float


class Question(TypedDict):
    """An audit row for one rendered prompt and its source anchor."""

    fold: Fold
    item_id: str
    character: str
    variety: Variety
    modern_spelling: str
    contrast: Contrast
    target: str
    options: list[Choice]
    gold_answer: str
    seed: int
    prompt_sha256: str
    metric: str
    messages: list[Message]


@dataclass(frozen=True)
class ContrastQuestion:
    """Store a candidate gold item, shared context, and nearest distractors."""

    item: MonoItem
    modern: str
    contrast: Contrast
    target: str
    fixed_context: tuple[str, str]
    distractors: tuple[tuple[float, str], ...]


def render_question(variety: Variety, modern: str, options: Sequence[str]) -> str:
    """Render the single-choice Baxter prompt without the character or source rank."""
    if not 1 <= len(options) <= len(LETTERS):
        raise ValueError("A reverse-lookup prompt requires 1 to 26 options")
    lines = [
        f"已知某漢字的{VARIETY_NAMES[variety]}讀音是 {modern}。以下哪個中古漢語讀音與它對應？",
        "選一項，輸出選項字母和對應的 Baxter 拼寫。",
    ]
    lines.extend(f"{letter}. {form}" for letter, form in zip(LETTERS, options))
    return "\n".join(lines)


def _segmental_distance(left: str, right: str) -> float | None:
    """Measure CLTS bal40 feature-edit distance between two historical IPA strings."""
    return clts_ipa_distance(left, right, profile="none", weight_profile=DEFAULT_WEIGHT_PROFILE)


@lru_cache(maxsize=8192)
def _historical_ipa(form: str) -> str | None:
    """Return scorable, tone-stripped CLTS-native IPA for one parsed Baxter form."""
    syllable, _ = parse_baxter(form)
    if syllable is None:
        return None
    try:
        segmental, tone = baxter_to_clts_components(form)
    except (ValueError, KeyError, IndexError):
        return None
    if tone != syllable.tone:
        return None
    return segmental if segmental and _segmental_distance(segmental, segmental) == 0 else None


def _rank_distractors(
    gold_ipa: str,
    options: Sequence[str],
    parsed: Mapping[str, Syllable],
    excluded: set[Syllable],
    contrast_index: int,
) -> tuple[tuple[float, str], ...]:
    """Select up to three options by distance then spelling, enforcing distinct contrasts."""
    ranked: list[tuple[float, str, str]] = []
    for form in options:
        if parsed[form] in excluded or (ipa := _historical_ipa(form)) is None:
            continue
        distance = _segmental_distance(*sorted((gold_ipa, ipa)))
        if distance is not None and distance > 0:
            ranked.append((distance, form, ipa))

    selected: list[tuple[float, str]] = []
    used_values: set[str] = set()
    used_ipa: list[str] = []
    for distance, form, ipa in sorted(ranked):
        value = parsed[form].tokens[contrast_index]
        if value in used_values or any(_segmental_distance(ipa, other) == 0 for other in used_ipa):
            continue
        selected.append((distance, form))
        used_values.add(value)
        used_ipa.append(ipa)
        if len(selected) == DISTRACTOR_COUNT:
            break
    return tuple(selected)


def neighbors(forms: set[str]) -> dict[str, dict[int, list[str]]]:
    """Index forms that differ from a target in exactly one MC component."""
    parsed: dict[str, tuple[str, str, str]] = {}
    index: dict[tuple[int, tuple[str, str]], set[str]] = defaultdict(set)
    for form in forms:
        syllable, _ = parse_baxter(form)
        if syllable is None:
            continue
        parsed[form] = syllable.tokens
        for part, (left, right) in enumerate(((1, 2), (0, 2), (0, 1))):
            index[part, (syllable.tokens[left], syllable.tokens[right])].add(form)
    result: dict[str, dict[int, list[str]]] = {}
    for form, tokens in parsed.items():
        result[form] = {}
        for part, (left, right) in enumerate(((1, 2), (0, 2), (0, 1))):
            key = part, (tokens[left], tokens[right])
            result[form][part] = sorted(index[key] - {form})
    return result


def _question_pool(items: Sequence[MonoItem]) -> tuple[list[ContrastQuestion], Counter[str]]:
    """Index the fold and variety's attestations and produce eligible gold/contrast pairs."""
    by_character: dict[str, dict[tuple[str, str], MonoItem]] = defaultdict(dict)
    attested: dict[str, set[Syllable]] = defaultdict(set)
    parsed: dict[str, Syllable] = {}
    for item in sorted(items, key=lambda row: row.item_id):
        modern = unicodedata.normalize(
            "NFC", normalize_modern_spelling(item.modern_spelling, item.variety)
        )
        form = item.mc_baxter.strip()
        by_character[item.character].setdefault((modern, form), item)
        syllable, _ = parse_baxter(form)
        if modern and syllable is not None:
            parsed[form] = syllable
            attested[modern].add(syllable)

    near = neighbors(set(parsed))
    exclusions: Counter[str] = Counter()
    questions: list[ContrastQuestion] = []
    for readings in by_character.values():
        if len(readings) != 1:
            exclusions["multiple_modern_or_historical_readings"] += 1
            continue
        (modern, gold), item = next(iter(readings.items()))
        if not modern or gold not in parsed:
            exclusions["missing_modern_or_unparsed_gold"] += 1
            continue
        gold_ipa = _historical_ipa(gold)
        if gold_ipa is None:
            exclusions["unscorable_gold_ipa"] += 1
            continue
        onset, rhyme, tone = parsed[gold].tokens
        for contrast, index in CONTRAST_INDEX.items():
            distractors = _rank_distractors(
                gold_ipa, near[gold][index], parsed, attested[modern], index
            )
            if len(distractors) != DISTRACTOR_COUNT:
                exclusions[f"too_few_{contrast}_distractors"] += 1
                continue
            target, context = (onset, (rhyme, tone)) if contrast == "onset" else (
                rhyme, (onset, tone)
            )
            questions.append(ContrastQuestion(item, modern, contrast, target, context, distractors))
    return questions, exclusions


def _sample(
    pool: Sequence[ContrastQuestion], fold: Fold, rng: random.Random
) -> list[ContrastQuestion]:
    """Draw diverse targets, with exact training quotas and validation backfill."""
    targets = sorted({(q.contrast, q.target) for q in pool})
    rng.shuffle(targets)
    priority = {target: i for i, target in enumerate(targets)}
    shuffled = list(pool)
    rng.shuffle(shuffled)
    quota = 50 if fold == "train" else 5
    remaining = Counter({"onset": quota, "rhyme": quota})
    selected: list[ContrastQuestion] = []
    used_characters: set[str] = set()
    counts: Counter[tuple[Contrast, str]] = Counter()
    seen_contexts: set[tuple[Contrast, str, tuple[str, str]]] = set()
    for index in range(sum(remaining.values())):
        preferred, other = ("onset", "rhyme") if index % 2 == 0 else ("rhyme", "onset")
        options = [q for q in shuffled if q.item.character not in used_characters]
        eligible = [q for q in options if q.contrast == preferred and remaining[preferred] > 0]
        # Reserve scarce characters when the preferred contrast has another choice.
        reserved = {q.item.character for q in options if q.contrast == other}
        if len(reserved) <= remaining[other]:
            unreserved = [q for q in eligible if q.item.character not in reserved]
            if fold == "train" or unreserved:
                eligible = unreserved
        if fold == "validation" and not eligible:
            eligible = [q for q in options if q.contrast == other and remaining[other] > 0]
            eligible = eligible or options
        if not eligible:
            continue
        choice = min(eligible, key=lambda q: (
            counts[q.contrast, q.target],
            priority[q.contrast, q.target],
            (q.contrast, q.target, q.fixed_context) in seen_contexts,
        ))
        selected.append(choice)
        used_characters.add(choice.item.character)
        counts[choice.contrast, choice.target] += 1
        seen_contexts.add((choice.contrast, choice.target, choice.fixed_context))
        remaining[choice.contrast] -= 1
    return selected


def _render_selected(
    selected: Sequence[ContrastQuestion], fold: Fold, seed: int, rng: random.Random
) -> list[Question]:
    """Shuffle selected choices, balance answer letters, and produce auditable records."""
    offset = TARGET_VARIETIES.index(selected[0].item.variety) if selected else 0
    positions = [(offset + i) % (DISTRACTOR_COUNT + 1) for i in range(len(selected))]
    rng.shuffle(positions)
    questions: list[Question] = []
    for q, position in zip(selected, positions):
        options = list(q.distractors)
        rng.shuffle(options)
        gold = q.item.mc_baxter.strip()
        options.insert(position, (0.0, gold))
        prompt = render_question(q.item.variety, q.modern, [form for _, form in options])
        answer = f"{LETTERS[position]}. {gold}"
        questions.append({
            "fold": fold,
            "item_id": q.item.item_id,
            "character": q.item.character,
            "variety": q.item.variety,
            "modern_spelling": q.modern,
            "contrast": q.contrast,
            "target": q.target,
            "options": [
                {"label": letter, "baxter": form, "distance": distance}
                for letter, (distance, form) in zip(LETTERS, options)
            ],
            "gold_answer": answer,
            "seed": seed,
            "prompt_sha256": sha256_text(prompt),
            "metric": METRIC,
            "messages": [
                {"role": "user", "content": prompt},
                {"role": "assistant", "content": answer},
            ],
        })
    return questions


def build_dataset(
    items: Sequence[MonoItem], seed: int = 42, *, varieties: Sequence[Variety] = TARGET_VARIETIES
) -> tuple[list[Question], dict[str, object]]:
    """Build both character-disjoint folds and variety audits from monophonic items."""
    groups: dict[tuple[Fold, Variety], list[MonoItem]] = defaultdict(list)
    for item in items:
        if not item.character or not item.item_id or not is_variety(item.variety):
            raise ValueError(f"Invalid monophonic item: {item.item_id!r}")
        fold: Fold = "validation" if is_mono_holdout_character(item.character) else "train"
        groups[fold, item.variety].append(item)

    questions: list[Question] = []
    audit: dict[str, object] = {}
    for fold in FOLDS:
        for variety in varieties:
            rng = random.Random(f"{seed}:{fold}:{variety}")
            pool, exclusions = _question_pool(groups[fold, variety])
            selected = _sample(pool, fold, rng)
            target_counts = {
                contrast: Counter(q.target for q in selected if q.contrast == contrast)
                for contrast in CONTRAST_INDEX
            }
            counts = {contrast: sum(values.values()) for contrast, values in target_counts.items()}
            if fold == "train" and counts != {"onset": 50, "rhyme": 50}:
                raise ValueError(f"{variety}: training quota unmet; selected {counts}")
            rows = _render_selected(selected, fold, seed, rng)
            questions.extend(rows)
            audit[f"{fold}/{variety}"] = {
                "selected": counts,
                "eligible": dict(Counter(q.contrast for q in pool)),
                "target_frequencies": target_counts,
                "distinct_targets": {contrast: len(c) for contrast, c in target_counts.items()},
                "answer_letters": dict(Counter(row["gold_answer"][0] for row in rows)),
                "exclusions": dict(exclusions),
                "shortfall": (100 if fold == "train" else 10) - len(rows),
            }
    return questions, audit


def _prompt_overlap(questions: Sequence[Question]) -> dict[str, int]:
    """Count shared and conflicting question identities, ignoring displayed option order."""
    targets: dict[tuple[Variety, str, tuple[str, ...]], dict[Fold, set[str]]] = defaultdict(
        lambda: defaultdict(set)
    )
    exact: dict[Fold, set[str]] = defaultdict(set)
    for row in questions:
        key = (
            row["variety"], row["modern_spelling"],
            tuple(sorted(option["baxter"] for option in row["options"])),
        )
        targets[key][row["fold"]].add(row["gold_answer"].split(". ", 1)[1])
        exact[row["fold"]].add(row["prompt_sha256"])
    shared_targets = [by_fold for by_fold in targets.values() if len(by_fold) > 1]
    return {
        "shared_rendered_prompts": len(exact["train"] & exact["validation"]),
        "shared_questions_ignoring_option_order": len(shared_targets),
        "conflicting_shared_questions": sum(
            len(by_fold["train"] | by_fold["validation"]) > 1 for by_fold in shared_targets
        ),
    }


def _export(
    train_path: Path, output_dir: Path, seed: int, variety: Variety | None = None
) -> None:
    """Write chat data, audit rows, and a checksum manifest to a new directory."""
    if output_dir.exists():
        raise FileExistsError(f"Output directory already exists: {output_dir}")
    input_digest = file_hash(train_path)
    questions, audit = build_dataset(
        read_mono_items(train_path), seed,
        varieties=TARGET_VARIETIES if variety is None else (variety,),
    )
    if variety is not None and len(questions) != 110:
        raise ValueError(f"{variety}: validation quota unmet; selected {len(questions) - 100}")
    if file_hash(train_path) != input_digest:
        raise ValueError(f"Monophonic input changed during export: {train_path}")
    output_dir.mkdir(parents=True, exist_ok=False)
    for fold in FOLDS:
        write_jsonl(
            output_dir / f"{fold}.jsonl",
            ({"messages": row["messages"]} for row in questions if row["fold"] == fold),
        )
    write_jsonl(output_dir / "questions.jsonl", questions)
    write_json(output_dir / "summary.json", {
        "schema_version": 1,
        "input_sha256": input_digest,
        "output_sha256": {
            name: file_hash(output_dir / name)
            for name in ("train.jsonl", "validation.jsonl", "questions.jsonl")
        },
        "seed": seed,
        "metric": METRIC,
        "clts_catalog": clts_catalog_metadata(),
        "dependencies": {package: version(package) for package in ("pyclts", "sinopy")},
        "counts_by_fold": dict(Counter(row["fold"] for row in questions)),
        "counts_by_variety_and_fold": audit,
        "fold_overlap": _prompt_overlap(questions),
    })


def main(argv: Sequence[str] | None = None) -> None:
    """Run the local export from a monophonic CSV with the prompt extra installed."""
    parser = argparse.ArgumentParser(
        description="Generate Liu-style reverse-lookup chat data (install sinitic[prompt])."
    )
    parser.add_argument("train_csv", type=Path, help="Prepared monophonic training CSV")
    parser.add_argument("output_dir", type=Path, help="New directory for chat data and audit files")
    parser.add_argument("--seed", "--question-seed", type=int, default=42,
                        help="Question sampling seed (default: 42)")
    parser.add_argument("--variety", choices=TARGET_VARIETIES,
                        help="Use only this variety for a Locality-Level Benchmark training arm")
    args = parser.parse_args(argv)
    _export(args.train_csv, args.output_dir, args.seed, args.variety)


if __name__ == "__main__":
    main()
