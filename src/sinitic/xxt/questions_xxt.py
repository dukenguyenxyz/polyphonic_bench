"""Prepare XXT questions and replay the unchanged Wiktionary decoding rules."""

from __future__ import annotations

import argparse
import json
import random
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory

from sinitic.liu_reverse_lookup import run, score, variants
from sinitic.data.dataset import LabeledPolyItem, PolyItem, read_labeled_poly_items, read_mono_items
from sinitic.data.io import file_hash, read_csv, sha256_text, write_csv, write_json, write_jsonl
from sinitic.data.varieties import TARGET_VARIETIES
from sinitic.evaluation import EvaluationReport, PredictedLinks, evaluate
from sinitic.methods import reverse_lookup_data as questions
from sinitic.xxt.xxt_adapter import parse, xxt_to_clts_ipa

DEFAULT_SEEDS: tuple[int, ...] = (42, 43, 44)


def display(form: str) -> str:
    """Render an unambiguous three-field spelling, omitting the empty onset."""
    onset, rhyme, tone = form.split("|")
    return ("" if onset == "ZERO" else onset) + rhyme + " " + tone


def segments(form: str) -> str:
    """Convert only the two segmental components for CLTS distractor distances."""
    onset, rhyme, _ = form.split("|")
    return xxt_to_clts_ipa(onset) + xxt_to_clts_ipa(rhyme)


def prompt(variety: str, modern: str, options: list[str], multi: bool) -> str:
    """Preserve the character-free Chinese question with XXT spelling and tone."""
    text = questions.render_question(variety, display(modern), options)
    text = text.replace("Baxter 拼寫", "周法高擬音和聲調")
    if multi:
        first, _, *choices = text.splitlines()
        text = "\n".join(
            [
                first.replace("哪個", "哪些"),
                '只輸出相符選項字母的 JSON 陣列，例如 ["A","C"]。若無相符選項，輸出 []。',
                *choices,
            ]
        )
    return text


def question(item: PolyItem, multi: bool) -> dict:
    """Shuffle all candidates deterministically, retaining distinct homophone IDs."""
    options = sorted(item.candidate_mc_readings, key=lambda c: int(c.reading_number))
    if not 1 <= len(options) <= 26:
        raise ValueError(item.item_id)
    random.Random(42 + int(item.item_id[:12], 16)).shuffle(options)
    forms = [display(c.baxter) for c in options]
    text = prompt(item.variety, item.modern_spelling, forms, multi)
    choices = [
        dict(answer=f"{letter}. {form}", reading_number=c.reading_number)
        for letter, form, c in zip(questions.LETTERS, forms, options)
    ]
    return dict(
        item_id=item.item_id,
        prompt=text,
        prompt_sha256=sha256_text(text),
        choices=choices,
        display_collision=len(forms) != len(set(forms)),
    )


def pair(text: str, answer: str) -> dict:
    """Create one chat example with a single supervised answer."""
    return {
        "messages": [
            dict(role="user", content=text),
            dict(role="assistant", content=answer),
        ]
    }


def write_arm(
    dest: Path, folds: dict, source: Path, arm: str, *, seed: int = 42
) -> None:
    """Bind the trainer to the exact dataset, shared prompts and immutable question counts."""
    dest.mkdir(parents=True)
    summary = dict(
        schema_version=1,
        seed=seed,
        source_sha256=file_hash(source),
        counts_by_fold={k: len(v) for k, v in folds.items()},
        output_sha256={},
        questions_sha256={},
        representation="xxt-016",
    )
    if arm in ("single", "multi"):
        summary.update(schema_version=2, arm=arm, protocol=run.MATCHED_PROTOCOL)
    for fold, rows in folds.items():
        path = dest / (fold + ".jsonl")
        write_jsonl(path, rows)
        summary["output_sha256"][path.name] = file_hash(path)
        texts = [row["messages"][0]["content"] for row in rows]
        summary["questions_sha256"][fold] = sha256_text(
            json.dumps(texts, ensure_ascii=False, separators=(",", ":"))
        )
    write_json(dest / "summary.json", summary)
    run.MATCHED_DEV_SHA256 = file_hash(source)
    run.checked_folds(dest)


def mono(data: Path, root: Path, *, question_seed: int = 42) -> None:
    """Reuse attestation, diversity, nearest-neighbour and letter balancing logic."""
    source = data / "main/train-monophonic.csv"
    questions.parse_baxter = parse
    questions.normalize_modern_spelling = lambda text, variety: text
    questions._historical_ipa = segments
    questions.METRIC = "XXT-016-CLTS-bal40-v1"
    rows, audit = questions.build_dataset(read_mono_items(source), seed=question_seed)
    write_json(root / "quota.json", audit)
    write_jsonl(
        root / "mono-audit.jsonl",
        [
            {k: v for k, v in r.items() if k not in ("messages", "prompt_sha256")}
            for r in rows
        ],
    )
    for scope in ("shared", *TARGET_VARIETIES):
        folds = {"train": [], "validation": []}
        for r in rows:
            if scope not in ("shared", r["variety"]):
                continue
            forms = [display(c["baxter"]) for c in r["options"]]
            if len(set(forms)) != 4:
                raise ValueError("Colliding training options")
            text = prompt(r["variety"], r["modern_spelling"], forms, False)
            gold = r["gold_answer"].split(". ", 1)
            folds[r["fold"]].append(pair(text, gold[0] + ". " + display(gold[1])))
        write_arm(root / scope, folds, source, scope, seed=question_seed)


def supervised(data: Path, root: Path) -> set:
    """Split development by character and exclude training copies of validation prompts."""
    source = data / "main/dev.csv"
    rows = read_labeled_poly_items(source)
    fit, _ = variants.character_folds(rows)
    examples = [(r, question(r.item, True)) for r in rows]
    validation = {
        variants.content_key(q) for r, q in examples if r.item.character not in fit
    }
    trained = set()
    for arm in ("single", "multi"):
        folds = {"train": [], "validation": []}
        for r, q in examples:
            fold = "train" if r.item.character in fit else "validation"
            if q["display_collision"] or (
                fold == "train" and variants.content_key(q) in validation
            ):
                continue
            if fold == "train":
                trained.add(variants.content_key(q))
            refs = r.reference_mc_reading_numbers
            if arm == "single":
                refs = {
                    min(
                        refs,
                        key=lambda mc: sha256_text(
                            f"task7-single:42:{r.item.item_id}:{mc}"
                        ),
                    )
                }
            answer = [key for key, value in variants.labels(q).items() if value in refs]
            if len(answer) != len(refs):
                raise ValueError("Missing reference choice")
            folds[fold].append(
                pair(q["prompt"], json.dumps(answer, separators=(",", ":")))
            )
        write_arm(root / arm, folds, source, arm)
    return trained


def prepare(
    data: Path,
    root: Path,
    *,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    question_seed: int | None = None,
) -> None:
    """Generate blind test requests separately from all fitting examples.

    Pairs each training seed ``s`` with ``question_seed=s`` under ``root/seed-<s>/``
    by default (FC-12), while allowing an explicit ``question_seed`` override for
    backward replay.
    """
    root.mkdir(parents=True)
    for training_seed in seeds:
        q_seed = question_seed if question_seed is not None else training_seed
        seed_root = root / f"seed-{training_seed}"
        seed_root.mkdir(parents=True)
        mono(data, seed_root, question_seed=q_seed)
        for arm in ("shared", *TARGET_VARIETIES):
            source = data / "varieties" / arm if arm in TARGET_VARIETIES else data / "main"
            for split in ("dev", "test"):
                items = [r.item for r in read_labeled_poly_items(source / (split + ".csv"))]
                rows = [question(item, False) for item in items]
                score.export_prompts(rows, seed_root / arm / (split + ".jsonl"))
    trained = supervised(data, root)
    for arm in ("single", "multi"):
        source = data / "main"
        for split in ("dev", "test"):
            items = [r.item for r in read_labeled_poly_items(source / (split + ".csv"))]
            rows = [question(item, True) for item in items]
            score.export_prompts(rows, root / arm / (split + ".jsonl"))
            if arm == "multi" and split == "test":
                write_json(
                    root / "overlap.json",
                    {
                        "ids": [
                            q["item_id"]
                            for q in rows
                            if variants.content_key(q) in trained
                        ]
                    },
                )


def score_non_overlapping(
    test_csv: Path,
    links: PredictedLinks,
    overlap_ids: set[str],
    output_dir: Path,
    summary_path: Path,
) -> dict[str, object]:
    """Evaluate predictions on the filtered cohort excluding direct-supervision overlap IDs."""
    raw_rows = read_csv(test_csv)
    all_ids = {row["item_id"] for row in raw_rows}
    unknown = overlap_ids - all_ids
    if unknown:
        raise ValueError(f"Overlap IDs missing from {test_csv}: {sorted(unknown)[:5]}")
    filtered_rows = [row for row in raw_rows if row["item_id"] not in overlap_ids]
    if not filtered_rows:
        raise ValueError(f"Filtering overlap removed every row from {test_csv}")
    with TemporaryDirectory() as temp:
        filtered_csv = Path(temp) / test_csv.name
        write_csv(filtered_csv, tuple(raw_rows[0]), filtered_rows)
        report: EvaluationReport = evaluate(lambda items: links, filtered_csv, output_dir)
    payload: dict[str, object] = {
        "schema_version": 1,
        "full_items": len(raw_rows),
        "overlap_excluded_items": len(overlap_ids),
        "non_overlapping_items": len(filtered_rows),
        "overlap_ids_sha256": sha256_text(
            json.dumps(sorted(overlap_ids), separators=(",", ":"))
        ),
        "metrics": report,
    }
    write_json(summary_path, payload)
    return payload


def _resolve_arm_prompt_path(root: Path, arm: str, seed: int | None) -> Path:
    """Resolve the blind test prompt path for an arm, honoring per-seed question dirs."""
    if arm not in ("single", "multi") and seed is not None:
        seeded = root / f"seed-{seed}" / arm / "test.jsonl"
        if seeded.is_file():
            return seeded
    return root / arm / "test.jsonl"


def replay(
    data: Path,
    root: Path,
    arm: str,
    output: Path,
    *,
    seed: int | None = None,
) -> None:
    """Verify receipts, map exact answers to IDs and score full, capped, and non-overlapping sets."""
    source = data / "varieties" / arm if arm in TARGET_VARIETIES else data / "main"
    path = source / "test.csv"
    matched = arm in ("single", "multi")
    rows = [question(r.item, matched) for r in read_labeled_poly_items(path)]
    receipt = json.loads((output / "test/completed.json").read_bytes())
    saved = output / "test/replies.jsonl"
    resolved_seed = seed if seed is not None else receipt.get("training_seed")
    prompts_path = _resolve_arm_prompt_path(root, arm, resolved_seed)
    if (
        receipt["smoke"]
        or receipt["replies_sha256"] != file_hash(saved)
        or receipt["prompts_sha256"] != file_hash(prompts_path)
    ):
        raise ValueError("Inference identity mismatch")
    replies = score.read_replies(saved)
    overlap_excluded: int | None = None
    overlap_path = root / "overlap.json"
    if matched:
        links, capped, outcomes = variants.decode_matched(
            rows, replies, single=arm == "single"
        )
        if arm == "multi":
            evaluate(lambda items: capped, path, output / "capped")
    else:
        links, outcomes = score.decode(rows, replies)
    evaluate(lambda items: links, path, output / "scores")
    if matched and overlap_path.is_file():
        overlap_ids = set(json.loads(overlap_path.read_bytes())["ids"])
        overlap_excluded = len(overlap_ids)
        score_non_overlapping(
            path,
            links,
            overlap_ids,
            output / "scores_non_overlapping",
            output / "scores" / "metrics_non_overlapping.json",
        )
        if arm == "multi":
            score_non_overlapping(
                path,
                capped,
                overlap_ids,
                output / "capped_non_overlapping",
                output / "capped" / "metrics_non_overlapping.json",
            )
    outcome_record: dict[str, object] = dict(
        counts=Counter(outcomes.values()), items=outcomes
    )
    if overlap_excluded is not None:
        outcome_record["overlap_excluded_items"] = overlap_excluded
    write_json(output / "outcomes.json", outcome_record)


def main(argv: Sequence[str] | None = None) -> None:
    """Parse CLI arguments for preparing or scoring XXT Liu-style question bundles."""
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)
    prep = subparsers.add_parser("prepare")
    prep.add_argument("data", type=Path)
    prep.add_argument("root", type=Path)
    prep.add_argument(
        "--seeds",
        default=",".join(str(s) for s in DEFAULT_SEEDS),
        help="Comma-separated training seeds to prepare (default: 42,43,44)",
    )
    prep.add_argument(
        "--question-seed",
        type=int,
        default=None,
        help="Optional fixed question_seed override across all seeds (default: pair with each seed)",
    )
    sc = subparsers.add_parser("score")
    sc.add_argument("data", type=Path)
    sc.add_argument("root", type=Path)
    sc.add_argument("arm")
    sc.add_argument("output", type=Path)
    sc.add_argument("--seed", type=int, default=None)
    args = parser.parse_args(argv)
    if args.action == "prepare":
        seeds = tuple(int(part.strip()) for part in args.seeds.split(",") if part.strip())
        if not seeds:
            parser.error("--seeds must contain at least one integer")
        prepare(args.data, args.root, seeds=seeds, question_seed=args.question_seed)
    else:
        replay(args.data, args.root, args.arm, args.output, seed=args.seed)


if __name__ == "__main__":
    main()
