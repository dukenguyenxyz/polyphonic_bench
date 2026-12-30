"""Prepare and score Wiktionary Liu-style reverse-lookup and Direct Supervision prompts."""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from collections import Counter
from collections.abc import Sequence
from pathlib import Path
from tempfile import TemporaryDirectory
from time import monotonic

from sinitic.liu_reverse_lookup import run, score as liu_score, variants
from sinitic.data.dataset import read_labeled_poly_items
from sinitic.data.io import file_hash, read_jsonl, write_json
from sinitic.data.varieties import TARGET_VARIETIES
from sinitic.evaluation import evaluate
from sinitic.methods import reverse_lookup_data
from sinitic.run_manifest import (
    build_run_manifest,
    hash_directory_files,
    hash_files,
    utc_now_iso,
    validate_run_manifest,
    write_run_manifest,
)

DEFAULT_SEEDS: tuple[int, ...] = (42, 43, 44)


def _export_blind_split(split_csv: Path, output_jsonl: Path, *, smoke_dev: bool = False) -> None:
    """Export blind single-choice Liu prompts from a labeled polyphonic CSV."""
    if smoke_dev:
        with TemporaryDirectory() as work:
            subset = Path(work) / "dev-smoke.csv"
            liu_score.write_dev_smoke(split_csv, subset)
            rows = read_labeled_poly_items(subset)
            liu_score.export_prompts(liu_score.questions([row.item for row in rows]), output_jsonl)
        return
    rows = read_labeled_poly_items(split_csv)
    liu_score.export_prompts(liu_score.questions([row.item for row in rows]), output_jsonl)


def prepare(
    datasets_dir: Path,
    splits_dir: Path,
    questions_root: Path,
    *,
    seeds: Sequence[int] = DEFAULT_SEEDS,
    question_seed: int | None = None,
) -> None:
    """Build per-seed CLTS-ranked monophonic questions, Direct Supervision arms, and blind prompts."""
    if questions_root.exists():
        raise FileExistsError(f"Questions root already exists: {questions_root}")
    questions_root.mkdir(parents=True)

    train_csv = datasets_dir / "train-monophonic.csv"
    dev_csv = datasets_dir / "dev.csv"
    test_csv = datasets_dir / "test.csv"
    run.MATCHED_DEV_SHA256 = file_hash(dev_csv)

    with TemporaryDirectory() as temp_str:
        temp = Path(temp_str)
        dev_smoke_jsonl = temp / "dev-smoke.jsonl"
        _export_blind_split(dev_csv, dev_smoke_jsonl, smoke_dev=True)

        blind_by_scope: dict[str, Path] = {"shared": temp / "shared-test.jsonl"}
        _export_blind_split(test_csv, blind_by_scope["shared"])
        for variety in TARGET_VARIETIES:
            v_blind = temp / f"{variety}-test.jsonl"
            _export_blind_split(splits_dir / variety / "test.csv", v_blind)
            blind_by_scope[variety] = v_blind

        full_prompts = {row["item_id"]: row for row in read_jsonl(blind_by_scope["shared"])}
        sliced_prompts = {
            row["item_id"]: row
            for variety in TARGET_VARIETIES
            for row in read_jsonl(blind_by_scope[variety])
        }
        if full_prompts != sliced_prompts:
            raise ValueError("Per-variety Wiktionary Liu test prompts differ from full test prompts")

        for training_seed in seeds:
            q_seed = question_seed if question_seed is not None else training_seed
            seed_root = questions_root / f"seed-{training_seed}"
            seed_root.mkdir(parents=True)
            reverse_lookup_data._export(train_csv, seed_root / "shared", q_seed, variety=None)
            shutil.copyfile(blind_by_scope["shared"], seed_root / "shared" / "test.jsonl")
            shutil.copyfile(dev_smoke_jsonl, seed_root / "shared" / "dev.jsonl")
            run.checked_folds(seed_root / "shared")

            for variety in TARGET_VARIETIES:
                reverse_lookup_data._export(
                    train_csv, seed_root / variety, q_seed, variety=variety
                )
                shutil.copyfile(blind_by_scope[variety], seed_root / variety / "test.jsonl")
                shutil.copyfile(dev_smoke_jsonl, seed_root / variety / "dev.jsonl")
                run.checked_folds(seed_root / variety)

        matched_dev_dir = temp / "matched-dev"
        variants.prepare_matched_dev(dev_csv, matched_dev_dir)
        matched_bundle = questions_root / "matched-bundle"
        variants.prepare_matched_test(test_csv, matched_dev_dir / "pilot", matched_bundle)
        shutil.copyfile(matched_bundle / "overlap.json", questions_root / "overlap.json")

        for arm in ("single", "multi"):
            arm_dest = questions_root / arm
            shutil.copytree(matched_dev_dir / "training" / arm, arm_dest)
            shutil.copyfile(matched_bundle / "blind" / f"{arm}.jsonl", arm_dest / "test.jsonl")
            shutil.copyfile(
                matched_dev_dir / "pilot" / "blind" / f"{arm}.jsonl",
                arm_dest / "dev.jsonl",
            )
            run.checked_folds(arm_dest)
            blind_rows = run.read_rows(arm_dest / "test.jsonl", blind=True)
            if len(blind_rows) != len(full_prompts):
                raise ValueError(
                    f"Direct supervision {arm} test prompt count {len(blind_rows)} != {len(full_prompts)}"
                )


def _resolve_arm_prompt_path(questions_root: Path, arm: str, seed: int | None) -> Path:
    """Resolve the blind test prompt path used for inference on ``arm``."""
    if arm not in ("single", "multi") and seed is not None:
        seeded = questions_root / f"seed-{seed}" / arm / "test.jsonl"
        if seeded.is_file():
            return seeded
    return questions_root / arm / "test.jsonl"


def replay(
    datasets_dir: Path,
    splits_dir: Path,
    questions_root: Path,
    arm: str,
    output_dir: Path,
    *,
    seed: int | None = None,
) -> None:
    """Verify inference provenance and score full, capped, and non-overlapping predictions."""
    started_at = utc_now_iso()
    started_clock = monotonic()
    completed_path = output_dir / "test" / "completed.json"
    replies_path = output_dir / "test" / "replies.jsonl"
    run_record_path = output_dir / "run.json"
    adapter_path = output_dir / "adapter" / "adapter_model.safetensors"

    receipt = json.loads(completed_path.read_bytes())
    run_record = json.loads(run_record_path.read_bytes())
    adapter_sha = file_hash(adapter_path)
    resolved_seed = seed if seed is not None else int(receipt["training_seed"])
    prompts_path = _resolve_arm_prompt_path(questions_root, arm, resolved_seed)

    if (
        receipt.get("smoke") is not False
        or run_record.get("smoke") is not False
        or receipt.get("training_seed") != resolved_seed
        or run_record.get("seed") != resolved_seed
        or receipt.get("adapter_sha256") != adapter_sha
        or run_record.get("adapter_sha256") != adapter_sha
        or receipt.get("replies_sha256") != file_hash(replies_path)
        or receipt.get("prompts_sha256") != file_hash(prompts_path)
    ):
        raise ValueError(f"Adapter or inference receipt provenance mismatch: {output_dir}")

    matched = arm in ("single", "multi")
    split_csv = (
        splits_dir / arm / "test.csv"
        if arm in TARGET_VARIETIES
        else datasets_dir / "test.csv"
    )

    if matched:
        key_path = questions_root / "matched-bundle" / f"key-{arm}.jsonl"
        key_rows = read_jsonl(key_path)
        replies = liu_score.read_replies(replies_path)
        links, capped, outcomes = variants.decode_matched(
            key_rows, replies, single=(arm == "single")
        )
        evaluate(lambda items: links, split_csv, output_dir / "scores")
        if arm == "multi":
            evaluate(lambda items: capped, split_csv, output_dir / "capped")

        labeled_rows = read_labeled_poly_items(split_csv)
        write_json(
            output_dir / "scores" / "strata.json",
            variants.score_strata(labeled_rows, links, outcomes),
        )
        if arm == "multi":
            write_json(
                output_dir / "capped" / "strata.json",
                variants.score_strata(labeled_rows, capped, outcomes),
            )

        overlap_path = questions_root / "overlap.json"
        if not overlap_path.is_file():
            raise FileNotFoundError(f"Missing Direct Supervision overlap.json: {overlap_path}")
        overlap_ids = set(json.loads(overlap_path.read_text(encoding="utf-8"))["ids"])
        variants.score_non_overlapping(
            split_csv,
            links,
            overlap_ids,
            output_dir / "scores_non_overlapping",
            output_dir / "scores" / "metrics_non_overlapping.json",
        )
        if arm == "multi":
            variants.score_non_overlapping(
                split_csv,
                capped,
                overlap_ids,
                output_dir / "capped_non_overlapping",
                output_dir / "capped" / "metrics_non_overlapping.json",
            )
        write_json(
            output_dir / "outcomes.json",
            {
                "counts": dict(Counter(outcomes.values())),
                "overlap_excluded_items": len(overlap_ids),
                "items": outcomes,
            },
        )
        question_seed_used = 42
    else:
        liu_score.score(
            split_csv,
            replies_path,
            completed_path,
            output_dir / "scores",
            frozen=False,
        )
        question_seed_used = int(run_record.get("question_seed", resolved_seed))

    output_digests = {
        rel: digest
        for rel, digest in hash_directory_files(output_dir).items()
        if not rel.startswith("checkpoints/")
    }
    manifest_path = write_run_manifest(
        output_dir,
        build_run_manifest(
            run_id=f"wiki-liu-{arm}-s{resolved_seed}",
            method="liu",
            variant=arm,
            stage="train+infer+score",
            split="test",
            status="completed",
            command=sys.argv,
            settings={
                "scope": arm,
                "protocol": run.MATCHED_PROTOCOL if matched else "monophonic-4choice-clts-bal40",
                "base_model": run.MODEL,
                "model_revision": run.REVISION,
                "distance_metric": None if matched else reverse_lookup_data.METRIC,
                "cutoff_mode": None,
                "epochs": 5,
                "phonetic_lambda": None,
            },
            seeds={
                "training_seed": resolved_seed,
                "question_seed": question_seed_used,
                "shuffle_seed": int(run_record.get("shuffle_seed", 42)),
            },
            started_at_utc=started_at,
            completed_at_utc=utc_now_iso(),
            elapsed_seconds=monotonic() - started_clock,
            input_sha256=hash_files(
                {
                    "test_split": split_csv,
                    "prompts": prompts_path,
                    "replies": replies_path,
                    "adapter": adapter_path,
                }
            ),
            output_sha256=output_digests,
            artifacts={rel: rel for rel in output_digests},
        ),
    )
    validate_run_manifest(json.loads(manifest_path.read_text(encoding="utf-8")))


def main(argv: Sequence[str] | None = None) -> None:
    """Parse CLI options to prepare or score Wiktionary Liu and Direct Supervision runs."""
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="action", required=True)

    prep = subparsers.add_parser("prepare")
    prep.add_argument("datasets", type=Path)
    prep.add_argument("splits", type=Path)
    prep.add_argument("questions", type=Path)
    prep.add_argument(
        "--seeds",
        default=",".join(str(s) for s in DEFAULT_SEEDS),
        help="Comma-separated training seeds to prepare (default: 42,43,44)",
    )
    prep.add_argument(
        "--question-seed",
        type=int,
        default=None,
        help="Optional fixed question_seed override (default: pair question_seed=seed)",
    )

    sc = subparsers.add_parser("score")
    sc.add_argument("datasets", type=Path)
    sc.add_argument("splits", type=Path)
    sc.add_argument("questions", type=Path)
    sc.add_argument("arm")
    sc.add_argument("output", type=Path)
    sc.add_argument("--seed", type=int, default=None)

    args = parser.parse_args(argv)
    if args.action == "prepare":
        seeds = tuple(int(part.strip()) for part in args.seeds.split(",") if part.strip())
        if not seeds:
            parser.error("--seeds must contain at least one integer")
        prepare(
            args.datasets,
            args.splits,
            args.questions,
            seeds=seeds,
            question_seed=args.question_seed,
        )
    else:
        replay(
            args.datasets,
            args.splits,
            args.questions,
            args.arm,
            args.output,
            seed=args.seed,
        )


if __name__ == "__main__":
    main()
