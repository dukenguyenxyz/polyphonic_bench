"""Unit tests for XXT question export, overlap-filtered scoring, and path resolution."""

from __future__ import annotations

import importlib
import json
from pathlib import Path

import pytest

from sinitic.data.dataset import LABELED_POLY_ITEM_FIELDS, read_labeled_poly_items
from sinitic.data.io import file_hash, write_csv, write_json, write_jsonl
from sinitic.liu_reverse_lookup import score as sc
from sinitic.xxt import questions_xxt as qx


def test_xxt_questions_replay_writes_both_full_and_non_overlapping_scores(
    tmp_path: Path,
) -> None:
    """XXT polyphonic supervision replay computes both full and overlap-filtered metrics."""

    data = tmp_path / "data"
    main_dir = data / "main"
    rows = [
        {
            "item_id": "aaaa00000001",
            "character": "甲",
            "variety": "mandarin",
            "modern_spelling": "p|a|55",
            "source_rank": 1,
            "candidate_mc_readings": json.dumps(
                [
                    {"reading_number": "1", "baxter": "p|a|平"},
                    {"reading_number": "2", "baxter": "t|i|去"},
                ]
            ),
            "reference_mc_reading_numbers": '["1"]',
        },
        {
            "item_id": "aaaa00000002",
            "character": "乙",
            "variety": "cantonese",
            "modern_spelling": "t|i|33",
            "source_rank": 1,
            "candidate_mc_readings": json.dumps(
                [
                    {"reading_number": "1", "baxter": "p|a|平"},
                    {"reading_number": "2", "baxter": "t|i|去"},
                ]
            ),
            "reference_mc_reading_numbers": '["2"]',
        },
        {
            "item_id": "aaaa00000003",
            "character": "丙",
            "variety": "northern_wu",
            "modern_spelling": "m|a|55",
            "source_rank": 1,
            "candidate_mc_readings": json.dumps(
                [
                    {"reading_number": "1", "baxter": "m|a|平"},
                    {"reading_number": "2", "baxter": "n|i|上"},
                ]
            ),
            "reference_mc_reading_numbers": '["1", "2"]',
        },
    ]
    write_csv(main_dir / "test.csv", LABELED_POLY_ITEM_FIELDS, rows)

    labeled = read_labeled_poly_items(main_dir / "test.csv")
    q_rows = [qx.question(r.item, True) for r in labeled]
    q_root = tmp_path / "questions"
    (q_root / "multi").mkdir(parents=True)
    prompts_path = q_root / "multi" / "test.jsonl"
    sc.export_prompts(q_rows, prompts_path)
    write_json(q_root / "overlap.json", {"ids": ["aaaa00000001"]})

    out = tmp_path / "out"
    (out / "test").mkdir(parents=True)
    replies = []
    for r, q in zip(labeled, q_rows, strict=True):
        by_num = {c["reading_number"]: c["answer"][0] for c in q["choices"]}
        if r.item.item_id == "aaaa00000001":
            ans = [by_num["1"]]
        elif r.item.item_id == "aaaa00000002":
            ans = [by_num["1"]]
        else:
            ans = sorted([by_num["1"], by_num["2"]])
        replies.append(
            {
                "item_id": q["item_id"],
                "prompt_sha256": q["prompt_sha256"],
                "response": json.dumps(ans, separators=(",", ":")),
                "finish_reason": "stop",
            }
        )
    replies_path = out / "test" / "replies.jsonl"
    write_jsonl(replies_path, replies)
    write_json(
        out / "test" / "completed.json",
        {
            "smoke": False,
            "training_seed": 42,
            "replies_sha256": file_hash(replies_path),
            "prompts_sha256": file_hash(prompts_path),
        },
    )

    qx.replay(data, q_root, "multi", out, seed=42)

    full_metrics = json.loads((out / "scores" / "metrics.json").read_text(encoding="utf-8"))
    non_ov_wrapper = json.loads(
        (out / "scores" / "metrics_non_overlapping.json").read_text(encoding="utf-8")
    )
    non_ov_direct = json.loads(
        (out / "scores_non_overlapping" / "metrics.json").read_text(encoding="utf-8")
    )
    capped_non_ov = json.loads(
        (out / "capped" / "metrics_non_overlapping.json").read_text(encoding="utf-8")
    )
    outcomes = json.loads((out / "outcomes.json").read_text(encoding="utf-8"))

    assert full_metrics["overall"]["evaluated_items"] == 3
    assert full_metrics["overall"]["true_positive"] == 3
    assert non_ov_wrapper["full_items"] == 3
    assert non_ov_wrapper["overlap_excluded_items"] == 1
    assert non_ov_wrapper["non_overlapping_items"] == 2
    assert non_ov_wrapper["metrics"] == non_ov_direct
    assert non_ov_direct["overall"]["evaluated_items"] == 2
    assert non_ov_direct["overall"]["true_positive"] == 2
    assert capped_non_ov["non_overlapping_items"] == 2
    assert capped_non_ov["metrics"]["overall"]["true_positive"] == 1
    assert outcomes["overlap_excluded_items"] == 1


def test_xxt_questions_resolve_per_seed_directory_and_fallback(
    tmp_path: Path,
) -> None:
    """Per-seed question resolution prefers seed-<S>/<arm> and falls back cleanly."""

    (tmp_path / "seed-43" / "shared").mkdir(parents=True)
    seeded_file = tmp_path / "seed-43" / "shared" / "test.jsonl"
    seeded_file.write_text("{}\n", encoding="utf-8")

    assert qx._resolve_arm_prompt_path(tmp_path, "shared", 43) == seeded_file
    assert qx._resolve_arm_prompt_path(tmp_path, "shared", 42) == tmp_path / "shared" / "test.jsonl"
    assert qx._resolve_arm_prompt_path(tmp_path, "multi", 43) == tmp_path / "multi" / "test.jsonl"
