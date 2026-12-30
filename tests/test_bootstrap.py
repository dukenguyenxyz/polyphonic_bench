"""Tests for paired character-clustered bootstrap 95% confidence intervals (FC-11)."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from sinitic.bootstrap import (
    BOOTSTRAP_METRICS,
    ClusterItem,
    bootstrap_by_variety,
    bootstrap_paired_by_variety,
    bootstrap_paired_difference,
    bootstrap_system,
    load_cluster_items,
    main as bootstrap_main,
)
from sinitic.data.io import write_csv


def test_bootstrap_known_answer_and_zero_difference_identity() -> None:
    """Verify exact point estimates, determinism, and zero-difference identity."""
    items_a = [
        ClusterItem("a1", "甲", "mandarin", tp=1, fp=0, fn=0, exact=True),
        ClusterItem("a2", "甲", "cantonese", tp=1, fp=0, fn=0, exact=True),
        ClusterItem("b1", "乙", "mandarin", tp=1, fp=1, fn=0, exact=False),
        ClusterItem("c1", "丙", "cantonese", tp=0, fp=0, fn=1, exact=False),
    ]
    # Hand-computed: TP=3, FP=1, FN=1 => P=0.75, R=0.75, F1=0.75, Exact=2/4=0.50
    res1 = bootstrap_system(items_a, n_resamples=500, seed=42)
    res2 = bootstrap_system(items_a, n_resamples=500, seed=42)
    assert res1 == res2
    assert res1["n_items"] == 4
    assert res1["n_characters"] == 3
    assert res1["metrics"]["precision"]["point"] == pytest.approx(0.75)
    assert res1["metrics"]["recall"]["point"] == pytest.approx(0.75)
    assert res1["metrics"]["f1"]["point"] == pytest.approx(0.75)
    assert res1["metrics"]["exact_item_set_accuracy"]["point"] == pytest.approx(0.50)

    # Zero-difference identity: A vs A has exact zero point, CI, and SE
    zero = bootstrap_paired_difference(items_a, items_a, n_resamples=500, seed=42)
    for metric in BOOTSTRAP_METRICS:
        diff = zero["difference"][metric]
        assert diff["point"] == 0.0
        assert diff["ci_low"] == 0.0
        assert diff["ci_high"] == 0.0
        assert diff["bootstrap_se"] == 0.0


def test_bootstrap_character_cluster_grouping_invariant() -> None:
    """Resampling clusters by character keeps all readings of a character together.

    With 2 characters (10 identical perfect readings on '甲', 10 identical wrong readings
    on '乙'), character-clustered resampling of C=2 clusters produces only 3 discrete
    F1 outcomes {0.0, 0.5, 1.0} with exact theoretical variance 0.125 (SE ≈ 0.3536),
    far larger than unclustered item-level resampling (SE ≈ 0.1118).
    """
    items = [
        ClusterItem(f"good-{i}", "甲", "mandarin", tp=1, fp=0, fn=0, exact=True)
        for i in range(10)
    ] + [
        ClusterItem(f"bad-{i}", "乙", "mandarin", tp=0, fp=1, fn=1, exact=False)
        for i in range(10)
    ]
    summary = bootstrap_system(items, n_resamples=2000, seed=42)
    assert summary["n_characters"] == 2
    assert summary["n_items"] == 20
    # Theoretical SE for Binomial(2, 0.5)/2 is sqrt(0.5*0.5/2) = 0.35355
    assert math.isclose(summary["metrics"]["f1"]["bootstrap_se"], 0.35355, abs_tol=0.025)
    assert summary["metrics"]["f1"]["ci_low"] == pytest.approx(0.0)
    assert summary["metrics"]["f1"]["ci_high"] == pytest.approx(1.0)


def test_paired_bootstrap_detects_strict_improvement_and_rejects_mismatched_cohorts() -> None:
    """Paired bootstrap yields strictly positive CI when A beats B on every character."""
    items_a = [
        ClusterItem(f"i-{c}", f"ch-{c}", "mandarin" if c % 2 == 0 else "cantonese", 1, 0, 0, True)
        for c in range(20)
    ]
    items_b = [
        ClusterItem(f"i-{c}", f"ch-{c}", "mandarin" if c % 2 == 0 else "cantonese", 0, 1, 1, False)
        for c in range(20)
    ]
    paired = bootstrap_paired_difference(items_a, items_b, n_resamples=400, seed=42)
    assert paired["difference"]["f1"]["point"] == pytest.approx(1.0)
    assert paired["difference"]["f1"]["ci_low"] == pytest.approx(1.0)
    assert paired["difference"]["f1"]["ci_high"] == pytest.approx(1.0)

    by_var = bootstrap_paired_by_variety(items_a, items_b, n_resamples=200, seed=42)
    assert set(by_var) == {"cantonese", "mandarin"}
    assert set(bootstrap_by_variety(items_a, n_resamples=200, seed=42)) == {
        "cantonese",
        "mandarin",
    }

    # Cohort mismatch checks
    with pytest.raises(ValueError, match="item membership"):
        bootstrap_paired_difference(items_a, items_b[:-1])
    bad_ref = [
        ClusterItem("i-0", "ch-0", "mandarin", tp=0, fp=0, fn=2, exact=False),
        *items_b[1:],
    ]
    with pytest.raises(ValueError, match="Reference link count mismatch"):
        bootstrap_paired_difference(items_a, bad_ref)


def test_load_cluster_items_and_cli_roundtrip(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """load_cluster_items validates items.csv counts and the CLI emits valid JSON."""
    fields = (
        "item_id",
        "character",
        "variety",
        "modern_spelling",
        "reference_mc_reading_numbers",
        "predicted_mc_reading_numbers",
        "true_positive",
        "false_positive",
        "false_negative",
    )
    csv_a = tmp_path / "a_items.csv"
    csv_b = tmp_path / "b_items.csv"
    write_csv(
        csv_a,
        fields,
        [
            {
                "item_id": "1",
                "character": "甲",
                "variety": "mandarin",
                "modern_spelling": "mā",
                "reference_mc_reading_numbers": "1",
                "predicted_mc_reading_numbers": "1",
                "true_positive": 1,
                "false_positive": 0,
                "false_negative": 0,
            },
            {
                "item_id": "2",
                "character": "乙",
                "variety": "cantonese",
                "modern_spelling": "ma1",
                "reference_mc_reading_numbers": "1|2",
                "predicted_mc_reading_numbers": "1",
                "true_positive": 1,
                "false_positive": 0,
                "false_negative": 1,
            },
        ],
    )
    write_csv(
        csv_b,
        fields,
        [
            {
                "item_id": "1",
                "character": "甲",
                "variety": "mandarin",
                "modern_spelling": "mā",
                "reference_mc_reading_numbers": "1",
                "predicted_mc_reading_numbers": "2",
                "true_positive": 0,
                "false_positive": 1,
                "false_negative": 1,
            },
            {
                "item_id": "2",
                "character": "乙",
                "variety": "cantonese",
                "modern_spelling": "ma1",
                "reference_mc_reading_numbers": "1|2",
                "predicted_mc_reading_numbers": "1",
                "true_positive": 1,
                "false_positive": 0,
                "false_negative": 1,
            },
        ],
    )

    loaded = load_cluster_items(csv_a)
    assert len(loaded) == 2
    assert loaded[0].exact is True and loaded[1].exact is False

    out_json = tmp_path / "paired.json"
    bootstrap_main(
        ["paired", str(csv_a), str(csv_b), "--n-resamples", "200", "--by-variety", "--output", str(out_json)]
    )
    stdout_payload = json.loads(capsys.readouterr().out)
    file_payload = json.loads(out_json.read_text(encoding="utf-8"))
    assert stdout_payload == file_payload
    assert stdout_payload["overall"]["difference"]["f1"]["point"] > 0.0

    # Corrupted count detection
    bad_csv = tmp_path / "bad.csv"
    write_csv(
        bad_csv,
        fields,
        [
            {
                "item_id": "1",
                "character": "甲",
                "variety": "mandarin",
                "modern_spelling": "mā",
                "reference_mc_reading_numbers": "1",
                "predicted_mc_reading_numbers": "1",
                "true_positive": 0,
                "false_positive": 0,
                "false_negative": 0,
            }
        ],
    )
    with pytest.raises(ValueError, match="inconsistent TP/FP/FN"):
        load_cluster_items(bad_csv)
