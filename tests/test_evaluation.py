"""Check baseline links, metric boundaries, and per-item reporting."""

from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path

import pytest

from sinitic.data.dataset import LABELED_POLY_ITEM_FIELDS, MCReading, PolyItem
from sinitic.data.io import read_csv, write_csv
from sinitic.evaluation import (
    PredictedLinks,
    collect_links,
    evaluate,
    link_metrics,
    precision_recall_f1,
)
from sinitic.methods import pick_one


def test_pick_one_breaks_rank_ties_by_item_id_and_sorts_reading_numbers_numerically() -> None:
    """Pick one breaks rank ties by item id and sorts reading numbers numerically."""
    candidates = (MCReading("10", "ma"), MCReading("2", "na"))
    items = [
        PolyItem("b", "甲", "mandarin", "mā", candidates, 1),
        PolyItem("a", "甲", "mandarin", "má", candidates, 1),
        PolyItem("0", "甲", "mandarin", "mǎ", candidates, 2),
        PolyItem("c", "甲", "cantonese", "ma1", (MCReading("3", "ma"),), 1),
        PolyItem("d", "乙", "mandarin", "mā", candidates, 1),
    ]
    assert pick_one.predict(items) == {"a": {"2"}, "c": {"3"}, "d": {"2"}}
    assert pick_one.predict(items[::-1]) == pick_one.predict(items)
    assert pick_one.predict([]) == {}


@pytest.mark.parametrize(("counts", "expected"), [
    ((0, 0, 0), (0, 0, 0)),
    ((0, 1, 0), (0, 0, 0)),
    ((0, 0, 1), (0, 0, 0)),
    ((1, 0, 0), (1, 1, 1)),
    ((2, 1, 2), (2 / 3, 1 / 2, 4 / 7)),
])
def test_precision_recall_f1_handles_zero_denominators(
    counts: tuple[int, int, int], expected: tuple[float, float, float]
) -> None:
    """Precision recall F1 handles zero denominators."""
    assert precision_recall_f1(*counts) == pytest.approx(expected)


def test_collect_links_and_metrics_count_each_unique_link_once() -> None:
    """Collect links and metrics count each unique link once."""
    predictions = collect_links(iter([("a", "1"), ("a", "1"), ("a", "2"), ("b", "3")]))
    assert predictions == {"a": {"1", "2"}, "b": {"3"}}
    assert collect_links([]) == {}
    assert link_metrics({"a": {"1", "3"}, "b": set(), "c": {"2"}}, predictions) == {
        "true_positive": 1, "false_positive": 2, "false_negative": 2,
        "precision": 1 / 3, "recall": 1 / 3, "f1": 1 / 3,
    }


def test_evaluation_scores_blind_items_and_writes_sorted_links_and_group_metrics(tmp_path: Path) -> None:
    """Evaluation scores blind items and writes sorted links and group metrics."""
    candidates = (MCReading("10", "ma"), MCReading("2", "na"), MCReading("3", "maX"))
    items = [
        PolyItem("a", "甲", "mandarin", "mā", candidates, 1),
        PolyItem("b", "甲", "mandarin", "má", candidates, 2),
        PolyItem("c", "甲", "cantonese", "ma1", candidates, 1),
    ]
    references = (["10", "2"], ["2"], ["3"])
    split = tmp_path / "dev.csv"
    rows = []
    for item, readings in zip(items, references):
        row = asdict(item)
        row["candidate_mc_readings"] = json.dumps(row["candidate_mc_readings"])
        row["reference_mc_reading_numbers"] = json.dumps(readings)
        rows.append(row)
    write_csv(split, LABELED_POLY_ITEM_FIELDS, rows)

    def predict(blind_items: list[PolyItem]) -> PredictedLinks:
        """Check the supplied blind items and return fixture links."""
        assert blind_items == items
        return {"c": {"3"}, "a": {"10", "3", "2"}}

    output = tmp_path / "report"
    result = evaluate(predict, split, output)
    assert result["split"] == "development"
    assert result["overall"] == {
        "true_positive": 3, "false_positive": 1, "false_negative": 1,
        "precision": 0.75, "recall": 0.75, "f1": 0.75,
        "evaluated_items": 3, "character_variety_groups": 2,
        "exact_item_set_accuracy": 1 / 3, "item_coverage": 2 / 3,
    }
    assert result["character_variety_groups"] == 2
    assert result["exact_character_variety_accuracy"] == 0.5
    assert result["by_variety"]["mandarin"]["f1"] == pytest.approx(2 / 3)
    assert result["by_variety"]["cantonese"]["f1"] == 1.0
    assert result["by_variety"]["northern_wu"]["evaluated_items"] == 0
    assert result == json.loads((output / "metrics.json").read_text(encoding="utf-8"))
    assert [(row["item_id"], row["mc_reading_number"]) for row in read_csv(output / "predictions.csv")] == [
        ("a", "2"), ("a", "3"), ("a", "10"), ("c", "3"),
    ]
    first, missed, correct = read_csv(output / "items.csv")
    assert first["reference_mc_reading_numbers"] == "2|10"
    assert first["predicted_mc_reading_numbers"] == "2|3|10"
    assert (first["true_positive"], first["false_positive"], first["false_negative"]) == ("2", "1", "0")
    assert (missed["predicted_mc_reading_numbers"], missed["false_negative"]) == ("", "1")
    assert (correct["predicted_mc_reading_numbers"], correct["false_positive"]) == ("3", "0")


def test_evaluation_writes_empty_reports_for_an_empty_split(tmp_path: Path) -> None:
    """Evaluation writes empty reports for an empty split."""
    split = tmp_path / "empty.csv"
    write_csv(split, LABELED_POLY_ITEM_FIELDS, [])
    output = tmp_path / "report"

    def predict(items: list[PolyItem]) -> PredictedLinks:
        """Check the supplied blind items and return fixture links."""
        assert items == []
        return {}

    result = evaluate(predict, split, output)
    assert result["split"] == "empty"
    assert all(value == 0 for value in result["overall"].values())
    assert result["exact_character_variety_accuracy"] == 0
    assert read_csv(output / "predictions.csv") == read_csv(output / "items.csv") == []


@pytest.mark.parametrize(
    ("method", "expected", "exact", "coverage"),
    [
        ("all-candidates", {"a": {"2", "10"}, "b": {"2", "10"}}, 0.5, 1.0),
        ("first-mc-per-target", {"a": {"2"}, "b": {"2"}}, 0.5, 1.0),
        ("first-target-per-mc", {"a": {"2", "10"}}, 0.0, 0.5),
    ],
)
def test_candidate_control_evaluates_every_target_and_preserves_numbered_entries(
    method: str, expected: PredictedLinks, exact: float, coverage: float,
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Check repeated target readings, numeric entry order, and shared Baxter spellings."""
    import sys

    from sinitic.__main__ import main

    candidates = (MCReading("10", "ma"), MCReading("2", "ma"))
    items = [
        PolyItem("a", "甲", "mandarin", "mā", candidates, 1),
        PolyItem("b", "甲", "mandarin", "má", candidates, 2),
    ]
    split = tmp_path / "test.csv"
    rows = []
    for item, refs in zip(items, (["2"], ["2", "10"]), strict=True):
        row = asdict(item)
        row["candidate_mc_readings"] = json.dumps(row["candidate_mc_readings"])
        row["reference_mc_reading_numbers"] = json.dumps(refs)
        rows.append(row)
    write_csv(split, LABELED_POLY_ITEM_FIELDS, rows)

    output = tmp_path / "scores"
    monkeypatch.setattr(
        sys, "argv", ["sinitic", "eval", method, str(split), "--output-dir", str(output)]
    )
    main()
    predictions = collect_links(
        (row["item_id"], row["mc_reading_number"])
        for row in read_csv(output / "predictions.csv")
    )
    assert predictions == expected
    metrics = json.loads((output / "metrics.json").read_bytes())["overall"]
    assert metrics["exact_item_set_accuracy"] == exact
    assert metrics["item_coverage"] == coverage



def test_candidate_controls_respect_candidate_specific_target_eligibility() -> None:
    """Source rank and then item ID decide ties within each character and variety."""
    from sinitic.methods import candidate_baselines as baselines

    first = MCReading("2", "ma")
    second = MCReading("10", "ma")
    items = [
        PolyItem("c", "甲", "mandarin", "mā", (first,), 1),
        PolyItem("a", "甲", "mandarin", "má", (first,), 1),
        PolyItem("b", "甲", "mandarin", "mǎ", (first, second), 2),
        PolyItem("z", "甲", "mandarin", "mà", (), 0),
        PolyItem("d", "甲", "cantonese", "ma1", (second,), 1),
        PolyItem("e", "乙", "mandarin", "ma", (first,), 1),
    ]
    expected = {"a": {"2"}, "b": {"10"}, "d": {"10"}, "e": {"2"}}
    assert baselines.first_target_per_mc(items) == expected
    assert baselines.first_target_per_mc(items[::-1]) == expected


@pytest.mark.parametrize(
    ("method", "expected"),
    [
        ("random-pick-one", {"b": {"2"}, "d": {"10"}}),
        ("random-mc-per-target", {"a": {"10"}, "b": {"2"}, "d": {"10"},
                                  "e": {"10"}, "f": {"8"}}),
        ("random-target-per-mc", {"b": {"2"}, "d": {"10"}, "e": {"10"}, "f": {"8"}}),
    ],
)
def test_seeded_candidate_controls_use_blind_options_and_stable_traversal(
    method: str, expected: PredictedLinks,
) -> None:
    """Reordering rows or candidate listings preserves seed-43 assignments."""
    from dataclasses import replace

    from sinitic.methods import candidate_baselines as baselines

    first = MCReading("2", "ma")
    second = MCReading("10", "ma")
    items = [
        PolyItem("b", "甲", "mandarin", "mā", (first,), 1),
        PolyItem("a", "甲", "mandarin", "má", (second, first), 1),
        PolyItem("c", "甲", "mandarin", "mǎ", (), 0),
        PolyItem("d", "甲", "cantonese", "ma1", (second,), 1),
        PolyItem("e", "甲", "mandarin", "mà", (second, first), 2),
        PolyItem("f", "甲", "mandarin", "mɑ", (MCReading("8", "na"),), 3),
    ]
    reordered = [
        replace(item, candidate_mc_readings=item.candidate_mc_readings[::-1])
        for item in reversed(items)
    ]
    predict = baselines.RANDOM_CONTROLS[method]
    assert predict(items, seed=43) == expected
    assert predict(reordered, seed=43) == expected
    assert predict(items, seed=42) != expected
