"""Evaluate predicted MC links against one prepared split."""

from collections import Counter, defaultdict
from collections.abc import Callable, Iterable, Mapping, Set
from pathlib import Path
from typing import TypeAlias, TypedDict

from sinitic.data.dataset import PolyItem, LabeledPolyItem, read_labeled_poly_items, reference_links
from sinitic.data.io import write_csv, write_json
from sinitic.data.varieties import TARGET_VARIETIES, Variety

# Predicted Middle Chinese reading numbers by pronunciation item ID.
PredictedLinks: TypeAlias = dict[str, set[str]]
# A batch predictor that consumes blind pronunciation items and returns their links.
Predictor: TypeAlias = Callable[[list[PolyItem]], PredictedLinks]
# Reference reading numbers keyed by pronunciation item ID.
ReferenceLinks: TypeAlias = Mapping[str, Set[str]]
# A candidate link consists of an item ID and a decimal reading number.
Link: TypeAlias = tuple[str, str]
# An item ID and reading number paired with a method-specific match score.
ScoredLink: TypeAlias = tuple[str, str, float]


class LinkMetrics(TypedDict):
    """Count link outcomes and report their micro-averaged precision, recall, and F1."""

    true_positive: int
    false_positive: int
    false_negative: int
    precision: float
    recall: float
    f1: float


class ItemMetrics(LinkMetrics):
    """Add denominator counts, exact link-set accuracy, and prediction coverage."""

    evaluated_items: int
    character_variety_groups: int
    exact_item_set_accuracy: float
    item_coverage: float


class EvaluationReport(TypedDict):
    """Summarize link metrics for the split and every supported variety.

    Include counts and exact-match accuracy for character and variety groups.
    """

    split: str
    overall: ItemMetrics
    by_variety: dict[Variety, ItemMetrics]
    character_variety_groups: int
    exact_character_variety_accuracy: float


class PolyItemOutcome(TypedDict):
    """Represent one CSV row with item metadata, pipe-delimited links, and counts."""

    item_id: str
    character: str
    variety: Variety
    modern_spelling: str
    reference_mc_reading_numbers: str
    predicted_mc_reading_numbers: str
    true_positive: int
    false_positive: int
    false_negative: int


def divide(numerator: int | float, denominator: int | float) -> float:
    """Divide two numbers and return zero when the denominator is zero."""
    return numerator / denominator if denominator else 0.0


def precision_recall_f1(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
    """Return precision, recall, and F1 in that order from link outcome counts."""
    precision = divide(tp, tp + fp)
    recall = divide(tp, tp + fn)
    return precision, recall, divide(2 * precision * recall, precision + recall)


def link_metrics(reference: ReferenceLinks, predictions: PredictedLinks) -> LinkMetrics:
    """Score predicted link sets for reference item IDs, treating missing sets as empty."""
    tp = fp = fn = 0
    for item_id, reference_numbers in reference.items():
        predicted = predictions.get(item_id, set())
        tp += len(reference_numbers & predicted)
        fp += len(predicted - reference_numbers)
        fn += len(reference_numbers - predicted)
    precision, recall, f1 = precision_recall_f1(tp, fp, fn)
    return {"true_positive": tp, "false_positive": fp, "false_negative": fn,
            "precision": precision, "recall": recall, "f1": f1}


def collect_links(pairs: Iterable[Link]) -> PredictedLinks:
    """Group item ID and reading number pairs into deduplicated predictions."""
    links: defaultdict[str, set[str]] = defaultdict(set)
    for item_id, number in pairs:
        links[item_id].add(number)
    return dict(links)


def _metrics(rows: list[LabeledPolyItem], predictions: PredictedLinks) -> ItemMetrics:
    """Measure link scores, exact matches, and coverage for the supplied labeled items."""
    reference = reference_links(rows)
    return {
        **link_metrics(reference, predictions),
        "evaluated_items": len(rows),
        "character_variety_groups": len(
            {(row.item.character, row.item.variety) for row in rows}
        ),
        "exact_item_set_accuracy": divide(
            sum(reference_numbers == predictions.get(item_id, set()) for item_id, reference_numbers in reference.items()),
            len(rows),
        ),
        "item_coverage": divide(sum(bool(predictions.get(item_id)) for item_id in reference), len(rows)),
    }


def evaluate(predict: Predictor, test: Path, output_dir: Path) -> EvaluationReport:
    """Score blind predictions on a prepared CSV and write the split's output files.

    Return the metrics written to metrics.json alongside the prediction and item CSVs.
    """
    rows = read_labeled_poly_items(test)
    predictions = predict([row.item for row in rows])
    by_variety: defaultdict[Variety, list[LabeledPolyItem]] = defaultdict(list)
    groups: defaultdict[tuple[str, Variety], list[bool]] = defaultdict(list)
    errors: list[PolyItemOutcome] = []
    for row in rows:
        item = row.item
        reference_numbers = row.reference_mc_reading_numbers
        predicted = predictions.get(item.item_id, set())
        by_variety[item.variety].append(row)
        groups[item.character, item.variety].append(reference_numbers == predicted)
        errors.append({
            "item_id": item.item_id,
            "character": item.character,
            "variety": item.variety,
            "modern_spelling": item.modern_spelling,
            "reference_mc_reading_numbers": "|".join(sorted(reference_numbers, key=int)),
            "predicted_mc_reading_numbers": "|".join(sorted(predicted, key=int)),
            "true_positive": len(reference_numbers & predicted),
            "false_positive": len(predicted - reference_numbers),
            "false_negative": len(reference_numbers - predicted),
        })

    summary: EvaluationReport = {
        "split": "development" if test.stem == "dev" else test.stem,
        "overall": _metrics(rows, predictions),
        "by_variety": {variety: _metrics(by_variety[variety], predictions)
                       for variety in TARGET_VARIETIES},
        "character_variety_groups": len(groups),
        "exact_character_variety_accuracy": divide(
            sum(all(matches) for matches in groups.values()), len(groups)
        ),
    }
    output_dir.mkdir(parents=True, exist_ok=True)
    write_csv(output_dir / "predictions.csv", ("item_id", "mc_reading_number"), (
        {"item_id": item_id, "mc_reading_number": number}
        for item_id, values in sorted(predictions.items())
        for number in sorted(values, key=int)
    ))
    write_csv(output_dir / "items.csv", (
        "item_id", "character", "variety", "modern_spelling", "reference_mc_reading_numbers",
        "predicted_mc_reading_numbers", "true_positive", "false_positive", "false_negative",
    ), errors)
    write_json(output_dir / "metrics.json", summary)
    return summary
