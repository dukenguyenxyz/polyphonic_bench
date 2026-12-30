"""Cluster training pair correspondences and tune link selection on development data."""

from __future__ import annotations

import csv
import json
import math
from collections import Counter, defaultdict
from collections.abc import Mapping, Sequence, Set
from itertools import groupby
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import TypeAlias, TypedDict, cast

from sinitic.data.mono_holdout import is_mono_holdout_character
from sinitic.data.dataset import MonoItem, PolyItem, LabeledPolyItem, reference_links
from sinitic.data.io import write_json
from sinitic.data.phonetic_normalization import (
    ALIGNMENT_COMPONENT_CODES,
    COMPONENT_BY_ALIGNMENT_CODE,
    COMPONENTS,
    Component,
    Syllable,
    parse_baxter,
    parse_modern,
)
from sinitic.data.varieties import Variety
from sinitic.evaluation import PredictedLinks, Predictor, ScoredLink, collect_links, divide

SMOOTHING_ALPHAS = (0.5, 2.0, 8.0)


# A training pair's character, parsed Middle Chinese syllable, and parsed modern syllable.
ParsedTrainingPair: TypeAlias = tuple[str, Syllable, Syllable]


class CorrespondenceTable(TypedDict):
    """Count aligned tokens for one component of one variety.

    ``pairs`` maps Middle Chinese tokens to counts by modern token. The two
    token totals count each side independently. ``total`` counts aligned pairs.
    """

    pairs: dict[str, dict[str, int]]
    mc_totals: dict[str, int]
    modern_totals: dict[str, int]
    total: int


# Correspondence tables keyed by onset, rhyme, and tone for one variety.
ComponentTables: TypeAlias = dict[Component, CorrespondenceTable]
# Learned component tables keyed by modern variety.
CorrespondenceModels: TypeAlias = dict[Variety, ComponentTables]


class ComponentMetrics(TypedDict):
    """Report held-out accuracy, mean log loss, and observed MC token coverage."""

    top_1_accuracy: float
    mean_negative_log_likelihood: float
    mc_context_coverage: float


class MonoHoldoutMetrics(TypedDict):
    """Report held-out character and pair counts and scores by component."""

    held_out_characters: int
    held_out_pairs: int
    components: dict[Component, ComponentMetrics]


class TrainingReport(TypedDict, total=False):
    """Report parsed pair counts by variety, failures by reason, and holdout results.

    ``learn`` supplies all fields. Callers of ``calibrate`` may supply a subset.
    """

    parsed_pairs_by_variety: dict[Variety, int]
    mono_parse_failures: dict[str, int]
    mono_holdout: dict[Variety, MonoHoldoutMetrics]


class ScoreThresholdResult(TypedDict):
    """Store development metrics and a cutoff, with None marking abstention."""

    threshold: float | None
    f1: float
    precision: float
    recall: float


class CoparDevCalibration(ScoreThresholdResult):
    """Record the selected cutoff and metrics with its smoothing strength."""

    alpha: float


class CoparFitReport(TrainingReport):
    """Combine available training diagnostics with development settings by variety."""

    development: dict[Variety, CoparDevCalibration]


class CoparModel(TypedDict):
    """Describe model.json, with learned tables and calibration settings by variety."""

    models: dict[Variety, dict[str, CorrespondenceTable]]
    smoothing_alpha: dict[Variety, float]
    thresholds: dict[Variety, float | None]


def fit(train_items: list[MonoItem], dev_items: list[LabeledPolyItem], output_dir: Path) -> CoparFitReport:
    """Learn from mono items and tune link selection on labeled development items.

    Save the model and diagnostics to ``output_dir`` and return the fit report.
    """
    models, report = learn(train_items)
    return calibrate(models, dev_items, output_dir, report)


def learn(train_items: list[MonoItem]) -> tuple[CorrespondenceModels, TrainingReport]:
    """Return correspondence tables and training diagnostics from mono items.

    Report results on a fixed 10% character holdout and fit the returned tables
    on all parseable mono items. Raise ValueError if no pair is usable.
    """
    pairs, skipped = _parse_training_pairs(train_items)
    models: CorrespondenceModels = {}
    validation: dict[Variety, MonoHoldoutMetrics] = {}
    with TemporaryDirectory() as temporary:
        directory = Path(temporary)
        for variety, rows in pairs.items():
            held_out = {
                character
                for character, _, _ in rows
                if is_mono_holdout_character(character)
            }
            training_rows = [row for row in rows if row[0] not in held_out]
            validation_rows = [row for row in rows if row[0] in held_out]
            if training_rows and validation_rows:
                validation_tables = _cluster(variety, training_rows, directory)
                validation[variety] = {
                    "held_out_characters": len(held_out),
                    "held_out_pairs": len(validation_rows),
                    "components": _heldout_metrics(validation_tables, validation_rows),
                }
            models[variety] = _cluster(variety, rows, directory)
    if not models:
        raise ValueError("No CoPaR-compatible training pairs")
    return models, {
        "parsed_pairs_by_variety": {variety: len(rows) for variety, rows in pairs.items()},
        "mono_parse_failures": dict(skipped),
        "mono_holdout": validation,
    }


def calibrate(
    models: CorrespondenceModels,
    dev_items: list[LabeledPolyItem],
    output_dir: Path,
    report: TrainingReport,
) -> CoparFitReport:
    """Tune learned tables on labeled development items and return the updated report.

    ``report`` contains any training diagnostics to carry forward. Write the
    calibrated model and fit summary to ``output_dir``.
    """
    settings = _tune(models, dev_items)
    model: CoparModel = {
        "models": {
            variety: {ALIGNMENT_COMPONENT_CODES[component]: table for component, table in tables.items()}
            for variety, tables in models.items()
        },
        "smoothing_alpha": {variety: row["alpha"] for variety, row in settings.items()},
        "thresholds": {variety: row["threshold"] for variety, row in settings.items()},
    }
    write_json(output_dir / "model.json", dict(model))
    fit_report: CoparFitReport = {**report, "development": settings}
    write_json(output_dir / "fit-summary.json", dict(fit_report))
    return fit_report


def load(model_dir: Path) -> Predictor:
    """Read the saved model from ``model_dir`` and return its link predictor.

    Expect a model.json written by ``calibrate``.
    """
    model = cast(
        CoparModel, json.loads((model_dir / "model.json").read_text(encoding="utf-8"))
    )
    # Each variety's saved keys i, n, and t become onset, rhyme, and tone.
    models: CorrespondenceModels = {
        variety: {COMPONENT_BY_ALIGNMENT_CODE[code]: table for code, table in tables.items()}
        for variety, tables in model["models"].items()
    }

    def predict(items: list[PolyItem]) -> PredictedLinks:
        """Map blind pronunciation item IDs to readings that pass their cutoffs."""
        # In this example, item_a is Mandarin and item_b is Cantonese, so
        # _by_variety puts them in separate groups.
        pairs: list[tuple[str, str]] = []
        for variety, rows in _by_variety(items).items():
            threshold = model["thresholds"].get(variety)
            if threshold is None:
                # If the Cantonese cutoff is None, skip item_b before scoring.
                continue
            scores = _scores(
                rows, models[variety], model["smoothing_alpha"][variety]
            )
            # Suppose item_a's readings "1", "2", and "3" score 0.84, 0.55,
            # and 0.70 with the Mandarin tables and smoothing. At a cutoff
            # of 0.70, readings "1" and "3" both pass.
            pairs.extend(
                (item_id, number)
                for item_id, number, score in scores
                if score >= threshold
            )
        # [("item_a", "1"), ("item_a", "3")] becomes {"item_a": {"1", "3"}}.
        return collect_links(pairs)

    return predict


def _by_variety(items: list[PolyItem]) -> dict[Variety, list[PolyItem]]:
    """Group pronunciation items by variety and retain order within each group."""
    groups: defaultdict[Variety, list[PolyItem]] = defaultdict(list)
    for item in items:
        groups[item.variety].append(item)
    return groups


def _parse_training_pairs(
    train_items: list[MonoItem],
) -> tuple[dict[Variety, list[ParsedTrainingPair]], Counter[str]]:
    """Return parsed training pairs by variety and skipped counts by reason.

    Count the Middle Chinese parse failure if both pronunciations fail.
    """
    pairs: defaultdict[Variety, list[ParsedTrainingPair]] = defaultdict(list)
    skipped: Counter[str] = Counter()
    for item in train_items:
        mc, mc_reason = parse_baxter(item.mc_baxter)
        modern, modern_reason = parse_modern(item.modern_spelling, item.variety)
        if mc is None or modern is None:
            skipped[mc_reason or modern_reason] += 1
            continue
        pairs[item.variety].append((item.character, mc, modern))
    return pairs, skipped


def _write_wordlist(path: Path, variety: Variety, pairs: list[ParsedTrainingPair]) -> None:
    """Write parsed training pairs for ``variety`` to a LingRex TSV at ``path``.

    Give each pair's two forms a shared alignment ID and use onset, rhyme,
    and tone as the three aligned positions.
    """
    structure = " ".join(ALIGNMENT_COMPONENT_CODES[component] for component in COMPONENTS)
    with path.open("w", encoding="utf-8", newline="") as stream:
        stream.write("# Wordlist\n\n# DATA\n")
        writer = csv.writer(stream, delimiter="\t", lineterminator="\n")
        writer.writerow(
            (
                "ID",
                "DOCULECT",
                "CONCEPT",
                "SEGMENTS",
                "ALIGNMENT",
                "STRUCTURE",
                "CROSSIDS",
            )
        )
        stream.write("#\n")
        for cross_id, (character, mc, modern) in enumerate(pairs, start=1):
            for doculect, syllable in (("MC", mc), (variety, modern)):
                tokens = " ".join(syllable.tokens)
                writer.writerow(
                    (
                        2 * cross_id - (doculect == "MC"),
                        doculect,
                        character,
                        tokens,
                        tokens,
                        structure,
                        cross_id,
                    )
                )


def _cluster(
    variety: Variety, pairs: list[ParsedTrainingPair], directory: Path
) -> ComponentTables:
    """Count correspondences by component for one variety's parsed training pairs.

    Write the wordlist to the scratch directory and run LingRex clustering.
    Raise ValueError for empty training pairs, incomplete alignments, or missing sites.
    """
    from lingrex.copar import CoPaR

    if not pairs:
        raise ValueError(f"No CoPaR-compatible training pairs for {variety}")
    wordlist = directory / f"{variety}.tsv"
    _write_wordlist(wordlist, variety, pairs)
    copar = CoPaR(
        str(wordlist),
        ref="crossids",
        fuzzy=False,
        segments="segments",
        transcription="segments",
        minrefs=2,
    )
    copar.get_sites()
    copar.cluster_sites()
    columns: Sequence[str] = copar.cols
    clusters: Mapping[tuple[str, tuple[str, ...]], Sequence[tuple[int, int]]] = (
        copar.clusters
    )
    mc_index = columns.index("MC")
    modern_index = columns.index(variety)
    tables: ComponentTables = {
        component: {
            "pairs": defaultdict(Counter),
            "mc_totals": Counter(),
            "modern_totals": Counter(),
            "total": 0,
        }
        for component in COMPONENTS
    }
    for (code, pattern), sites in clusters.items():
        mc, modern = str(pattern[mc_index]), str(pattern[modern_index])
        if mc in {"Ø", "-"} or modern in {"Ø", "-"}:
            raise ValueError(f"CoPaR produced an incomplete {variety} correspondence")
        support = len(sites)
        table = tables[COMPONENT_BY_ALIGNMENT_CODE[code]]
        table["pairs"][mc][modern] += support
        table["mc_totals"][mc] += support
        table["modern_totals"][modern] += support
        table["total"] += support
    if any(table["total"] != len(pairs) for table in tables.values()):
        raise ValueError(f"CoPaR lost aligned sites for {variety}")
    return tables


def _heldout_metrics(
    tables: ComponentTables, pairs: list[ParsedTrainingPair]
) -> dict[Component, ComponentMetrics]:
    """Score nonempty held-out training pairs using one variety's training tables.

    Return top-1 accuracy, mean negative log likelihood, and observed Middle
    Chinese token coverage for each component at fixed smoothing strength.
    """
    metrics: dict[Component, ComponentMetrics] = {}
    for index, component in enumerate(COMPONENTS):
        table = tables[component]
        modern_tokens = table["modern_totals"]
        correct = seen = 0
        log_loss = 0.0
        for _, mc_syllable, modern_syllable in pairs:
            mc, target = mc_syllable.tokens[index], modern_syllable.tokens[index]
            predicted = max(
                modern_tokens,
                key=lambda modern: (_conditional(table, mc, modern, 2.0)[0], modern),
            )
            correct += predicted == target
            seen += mc in table["mc_totals"]
            probability, _ = _conditional(table, mc, target, 2.0)
            log_loss -= math.log(probability)
        metrics[component] = {
            "top_1_accuracy": correct / len(pairs),
            "mean_negative_log_likelihood": log_loss / len(pairs),
            "mc_context_coverage": seen / len(pairs),
        }
    return metrics


def _conditional(
    table: CorrespondenceTable, mc: str, modern: str, alpha: float
) -> tuple[float, float]:
    """Return the conditional and background probabilities of a modern token.

    Use one component's counts, the supplied Middle Chinese and modern tokens,
    and positive smoothing strength ``alpha``.
    """
    background = table["modern_totals"]
    vocabulary = len(background) + 1
    prior = (background.get(modern, 0) + 0.5) / (table["total"] + 0.5 * vocabulary)
    total = table["mc_totals"].get(mc, 0)
    support = table["pairs"].get(mc, {}).get(modern, 0)
    conditional = (support + alpha * prior) / (total + alpha)
    return conditional, prior


def _component_score(
    table: CorrespondenceTable, mc: str, modern: str, alpha: float
) -> float:
    """Score an MC–modern token pair by its rounded log probability ratio.

    Use one component's counts and positive smoothing strength ``alpha``.
    """
    conditional, prior = _conditional(table, mc, modern, alpha)
    return round(math.log(conditional / prior), 10)


def _scores(
    items: list[PolyItem], tables: ComponentTables, alpha: float
) -> list[ScoredLink]:
    """Return one mean component score per parseable candidate link.

    Use items and learned tables for one variety with smoothing ``alpha``.
    Keep item and candidate order and skip links with an unparseable form.
    """
    scores: list[ScoredLink] = []
    for item in items:
        modern, _ = parse_modern(item.modern_spelling, item.variety)
        if modern is None:
            continue
        for candidate in item.candidate_mc_readings:
            mc, _ = parse_baxter(candidate.baxter)
            if mc is None:
                continue
            score = sum(
                _component_score(tables[component], source, target, alpha)
                for component, source, target in zip(
                    COMPONENTS, mc.tokens, modern.tokens
                )
            ) / len(COMPONENTS)
            scores.append((item.item_id, candidate.reading_number, score))
    return scores


def _select_score_threshold(
    scores: list[ScoredLink], references_by_item: Mapping[str, Set[str]], positives: int
) -> ScoreThresholdResult:
    """Return the cutoff and metrics with the best link F1, then precision.

    ``references_by_item`` maps item IDs to reference reading numbers. ``positives`` counts
    all reference links for the variety, including links absent from ``scores``.
    Equal scores enter together. A cutoff of None leaves all links unpredicted.
    """
    best: ScoreThresholdResult = {
        "threshold": None,
        "f1": 0.0,
        "precision": 0.0,
        "recall": 0.0,
    }
    tp = fp = 0
    for threshold, tied_rows in groupby(
        sorted(scores, key=lambda row: -row[2]), key=lambda row: row[2]
    ):
        for item_id, number, _ in tied_rows:
            correct = number in references_by_item[item_id]
            tp += correct
            fp += not correct
        f1 = divide(2 * tp, tp + fp + positives)
        precision = divide(tp, tp + fp)
        if (f1, precision) > (best["f1"], best["precision"]):
            best = {
                "threshold": threshold,
                "f1": f1,
                "precision": precision,
                "recall": divide(tp, positives),
            }
    return best


def _tune(
    models: CorrespondenceModels, dev_items: list[LabeledPolyItem]
) -> dict[Variety, CoparDevCalibration]:
    """Choose smoothing and a cutoff per modeled variety from labeled development links.

    Return the winning settings and development metrics keyed by variety.
    Compare F1, then precision, then proximity to the default smoothing value.
    """
    references_by_item = reference_links(dev_items)
    groups = _by_variety([row.item for row in dev_items])
    settings: dict[Variety, CoparDevCalibration] = {}
    for variety, model in models.items():
        items = groups.get(variety, [])
        positives = sum(len(references_by_item[item.item_id]) for item in items)
        grid: list[CoparDevCalibration] = [
            {
                **_select_score_threshold(_scores(items, model, alpha), references_by_item, positives),
                "alpha": alpha,
            }
            for alpha in SMOOTHING_ALPHAS
        ]
        settings[variety] = max(
            grid,
            key=lambda row: (row["f1"], row["precision"], -abs(row["alpha"] - 2.0)),
        )
    return settings
