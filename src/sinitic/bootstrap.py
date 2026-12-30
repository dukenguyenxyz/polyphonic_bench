"""Paired character-clustered bootstrap 95% confidence intervals for link evaluation."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Literal, TypeAlias, TypedDict

import numpy as np

from sinitic.data.dataset import LabeledPolyItem
from sinitic.data.io import read_csv, write_json
from sinitic.evaluation import PredictedLinks, divide, precision_recall_f1

# Supported metrics computed on every bootstrap resample.
BootstrapMetricName: TypeAlias = Literal[
    "precision",
    "recall",
    "f1",
    "exact_item_set_accuracy",
]
BOOTSTRAP_METRICS: tuple[BootstrapMetricName, ...] = (
    "precision",
    "recall",
    "f1",
    "exact_item_set_accuracy",
)
DEFAULT_BOOTSTRAP_RESAMPLES: int = 2000
DEFAULT_BOOTSTRAP_SEED: int = 42
DEFAULT_BOOTSTRAP_ALPHA: float = 0.05


@dataclass(frozen=True)
class ClusterItem:
    """Store per-item sufficient statistics tagged with its character cluster and variety."""

    item_id: str
    character: str
    variety: str
    tp: int
    fp: int
    fn: int
    exact: bool


class MetricInterval(TypedDict):
    """Store a point estimate, two-sided percentile CI, and bootstrap standard error."""

    point: float
    ci_low: float
    ci_high: float
    bootstrap_se: float


class MultiSeedMetricInterval(MetricInterval):
    """Extend ``MetricInterval`` with the sample SD across independent training seeds."""

    cross_seed_sd: float


class BootstrapSummary(TypedDict):
    """Summarize single-system character-clustered bootstrap intervals for one cohort."""

    n_items: int
    n_characters: int
    n_resamples: int
    seed: int
    alpha: float
    metrics: dict[BootstrapMetricName, MetricInterval]


class MultiSeedBootstrapSummary(TypedDict):
    """Summarize a multi-seed mean via shared character-cluster bootstrap resamples."""

    n_seeds: int
    n_items: int
    n_characters: int
    n_resamples: int
    seed: int
    alpha: float
    metrics: dict[BootstrapMetricName, MultiSeedMetricInterval]


class PairedBootstrapSummary(TypedDict):
    """Summarize system A, system B, and paired (A - B) character-clustered bootstrap CIs."""

    n_items: int
    n_characters: int
    n_resamples: int
    seed: int
    alpha: float
    system_a: dict[BootstrapMetricName, MetricInterval]
    system_b: dict[BootstrapMetricName, MetricInterval]
    difference: dict[BootstrapMetricName, MetricInterval]


class MultiSeedPairedBootstrapSummary(TypedDict):
    """Summarize paired (mean_A - mean_B) character-clustered bootstrap CIs across seeds."""

    n_seeds_a: int
    n_seeds_b: int
    n_items: int
    n_characters: int
    n_resamples: int
    seed: int
    alpha: float
    system_a: dict[BootstrapMetricName, MultiSeedMetricInterval]
    system_b: dict[BootstrapMetricName, MultiSeedMetricInterval]
    difference: dict[BootstrapMetricName, MetricInterval]


def cluster_items_from_predictions(
    rows: Sequence[LabeledPolyItem],
    predictions: PredictedLinks,
) -> list[ClusterItem]:
    """Convert labeled evaluation rows and blind predictions into ``ClusterItem`` records."""
    items: list[ClusterItem] = []
    for row in rows:
        item = row.item
        refs = row.reference_mc_reading_numbers
        pred = predictions.get(item.item_id, set())
        items.append(
            ClusterItem(
                item_id=item.item_id,
                character=item.character,
                variety=item.variety,
                tp=len(refs & pred),
                fp=len(pred - refs),
                fn=len(refs - pred),
                exact=(refs == pred),
            )
        )
    return items


def load_cluster_items(items_csv: Path) -> list[ClusterItem]:
    """Load and validate an evaluator ``items.csv`` into ``ClusterItem`` records.

    Raises:
        FileNotFoundError: If ``items_csv`` does not exist.
        ValueError: If required columns are missing, item IDs duplicate, or stored
            TP/FP/FN counts disagree with the reference and predicted reading sets.
    """
    if not items_csv.is_file():
        raise FileNotFoundError(f"Missing items CSV: {items_csv}")
    raw_rows = read_csv(items_csv)
    required = {
        "item_id",
        "character",
        "variety",
        "reference_mc_reading_numbers",
        "predicted_mc_reading_numbers",
        "true_positive",
        "false_positive",
        "false_negative",
    }
    if raw_rows and not required.issubset(raw_rows[0].keys()):
        missing = sorted(required - set(raw_rows[0].keys()))
        raise ValueError(f"{items_csv}: missing required columns {missing}")
    seen: set[str] = set()
    items: list[ClusterItem] = []
    for row in raw_rows:
        item_id = row["item_id"]
        if not item_id or item_id in seen:
            raise ValueError(f"{items_csv}: empty or duplicate item_id {item_id!r}")
        seen.add(item_id)
        refs = set(filter(None, row["reference_mc_reading_numbers"].split("|")))
        pred = set(filter(None, row["predicted_mc_reading_numbers"].split("|")))
        tp = int(row["true_positive"])
        fp = int(row["false_positive"])
        fn = int(row["false_negative"])
        if (tp, fp, fn) != (len(refs & pred), len(pred - refs), len(refs - pred)):
            raise ValueError(f"{items_csv}: inconsistent TP/FP/FN counts for {item_id}")
        items.append(
            ClusterItem(
                item_id=item_id,
                character=row["character"],
                variety=row["variety"],
                tp=tp,
                fp=fp,
                fn=fn,
                exact=(refs == pred),
            )
        )
    return items


def _validate_bootstrap_params(n_resamples: int, alpha: float) -> None:
    """Validate bootstrap sample count and significance level."""
    if n_resamples < 1:
        raise ValueError(f"n_resamples must be positive, got {n_resamples}")
    if not (0.0 < alpha < 1.0):
        raise ValueError(f"alpha must lie strictly between 0 and 1, got {alpha}")


def _cluster_arrays(
    items: Sequence[ClusterItem], characters: Sequence[str]
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Aggregate item counts by character in the exact supplied character order."""
    by_char: dict[str, list[int]] = {char: [0, 0, 0, 0, 0] for char in characters}
    for item in items:
        bucket = by_char[item.character]
        bucket[0] += item.tp
        bucket[1] += item.fp
        bucket[2] += item.fn
        bucket[3] += int(item.exact)
        bucket[4] += 1
    tp = np.array([by_char[c][0] for c in characters], dtype=np.float64)
    fp = np.array([by_char[c][1] for c in characters], dtype=np.float64)
    fn = np.array([by_char[c][2] for c in characters], dtype=np.float64)
    exact = np.array([by_char[c][3] for c in characters], dtype=np.float64)
    counts = np.array([by_char[c][4] for c in characters], dtype=np.float64)
    return tp, fp, fn, exact, counts


def _point_metrics(items: Sequence[ClusterItem]) -> dict[BootstrapMetricName, float]:
    """Compute exact micro link metrics and exact item-set accuracy on a cohort."""
    tp = sum(item.tp for item in items)
    fp = sum(item.fp for item in items)
    fn = sum(item.fn for item in items)
    exact = sum(int(item.exact) for item in items)
    precision, recall, f1 = precision_recall_f1(tp, fp, fn)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "exact_item_set_accuracy": divide(exact, len(items)),
    }


def _resample_weights(n_characters: int, n_resamples: int, seed: int) -> np.ndarray:
    """Draw ``(n_resamples, n_characters)`` multinomial character-cluster weights."""
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, n_characters, size=(n_resamples, n_characters))
    weights = np.zeros((n_resamples, n_characters), dtype=np.float64)
    row_indices = np.repeat(np.arange(n_resamples), n_characters)
    np.add.at(weights, (row_indices, draws.ravel()), 1.0)
    return weights


def _evaluate_resamples(
    weights: np.ndarray,
    tp: np.ndarray,
    fp: np.ndarray,
    fn: np.ndarray,
    exact: np.ndarray,
    counts: np.ndarray,
) -> dict[BootstrapMetricName, np.ndarray]:
    """Evaluate precision, recall, F1, and exact item-set accuracy across all resamples."""
    b_tp = weights @ tp
    b_fp = weights @ fp
    b_fn = weights @ fn
    b_exact = weights @ exact
    b_n = weights @ counts

    pred = b_tp + b_fp
    gold = b_tp + b_fn
    precision = np.divide(b_tp, pred, out=np.zeros_like(b_tp), where=pred > 0.0)
    recall = np.divide(b_tp, gold, out=np.zeros_like(b_tp), where=gold > 0.0)
    denom = precision + recall
    f1 = np.divide(2.0 * precision * recall, denom, out=np.zeros_like(b_tp), where=denom > 0.0)
    exact_acc = np.divide(b_exact, b_n, out=np.zeros_like(b_exact), where=b_n > 0.0)
    return {
        "precision": precision,
        "recall": recall,
        "f1": f1,
        "exact_item_set_accuracy": exact_acc,
    }


def _summarize_interval(
    point: float, draws: np.ndarray, alpha: float
) -> MetricInterval:
    """Build a percentile CI and bootstrap standard error from resampled values."""
    low_pct = 100.0 * (alpha / 2.0)
    high_pct = 100.0 * (1.0 - alpha / 2.0)
    ci_low, ci_high = np.percentile(draws, [low_pct, high_pct])
    se = float(np.std(draws, ddof=1)) if len(draws) > 1 else 0.0
    return {
        "point": float(point),
        "ci_low": float(ci_low),
        "ci_high": float(ci_high),
        "bootstrap_se": se,
    }


def bootstrap_system(
    items: Sequence[ClusterItem],
    *,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    alpha: float = DEFAULT_BOOTSTRAP_ALPHA,
) -> BootstrapSummary:
    """Compute character-clustered percentile bootstrap CIs for a single system.

    All pronunciation items belonging to the same character are resampled together
    as one cluster with replacement.
    """
    _validate_bootstrap_params(n_resamples, alpha)
    if not items:
        raise ValueError("Cannot bootstrap an empty item cohort")
    characters = sorted({item.character for item in items})
    weights = _resample_weights(len(characters), n_resamples, seed)
    arrays = _cluster_arrays(items, characters)
    resampled = _evaluate_resamples(weights, *arrays)
    points = _point_metrics(items)
    return {
        "n_items": len(items),
        "n_characters": len(characters),
        "n_resamples": n_resamples,
        "seed": seed,
        "alpha": alpha,
        "metrics": {
            metric: _summarize_interval(points[metric], resampled[metric], alpha)
            for metric in BOOTSTRAP_METRICS
        },
    }


def _validate_paired_cohorts(
    items_a: Sequence[ClusterItem], items_b: Sequence[ClusterItem]
) -> None:
    """Verify both systems were evaluated on identical items and reference link counts."""
    if not items_a or not items_b:
        raise ValueError("Cannot run paired bootstrap on an empty item cohort")
    map_a = {item.item_id: item for item in items_a}
    map_b = {item.item_id: item for item in items_b}
    if len(map_a) != len(items_a) or len(map_b) != len(items_b):
        raise ValueError("Duplicate item_id entries in paired bootstrap cohort")
    if map_a.keys() != map_b.keys():
        raise ValueError(
            f"Paired cohorts differ in item membership: "
            f"{len(map_a.keys() - map_b.keys())} only in A, "
            f"{len(map_b.keys() - map_a.keys())} only in B"
        )
    for item_id, left in map_a.items():
        right = map_b[item_id]
        if left.character != right.character or left.variety != right.variety:
            raise ValueError(f"Item metadata mismatch for {item_id}")
        if (left.tp + left.fn) != (right.tp + right.fn):
            raise ValueError(f"Reference link count mismatch for {item_id}")


def bootstrap_paired_difference(
    items_a: Sequence[ClusterItem],
    items_b: Sequence[ClusterItem],
    *,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    alpha: float = DEFAULT_BOOTSTRAP_ALPHA,
) -> PairedBootstrapSummary:
    """Compute paired character-clustered bootstrap 95% CIs for ``system_a - system_b``.

    Both systems share the exact same character-cluster resample weights on every draw.
    """
    _validate_bootstrap_params(n_resamples, alpha)
    _validate_paired_cohorts(items_a, items_b)
    characters = sorted({item.character for item in items_a})
    weights = _resample_weights(len(characters), n_resamples, seed)
    draws_a = _evaluate_resamples(weights, *_cluster_arrays(items_a, characters))
    draws_b = _evaluate_resamples(weights, *_cluster_arrays(items_b, characters))
    points_a = _point_metrics(items_a)
    points_b = _point_metrics(items_b)
    return {
        "n_items": len(items_a),
        "n_characters": len(characters),
        "n_resamples": n_resamples,
        "seed": seed,
        "alpha": alpha,
        "system_a": {
            metric: _summarize_interval(points_a[metric], draws_a[metric], alpha)
            for metric in BOOTSTRAP_METRICS
        },
        "system_b": {
            metric: _summarize_interval(points_b[metric], draws_b[metric], alpha)
            for metric in BOOTSTRAP_METRICS
        },
        "difference": {
            metric: _summarize_interval(
                points_a[metric] - points_b[metric],
                draws_a[metric] - draws_b[metric],
                alpha,
            )
            for metric in BOOTSTRAP_METRICS
        },
    }


def bootstrap_by_variety(
    items: Sequence[ClusterItem],
    *,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    alpha: float = DEFAULT_BOOTSTRAP_ALPHA,
) -> dict[str, BootstrapSummary]:
    """Run ``bootstrap_system`` independently for each variety present in ``items``."""
    grouped: defaultdict[str, list[ClusterItem]] = defaultdict(list)
    for item in items:
        grouped[item.variety].append(item)
    return {
        variety: bootstrap_system(
            grouped[variety], n_resamples=n_resamples, seed=seed, alpha=alpha
        )
        for variety in sorted(grouped)
    }


def bootstrap_paired_by_variety(
    items_a: Sequence[ClusterItem],
    items_b: Sequence[ClusterItem],
    *,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    alpha: float = DEFAULT_BOOTSTRAP_ALPHA,
) -> dict[str, PairedBootstrapSummary]:
    """Run ``bootstrap_paired_difference`` independently for each variety present."""
    _validate_paired_cohorts(items_a, items_b)
    grouped_a: defaultdict[str, list[ClusterItem]] = defaultdict(list)
    grouped_b: defaultdict[str, list[ClusterItem]] = defaultdict(list)
    for item in items_a:
        grouped_a[item.variety].append(item)
    for item in items_b:
        grouped_b[item.variety].append(item)
    return {
        variety: bootstrap_paired_difference(
            grouped_a[variety],
            grouped_b[variety],
            n_resamples=n_resamples,
            seed=seed,
            alpha=alpha,
        )
        for variety in sorted(grouped_a)
    }


def _summarize_multiseed_interval(
    seed_points: Sequence[float], mean_draws: np.ndarray, alpha: float
) -> MultiSeedMetricInterval:
    """Build a multi-seed percentile CI alongside cross-seed sample SD."""
    point = float(np.mean(seed_points))
    cross_seed_sd = float(np.std(seed_points, ddof=1)) if len(seed_points) > 1 else 0.0
    base = _summarize_interval(point, mean_draws, alpha)
    return {**base, "cross_seed_sd": cross_seed_sd}


def _evaluate_multiseed_resamples(
    runs: Sequence[Sequence[ClusterItem]],
    characters: Sequence[str],
    weights: np.ndarray,
) -> tuple[dict[BootstrapMetricName, list[float]], dict[BootstrapMetricName, np.ndarray]]:
    """Average per-seed metrics inside each shared character-cluster resample."""
    per_seed_points: dict[BootstrapMetricName, list[float]] = {m: [] for m in BOOTSTRAP_METRICS}
    mean_draws: dict[BootstrapMetricName, np.ndarray] = {
        m: np.zeros(weights.shape[0], dtype=np.float64) for m in BOOTSTRAP_METRICS
    }
    n_seeds = float(len(runs))
    for run_items in runs:
        pts = _point_metrics(run_items)
        draws = _evaluate_resamples(weights, *_cluster_arrays(run_items, characters))
        for metric in BOOTSTRAP_METRICS:
            per_seed_points[metric].append(pts[metric])
            mean_draws[metric] += draws[metric] / n_seeds
    return per_seed_points, mean_draws


def bootstrap_multiseed_system(
    runs: Sequence[Sequence[ClusterItem]],
    *,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    alpha: float = DEFAULT_BOOTSTRAP_ALPHA,
) -> MultiSeedBootstrapSummary:
    """Compute character-clustered 95% CIs for the multi-seed mean without pseudoreplication.

    Draws one shared ``(n_resamples, n_characters)`` weight matrix and averages each
    metric across seeds inside every resample, reporting cross-seed sample SD alongside
    the percentile interval.
    """
    _validate_bootstrap_params(n_resamples, alpha)
    if not runs:
        raise ValueError("Cannot run multi-seed bootstrap with zero runs")
    reference = runs[0]
    if not reference:
        raise ValueError("Cannot bootstrap an empty item cohort")
    for other in runs[1:]:
        _validate_paired_cohorts(reference, other)
    characters = sorted({item.character for item in reference})
    weights = _resample_weights(len(characters), n_resamples, seed)
    seed_points, mean_draws = _evaluate_multiseed_resamples(runs, characters, weights)
    return {
        "n_seeds": len(runs),
        "n_items": len(reference),
        "n_characters": len(characters),
        "n_resamples": n_resamples,
        "seed": seed,
        "alpha": alpha,
        "metrics": {
            metric: _summarize_multiseed_interval(seed_points[metric], mean_draws[metric], alpha)
            for metric in BOOTSTRAP_METRICS
        },
    }


def bootstrap_multiseed_paired_difference(
    runs_a: Sequence[Sequence[ClusterItem]],
    runs_b: Sequence[Sequence[ClusterItem]],
    *,
    n_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    seed: int = DEFAULT_BOOTSTRAP_SEED,
    alpha: float = DEFAULT_BOOTSTRAP_ALPHA,
) -> MultiSeedPairedBootstrapSummary:
    """Compute paired character-clustered 95% CIs for ``mean(runs_a) - mean(runs_b)``.

    Supports both multi-seed vs. multi-seed (e.g. 3-seed Reflex vs. 3-seed Liu) and
    multi-seed vs. deterministic single-run baselines (e.g. 3-seed Reflex vs. 1-run CoPaR)
    using one shared ``(n_resamples, n_characters)`` weight matrix.
    """
    _validate_bootstrap_params(n_resamples, alpha)
    if not runs_a or not runs_b:
        raise ValueError("Cannot run multi-seed paired bootstrap with zero runs")
    reference = runs_a[0]
    for other in (*runs_a[1:], *runs_b):
        _validate_paired_cohorts(reference, other)
    characters = sorted({item.character for item in reference})
    weights = _resample_weights(len(characters), n_resamples, seed)
    points_a, draws_a = _evaluate_multiseed_resamples(runs_a, characters, weights)
    points_b, draws_b = _evaluate_multiseed_resamples(runs_b, characters, weights)
    return {
        "n_seeds_a": len(runs_a),
        "n_seeds_b": len(runs_b),
        "n_items": len(reference),
        "n_characters": len(characters),
        "n_resamples": n_resamples,
        "seed": seed,
        "alpha": alpha,
        "system_a": {
            metric: _summarize_multiseed_interval(points_a[metric], draws_a[metric], alpha)
            for metric in BOOTSTRAP_METRICS
        },
        "system_b": {
            metric: _summarize_multiseed_interval(points_b[metric], draws_b[metric], alpha)
            for metric in BOOTSTRAP_METRICS
        },
        "difference": {
            metric: _summarize_interval(
                float(np.mean(points_a[metric])) - float(np.mean(points_b[metric])),
                draws_a[metric] - draws_b[metric],
                alpha,
            )
            for metric in BOOTSTRAP_METRICS
        },
    }


def main(argv: Sequence[str] | None = None) -> None:
    """Compute single-system, paired, or multi-seed character-clustered bootstrap 95% CIs."""
    parser = argparse.ArgumentParser(description=__doc__)
    subparsers = parser.add_subparsers(dest="command", required=True)
    for name in ("single", "paired"):
        cmd = subparsers.add_parser(name)
        cmd.add_argument("items_a", type=Path, help="Path to system A items.csv")
        if name == "paired":
            cmd.add_argument("items_b", type=Path, help="Path to system B items.csv")
        cmd.add_argument("--n-resamples", type=int, default=DEFAULT_BOOTSTRAP_RESAMPLES)
        cmd.add_argument("--seed", type=int, default=DEFAULT_BOOTSTRAP_SEED)
        cmd.add_argument("--alpha", type=float, default=DEFAULT_BOOTSTRAP_ALPHA)
        cmd.add_argument("--by-variety", action="store_true")
        cmd.add_argument("--output", type=Path, default=None)
    ms_single = subparsers.add_parser("multiseed-single")
    ms_single.add_argument("items_a", type=Path, nargs="+", help="System A seed items.csv paths")
    ms_single.add_argument("--n-resamples", type=int, default=DEFAULT_BOOTSTRAP_RESAMPLES)
    ms_single.add_argument("--seed", type=int, default=DEFAULT_BOOTSTRAP_SEED)
    ms_single.add_argument("--alpha", type=float, default=DEFAULT_BOOTSTRAP_ALPHA)
    ms_single.add_argument("--output", type=Path, default=None)
    ms_paired = subparsers.add_parser("multiseed-paired")
    ms_paired.add_argument("--system-a", type=Path, nargs="+", required=True)
    ms_paired.add_argument("--system-b", type=Path, nargs="+", required=True)
    ms_paired.add_argument("--n-resamples", type=int, default=DEFAULT_BOOTSTRAP_RESAMPLES)
    ms_paired.add_argument("--seed", type=int, default=DEFAULT_BOOTSTRAP_SEED)
    ms_paired.add_argument("--alpha", type=float, default=DEFAULT_BOOTSTRAP_ALPHA)
    ms_paired.add_argument("--output", type=Path, default=None)
    args = parser.parse_args(argv)

    result: Mapping[str, object]
    if args.command == "single":
        items_a = load_cluster_items(args.items_a)
        overall = bootstrap_system(
            items_a, n_resamples=args.n_resamples, seed=args.seed, alpha=args.alpha
        )
        result = {"overall": overall}
        if args.by_variety:
            result["by_variety"] = bootstrap_by_variety(
                items_a, n_resamples=args.n_resamples, seed=args.seed, alpha=args.alpha
            )
    elif args.command == "paired":
        items_a = load_cluster_items(args.items_a)
        items_b = load_cluster_items(args.items_b)
        overall_paired = bootstrap_paired_difference(
            items_a,
            items_b,
            n_resamples=args.n_resamples,
            seed=args.seed,
            alpha=args.alpha,
        )
        result = {"overall": overall_paired}
        if args.by_variety:
            result["by_variety"] = bootstrap_paired_by_variety(
                items_a,
                items_b,
                n_resamples=args.n_resamples,
                seed=args.seed,
                alpha=args.alpha,
            )
    elif args.command == "multiseed-single":
        runs_a = [load_cluster_items(p) for p in args.items_a]
        result = {
            "overall": bootstrap_multiseed_system(
                runs_a, n_resamples=args.n_resamples, seed=args.seed, alpha=args.alpha
            )
        }
    else:
        runs_a = [load_cluster_items(p) for p in args.system_a]
        runs_b = [load_cluster_items(p) for p in args.system_b]
        result = {
            "overall": bootstrap_multiseed_paired_difference(
                runs_a, runs_b, n_resamples=args.n_resamples, seed=args.seed, alpha=args.alpha
            )
        }

    if args.output is not None:
        write_json(args.output, result)
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
