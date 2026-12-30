"""Prepare, train, and compare downstream reconstruction on the Variety-Level Benchmark."""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path
from random import Random
from statistics import mean, stdev
from time import monotonic

from sinitic import downstream
from sinitic.data.dataset import LabeledPolyItem, read_labeled_poly_items, read_mono_items, reference_links
from sinitic.data.io import file_hash, read_csv, write_csv, write_json
from sinitic.downstream import (
    ALIGNMENTS,
    COVERAGES,
    GroupId,
    ReconstructionGroup,
    changed_groups,
    character_key,
    coverage_counts,
    match_coverage,
    monophonic_groups,
    partition_dev,
    polyphonic_groups,
    prediction_record,
    read_groups,
    target_tokens,
    write_groups,
)
from sinitic.methods import copar, pick_one

METRICS = ("exact", "phoneme_edit_distance", "normalized_phoneme_edit_distance")
MetricRow = Mapping[str, str | int | float]
ScoredRows = Mapping[GroupId, MetricRow]


def eligible(groups: list[ReconstructionGroup], minimum: int) -> list[ReconstructionGroup]:
    """Require modern input from at least the specified number of target varieties."""
    return [group for group in groups if len(group.varieties) >= minimum]


def reference_groups(rows: list[LabeledPolyItem], minimum: int) -> list[ReconstructionGroup]:
    """Build reference-only evaluation groups and mark inputs with multiple documented links."""
    multi = {row.item.item_id for row in rows if len(row.reference_mc_reading_numbers) > 1}
    groups = polyphonic_groups([row.item for row in rows], reference_links(rows), multi_link_items=multi)
    return eligible(groups, minimum)


def prepare(data: Path, output: Path, seed: int, minimum: int) -> None:
    """Freeze character-disjoint cohorts and build the six training conditions."""
    names = ("train-monophonic.csv", "dev.csv", "test.csv", "wiktionary/readings.jsonl")
    hashes = {name: file_hash(data / name) for name in names}
    mono = read_mono_items(data / names[0])
    dev = read_labeled_poly_items(data / names[1])
    test = read_labeled_poly_items(data / names[2])
    test_keys = {character_key(row.item.character) for row in test}
    dev_rows = [row for row in dev if character_key(row.item.character) not in test_keys]
    held_out = test_keys | {character_key(row.item.character) for row in dev_rows}
    mono_rows = [row for row in mono if character_key(row.character) not in held_out]
    fit, calibration, validation = partition_dev(dev_rows, seed)
    common = eligible(monophonic_groups(mono_rows), minimum)
    evaluation = {"validation": reference_groups(validation, minimum), "test": reference_groups(test, minimum)}
    if not (fit and calibration and common and all(evaluation.values())):
        raise ValueError("Insufficient disjoint data for the reconstruction protocol")

    output.mkdir(parents=True, exist_ok=False)
    copar.fit(mono_rows, calibration, output / "copar-aligner")
    items = [row.item for row in fit]
    predictors = {"pick-one": pick_one.predict, "copar": copar.load(output / "copar-aligner")}
    # These predictors receive the fit rows without their documented links.
    links = {"reference": reference_links(fit), **{name: predict(items) for name, predict in predictors.items()}}
    all_groups = {name: polyphonic_groups(items, links[name]) for name in ALIGNMENTS}
    sizes = {
        "matched": match_coverage(all_groups, minimum),
        "natural": {name: eligible(groups, minimum) for name, groups in all_groups.items()},
    }
    if any(not groups for coverage in sizes.values() for groups in coverage.values()):
        raise ValueError("A reconstruction condition has no eligible polyphonic training groups")

    # Validate the target representation across the frozen cohorts, without supplying it as model input.
    forms = {g.baxter for g in common}
    forms.update(g.baxter for groups in evaluation.values() for g in groups)
    forms.update(g.baxter for groups in all_groups.values() for g in groups)
    if len(forms) != len({target_tokens(form) for form in forms}):
        raise ValueError("MC phoneme-and-tone tokens collapse distinct Baxter spellings in this cohort")

    write_groups(output / "monophonic.jsonl", common)
    for name, groups in evaluation.items():
        write_groups(output / f"{name}.jsonl", groups)
    for mode, arms in sizes.items():
        for name, groups in arms.items():
            write_groups(output / mode / f"{name}.jsonl", groups)
    splits = {"fit": fit, "copar-calibration": calibration, "validation": validation, "test": test}
    write_csv(output / "split-characters.csv", ("split", "character"), (
        {"split": split, "character": character}
        for split, rows in splits.items() for character in sorted({row.item.character for row in rows})
    ))
    write_json(output / "design.json", {
        "schema_version": 1, "split_seed": seed, "min_varieties": minimum,
        "input_sha256": hashes,
        "source_sha256": {"preparation": file_hash(Path(__file__)), "grouping": file_hash(Path(downstream.__file__))},
        "packages": {package: version(package) for package in ("lingrex", "lingpy", "pyclts", "sinopy")},
        "prepared_sha256": {
            str(path.relative_to(output)): file_hash(path)
            for path in sorted(output.rglob("*")) if path.is_file()
        },
        "excluded_for_compatibility_overlap": {"mono_rows": len(mono) - len(mono_rows), "dev_rows": len(dev) - len(dev_rows)},
        "monophonic_training": coverage_counts(common),
        "polyphonic_training": {mode: {name: coverage_counts(rows) for name, rows in arms.items()} for mode, arms in sizes.items()},
        "training_input_changes_from_pick_one": {
            mode: {name: changed_groups(arms["pick-one"], arms[name]) for name in ("reference", "copar")}
            for mode, arms in sizes.items()
        },
        "evaluation": {name: coverage_counts(groups) for name, groups in evaluation.items()},
    })


def summarize(rows: Sequence[MetricRow]) -> dict[str, object]:
    """Average group metrics overall and by reference overlap and variety count."""
    strata = {
        "overall": rows,
        "contains_multi_link_reading": [row for row in rows if int(row["multi_link_input"]) == 1],
        "single_link_readings_only": [row for row in rows if int(row["multi_link_input"]) == 0],
        **{f"{count}_varieties": [row for row in rows if int(row["variety_count"]) == count] for count in (2, 3, 4)},
    }
    return {
        name: {"groups": len(group), **{metric: mean(float(row[metric]) for row in group) if group else None for metric in METRICS}}
        for name, group in strata.items()
    }


def fit(args: argparse.Namespace) -> None:
    """Fit one arm and evaluate on validation while reserving test for the paired comparison."""
    import torch

    from sinitic.methods import reconstruction

    design_path = args.design / "design.json"
    design_hash = file_hash(design_path)
    design = json.loads(design_path.read_bytes())
    for relative, expected in design["prepared_sha256"].items():
        if relative != "test.jsonl" and file_hash(args.design / relative) != expected:
            raise ValueError(f"Prepared input changed: {relative}")

    common = read_groups(args.design / "monophonic.jsonl")
    vocabulary_rows = common + [group for name in ALIGNMENTS for group in read_groups(args.design / "natural" / f"{name}.jsonl")]
    vocabulary = reconstruction.Vocabulary.fit(vocabulary_rows)
    groups = common + read_groups(args.design / args.coverage / f"{args.alignment}.jsonl")
    step_count = args.steps if args.steps is not None else (2 if args.smoke else 3000)
    if args.smoke:
        groups = common[:32] + groups[len(common):len(common) + 32]
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)
    args.output.mkdir(parents=True, exist_ok=False)
    started = monotonic()
    model, final_loss = reconstruction.train(
        groups, vocabulary, device, seed=args.seed, steps=step_count,
        batch_size=args.batch_size, small=args.smoke,
    )
    examples = read_groups(args.design / "validation.jsonl")
    if args.smoke:
        examples = examples[:16]
    answers = reconstruction.predict(examples, vocabulary, model, device, args.batch_size)
    scored = [prediction_record(group, answer) for group, answer in zip(examples, answers, strict=True)]
    write_csv(args.output / "validation.csv", tuple(scored[0]), scored)
    torch.save(model.cpu().state_dict(), args.output / "model.pt")
    write_json(args.output / "vocabulary.json", asdict(vocabulary))
    write_json(args.output / "run.json", {
        "schema_version": 1, "alignment": args.alignment, "coverage": args.coverage,
        "design_sha256": design_hash, "smoke": args.smoke,
        "settings": {"seed": args.seed, "steps": step_count, "batch_size": args.batch_size, "device": args.device, "threads": args.threads},
        "packages": {package: version(package) for package in ("torch", "pyclts", "sinopy")},
        "model_source_sha256": file_hash(Path(reconstruction.__file__)),
        "training": coverage_counts(groups), "final_loss": final_loss, "elapsed_seconds": monotonic() - started,
        "output_sha256": {name: file_hash(args.output / name) for name in ("model.pt", "vocabulary.json", "validation.csv")},
        "validation": summarize(scored),
    })


def paired_delta(
    baseline: ScoredRows, comparison: ScoredRows, metric: str, draws: int,
) -> dict[str, float]:
    """Estimate a paired score difference with a percentile interval resampling characters."""
    by_character: dict[str, list[float]] = defaultdict(list)
    for key, row in baseline.items():
        by_character[character_key(key[0])].append(float(comparison[key][metric]) - float(row[metric]))
    blocks = [(sum(values), len(values)) for values in by_character.values()]
    rng = Random(42)
    bootstrap = []
    for _ in range(draws):
        sample = rng.choices(blocks, k=len(blocks))
        bootstrap.append(sum(total for total, _ in sample) / sum(count for _, count in sample))
    bootstrap.sort()
    return {"delta": sum(total for total, _ in blocks) / len(baseline),
            "lower_95": bootstrap[int(0.025 * (draws - 1))], "upper_95": bootstrap[int(0.975 * (draws - 1))]}


def paired_multiseed_delta(
    baselines: Sequence[ScoredRows],
    comparisons: Sequence[ScoredRows],
    metric: str,
    draws: int,
) -> dict[str, float]:
    """Estimate a 3-seed-mean paired difference via one shared character-cluster bootstrap.

    Draws one shared character-block resample sequence across seeds, averages per-seed
    paired deltas inside each resample (avoiding pseudoreplication), and reports the
    cross-seed sample SD alongside the 95% percentile CI (SC-15).
    """
    if not baselines or len(baselines) != len(comparisons):
        raise ValueError("Paired multi-seed delta requires matching nonempty baseline and comparison runs")
    ref_keys = set(baselines[0])
    for base, comp in zip(baselines, comparisons, strict=True):
        if set(base) != ref_keys or set(comp) != ref_keys:
            raise ValueError("All reconstruction seeds must share the exact same evaluated group keys")
    characters = sorted({character_key(key[0]) for key in ref_keys})
    n_groups = len(ref_keys)
    per_seed_blocks: list[list[tuple[float, int]]] = []
    seed_deltas: list[float] = []
    for base, comp in zip(baselines, comparisons, strict=True):
        by_char: dict[str, list[float]] = defaultdict(list)
        for key in ref_keys:
            by_char[character_key(key[0])].append(float(comp[key][metric]) - float(base[key][metric]))
        blocks = [(sum(by_char[ch]), len(by_char[ch])) for ch in characters]
        per_seed_blocks.append(blocks)
        seed_deltas.append(sum(total for total, _ in blocks) / n_groups)

    rng = Random(42)
    n_chars = len(characters)
    bootstrap: list[float] = []
    for _ in range(draws):
        indices = rng.choices(range(n_chars), k=n_chars)
        draw_values = [
            sum(blocks[i][0] for i in indices) / sum(blocks[i][1] for i in indices)
            for blocks in per_seed_blocks
        ]
        bootstrap.append(mean(draw_values))
    bootstrap.sort()
    return {
        "n_seeds": float(len(baselines)),
        "delta": mean(seed_deltas),
        "cross_seed_sd": stdev(seed_deltas) if len(seed_deltas) > 1 else 0.0,
        "lower_95": bootstrap[int(0.025 * (draws - 1))],
        "upper_95": bootstrap[int(0.975 * (draws - 1))],
    }


def _load_scored_csv(path: Path) -> dict[GroupId, MetricRow]:
    """Read a per-seed comparison CSV indexed by ``(character, reading_number)``."""
    indexed: dict[GroupId, MetricRow] = {}
    for row in read_csv(path):
        reading_num = row.get("reading_number")
        if reading_num is None:
            reading_num = row.get("mc_reading_number")
        if reading_num is None:
            raise ValueError(f"{path}: missing 'reading_number' column")
        key: GroupId = (row["character"], reading_num)
        if key in indexed:
            raise ValueError(f"{path}: duplicate group key {key!r}")
        indexed[key] = row
    return indexed


def compare_multiseed(args: argparse.Namespace) -> None:
    """Aggregate multiple per-seed ``compare`` directories into one 3-seed-mean paired CI report."""
    if not args.comparisons:
        raise ValueError("At least one per-seed comparison directory is required")
    manifests = [json.loads((comp_dir / "comparison.json").read_bytes()) for comp_dir in args.comparisons]
    design_sha = manifests[0]["design_sha256"]
    test_sha = manifests[0]["test_sha256"]
    for comp_dir, manifest in zip(args.comparisons, manifests, strict=True):
        if manifest["design_sha256"] != design_sha or manifest["test_sha256"] != test_sha:
            raise ValueError(f"Mismatched design or test cohort in {comp_dir}")
    report: dict[str, object] = {}
    for scope in COVERAGES:
        scores_by_arm: dict[str, list[dict[GroupId, MetricRow]]] = {
            arm: [_load_scored_csv(comp_dir / scope / f"{arm}.csv") for comp_dir in args.comparisons]
            for arm in ALIGNMENTS
        }
        report[scope] = {
            "vs_pick_one": {
                arm: {
                    metric: paired_multiseed_delta(
                        scores_by_arm["pick-one"],
                        scores_by_arm[arm],
                        metric,
                        args.bootstrap_draws,
                    )
                    for metric in METRICS
                }
                for arm in ("reference", "copar")
            }
        }
    write_json(args.output, {
        "schema_version": 1,
        "design_sha256": design_sha,
        "test_sha256": test_sha,
        "n_seeds": len(args.comparisons),
        "bootstrap_draws": args.bootstrap_draws,
        "bootstrap_seed": 42,
        "results": report,
    })


def compare(args: argparse.Namespace) -> None:
    """Validate all six fits, then score them on the same reference-linked test examples."""
    import torch

    from sinitic.methods import reconstruction

    design_digest = file_hash(args.design / "design.json")
    manifest = json.loads((args.design / "design.json").read_bytes())
    model_source = file_hash(Path(reconstruction.__file__))
    settings = None
    for scope in COVERAGES:
        for arm in ALIGNMENTS:
            run = args.runs / scope / arm
            record = json.loads((run / "run.json").read_bytes())
            identity = (record["design_sha256"], record["coverage"], record["alignment"], record["smoke"])
            if identity != (design_digest, scope, arm, False) or record["model_source_sha256"] != model_source:
                raise ValueError(f"Ineligible reconstruction run: {run}")
            training_settings = (record["settings"], record["packages"], record["output_sha256"]["vocabulary.json"])
            if settings is None:
                settings = training_settings
            if settings != training_settings:
                raise ValueError(f"Unmatched reconstruction settings: {run}")
            for name, expected in record["output_sha256"].items():
                if file_hash(run / name) != expected:
                    raise ValueError(f"Training artifact changed: {run / name}")

    test = args.design / "test.jsonl"
    if file_hash(test) != manifest["prepared_sha256"]["test.jsonl"]:
        raise ValueError("Prepared test cohort has changed")
    groups = read_groups(test)
    args.output.mkdir(parents=True, exist_ok=False)
    device = torch.device(args.device)
    torch.set_num_threads(args.threads)
    assert settings is not None
    batch_size = settings[0]["batch_size"]
    report = {}
    for scope in COVERAGES:
        scores: dict[str, dict[GroupId, MetricRow]] = {}
        for arm in ALIGNMENTS:
            run = args.runs / scope / arm
            vocab = reconstruction.Vocabulary(**json.loads((run / "vocabulary.json").read_bytes()))
            model = reconstruction.ReconstructionTransformer(vocab).to(device)
            model.load_state_dict(torch.load(run / "model.pt", map_location=device, weights_only=True))
            answers = reconstruction.predict(groups, vocab, model, device, batch_size)
            rows = [prediction_record(group, answer) for group, answer in zip(groups, answers, strict=True)]
            write_csv(args.output / scope / f"{arm}.csv", tuple(rows[0]), rows)
            scores[arm] = {group.key: row for group, row in zip(groups, rows, strict=True)}
        report[scope] = {
            "absolute": {arm: summarize(list(scores[arm].values())) for arm in ALIGNMENTS},
            "vs_pick_one": {
                arm: {metric: paired_delta(scores["pick-one"], scores[arm], metric, args.bootstrap_draws) for metric in METRICS}
                for arm in ("reference", "copar")
            },
        }
    write_json(args.output / "comparison.json", {
        "design_sha256": design_digest, "bootstrap_draws": args.bootstrap_draws, "bootstrap_seed": 42,
        "evaluation_device": args.device, "test_sha256": file_hash(test),
        "test_predictions_sha256": {
            f"{scope}/{arm}.csv": file_hash(args.output / scope / f"{arm}.csv") for scope in COVERAGES for arm in ALIGNMENTS
        },
        "training_coverage": manifest["polyphonic_training"],
        "training_input_changes_from_pick_one": manifest["training_input_changes_from_pick_one"],
        "results": report,
    })


def positive(value: str) -> int:
    """Read a strictly positive command-line integer."""
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return number


def main() -> None:
    """Dispatch independent preparation, fitting, and paired scoring commands."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    prep = commands.add_parser("prepare", help="Build the character-disjoint reconstruction datasets")
    prep.add_argument("data", type=Path, help="Directory containing the Variety-Level Benchmark CSVs")
    prep.add_argument("output", type=Path)
    prep.add_argument("--seed", type=int, default=42)
    prep.add_argument("--min-varieties", type=int, choices=(2, 3, 4), default=2)
    training = commands.add_parser("fit", help="Train a reconstruction condition and score validation")
    training.add_argument("design", type=Path)
    training.add_argument("output", type=Path)
    training.add_argument("--alignment", choices=ALIGNMENTS, required=True)
    training.add_argument("--coverage", choices=COVERAGES, required=True)
    training.add_argument("--seed", type=int, default=42)
    training.add_argument("--steps", type=positive)
    training.add_argument("--batch-size", type=positive, default=32)
    training.add_argument("--threads", type=positive, default=4)
    training.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    training.add_argument("--smoke", action="store_true", help="Use a tiny model, data subset and step budget")
    scoring = commands.add_parser("compare", help="Evaluate matching full runs under COVERAGE/ALIGNMENT on test")
    scoring.add_argument("design", type=Path)
    scoring.add_argument("runs", type=Path)
    scoring.add_argument("output", type=Path)
    scoring.add_argument("--bootstrap-draws", type=positive, default=2000)
    scoring.add_argument("--device", choices=("cpu", "cuda"), default="cpu")
    scoring.add_argument("--threads", type=positive, default=4)
    ms_scoring = commands.add_parser(
        "compare-multiseed",
        help="Aggregate multiple per-seed compare output directories with shared-character 95% CIs",
    )
    ms_scoring.add_argument("output", type=Path)
    ms_scoring.add_argument("comparisons", type=Path, nargs="+")
    ms_scoring.add_argument("--bootstrap-draws", type=positive, default=2000)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.data, args.output, args.seed, args.min_varieties)
    elif args.command == "fit":
        fit(args)
    elif args.command == "compare-multiseed":
        compare_multiseed(args)
    else:
        compare(args)


if __name__ == "__main__":
    main()
