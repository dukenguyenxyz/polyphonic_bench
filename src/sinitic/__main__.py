"""Build PolyphonicBench datasets, fit methods, and evaluate variety-level or locality-level experiments."""

from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Mapping
from functools import partial
from pathlib import Path
from time import monotonic
from typing import Literal, TypeAlias, cast

from sinitic.data.dataset import (
    MonoItem,
    LabeledPolyItem,
    read_mono_items,
    read_labeled_poly_items,
)
from sinitic.data.localities import LOCALITY_VARIETIES, MATCHED_LOCALITY_TAGS, LocalityTag
from sinitic.data.rebuild import SNAPSHOT_FILENAME
from sinitic.evaluation import Predictor, evaluate
from sinitic.locality_benchmark import LocalityComparisonRow
from sinitic.methods import candidate_baselines
from sinitic.run_manifest import (
    build_run_manifest,
    hash_directory_files,
    hash_files,
    utc_now_iso,
    write_run_manifest,
)

# Supported Reflex cutoff calibration grids (mirrored from reflex_network to avoid torch import).
CUTOFF_MODES: tuple[str, ...] = ("exact", "fine-0.005", "grid-0.025")
DEFAULT_CUTOFF_MODE: str = "fine-0.005"
DEFAULT_REFLEX_EPOCHS: int = 30

# The canonical names for the supported experiment methods.
Method: TypeAlias = Literal[
    "pick-one",
    "all-candidates",
    "first-mc-per-target",
    "first-target-per-mc",
    "random-pick-one",
    "random-mc-per-target",
    "random-target-per-mc",
    "forward",
    "copar",
    "copar-multivariety",
    "bidirectional",
]

METHODS: dict[str, Method] = {
    "1": "pick-one",
    "2": "forward",
    "3": "copar",
    "5": "bidirectional",
}
NEEDS_DEV: set[Method] = {"forward", "copar", "copar-multivariety", "bidirectional"}
STATELESS: dict[Method, str] = {
    "pick-one": "Pick-One",
    "all-candidates": "All-candidates",
    "first-mc-per-target": "First-MC-per-target",
    "first-target-per-mc": "First-target-per-MC",
    "random-pick-one": "Random Pick-One",
    "random-mc-per-target": "Random-MC-per-target",
    "random-target-per-mc": "Random-target-per-MC",
}
RETIRED_METHODS = {
    "4",
    "rules",
    "6",
    "6-sft",
    "6-non-sft",
    "selector-sft",
    "selector-non-sft",
}


def _method_name(value: str) -> str:
    """Resolve the CLI value or explain where retired methods are preserved."""
    if value in RETIRED_METHODS:
        raise argparse.ArgumentTypeError(
            f"{value} is retired and not included in this repository. "
            "For the Single-label LLM and polyphonic supervision ablation, see src/sinitic/liu_reverse_lookup."
        )
    return METHODS.get(value, value)


def main() -> None:
    """Dispatch the command-line arguments and print the resulting report as JSON."""
    parser = _parser()
    args = parser.parse_args()
    if hasattr(args, "method"):
        if getattr(args, "phonetic_lambda", None) is not None and args.method not in {
            "forward",
            "bidirectional",
        }:
            parser.error(
                "--phonetic-lambda applies to Forward or Bidirectional pronunciation predictor (reflex) training"
            )
        if getattr(args, "split_distance", False) and args.method not in {"forward", "bidirectional"}:
            parser.error("--split-distance applies only to pronunciation predictor (reflex) training")
        if getattr(args, "distance_metric", None) is not None:
            if args.method not in {"forward", "bidirectional"}:
                parser.error("--distance-metric applies only to pronunciation predictor (reflex) training")
            if getattr(args, "split_distance", False):
                parser.error("Cannot combine --split-distance with --distance-metric")
        if getattr(args, "cutoff_mode", None) is not None and args.method not in {
            "forward",
            "bidirectional",
        }:
            parser.error("--cutoff-mode applies only to pronunciation predictor (reflex) training")
        if args.command == "fit":
            if args.method in STATELESS:
                parser.error(f"{STATELESS[args.method]} has no fit stage. Use eval.")
            if args.method in NEEDS_DEV and args.dev is None:
                parser.error(f"{args.method} needs a development CSV")
            if args.method not in NEEDS_DEV and args.dev is not None:
                parser.error(f"{args.method} takes only the monophonic training CSV")
    if args.dry_run:
        print(json.dumps(_dry_run(args), ensure_ascii=False, indent=2, default=str))
        return

    result: Mapping[str, object] | list[LocalityComparisonRow]
    if args.command == "rebuild-data":
        from sinitic.data.rebuild import rebuild

        result = rebuild(args.dump, args.output_dir)
    elif args.command == "extract-wiktionary":
        from sinitic.data.extract_wiktionary import extract

        result = extract(args.dump, args.output)
    elif args.command == "validate-source":
        from sinitic.data.validate_source import validate_source

        result = validate_source(args.source)
    elif args.command == "build-data":
        from sinitic.data.build import build

        result = build(args.source, args.output_dir, seed=args.seed)
    else:
        # argparse restricts this argument to a canonical name or a registered alias.
        method = cast(Method, args.method)
        run_dir = _default_run_dir(method, args.seed)
        started_at = utc_now_iso()
        started_clock = monotonic()
        if args.command == "compare-localities":
            output_dir = args.output_dir or run_dir / "localities"
            result = _compare(method, args, output_dir)
            _emit_cli_manifest(
                command="compare-localities",
                method=method,
                args=args,
                output_dir=output_dir,
                started_at=started_at,
                elapsed=monotonic() - started_clock,
                input_paths={},
                result=None,
            )
        elif args.command == "fit":
            model_dir = args.model_dir or run_dir / "model"
            train_items = read_mono_items(args.train)
            dev_items = read_labeled_poly_items(args.dev) if args.dev else []
            result = _fit(
                method,
                args,
                train_items,
                dev_items,
                model_dir,
                None,
            )
            _emit_cli_manifest(
                command="fit",
                method=method,
                args=args,
                output_dir=model_dir,
                started_at=started_at,
                elapsed=monotonic() - started_clock,
                input_paths={"train": args.train, "dev": args.dev},
                result=result,
            )
        else:
            model_dir = args.model_dir or run_dir / "model"
            output_dir = args.output_dir or run_dir / args.test.stem
            predictor = _predictor(
                method,
                model_dir,
                output_dir,
                None,
                seed=args.seed,
            )
            result = evaluate(predictor, args.test, output_dir)
            _emit_cli_manifest(
                command="eval",
                method=method,
                args=args,
                output_dir=output_dir,
                started_at=started_at,
                elapsed=monotonic() - started_clock,
                input_paths={
                    "test": args.test,
                    "model_checkpoint": model_dir / "model.pt",
                    "fit_summary": model_dir / "fit-summary.json",
                },
                result=result,
                model_dir=model_dir,
            )
    print(json.dumps(result, ensure_ascii=False, indent=2))


def _parser() -> argparse.ArgumentParser:
    """Construct the parser for data preparation, model fitting, and evaluation."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    wiktionary = Path("datasets/wiktionary")
    source = wiktionary / "readings.jsonl"
    rebuild = commands.add_parser(
        "rebuild-data", help="Verify the original dump and rebuild all datasets"
    )
    rebuild.add_argument(
        "--output-dir",
        type=Path,
        default=wiktionary,
        help="Directory for the JSONL and splits",
    )
    extract = commands.add_parser(
        "extract-wiktionary", help="Extract the source JSONL from a Wiktionary dump"
    )
    for command in (rebuild, extract):
        command.add_argument(
            "--dump",
            type=Path,
            default=wiktionary / SNAPSHOT_FILENAME,
            help="Path to the XML dump",
        )
    extract.add_argument("--output", type=Path, default=source)
    validate = commands.add_parser(
        "validate-source", help="Check the Wiktionary source JSONL"
    )
    build = commands.add_parser(
        "build-data",
        help="Write the Variety-Level and Locality-Level Benchmark datasets",
    )
    for command in (validate, build):
        command.add_argument(
            "--source", type=Path, default=source, help="Extracted Wiktionary JSONL"
        )
    build.add_argument("--output-dir", type=Path, default=wiktionary)
    build.add_argument("--seed", type=int, default=42)
    fit = commands.add_parser("fit", help="Fit a method on monophonic items")
    test = commands.add_parser("eval", help="Predict links and score a labeled split")
    compare = commands.add_parser(
        "compare-localities",
        help="Compare parent-variety (pooled) and locality-only (local) training",
    )
    names = sorted(set(METHODS.values()) | STATELESS.keys())
    for command in (fit, test, compare):
        supported = (
            names if command is compare else sorted([*names, "copar-multivariety"])
        )
        command.add_argument(
            "method",
            type=_method_name,
            choices=supported,
            metavar="{1,2,3,5," + ",".join(supported) + "}",
        )
        command.add_argument("--seed", type=int)
        command.add_argument("--batch-size", type=_positive)
    for command in (fit, test):
        command.add_argument("--model-dir", type=Path)
    for command in (fit, compare):
        command.add_argument("--epochs", type=_positive)
        command.add_argument(
            "--phonetic-lambda",
            type=float,
            help="Weight of expected target phonetic distance in Forward pronunciation predictor training",
        )
        command.add_argument(
            "--split-distance", action="store_true",
            help="Use separate onset and rhyme edits instead of one joined pronunciation predictor edit",
        )
        command.add_argument(
            "--distance-metric",
            help="Explicit registered pronunciation predictor distance metric ID (overrides default CLTS joined metric)",
        )
        command.add_argument(
            "--cutoff-mode",
            choices=CUTOFF_MODES,
            help="Pronunciation predictor (reflex) development cutoff calibration mode (default: fine-0.005)",
        )
        command.add_argument("--hidden", type=_positive, default=128)
        command.add_argument("--max-training-pairs", "--max-anchors", type=_positive)
    for command in (test, compare):
        command.add_argument("--output-dir", type=Path)
    fit.add_argument("train", type=Path)
    fit.add_argument("dev", type=Path, nargs="?")
    test.add_argument("test", type=Path)
    compare.add_argument("--data-dir", type=Path, default=wiktionary)
    compare.add_argument(
        "--locality-tag",
        "--tag",
        choices=tuple(LOCALITY_VARIETIES),
        action="append",
        help="Locality tags to compare (default: the 4 matched Option B cities xm, zz, sh, sz)",
    )
    for command in (rebuild, extract, validate, build, fit, test, compare):
        command.add_argument(
            "--dry-run",
            action="store_true",
            help="Print the run plan without writing files or calling models",
        )
    return parser


def _positive(value: str) -> int:
    """Convert a command-line value to an integer and reject nonpositive values."""
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("Must be a positive integer")
    return number


def _default_run_dir(method: Method, seed: int | None) -> Path:
    """Use a distinct default output path for each random assignment seed."""
    base = Path("runs") / method
    if method in candidate_baselines.RANDOM_CONTROLS:
        return base / f"seed-{42 if seed is None else seed}"
    return base


def _dry_run(args: argparse.Namespace) -> dict[str, object]:
    """Describe the selected command and its resolved run paths."""
    plan = {key: value for key, value in vars(args).items() if value is not None}
    if hasattr(args, "method"):
        run_dir = _default_run_dir(args.method, args.seed)
        if args.command in {"fit", "eval"}:
            plan["model_dir"] = args.model_dir or run_dir / "model"
        if args.command == "eval":
            plan["output_dir"] = args.output_dir or run_dir / args.test.stem
        elif args.command == "compare-localities":
            plan["output_dir"] = args.output_dir or run_dir / "localities"
            plan["locality_tag"] = args.locality_tag or list(MATCHED_LOCALITY_TAGS)
    return plan


def _compare(
    method: Method, args: argparse.Namespace, output_dir: Path
) -> list[LocalityComparisonRow]:
    """Run a method on the requested localities and return their comparison rows."""
    from sinitic.locality_benchmark import compare

    stateless = method in STATELESS
    tags = cast(list[LocalityTag] | None, args.locality_tag)
    return compare(
        args.data_dir,
        output_dir,
        fit=None if stateless else partial(_fit, method, args),
        load=partial(_predictor, method, seed=args.seed),
        needs_dev=method in NEEDS_DEV,
        tags=list(dict.fromkeys(tags or MATCHED_LOCALITY_TAGS)),
    )


def _fit(
    method: Method,
    args: argparse.Namespace,
    train_items: list[MonoItem],
    dev_items: list[LabeledPolyItem],
    model_dir: Path,
    _responses: Path | None,
) -> Mapping[str, object]:
    """Fit the selected method with the supplied inputs and return its training report."""
    seed = args.seed if args.seed is not None else 42
    if method == "copar":
        from sinitic.methods import copar

        return copar.fit(train_items, dev_items, model_dir)
    if method == "copar-multivariety":
        from sinitic.methods import copar_multivariety

        return copar_multivariety.fit(train_items, dev_items, model_dir)
    if method in {"forward", "bidirectional"}:
        from sinitic.methods import reflex

        return reflex.fit(
            train_items,
            dev_items,
            model_dir,
            bidirectional=method == "bidirectional",
            epochs=args.epochs or DEFAULT_REFLEX_EPOCHS,
            batch_size=args.batch_size or 128,
            hidden=args.hidden,
            max_training_pairs=args.max_training_pairs,
            seed=seed,
            phonetic_lambda=args.phonetic_lambda or 0.0,
            split_distance=args.split_distance,
            distance_metric=args.distance_metric,
            cutoff_mode=args.cutoff_mode or DEFAULT_CUTOFF_MODE,
        )
    raise ValueError(f"{method} has no fit stage")


def _emit_cli_manifest(
    *,
    command: Literal["fit", "eval", "compare-localities"],
    method: Method,
    args: argparse.Namespace,
    output_dir: Path,
    started_at: str,
    elapsed: float,
    input_paths: Mapping[str, Path | None],
    result: Mapping[str, object] | None,
    model_dir: Path | None = None,
) -> None:
    """Emit a unified RSG §12 run-manifest.json for CLI fit, eval, and compare-localities."""
    is_reflex = method in {"forward", "bidirectional"}
    seed = args.seed if args.seed is not None else 42
    phonetic_lambda = getattr(args, "phonetic_lambda", None)
    epochs = getattr(args, "epochs", None)
    cutoff_mode = getattr(args, "cutoff_mode", None)
    distance_metric = getattr(args, "distance_metric", None)
    if result is not None and isinstance(result, Mapping):
        if "distance_metric" in result:
            distance_metric = result["distance_metric"]
        if "cutoff_mode" in result:
            cutoff_mode = result["cutoff_mode"]
    if command == "eval" and model_dir is not None:
        fit_summary_path = model_dir / "fit-summary.json"
        if fit_summary_path.is_file():
            try:
                fit_summary = json.loads(fit_summary_path.read_text(encoding="utf-8"))
                distance_metric = fit_summary.get("distance_metric", distance_metric)
                cutoff_mode = fit_summary.get("cutoff_mode", cutoff_mode)
                fit_settings = fit_summary.get("settings", {})
                if isinstance(fit_settings, Mapping):
                    epochs = fit_settings.get("epochs_requested", epochs)
                    phonetic_lambda = fit_settings.get("phonetic_lambda", phonetic_lambda)
            except (OSError, ValueError):
                pass
    resolved_epochs = (epochs or DEFAULT_REFLEX_EPOCHS) if is_reflex and command != "eval" else epochs
    resolved_cutoff = (cutoff_mode or DEFAULT_CUTOFF_MODE) if is_reflex and command != "eval" else cutoff_mode
    resolved_lambda = (phonetic_lambda or 0.0) if is_reflex and command != "eval" else phonetic_lambda
    if command == "fit":
        split = "train+dev" if getattr(args, "dev", None) is not None else "train"
    elif command == "eval":
        split = "development" if args.test.stem == "dev" else args.test.stem
    else:
        split = "localities"
    variant = (
        f"lambda-{resolved_lambda:g}"
        if is_reflex and resolved_lambda is not None
        else "default"
    )
    settings: dict[str, object] = {
        "distance_metric": distance_metric,
        "cutoff_mode": resolved_cutoff,
        "epochs": resolved_epochs,
        "phonetic_lambda": resolved_lambda,
        "batch_size": getattr(args, "batch_size", None),
        "hidden": getattr(args, "hidden", None),
        "split_distance": getattr(args, "split_distance", False),
        "max_training_pairs": getattr(args, "max_training_pairs", None),
    }
    if command == "compare-localities":
        settings["locality_tags"] = list(
            dict.fromkeys(args.locality_tag or MATCHED_LOCALITY_TAGS)
        )
    output_digests = hash_directory_files(output_dir)
    artifacts = {rel: rel for rel in output_digests}
    manifest = build_run_manifest(
        run_id=f"{method}-{command}-{output_dir.name}",
        method=method,
        variant=variant,
        stage=command,
        split=split,
        status="completed",
        command=sys.argv,
        settings=settings,
        seeds={"seed": seed},
        started_at_utc=started_at,
        completed_at_utc=utc_now_iso(),
        elapsed_seconds=elapsed,
        input_sha256=hash_files(input_paths),
        output_sha256=output_digests,
        artifacts=artifacts,
    )
    write_run_manifest(output_dir, manifest)


def _predictor(
    method: Method,
    model_dir: Path,
    _output_dir: Path,
    _responses: Path | None,
    *,
    seed: int | None = None,
) -> Predictor:
    """Load a predictor from the named method and fitted model artifacts."""
    if method == "all-candidates":
        return candidate_baselines.all_candidates
    if method == "first-mc-per-target":
        return candidate_baselines.first_mc_per_target
    if method == "first-target-per-mc":
        return candidate_baselines.first_target_per_mc
    if method in candidate_baselines.RANDOM_CONTROLS:
        return partial(
            candidate_baselines.RANDOM_CONTROLS[method],
            seed=42 if seed is None else seed,
        )
    if method == "pick-one":
        from sinitic.methods import pick_one

        return pick_one.predict
    if method in {"copar", "copar-multivariety"}:
        from sinitic.methods import copar

        return copar.load(model_dir)
    if method in {"forward", "bidirectional"}:
        from sinitic.methods import reflex

        return reflex.load(model_dir, bidirectional=method == "bidirectional")
    raise ValueError(f"Unsupported method: {method}")


if __name__ == "__main__":
    main()
