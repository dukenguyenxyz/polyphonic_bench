"""Verify the distributed PolyphonicBench manifests and Wiktionary First-pair baseline offline."""

from __future__ import annotations

import json
from math import isclose
from pathlib import Path
from tempfile import TemporaryDirectory

from sinitic.data.io import file_hash
from sinitic.evaluation import evaluate
from sinitic.methods import pick_one

# Frozen reference scores for Wiktionary First-pair (pick_one) on datasets/wiktionary/test.csv.
WIKTIONARY_FIRST_PAIR_ITEMS = 1430
WIKTIONARY_FIRST_PAIR_REFERENCE_PCT: dict[str, float] = {
    "f1": 33.494081543182816,
    "exact": 20.20979020979021,
    "precision": 57.70392749244713,
    "recall": 23.59481161210624,
    "coverage": 46.29370629370629,
}


def check_digest(path: Path, expected: str) -> None:
    """Fail with the affected filename when a distributed file has changed."""
    if file_hash(path) != expected:
        raise ValueError(f"Checksum mismatch for {path}")


def verify_release(root: Path) -> None:
    """Verify repository manifests and replay Wiktionary First-pair (pick_one) offline."""
    wiktionary = root / "datasets" / "wiktionary"
    hashes = root / "datasets" / "checksums.txt"
    for line in hashes.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        expected, name = line.split("  ", 1)
        check_digest(root / name, expected)

    manifest = json.loads((wiktionary / "manifest.json").read_text(encoding="utf-8"))
    for name, expected in manifest["outputs"].items():
        check_digest(wiktionary / name, expected)

    with TemporaryDirectory() as output:
        scores = evaluate(pick_one.predict, wiktionary / "test.csv", Path(output))["overall"]
    if scores["evaluated_items"] != WIKTIONARY_FIRST_PAIR_ITEMS:
        raise ValueError("Wiktionary test item count differs from the frozen reference")
    for column, value in (
        ("f1", scores["f1"]),
        ("exact", scores["exact_item_set_accuracy"]),
        ("precision", scores["precision"]),
        ("recall", scores["recall"]),
        ("coverage", scores["item_coverage"]),
    ):
        reference = WIKTIONARY_FIRST_PAIR_REFERENCE_PCT[column]
        if not isclose(100 * value, reference, rel_tol=0, abs_tol=1e-12):
            raise ValueError(f"First-pair (pick_one) {column} differs from the frozen reference")
    print(
        f"Checksums verified. Wiktionary First-pair (pick_one): {scores['evaluated_items']} readings, "
        f"F1 {100 * scores['f1']:.2f}%, exact {100 * scores['exact_item_set_accuracy']:.2f}%."
    )


if __name__ == "__main__":
    verify_release(Path(__file__).resolve().parents[2])
