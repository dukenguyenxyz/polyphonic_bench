"""Export blind Liu-style questions and replay the replies against local references."""

import argparse
from collections import Counter
from collections.abc import Sequence
import hashlib
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import random
from typing import TypedDict

from sinitic.data.dataset import LabeledPolyItem, PolyItem, read_labeled_poly_items
from sinitic.data.io import file_hash, read_csv, write_csv
from sinitic.data.phonetic_normalization import normalize_modern_spelling
from sinitic.data.varieties import TARGET_VARIETIES
from sinitic.evaluation import PredictedLinks, divide, evaluate, link_metrics
from sinitic.methods.reverse_lookup_data import LETTERS, render_question

QUESTION_ORDER_SEED = 42
# Frozen v1 replay constants (pre-hygiene datasets/wiktionary/test.csv and seed-42 adapter).
V1_TEST_ITEMS = 1431
V1_REFERENCE_LINKS = 1620
V1_TEST_SHA256 = "d78b78c15d4a65bbb552d762eed0fffaa35e58d2869f9bc5b74e7d69dd0f0b92"
# Compatibility aliases retained for legacy v1 replay tests.
TEST_ITEMS = V1_TEST_ITEMS
REFERENCE_LINKS = V1_REFERENCE_LINKS
TEST_SHA256 = V1_TEST_SHA256
# Current Phase 1 (hygiene-rebuilt) datasets/wiktionary/dev.csv digest for dev-smoke exports.
DEV_SHA256 = "e33981a348f222ccb826a8500ae5a598b86490724047fe7207aef155399cb0cf"
SMOKE_PER_VARIETY = 4
ADAPTER_SHA256 = "5a6b4ca4b2aeea58e877fa0e14a0c4e283971845f2ec349da97c0aaef286fd43"
MODEL_REVISION = "b968826d9c46dd6066d109eabc6255188de91218"


def active_dataset_hashes(data_dir: Path | None = None) -> dict[str, str]:
    """Load current verified dataset SHA-256 digests from ``datasets/wiktionary/manifest.json``."""
    root = (
        data_dir
        if data_dir is not None
        else Path(__file__).resolve().parents[3] / "datasets/wiktionary"
    )
    manifest_path = root / "manifest.json"
    if manifest_path.is_file():
        outputs = json.loads(manifest_path.read_text(encoding="utf-8")).get("outputs", {})
        if "dev.csv" in outputs and "test.csv" in outputs:
            return {
                "dev.csv": str(outputs["dev.csv"]),
                "test.csv": str(outputs["test.csv"]),
            }
    return {"dev.csv": DEV_SHA256, "test.csv": V1_TEST_SHA256}


class Choice(TypedDict):
    """Carry the exact canonical response and corresponding indexed reading."""

    answer: str
    reading_number: str


class Question(TypedDict):
    """Keep one exact prompt and ordered choices on the scoring workstation."""

    item_id: str
    prompt: str
    prompt_sha256: str
    choices: list[Choice]
    display_collision: bool


def questions(items: Sequence[PolyItem]) -> list[Question]:
    """Render seeded single-choice prompts without characters or reference labels."""
    rows = []
    for item in items:
        candidates = sorted(item.candidate_mc_readings, key=lambda row: int(row.reading_number))
        if not candidates or len(candidates) > len(LETTERS) or any(
            not candidate.baxter.strip() for candidate in candidates
        ):
            raise ValueError(f"Unsupported candidate inventory for {item.item_id}")
        random.Random(QUESTION_ORDER_SEED + int(item.item_id[:12], 16)).shuffle(candidates)
        forms = [candidate.baxter.strip() for candidate in candidates]
        modern = normalize_modern_spelling(item.modern_spelling, item.variety)
        prompt = render_question(item.variety, modern, forms)
        rows.append(
            Question(
                item_id=item.item_id,
                prompt=prompt,
                prompt_sha256=hashlib.sha256(prompt.encode("utf-8")).hexdigest(),
                choices=[
                    Choice(answer=f"{letter}. {form}", reading_number=candidate.reading_number)
                    for letter, form, candidate in zip(LETTERS, forms, candidates)
                ],
                display_collision=len(forms) != len(set(forms)),
            )
        )
    if len({row["item_id"] for row in rows}) != len(rows):
        raise ValueError("Duplicate held-out item ID")
    return rows


def load_frozen_test(path: Path) -> list[LabeledPolyItem]:
    """Require the frozen pooled test bytes and the exact published denominators."""
    if hashlib.sha256(path.read_bytes()).hexdigest() != TEST_SHA256:
        raise ValueError(f"Frozen held-out test checksum mismatch: {path}")
    rows = read_labeled_poly_items(path)
    if (
        len(rows) != TEST_ITEMS
        or sum(len(row.reference_mc_reading_numbers) for row in rows) != REFERENCE_LINKS
    ):
        raise ValueError("Unexpected held-out item or reference-link count")
    return rows


def write_dev_smoke(source: Path, output: Path) -> None:
    """Write four rows per variety from the pinned development CSV only."""
    expected_dev = active_dataset_hashes(source.parent)["dev.csv"]
    if file_hash(source) not in {expected_dev, DEV_SHA256}:
        raise ValueError("Development smoke requires the frozen Variety-Level dev.csv")
    rows = read_csv(source)
    seen: Counter[str] = Counter()
    selected = []
    for row in rows:
        variety = row["variety"]
        if variety in TARGET_VARIETIES and seen[variety] < SMOKE_PER_VARIETY:
            selected.append(row)
            seen[variety] += 1
    if len(selected) != len(TARGET_VARIETIES) * SMOKE_PER_VARIETY:
        raise ValueError("Development smoke subset is incomplete")
    write_csv(output, tuple(rows[0]), selected)


def export_prompts(rows: Sequence[Question], output: Path) -> None:
    """Write prompt-only JSONL with stable IDs to a new upload file."""
    with output.open("x", encoding="utf-8") as stream:
        for row in rows:
            request = {
                "item_id": row["item_id"],
                "messages": [{"role": "user", "content": row["prompt"]}],
            }
            stream.write(json.dumps(request, ensure_ascii=False) + "\n")


def read_replies(path: Path) -> dict[str, dict[str, object]]:
    """Read one saved reply per item, rejecting duplicate item IDs."""
    replies = {}
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            row = json.loads(line)
            item_id = row["item_id"]
            if not isinstance(item_id, str) or item_id in replies:
                raise ValueError(f"Bad or duplicate reply item ID {item_id!r} in {path}")
            replies[item_id] = row
    return replies


def decode(
    rows: Sequence[Question], replies: dict[str, dict[str, object]]
) -> tuple[PredictedLinks, dict[str, str]]:
    """Map exact untruncated single choices to one link and record other outcomes."""
    predictions: PredictedLinks = {}
    outcomes = {}
    expected_ids = {row["item_id"] for row in rows}
    if expected_ids != replies.keys():
        missing = len(expected_ids - replies.keys())
        unexpected = len(replies.keys() - expected_ids)
        raise ValueError(f"Reply coverage mismatch: {missing} missing, {unexpected} unexpected")
    for row in rows:
        item_id = row["item_id"]
        reply = replies[item_id]
        if reply.get("prompt_sha256") != row["prompt_sha256"]:
            raise ValueError(f"Prompt digest mismatch for {item_id}")
        finish = reply.get("finish_reason")
        answer = reply.get("response")
        options = {choice["answer"]: choice["reading_number"] for choice in row["choices"]}
        if finish == "length":
            outcomes[item_id] = "truncated"
        elif isinstance(answer, str) and finish == "stop" and answer.strip() in options:
            predictions[item_id] = {options[answer.strip()]}
            outcomes[item_id] = "selected"
        else:
            outcomes[item_id] = "invalid"
    return predictions, outcomes


def score(
    split: Path, reply_path: Path, completion: Path, output: Path, *, frozen: bool,
    smoke_dev: bool = False,
) -> None:
    """Require completed inference, then replay all responses against local references."""
    labeled = load_frozen_test(split) if frozen else read_labeled_poly_items(split)
    manifest = json.loads(completion.read_bytes())
    actual_digest = hashlib.sha256(reply_path.read_bytes()).hexdigest()
    if (
        manifest.get("items") != len(labeled)
        or manifest.get("model_revision") != MODEL_REVISION
        or manifest.get("replies_sha256") != actual_digest
        or (manifest.get("smoke") is True) != smoke_dev
        or (not frozen and manifest.get("schema_version") != 1)
        or not manifest.get("adapter_sha256")
        or (frozen and manifest.get("adapter_sha256") != ADAPTER_SHA256)
    ):
        raise ValueError("Completion manifest does not match the split, adapter or reply bytes")
    queries = questions([row.item for row in labeled])
    predictions, outcomes = decode(queries, read_replies(reply_path))
    output.mkdir(parents=True, exist_ok=False)

    def predict(items: list[PolyItem]) -> PredictedLinks:
        """Return the saved held-out predictions for exactly the given items."""
        if [item.item_id for item in items] != [query["item_id"] for query in queries]:
            raise ValueError("Evaluator item order or identity changed during replay")
        return predictions

    results = evaluate(predict, split, output)
    single = {
        row.item.item_id: row.reference_mc_reading_numbers
        for row in labeled if len(row.reference_mc_reading_numbers) == 1
    }
    multi = {
        row.item.item_id: row.reference_mc_reading_numbers
        for row in labeled if len(row.reference_mc_reading_numbers) > 1
    }
    counts = Counter(outcomes.values())
    supplemental = {
        "split": split.stem,
        "question_order_seed": QUESTION_ORDER_SEED,
        "adapter_sha256": manifest["adapter_sha256"],
        "model_revision": MODEL_REVISION,
        "training_seed": manifest.get("training_seed", 42 if frozen else None),
        "evaluated_items": len(queries),
        "reference_links": len(single) + sum(len(links) for links in multi.values()),
        "single_reference_items": len(single),
        "single_reference_accuracy": divide(link_metrics(single, predictions)["true_positive"], len(single)),
        "multi_reference_items": len(multi),
        "multi_reference_link_recall": link_metrics(multi, predictions)["recall"],
        "display_collision_items": sum(row["display_collision"] for row in queries),
        "outcomes": {name: counts[name] for name in ("selected", "invalid", "truncated")},
        "invalid_answer_rate": divide(counts["invalid"], len(queries)),
        "abstention_rate": divide(len(queries) - counts["selected"], len(queries)),
        "input_sha256": {
            path.name: hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (split, reply_path)
        },
    }
    if smoke_dev:
        supplemental["smoke"] = True
    (output / "supplemental.json").write_text(
        json.dumps(supplemental, indent=2) + "\n", encoding="utf-8"
    )
    print(json.dumps({"metrics": results["overall"], **supplemental}, indent=2))


def main() -> None:
    """Parse an offline export or scoring command on a prepared split."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="action", required=True)
    export = commands.add_parser("export")
    export.add_argument("heldout_csv", type=Path)
    export.add_argument("output", type=Path)
    export_mode = export.add_mutually_exclusive_group()
    export_mode.add_argument("--frozen", action="store_true",
                        help="Verify the published Variety-Level Benchmark test checksum")
    export_mode.add_argument("--smoke-dev", action="store_true",
                             help="Export a tiny blind subset from the frozen development set")
    evaluate_saved = commands.add_parser("score")
    evaluate_saved.add_argument("heldout_csv", type=Path)
    evaluate_saved.add_argument("replies", type=Path)
    evaluate_saved.add_argument("completion", type=Path)
    evaluate_saved.add_argument("output", type=Path)
    score_mode = evaluate_saved.add_mutually_exclusive_group()
    score_mode.add_argument("--frozen", action="store_true",
                                help="Require the published test and seed-42 adapter checksums")
    score_mode.add_argument("--smoke-dev", action="store_true",
                            help="Allow a smoke manifest on the pinned development subset only")
    args = parser.parse_args()
    if args.smoke_dev:
        with TemporaryDirectory() as work:
            subset = Path(work) / "dev-smoke.csv"
            write_dev_smoke(args.heldout_csv, subset)
            if args.action == "export":
                rows = read_labeled_poly_items(subset)
                export_prompts(questions([row.item for row in rows]), args.output)
            else:
                score(subset, args.replies, args.completion, args.output, frozen=False, smoke_dev=True)
        return
    if args.action == "export":
        labeled = (
            load_frozen_test(args.heldout_csv) if args.frozen else read_labeled_poly_items(args.heldout_csv)
        )
        export_prompts(questions([row.item for row in labeled]), args.output)
    else:
        score(args.heldout_csv, args.replies, args.completion, args.output, frozen=args.frozen)


if __name__ == "__main__":
    main()
