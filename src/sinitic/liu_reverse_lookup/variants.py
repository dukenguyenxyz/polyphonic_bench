"""Prepare and replay matched JSON-list polyphonic supervision ablation experiments."""

from __future__ import annotations

import argparse
import csv
import gzip
import json
import unicodedata
from collections import Counter, defaultdict
from collections.abc import Sequence
from pathlib import Path
from statistics import mean, stdev
from tempfile import TemporaryDirectory

from sinitic.liu_reverse_lookup.run import MATCHED_MAX_NEW_TOKENS, MATCHED_PROTOCOL
from sinitic.liu_reverse_lookup.score import (
    ADAPTER_SHA256,
    DEV_SHA256,
    MODEL_REVISION,
    QUESTION_ORDER_SEED,
    TEST_SHA256,
    V1_TEST_SHA256,
    Question,
    active_dataset_hashes,
    decode,
    export_prompts,
    questions,
    read_replies,
)
from sinitic.data.dataset import LabeledPolyItem, PolyItem, read_labeled_poly_items
from sinitic.data.io import file_hash, read_csv, read_jsonl, sha256_text, write_csv, write_json, write_jsonl
from sinitic.data.modern_ipa import HOKKIEN, modern_ipa
from sinitic.data.reading_forms import parse_reading_forms
from sinitic.data.validate_source import read_source
from sinitic.data.varieties import TARGET_VARIETIES, Variety
from sinitic.evaluation import PredictedLinks, divide, evaluate, link_metrics

IPA_PROTOCOL = "verified-segmental-ipa-v1"
SOURCE_SHA256 = "992fb8f9368bdab9c7cd85b82539998532430c0951d9b2668861e2691ced9224"
AUDIT_SHA256 = "1f57a04780873ce760d3d4449c2b1f836347c2e2b15ebda52379b12135d1c05c"
METRICS = ("precision", "recall", "f1", "exact_item_set_accuracy", "item_coverage")
MATCHED_ARMS = ("single", "multi")
IPA_ARMS = ("romanization", "ipa")


def verify_input(path: Path, expected: str) -> None:
    """Require the local frozen input before writing any artifacts."""
    if file_hash(path) != expected:
        raise ValueError(f"Input checksum mismatch: {path}")


def paired_question(item: PolyItem, *, json_list: bool) -> Question | None:
    """Build one blind prompt or exclude a question with unsupported options."""
    options = item.candidate_mc_readings
    if not options or len(options) > 26 or any(not entry.baxter.strip() for entry in options):
        return None
    row, = questions([item])
    if row["display_collision"]:
        return None
    if json_list:
        first, _, *choices = row["prompt"].splitlines()
        prompt = "\n".join([
            first.replace("哪個", "哪些"),
            '只輸出相符選項字母的 JSON 陣列，例如 ["A","C"]。若無相符選項，輸出 []。',
            *choices,
        ])
        row.update(prompt=prompt, prompt_sha256=sha256_text(prompt))
    return row


def labels(row: Question) -> dict[str, str]:
    """Map each displayed letter to the indexed MC reading it represents."""
    return {choice["answer"][0]: choice["reading_number"] for choice in row["choices"]}


def content_key(row: Question) -> tuple[str, tuple[str, ...]]:
    """Identify identical question content independently of displayed letter order."""
    options = tuple(sorted(choice["answer"].partition(". ")[2] for choice in row["choices"]))
    return row["prompt"].splitlines()[0], options


def character_folds(rows: Sequence[LabeledPolyItem]) -> tuple[set[str], set[str]]:
    """Freeze 80:20 fitting/tuning cohorts by the hash of the written character."""
    characters = sorted(
        {row.item.character for row in rows},
        key=lambda character: (sha256_text(f"task7-split:42:{character}"), character),
    )
    boundary = len(characters) * 4 // 5
    return set(characters[:boundary]), set(characters[boundary:])


def write_pairs(
    output: Path, split: Path, protocol: str, arms: dict[str, list[Question]],
    details: dict[str, object],
) -> None:
    """Write GPU-safe prompt pairs and keep their candidate-to-reading keys locally."""
    sequences = [[(row["item_id"], row["choices"]) for row in rows] for rows in arms.values()]
    if not sequences[0] or any(seq != sequences[0] for seq in sequences[1:]):
        raise ValueError("Prompt arms must cover identical nonempty item and candidate sequences")
    output.mkdir(parents=True, exist_ok=False)
    blind = output / "blind"
    blind.mkdir()
    artifacts = {}
    for arm, rows in arms.items():
        key = output / f"key-{arm}.jsonl"
        upload = blind / f"{arm}.jsonl"
        write_jsonl(key, rows)
        export_prompts(rows, upload)
        artifacts[arm] = {"key_sha256": file_hash(key), "prompts_sha256": file_hash(upload)}
    write_json(output / "design.json", {
        "schema_version": 1,
        "split_sha256": file_hash(split),
        "protocol": protocol,
        "question_order_seed": QUESTION_ORDER_SEED,
        "items": len(sequences[0]),
        "artifacts": artifacts,
        **details,
    })


def prepare_matched_dev(dev: Path, output: Path) -> None:
    """Prepare identical fit/validation questions with singleton or full JSON labels."""
    expected_dev = active_dataset_hashes(dev.parent)["dev.csv"]
    verify_input(dev, expected_dev)
    rows = read_labeled_poly_items(dev)
    fit, _ = character_folds(rows)
    known: dict[str, list[tuple[Question, list[str], list[str], str]]] = {
        "train": [], "validation": [],
    }
    counts: dict[str, Counter[str]] = {fold: Counter() for fold in known}
    excluded: Counter[str] = Counter()
    for labeled in rows:
        fold = "train" if labeled.item.character in fit else "validation"
        row = paired_question(labeled.item, json_list=True)
        if row is None:
            excluded[fold] += 1
            continue
        index = labels(row)
        refs = labeled.reference_mc_reading_numbers
        if not refs or not refs <= set(index.values()):
            raise ValueError(f"Reference outside displayed inventory: {row['item_id']}")
        full = [letter for letter, number in index.items() if number in refs]
        # Choose on reference entry IDs, before mapping to displayed letter order.
        chosen = min(refs, key=lambda mc: sha256_text(f"task7-single:42:{row['item_id']}:{mc}"))
        single = [letter for letter, number in index.items() if number == chosen]
        known[fold].append((row, single, full, labeled.item.character))

    tuning_content = {content_key(row) for row, *_ in known["validation"]}
    train_before = len(known["train"])
    known["train"] = [entry for entry in known["train"] if content_key(entry[0]) not in tuning_content]
    variety_by_item = {entry.item.item_id: entry.item.variety for entry in rows}
    for fold, entries in known.items():
        for row, _, gold, _ in entries:
            stratum = "single-link" if len(gold) == 1 else "multi-link"
            counts[fold][f"{variety_by_item[row['item_id']]}/{stratum}"] += 1

    required = {f"{variety}/{group}" for variety in TARGET_VARIETIES
                for group in ("single-link", "multi-link")}
    if any(set(count) != required for count in counts.values()):
        raise ValueError("At least one variety/reference-count stratum missing from fit or validation")
    hashes = {
        fold: sha256_text(json.dumps([row["prompt"] for row, *_ in qs],
                                     ensure_ascii=False, separators=(",", ":")))
        for fold, qs in known.items()
    }
    output.mkdir(parents=True, exist_ok=False)
    for arm in MATCHED_ARMS:
        dest = output / "training" / arm
        for fold, qs in known.items():
            write_jsonl(dest / f"{fold}.jsonl", (
                {"messages": [
                    {"role": "user", "content": row["prompt"]},
                    {"role": "assistant", "content": json.dumps(single if arm == "single" else full,
                                                               separators=(",", ":"))},
                ]}
                for row, single, full, _ in qs
            ))
        write_json(dest / "summary.json", {
            "schema_version": 2,
            "protocol": MATCHED_PROTOCOL,
            "arm": arm,
            "seed": 42,
            "source_sha256": expected_dev,
            "counts_by_fold": {fold: len(qs) for fold, qs in known.items()},
            "questions_sha256": hashes,
            "output_sha256": {f"{fold}.jsonl": file_hash(dest / f"{fold}.jsonl") for fold in known},
        })
    eval_rows = [row for row, *_ in known["validation"]]
    write_pairs(output / "pilot", dev, MATCHED_PROTOCOL, dict.fromkeys(MATCHED_ARMS, eval_rows), {
        "stage": "development-pilot",
        "questions_sha256": hashes,
        "counts_by_fold_and_stratum": counts,
        "characters_by_fold": {fold: len({char for _, _, _, char in qs}) for fold, qs in known.items()},
        "excluded_prompt_rows_by_fold": dict(excluded),
        "fit_questions_removed_for_tuning_content_overlap": train_before - len(known["train"]),
    })


def prepare_matched_test(test: Path, pilot: Path, output: Path, *, frozen: bool = False) -> None:
    """Export confirmation prompts separately from fitting after a development decision."""
    expected_hashes = active_dataset_hashes(test.parent)
    expected_test = V1_TEST_SHA256 if frozen else expected_hashes["test.csv"]
    verify_input(test, expected_test)
    record = json.loads((pilot / "design.json").read_bytes())
    valid_dev_digests = {expected_hashes["dev.csv"], DEV_SHA256}
    if record["protocol"] != MATCHED_PROTOCOL or record["split_sha256"] not in valid_dev_digests:
        raise ValueError("Use a matched pilot design from the frozen development set")
    items = [row.item for row in read_labeled_poly_items(test)]
    prompts = [row for item in items if (row := paired_question(item, json_list=True)) is not None]
    if len(prompts) != len(items):
        raise ValueError("The confirmation cohort contains unsupported questions")
    overlap_ids: list[str] = []
    train_jsonl = pilot.parent / "training" / "multi" / "train.jsonl"
    if train_jsonl.is_file():
        trained_keys: set[tuple[str, tuple[str, ...]]] = set()
        for entry in read_jsonl(train_jsonl):
            prompt_text = entry["messages"][0]["content"]
            lines = prompt_text.splitlines()
            options = tuple(sorted(line.partition(". ")[2] for line in lines[2:] if ". " in line))
            trained_keys.add((lines[0], options))
        overlap_ids = [row["item_id"] for row in prompts if content_key(row) in trained_keys]
    write_pairs(output, test, MATCHED_PROTOCOL, dict.fromkeys(MATCHED_ARMS, prompts), {
        "stage": "confirmation",
        "questions_sha256": record["questions_sha256"],
        "pilot_design_sha256": file_hash(pilot / "design.json"),
        "overlap_items": len(overlap_ids),
    })
    write_json(output / "overlap.json", {"ids": overlap_ids})


def score_non_overlapping(
    split_csv: Path,
    links: PredictedLinks,
    overlap_ids: set[str],
    output_dir: Path,
    summary_path: Path,
) -> dict[str, object]:
    """Evaluate predictions on the filtered cohort excluding direct-supervision overlap IDs."""
    raw_rows = read_csv(split_csv)
    all_ids = {row["item_id"] for row in raw_rows}
    unknown = overlap_ids - all_ids
    if unknown:
        raise ValueError(f"Overlap IDs missing from {split_csv}: {sorted(unknown)[:5]}")
    filtered_rows = [row for row in raw_rows if row["item_id"] not in overlap_ids]
    if not filtered_rows:
        raise ValueError(f"Filtering overlap removed every row from {split_csv}")
    with TemporaryDirectory() as temp:
        filtered_csv = Path(temp) / split_csv.name
        write_csv(filtered_csv, tuple(raw_rows[0]), filtered_rows)
        report = evaluate(lambda items: links, filtered_csv, output_dir)
    payload: dict[str, object] = {
        "schema_version": 1,
        "full_items": len(raw_rows),
        "overlap_excluded_items": len(overlap_ids),
        "non_overlapping_items": len(filtered_rows),
        "overlap_ids_sha256": sha256_text(
            json.dumps(sorted(overlap_ids), separators=(",", ":"))
        ),
        "metrics": report,
    }
    write_json(summary_path, payload)
    return payload


def explicit_tags(source: Path) -> dict[tuple[str, Variety, str], set[str]]:
    """Index raw source tags and retain a marker for any untagged attestation."""
    result: defaultdict[tuple[str, Variety, str], set[str]] = defaultdict(set)
    for entry in read_source(source):
        for group in entry["pronunciation_groups"]:
            for variety in ("southern_min_hokkien", "northern_wu"):
                for parsed in parse_reading_forms(group["readings"].get(variety, ""), variety):
                    key = entry["character"], variety, parsed.modern_spelling
                    result[key].update(parsed.region_tags or ("",))
    return result


def audited_ipa(audit: Path) -> dict[tuple[str, str, str, str], str]:
    """Index segment strings which matched the frozen source Lua audit."""
    with gzip.open(audit, "rt", encoding="utf-8", newline="") as stream:
        return {
            (row["variety"], row["spelling"], row["source_tag"], row["lect"]): row["lua_segments"]
            for row in csv.DictReader(stream) if row["result"] == "match"
        }


def ipa_row(
    item: PolyItem, tags_by_item: dict[tuple[str, Variety, str], set[str]],
    matches: dict[tuple[str, str, str, str], str],
) -> tuple[str, str] | str:
    """Return confirmed locality and audited segmental IPA, or an exclusion reason."""
    if item.variety in ("mandarin", "cantonese"):
        tag = ""
    else:
        tags = tags_by_item.get((item.character, item.variety, item.modern_spelling), set())
        if len(tags) != 1 or "" in tags:
            return "missing-or-ambiguous-source-tag"
        tag, = tags
        if item.variety == "southern_min_hokkien" and len(HOKKIEN.get(tag, ())) != 1:
            return "source-tag-does-not-confirm-one-lect"
    candidates = modern_ipa(item.modern_spelling, item.variety, tag)
    if len(candidates) != 1:
        return "no-unique-ipa-realization"
    (lect, components), = candidates.items()
    segmental = components.onset + components.rhyme
    recorded = matches.get((item.variety, item.modern_spelling, tag, lect))
    if not recorded or unicodedata.normalize("NFC", segmental) != unicodedata.normalize("NFC", recorded):
        return "segmental-ipa-unverified"
    display = {
        "mandarin": "Standard/Beijing Mandarin",
        "cantonese": "Standard Cantonese (Guangzhou/Hong Kong field)",
    }.get(item.variety, lect)
    return display, segmental


def prepare_ipa(
    split: Path, source: Path, audit: Path, output: Path, *, test: bool,
    pilot_per_variety: int | None,
) -> None:
    """RETIRED 1-seed pilot (FC-12): build paired prompts differing by one audited IPA line."""
    if pilot_per_variety is not None and (test or pilot_per_variety < 1):
        raise ValueError("A pilot size is available only for development and must be positive")
    verify_input(split, TEST_SHA256 if test else DEV_SHA256)
    verify_input(source, SOURCE_SHA256)
    verify_input(audit, AUDIT_SHA256)
    tags = explicit_tags(source)
    matches = audited_ipa(audit)
    commons: list[Question] = []
    enriched: list[Question] = []
    coverage: dict[Variety, Counter[str]] = {variety: Counter() for variety in TARGET_VARIETIES}
    for labeled in read_labeled_poly_items(split):
        item = labeled.item
        count = coverage[item.variety]
        count["items"] += 1
        question = paired_question(item, json_list=False)
        if question is None:
            count["unsupported-options"] += 1
            continue
        verified = ipa_row(item, tags, matches)
        if isinstance(verified, str):
            count[verified] += 1
            continue
        count["covered"] += 1
        if pilot_per_variety is not None and count["exported"] >= pilot_per_variety:
            continue
        count["exported"] += 1
        locality, ipa = verified
        common = f"Locality: {locality}\n{question['prompt']}"
        appended = f"{common}\nModern segmental IPA: [{ipa}]"
        commons.append({**question, "prompt": common, "prompt_sha256": sha256_text(common)})
        enriched.append({**question, "prompt": appended, "prompt_sha256": sha256_text(appended)})
    write_pairs(output, split, IPA_PROTOCOL, dict(zip(IPA_ARMS, (commons, enriched))), {
        "stage": "confirmation" if test else "development-pilot",
        "source_sha256": file_hash(source),
        "lua_audit_sha256": file_hash(audit),
        "coverage_by_variety": coverage,
        "pilot_per_variety": pilot_per_variety,
    })


def decode_matched(
    rows: Sequence[Question], replies: dict[str, dict[str, object]], *, single: bool,
) -> tuple[PredictedLinks, PredictedLinks, dict[str, str]]:
    """Decode strict answer lists and derive a one-link copy using displayed order."""
    if {row["item_id"] for row in rows} != replies.keys():
        raise ValueError("Reply coverage mismatch")
    links: PredictedLinks = {}
    capped: PredictedLinks = {}
    outcomes = {}
    for row in rows:
        item = row["item_id"]
        reply = replies[item]
        if reply.get("prompt_sha256") != row["prompt_sha256"]:
            raise ValueError(f"Prompt digest mismatch: {item}")
        status = reply.get("finish_reason")
        if status == "length":
            outcomes[item] = "truncated"
            continue
        if status != "stop" or not isinstance(reply.get("response"), str):
            outcomes[item] = "invalid-finish"
            continue
        try:
            answer = json.loads(reply["response"])
        except ValueError:
            outcomes[item] = "invalid-json"
            continue
        options = labels(row)
        if not isinstance(answer, list) or any(not isinstance(letter, str) for letter in answer):
            outcomes[item] = "invalid-list"
        elif any(letter not in options for letter in answer):
            outcomes[item] = "unknown-option"
        elif len(answer) != len(set(answer)):
            outcomes[item] = "duplicate-option"
        elif single and len(answer) > 1:
            outcomes[item] = "too-many-options"
        elif not answer:
            outcomes[item] = "empty-set"
        else:
            chosen = set(answer)
            links[item] = {options[letter] for letter in chosen}
            capped[item] = {next(number for letter, number in options.items() if letter in chosen)}
            outcomes[item] = "selected"
    return links, capped, outcomes


def score_strata(
    rows: Sequence[LabeledPolyItem], links: PredictedLinks, outcomes: dict[str, str],
) -> dict[str, object]:
    """Score all items and both reference-link strata with shared link metrics."""
    strata = {
        "overall": rows,
        "single-link": [row for row in rows if len(row.reference_mc_reading_numbers) == 1],
        "multi-link": [row for row in rows if len(row.reference_mc_reading_numbers) > 1],
    }
    result = {}
    for name, group in strata.items():
        refs = {row.item.item_id: row.reference_mc_reading_numbers for row in group}
        result[name] = {
            **link_metrics(refs, links),
            "items": len(refs),
            "exact_item_set_accuracy": divide(sum(v == links.get(k, set()) for k, v in refs.items()), len(refs)),
            "item_coverage": divide(sum(bool(links.get(k)) for k in refs), len(refs)),
            "outcomes": dict(Counter(outcomes[k] for k in refs)),
        }
    return result


def replay(bundle: Path, split: Path, first: Path, second: Path, output: Path) -> None:
    """Validate paired reply manifests and write common-cohort metrics without retraining."""
    design = json.loads((bundle / "design.json").read_bytes())
    verify_input(split, design["split_sha256"])
    protocol = design["protocol"]
    if design["schema_version"] != 1 or protocol not in (MATCHED_PROTOCOL, IPA_PROTOCOL):
        raise ValueError("Unsupported design manifest")
    arms = MATCHED_ARMS if protocol == MATCHED_PROTOCOL else IPA_ARMS
    keys: dict[str, list[Question]] = {}
    manifests = {}
    decoded = {}
    for arm, run in zip(arms, (first, second)):
        key = bundle / f"key-{arm}.jsonl"
        blind = bundle / "blind" / f"{arm}.jsonl"
        verify_input(key, design["artifacts"][arm]["key_sha256"])
        verify_input(blind, design["artifacts"][arm]["prompts_sha256"])
        keys[arm] = read_jsonl(key)
        manifest = json.loads((run / "completed.json").read_bytes())
        reply = run / "replies.jsonl"
        verify_input(reply, manifest["replies_sha256"])
        if (
            manifest.get("schema_version") != 1
            or manifest.get("model_revision") != MODEL_REVISION
            or manifest.get("smoke") is not False
            or manifest.get("items") != design["items"]
            or type(manifest.get("training_seed")) is not int
            or not manifest.get("adapter_sha256")
            or manifest.get("prompts_sha256") != file_hash(blind)
        ):
            raise ValueError(f"Reply manifest does not match the admitted prompt arm: {run}")
        replies = read_replies(reply)
        if protocol == MATCHED_PROTOCOL:
            if (manifest.get("protocol") != MATCHED_PROTOCOL or manifest.get("arm") != arm
                    or manifest.get("max_new_tokens") != MATCHED_MAX_NEW_TOKENS
                    or manifest.get("shuffle_seed") != 42
                    or manifest.get("questions_sha256") != design["questions_sha256"]):
                raise ValueError(f"Adapter manifest does not match the fitted experiment: {run}")
            links, capped, outcomes = decode_matched(keys[arm], replies, single=arm == "single")
            decoded[arm] = links, outcomes
            if arm == "multi":
                decoded["multi-capped-at-one"] = capped, outcomes
        else:
            if (manifest["adapter_sha256"] != ADAPTER_SHA256 or manifest.get("protocol")
                    or manifest["training_seed"] != 42):
                raise ValueError("IPA comparison requires the frozen original single-choice adapter")
            decoded[arm] = decode(keys[arm], replies)
        manifests[arm] = manifest
    if manifests[arms[0]]["training_seed"] != manifests[arms[1]]["training_seed"]:
        raise ValueError("Run pair uses different seeds")
    if manifests[arms[0]].get("runner_sha256") != manifests[arms[1]].get("runner_sha256"):
        raise ValueError("Run pair uses different inference code")
    first_keys, second_keys = (keys[arm] for arm in arms)
    if ([(row["item_id"], row["choices"]) for row in first_keys]
            != [(row["item_id"], row["choices"]) for row in second_keys]):
        raise ValueError("Arms differ in item or candidate order")
    for one, two in zip(first_keys, second_keys, strict=True):
        shared = one["prompt"] == two["prompt"]
        if protocol == IPA_PROTOCOL:
            prefix = f"{one['prompt']}\nModern segmental IPA: ["
            shared = two["prompt"].startswith(prefix) and bool(two["prompt"][len(prefix):-1])
            shared = shared and two["prompt"].endswith("]") and "\n" not in two["prompt"][len(prefix):]
        if not shared:
            raise ValueError(f"Unexpected prompt difference: {one['item_id']}")

    ids = {row["item_id"] for row in first_keys}
    csv_rows = [row for row in read_csv(split) if row["item_id"] in ids]
    if len(csv_rows) != len(ids) or {row["item_id"] for row in csv_rows} != ids:
        raise ValueError("Prompt IDs do not match the frozen evaluation subset")
    output.mkdir(parents=True, exist_ok=False)
    results = {}
    by_variety = {}
    with TemporaryDirectory() as temp:
        subset = Path(temp) / split.name
        write_csv(subset, tuple(csv_rows[0]), csv_rows)
        rows = read_labeled_poly_items(subset)
        for arm, (links, outcomes) in decoded.items():
            def predict(items: list[PolyItem], *, links: PredictedLinks = links) -> PredictedLinks:
                """Return the validated blind link set for the unchanged subset."""
                if {item.item_id for item in items} != ids:
                    raise ValueError("Evaluation changed the matched cohort")
                return links

            report = evaluate(predict, subset, output / arm)
            by_variety[arm] = report["by_variety"]
            write_jsonl(output / arm / "outcomes.jsonl",
                        ({"item_id": row.item.item_id, "status": outcomes[row.item.item_id]} for row in rows))
            results[arm] = score_strata(rows, links, outcomes)
    pairs = (
        (("multi", "single"), ("multi", "multi-capped-at-one"))
        if protocol == MATCHED_PROTOCOL else (("ipa", "romanization"),)
    )
    deltas = {
        f"{arm}-minus-{baseline}": {
            stratum: {key: scores[key] - results[baseline][stratum][key] for key in METRICS}
            for stratum, scores in results[arm].items()
        }
        for arm, baseline in pairs
    }
    non_overlapping: dict[str, object] = {}
    overlap_path = bundle / "overlap.json"
    if protocol == MATCHED_PROTOCOL and overlap_path.is_file():
        overlap_ids = set(json.loads(overlap_path.read_text(encoding="utf-8")).get("ids", ()))
        for arm, (links, _outcomes) in decoded.items():
            non_overlapping[arm] = score_non_overlapping(
                split,
                links,
                overlap_ids,
                output / arm / "non-overlapping",
                output / arm / "non-overlapping-summary.json",
            )
    write_json(output / "comparison.json", {
        "schema_version": 1, "protocol": protocol, "stage": design["stage"],
        "design_sha256": file_hash(bundle / "design.json"), "split_sha256": design["split_sha256"],
        "training_seed": manifests[arms[0]]["training_seed"],
        "variant_manifests": manifests, "coverage_by_variety": design.get("coverage_by_variety"),
        "scores": results, "by_variety": by_variety, "paired_differences": deltas,
        "non_overlapping": non_overlapping,
    })


def aggregate_matched(comparisons: Sequence[Path], output: Path) -> None:
    """Summarize the exact three confirmation seeds, including within-seed deltas."""
    if output.exists():
        raise FileExistsError(output)
    seeds = (42, 43, 44)
    arms = (*MATCHED_ARMS, "multi-capped-at-one")
    strata = ("overall", "single-link", "multi-link")
    deltas = (("multi", "single"), ("multi", "multi-capped-at-one"))
    by_seed = {}
    cohort = None
    valid_test_digests = {active_dataset_hashes()["test.csv"], V1_TEST_SHA256}
    for path in comparisons:
        report = json.loads(path.read_bytes())
        seed = report.get("training_seed")
        if seed not in seeds or seed in by_seed or (
            report.get("schema_version") != 1 or report.get("protocol") != MATCHED_PROTOCOL
            or report.get("stage") != "confirmation"
            or report.get("split_sha256") not in valid_test_digests
            or not report.get("design_sha256") or set(report.get("scores", ())) != set(arms)
            or set(report.get("variant_manifests", ())) != set(MATCHED_ARMS)
        ):
            raise ValueError(f"Duplicate seed or incompatible Task 7 confirmation report: {path}")
        manifests = report["variant_manifests"]
        for arm in MATCHED_ARMS:
            manifest = manifests[arm]
            if (
                manifest.get("arm") != arm or manifest.get("training_seed") != seed
                or manifest.get("protocol") != MATCHED_PROTOCOL or not manifest.get("prompts_sha256")
                or manifest.get("max_new_tokens") != MATCHED_MAX_NEW_TOKENS
                or manifest.get("model_revision") != MODEL_REVISION or not manifest.get("questions_sha256")
                or manifest.get("smoke") is not False or manifest.get("shuffle_seed") != 42
            ):
                raise ValueError(f"Mismatched confirmation arm {arm}: {path}")
        if (manifests["single"]["prompts_sha256"] != manifests["multi"]["prompts_sha256"]
                or manifests["single"]["questions_sha256"] != manifests["multi"]["questions_sha256"]):
            raise ValueError(f"Comparison arms used different prompts: {path}")
        key = (report["design_sha256"], manifests["single"]["prompts_sha256"],
               manifests["single"]["questions_sha256"])
        if cohort is not None and key != cohort:
            raise ValueError(f"Different confirmation design or prompt cohorts: {path}")
        cohort = key
        by_seed[seed] = report["scores"]

    if set(by_seed) != set(seeds):
        raise ValueError("Task 7 aggregation requires exactly seeds 42, 43, and 44")
    results = []
    for label, arm, baseline in (
        *((arm, arm, None) for arm in arms),
        *((f"{arm}-minus-{base}", arm, base) for arm, base in deltas),
    ):
        for stratum in strata:
            per_seed = {
                seed: {
                    metric: by_seed[seed][arm][stratum][metric]
                    - (by_seed[seed][baseline][stratum][metric] if baseline else 0)
                    for metric in METRICS
                }
                for seed in seeds
            }
            base = {"comparison": label, "stratum": stratum, "design_sha256": cohort[0]}
            results.extend({**base, "statistic": "seed", "seed": seed, **scores}
                           for seed, scores in per_seed.items())
            for statistic, summarize in (("mean", mean), ("sample-sd", stdev)):
                results.append({
                    **base, "statistic": statistic, "seed": "",
                    **{metric: summarize(row[metric] for row in per_seed.values())
                       for metric in METRICS},
                })
    write_csv(output, tuple(results[0]), results)


def main() -> None:
    """Dispatch local preparation and paired scoring."""
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    dev = commands.add_parser("matched-dev")
    dev.add_argument("dev", type=Path)
    dev.add_argument("output", type=Path)
    test = commands.add_parser("matched-test")
    test.add_argument("test", type=Path)
    test.add_argument("pilot", type=Path)
    test.add_argument("output", type=Path)
    ipa = commands.add_parser("ipa")
    ipa.add_argument("split", type=Path)
    ipa.add_argument("source", type=Path)
    ipa.add_argument("audit", type=Path)
    ipa.add_argument("output", type=Path)
    ipa.add_argument("--test", action="store_true")
    ipa.add_argument("--pilot-per-variety", type=int)
    score = commands.add_parser("score")
    for name in ("bundle", "split", "first", "second", "output"):
        score.add_argument(name, type=Path)
    aggregate = commands.add_parser("aggregate-matched")
    aggregate.add_argument("output", type=Path)
    aggregate.add_argument("comparisons", type=Path, nargs=3)
    args = parser.parse_args()
    if args.command == "matched-dev":
        prepare_matched_dev(args.dev, args.output)
    elif args.command == "matched-test":
        prepare_matched_test(args.test, args.pilot, args.output)
    elif args.command == "ipa":
        prepare_ipa(args.split, args.source, args.audit, args.output, test=args.test,
                    pilot_per_variety=args.pilot_per_variety)
    elif args.command == "aggregate-matched":
        aggregate_matched(args.comparisons, args.output)
    else:
        replay(args.bundle, args.split, args.first, args.second, args.output)


if __name__ == "__main__":
    main()
