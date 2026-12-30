"""Build private XXT replication cohorts. Run from root with PYTHONPATH=src.

Use --audit to recheck the CSV files from read-only sources without exporting.
Pooled items combine exact within-variety matches. Only source-order.csv uses worksheet ranks.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import random
import shutil
import sqlite3
import subprocess
import tempfile
from collections import Counter, defaultdict
from collections.abc import Iterable, Iterator, Mapping
from contextlib import closing
from dataclasses import dataclass
from pathlib import Path
from typing import TypeAlias

from sinitic.data.dataset import (
    LABELED_POLY_ITEM_FIELDS,
    MONO_ITEM_FIELDS,
    read_labeled_poly_items,
    read_mono_items,
)
from sinitic.data.phonetic_normalization import parse_baxter

REPO_ROOT = Path(__file__).resolve().parents[3]
PUBLIC_XXT_DATA = REPO_ROOT / "datasets/xxt/data"
PRIVATE = REPO_ROOT / "_private/benchmark"
DATA = PUBLIC_XXT_DATA if PUBLIC_XXT_DATA.is_dir() else PRIVATE / "data"
SURVEYS = {
    "027": "mandarin",
    "272": "cantonese",
    "118": "northern_wu",
    "120": "northern_wu",
    "130": "northern_wu",
    "221": "southern_min_hokkien",
    "222": "southern_min_hokkien",
}
# All five non-Mandarin/Cantonese surveys exported under local/ in xxt-v1.
LOCALITY_SURVEYS: tuple[str, ...] = ("118", "120", "130", "221", "222")
# Option B: the four matched cities present in both Wiktionary and XXT with >=30 test items each.
# Survey 130 (Shaoxing, n=13 test readings) remains in pooled Northern Wu (SURVEYS) for split
# stability and is omitted from the Option B local/ cohort.
MATCHED_LOCALITY_SURVEYS: tuple[str, ...] = ("118", "120", "221", "222")
# Verified source/encoding typos in sources.sqlite (Turn 1212 audit, Instruction 1220):
#   118 Suzhou 劈: pʰ` -> pʰ
#   222 Xiamen 白: ̃ɪk -> ɪk
#   272 Guangzhou 馱: ́ɔ -> ɔ
#   120 Shanghai (魚/𩺰/吳/午): ɲ̀ -> ɲ̍
#   130 Shaoxing (魚/𩺰/五/午): ŋ̀ -> ŋ̍
#   221 Zhangzhou (買/嬭/乃/艾/奈/妹/耐): aĩ̃ -> aĩ (duplicate combining tilde, SC-08)
TYPO_ONSET_REPAIRS: dict[str, str] = {"pʰ`": "pʰ"}
TYPO_RHYME_REPAIRS: dict[str, str] = {
    "\u0303ɪk": "ɪk",
    "\u0301ɔ": "ɔ",
    "ɲ\u0300": "ɲ\u030d",
    "ŋ\u0300": "ŋ\u030d",
    "a\u0129\u0303": "a\u0129",
    "ai\u0303\u0303": "a\u0129",
}
NATIVE = ("014", "015", "016", "017", "018")
ALL = ("013", *NATIVE, "baxter")
TRAIN = "train-monophonic"
SPLITS = (TRAIN, "dev", "test")
# Raw workbook payload or output CSV fields.
Row: TypeAlias = dict[str, str]
# Historical ID to system to unique three-token representation.
Forms: TypeAlias = dict[str, dict[str, str]]
# Head to full candidate IDs in a fixed random permutation.
Inventory: TypeAlias = dict[str, tuple[str, ...]]
# Rows of an inspection table with a header.
Table: TypeAlias = list[list[str | int]]


@dataclass(frozen=True, order=True)
class Key:
    """The only fields used for blind identity and modern ordering."""

    survey: str
    head: str
    spelling: str

    def uid(self) -> str:
        """Return a stable digest of the three public observations."""
        return hashlib.sha256(
            f"{self.survey}|{self.head}|{self.spelling}".encode()
        ).hexdigest()[:24]


@dataclass(frozen=True)
class Evidence:
    """Store silver links and earliest source position for the diagnostic."""

    links: frozenset[str]
    position: tuple[int, int]


def digest(path: Path) -> str:
    """Hash a private artifact by bytes without interpreting any answers."""
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def raw(db: sqlite3.Connection, survey: str) -> Iterator[Row]:
    """Stream one native worksheet in its source order."""
    query = "SELECT payload FROM raw WHERE source='xxt' AND survey=? ORDER BY rowid"
    for (payload,) in db.execute(query, (survey,)):
        yield json.loads(payload)


def encode(onset: str, rhyme: str, tone: str) -> str:
    """Keep raw components, mapping only explicit native zero to ZERO."""
    if not all((onset, rhyme, tone)) or "|" in onset + rhyme + tone:
        raise ValueError("Missing or invalid XXT component")
    return "|".join(("ZERO" if onset == "0" else onset, rhyme, tone))


def load_history(db: sqlite3.Connection) -> tuple[Inventory, Forms]:
    """Join exact 020 head and ID, rejecting absent and nonunique renderings."""
    heads: dict[str, list[str]] = defaultdict(list)
    base: dict[str, Row] = {}
    for r in raw(db, "020"):
        number = r["A"]
        if not number.isdecimal() or number in base:
            raise ValueError("Duplicate or invalid 020 identifier")
        base[number] = r
        heads[r["B"]].append(number)
    if len(base) != 25528:
        raise ValueError("Unexpected 020 size")
    forms: Forms = {n: {} for n in base}
    for system in ALL[:-1]:
        values: dict[str, set[str]] = defaultdict(set)
        for r in raw(db, system):
            n = r["A"]
            if n in base and r["B"] == base[n]["B"]:
                values[n].add(
                    encode(r["C"], r["D"], base[n]["D"])
                    if r.get("C") and r.get("D")
                    else ""
                )
        for n, choices in values.items():
            if len(choices) == 1 and "" not in choices:
                forms[n][system] = next(iter(choices))
    history, wiki = json.loads((DATA / "history.json").read_text())
    for head, entries in history.items():
        for entry in entries:
            n = entry["xiaoxuetang_id"]
            if head != base[n]["B"]:
                raise ValueError("History disagrees with 020")
            match = wiki.get(head, {}).get(entry.get("wiktionary_mc_number"))
            if (
                entry["wiki_mapping"] != "confirmed"
                or not match
                or match["state"] != "confirmed"
                or match["entry"] != "GY-" + n
            ):
                continue
            syllable, _ = parse_baxter(match["baxter"])
            if syllable:
                forms[n]["baxter"] = "|".join(syllable.tokens)
    # Randomize numeric IDs once per head, independently of modern links and arm.
    for head, numbers in heads.items():
        numbers.sort(key=int)
        random.Random("xxt-v1:" + head).shuffle(numbers)
    return {head: tuple(numbers) for head, numbers in heads.items()}, forms


def alternatives(row: Row, *, clean_typos: bool = True) -> Iterator[tuple[int, str]]:
    """Expand parallel C–F alternatives with singleton broadcast and numeric pitch.

    When ``clean_typos`` is true (default for ``xxt-v2``), apply the five
    verified source/encoding typo repairs and drop rows whose rhyme is the
    missing-rhyme placeholder ``"0"`` (e.g. Xiamen 222 ``茅`` ``h|0|24``).
    Pass ``clean_typos=False`` to reproduce ``xxt-v1`` verbatim.
    """
    fields = [row.get(k, "").split("/") for k in "CDEF"]
    length = max(map(len, fields))
    if any(len(x) not in (1, length) for x in fields) or not all(
        t.isdecimal() for t in fields[2]
    ):
        return
    for j in range(length):
        onset, rhyme, tone, _ = (x[j % len(x)] for x in fields)
        if clean_typos and rhyme == "0":
            continue
        if (
            onset
            and rhyme
            and "--" not in onset + rhyme
            and not any(x in onset + rhyme for x in "?[]")
        ):
            if clean_typos:
                onset = TYPO_ONSET_REPAIRS.get(onset, onset)
                rhyme = TYPO_RHYME_REPAIRS.get(rhyme, rhyme)
            yield j, encode(onset, rhyme, tone)


def group(
    survey: str,
    rows: Iterable[Row],
    inventory: Inventory,
    counts: Counter[tuple[str, str]],
    *,
    clean_typos: bool = True,
) -> dict[Key, Evidence]:
    """Union exact links per form. One incompatible link invalidates the form."""
    links: dict[Key, set[str]] = defaultdict(set)
    first: dict[Key, tuple[int, int]] = {}
    for row in rows:
        counts[survey, "Raw rows"] += 1
        readings = list(alternatives(row, clean_typos=clean_typos))
        if not readings:
            counts[survey, "Unresolved rows"] += 1
        for j, spelling in readings:
            key = Key(survey, row["B"], spelling)
            links[key].add(row["A"])
            pos = int(row["row"]), j
            first[key] = min(pos, first.get(key, pos))
    result = {}
    for key, refs in links.items():
        if refs <= set(inventory.get(key.head, ())):
            result[key] = Evidence(frozenset(refs), first[key])
        else:
            counts[survey, "Invalid link forms"] += 1
    return result


def assign(
    keys: Iterable[Key],
    inventory: Inventory,
    existing: Mapping[str, str],
    reserved: set[str],
) -> Row:
    """Reuse compatible roles and split new poly heads by survey membership."""
    scopes: dict[str, set[str]] = defaultdict(set)
    for key in keys:
        if key.head not in reserved:
            scopes[key.head].add(key.survey)
    strata: dict[tuple[str, ...], list[str]] = defaultdict(list)
    roles = {}
    for head, surveys in scopes.items():
        prior = existing.get(head)
        if len(inventory[head]) == 1:
            if prior in (None, TRAIN):
                roles[head] = TRAIN
        elif prior in ("dev", "test"):
            roles[head] = prior
        elif prior is None:
            strata[tuple(sorted(surveys))].append(head)
    rng = random.Random(42)
    # Carry rounding between small strata so the total test quota is 20%.
    seen = 0
    for scopes_key in sorted(strata):
        heads = sorted(strata[scopes_key])
        rng.shuffle(heads)
        quota = round((seen + len(heads)) / 5) - round(seen / 5)
        seen += len(heads)
        roles.update({h: "test" if j < quota else "dev" for j, h in enumerate(heads)})
    return roles


def pool(keys: list[Key], evidence: Mapping[Key, Evidence]) -> dict[Key, Evidence]:
    """Merge matching modern forms within a variety after survey-level grouping.

    Retain every contributing survey and link. Use the first survey's position
    for the separate diagnostic only.
    """
    matches: dict[tuple[str, str, str], list[Key]] = defaultdict(list)
    for key in sorted(keys):
        matches[SURVEYS[key.survey], key.head, key.spelling].append(key)
    pooled = {}
    for (_, head, spelling), items in matches.items():
        merged = Key(",".join(k.survey for k in items), head, spelling)
        refs = frozenset(n for k in items for n in evidence[k].links)
        pooled[merged] = Evidence(refs, evidence[items[0]].position)
    return pooled


def prepare(
    keys: list[Key],
    evidence: Mapping[Key, Evidence],
    inventory: Inventory,
    forms: Forms,
    system: str,
    diagnostic: bool = False,
) -> list[Row]:
    """Serialize full inventories and keep reference fields outside blind ordering."""
    ranks: Counter[tuple[str, str]] = Counter()
    by_key = {}
    order = (
        sorted(keys, key=lambda k: (k.survey[:3], evidence[k].position, k))
        if diagnostic
        else sorted(keys)
    )
    for key in order:
        pair = SURVEYS[key.survey[:3]], key.head
        ranks[pair] += 1
        by_key[key] = str(ranks[pair])
    result = []
    for key in sorted(keys):
        row = dict(
            item_id=key.uid(),
            character=key.head,
            variety=SURVEYS[key.survey[:3]],
            modern_spelling=key.spelling,
            locality=key.survey,
        )
        ids = inventory[key.head]
        if len(ids) == 1:
            row["mc_baxter"] = forms[ids[0]][system]
        else:
            choices = [dict(reading_number=n, baxter=forms[n][system]) for n in ids]
            row.update(
                candidate_mc_readings=json.dumps(choices, ensure_ascii=False),
                reference_mc_reading_numbers=json.dumps(
                    sorted(evidence[key].links, key=int)
                ),
                source_rank=by_key[key],
            )
        result.append(row)
    return result


def check_file(path: Path, rows: list[Row], training: bool, write: bool) -> None:
    """Optionally create a CSV. Verify exact ordered content and loader compatibility."""
    columns = MONO_ITEM_FIELDS if training else LABELED_POLY_ITEM_FIELDS
    if not rows or len({r["item_id"] for r in rows}) != len(rows):
        raise ValueError(f"Empty or duplicate items in {path}")
    if write:
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf8", newline="") as out:
            writer = csv.DictWriter(out, fieldnames=columns)
            writer.writeheader()
            writer.writerows(rows)
    with path.open(encoding="utf8", newline="") as file:
        reader = csv.DictReader(file)
        if reader.fieldnames != list(columns) or list(reader) != rows:
            raise ValueError(f"CSV content mismatch in {path}")
    loaded = read_mono_items(path) if training else read_labeled_poly_items(path)
    if len(loaded) != len(rows):
        raise ValueError(f"Loader mismatch in {path}")


def validate_paired(left: list[Row], right: list[Row]) -> None:
    """Reject unequal ordered identities, candidate IDs, ranks or reference sets."""
    for a, b in zip(left, right, strict=True):
        for field in (
            "item_id",
            "character",
            "variety",
            "modern_spelling",
            "locality",
            "source_rank",
            "reference_mc_reading_numbers",
        ):
            if a.get(field) != b.get(field):
                raise ValueError(f"Unpaired {field}")
        if "candidate_mc_readings" in a:
            ids = [
                [c["reading_number"] for c in json.loads(r["candidate_mc_readings"])]
                for r in (a, b)
            ]
            if ids[0] != ids[1]:
                raise ValueError("Unpaired candidate IDs")


def build(
    folder: Path,
    write: bool,
    *,
    clean_typos: bool = True,
    local_surveys: tuple[str, ...] = MATCHED_LOCALITY_SURVEYS,
    schema_version: int = 2,
) -> None:
    """Build or independently re-read the entire freeze and check scope membership."""
    protected = json.loads((DATA / "protected.json").read_text())
    existing = protected["assignments"]
    reserved = set(protected["diagnostic"])
    if (
        len(reserved) != 32
        or len(protected["inputs"]) != 54
        or Counter(existing.values()) != {TRAIN: 10320, "dev": 899, "test": 225}
    ):
        raise ValueError("Wrong protected inventory")
    for source in protected["inputs"]:
        if digest(DATA / source["path"]) != source["sha256"]:
            raise ValueError("Protected file mismatch")
    counts: Counter[tuple[str, str]] = Counter()
    with closing(
        sqlite3.connect(f"file:{DATA}/sources.sqlite?mode=ro", uri=True)
    ) as db:
        inventory, forms = load_history(db)
        evidence = {
            k: v
            for s in SURVEYS
            for k, v in group(
                s, raw(db, s), inventory, counts, clean_typos=clean_typos
            ).items()
        }
    roles = assign(evidence, inventory, existing, reserved)
    for head, split in roles.items():
        if (
            head in reserved
            or existing.get(head, split) != split
            or (split == TRAIN) != (len(inventory[head]) == 1)
        ):
            raise ValueError("Incompatible split assignment")
    for k in evidence:
        if k.head not in roles:
            counts[
                k.survey, "Reserved forms" if k.head in reserved else "Role conflicts"
            ] += 1
    summary: Table = [
        ["Cohort", "Survey", "Split", "Forms", "Heads", "Existing heads", "New heads"]
    ]
    examples: Table = [
        [
            "Survey",
            "Character",
            "Modern spelling",
            "XXT ID",
            "Zhou 016",
            "Raw 016 onset",
            "Raw 016 rhyme",
            "020 tone",
        ]
    ]
    outputs = {}
    for cohort, systems in (("main", ("016",)), ("native", NATIVE), ("all", ALL)):
        complete = {
            h
            for h in roles
            if all(set(systems) <= forms[n].keys() for n in inventory[h])
        }
        for key in evidence:
            if key.head in roles and key.head not in complete:
                counts[key.survey, f"Missing in {cohort}"] += 1
        for split in SPLITS:
            keys = sorted(
                k for k in evidence if k.head in complete and roles[k.head] == split
            )
            pooled = pool(keys, evidence)
            for survey in ("Pooled", *SURVEYS):
                selected = (
                    list(pooled)
                    if survey == "Pooled"
                    else [k for k in keys if k.survey == survey]
                )
                if not selected:
                    raise ValueError(f"Empty {cohort} {survey} {split}")
                heads = {k.head for k in selected}
                stats = [
                    cohort,
                    survey,
                    split,
                    len(selected),
                    len(heads),
                    len(heads & existing.keys()),
                    len(heads - existing.keys()),
                ]
                summary.append(stats)
                if survey == "Pooled":
                    print(*stats, flush=True)
                elif cohort == "main" and split == TRAIN:
                    for k in selected[:10]:
                        n = inventory[k.head][0]
                        value = forms[n]["016"]
                        onset, rhyme, tone = value.split("|")
                        examples.append(
                            [
                                survey,
                                k.head,
                                k.spelling,
                                n,
                                value,
                                "0" if onset == "ZERO" else onset,
                                rhyme,
                                tone,
                            ]
                        )
            primary = prepare(list(pooled), pooled, inventory, forms, "016")
            variants = {
                cohort if cohort == "main" else f"{cohort}/{system}": system
                for system in systems
            }
            if cohort == "main":
                variants.update({f"local/{s}": "016" for s in local_surveys})
            for variant, system in variants.items():
                local = variant.startswith("local/")
                subset = (
                    [k for k in keys if k.survey == variant[-3:]]
                    if local
                    else list(pooled)
                )
                rows = prepare(
                    subset, evidence if local else pooled, inventory, forms, system
                )
                if not local:
                    validate_paired(primary, rows)
                name = f"{variant}/{split}.csv"
                check_file(folder / name, rows, split == TRAIN, write)
                outputs[name] = digest(folder / name)
            if cohort == "main" and split == "test":
                diagnostic = prepare(
                    list(pooled), pooled, inventory, forms, "016", True
                )
                validate_paired(
                    primary,
                    [
                        dict(b, source_rank=a["source_rank"])
                        for a, b in zip(primary, diagnostic, strict=True)
                    ],
                )
                name = "main/source-order.csv"
                check_file(folder / name, diagnostic, False, write)
                outputs[name] = digest(folder / name)
    fields = [
        "Raw rows",
        "Unresolved rows",
        "Invalid link forms",
        "Reserved forms",
        "Role conflicts",
        "Missing in main",
        "Missing in native",
        "Missing in all",
    ]
    eligibility: Table = [
        ["Survey", *fields],
        *[[s, *[counts[s, c] for c in fields]] for s in SURVEYS],
    ]
    tables = {
        "Split counts": summary,
        "Eligibility": eligibility,
        "Training examples": examples,
    }
    manifest: dict[str, object] = {
        "schema_version": schema_version,
        "seed": 42,
        "inputs": {
            p: digest(DATA / p)
            for p in ("sources.sqlite", "history.json", "protected.json")
        },
        "outputs": outputs,
        "builder": digest(Path(__file__)),
    }
    if schema_version >= 2:
        manifest["clean_typos"] = clean_typos
        manifest["local_surveys"] = list(local_surveys)
        manifest["pooled_surveys"] = list(SURVEYS)
    for filename, data in (("inspection.json", tables), ("manifest.json", manifest)):
        path = folder / filename
        if write:
            path.write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
        else:
            saved = json.loads(path.read_text())
            if filename == "manifest.json":
                # Preserve the recorded original builder when auditing a pre-migration freeze.
                original = {
                    1: "4da9313f02f9ee892aaf6243a9614d8d71011a2ea63abd9fe1e7cd41a13d514b",
                    2: "229428c289259a23cd26bbe19f69bd13200b274e3babc37eb045ff55046698ff",
                }
                if saved.get("builder") == original[schema_version]:
                    saved["builder"] = manifest["builder"]
            if saved != data:
                raise ValueError(f"Audit mismatch in {filename}")


def verify_xxt_manifest(output_dir: Path, manifest_path: Path) -> None:
    """Verify every output CSV listed in ``manifest_path`` against its SHA-256 digest."""
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    for rel_path, expected in manifest["outputs"].items():
        target = output_dir / rel_path
        if not target.is_file():
            raise FileNotFoundError(f"Missing reconstructed XXT output: {target}")
        actual = digest(target)
        if actual != expected:
            raise ValueError(
                f"SHA-256 mismatch for {target}: expected {expected}, got {actual}"
            )


def main() -> None:
    """Build or audit the XXT track splits and optionally verify against the frozen manifest."""
    global DATA
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--data-dir",
        type=Path,
        default=DATA,
        help="Directory containing sources.sqlite, history.json, protected.json, and protected inputs.",
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=REPO_ROOT / "datasets/xxt/splits",
        help="Output directory for generated XXT split CSVs.",
    )
    parser.add_argument(
        "--dataset-version",
        choices=("v1", "v2"),
        default="v2",
        help="Dataset hygiene/locality version (v2 = cleaned typos + 4 matched localities; v1 = legacy)",
    )
    parser.add_argument("--audit", action="store_true")
    parser.add_argument(
        "--verify-manifest",
        type=Path,
        help="Optional path to datasets/xxt/manifest.json to verify output CSV SHA-256 digests.",
    )
    parser.add_argument("--skip-workbook", action="store_true", help="Build CSV and JSON only.")
    args = parser.parse_args()
    DATA = args.data_dir.resolve()
    out = args.output.resolve()
    clean_typos = args.dataset_version == "v2"
    local_surveys = MATCHED_LOCALITY_SURVEYS if clean_typos else LOCALITY_SURVEYS
    schema_version = 2 if clean_typos else 1
    if args.audit:
        build(
            out,
            False,
            clean_typos=clean_typos,
            local_surveys=local_surveys,
            schema_version=schema_version,
        )
        if args.verify_manifest is not None:
            verify_xxt_manifest(out, args.verify_manifest.resolve())
        return
    if out.exists():
        raise FileExistsError(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
        folder = Path(tmp) / out.name
        build(
            folder,
            True,
            clean_typos=clean_typos,
            local_surveys=local_surveys,
            schema_version=schema_version,
        )
        if args.skip_workbook:
            folder.rename(out)
            if args.verify_manifest is not None:
                verify_xxt_manifest(out, args.verify_manifest.resolve())
            return
        node_bin = shutil.which("node")
        if node_bin is None:
            raise FileNotFoundError(
                "Node.js binary 'node' not found on PATH for inspection.xlsx export; "
                "pass --skip-workbook to build CSV and JSON only."
            )
        subprocess.run(
            [
                node_bin,
                REPO_ROOT / "_private/archived/benchmark_survey_prep/export.mjs",
                folder / "inspection.json",
                folder / "inspection.xlsx",
                folder / "preview",
            ],
            check=True,
        )
        folder.rename(out)
        if args.verify_manifest is not None:
            verify_xxt_manifest(out, args.verify_manifest.resolve())


if __name__ == "__main__":
    main()
