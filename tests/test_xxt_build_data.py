"""Exercise XXT inputs and split isolation using synthetic observations."""

import csv
import json
from collections import Counter
from pathlib import Path

import pytest

from sinitic.xxt.build_data import (
    DATA,
    LOCALITY_SURVEYS,
    MATCHED_LOCALITY_SURVEYS,
    PRIVATE,
    TRAIN,
    Evidence,
    Key,
    Row,
    alternatives,
    assign,
    check_file,
    digest,
    encode,
    group,
    pool,
    prepare,
    validate_paired,
)

INVENTORY = {"甲": ("3", "1", "2")}
FORMS = {"1": {"016": "m|a|平"}, "2": {"016": "m|a|平"}, "3": {"016": "p|u|去"}}


@pytest.mark.parametrize(
    "raw",
    [
        {"C": "", "D": "a", "E": "51"},
        {"C": "0", "D": "?", "E": "51"},
        {"C": "0", "D": "--", "E": "51"},
        {"C": "0", "D": "a/u/i", "E": "51/52"},
        {"C": "0", "D": "u", "E": "51/unknown"},
    ],
)
def test_unresolved_alternatives(raw: Row) -> None:
    """Reject missing segments, uncertain notation and malformed parallels."""
    assert list(alternatives(raw)) == []


def test_parallel_with_zero() -> None:
    """Repeat singleton onset and distinguish explicit zero from missing onset."""
    assert list(alternatives(dict(C="0", D="a/i", E="22/55"))) == [
        (0, "ZERO|a|22"),
        (1, "ZERO|i|55"),
    ]
    with pytest.raises(ValueError, match="Missing"):
        encode("", "i", "平")


def observation(number: str, row: str, rhyme: str = "a") -> Row:
    """Return one synthetic native observation of 甲."""
    return dict(A=number, B="甲", C="m", D=rhyme, E="51", row=row)


def test_group_invalidates_mixed_form() -> None:
    """A stray ID invalidates all links of the same modern observation."""
    counts: Counter[tuple[str, str]] = Counter()
    rows = [observation("1", "2"), observation("4", "3"), observation("2", "4", "i")]
    assert group("118", rows, INVENTORY, counts) == {
        Key("118", "甲", "m|i|51"): Evidence(frozenset({"2"}), (4, 0))
    }
    assert counts["118", "Invalid link forms"] == 1


def test_pool_exact_within_variety() -> None:
    """Union surveys and valid evidence within Wu, retaining an identical Min form."""
    evidence = {}
    for survey, number in [("120", "1"), ("118", "2"), ("222", "3")]:
        evidence.update(
            group(survey, [observation(number, number)], INVENTORY, Counter())
        )
    pooled = pool(list(evidence), evidence)
    assert pooled == {
        Key("118,120", "甲", "m|a|51"): Evidence(frozenset({"1", "2"}), (2, 0)),
        Key("222", "甲", "m|a|51"): Evidence(frozenset({"3"}), (3, 0)),
    }


def test_blind_inputs_and_loader(tmp_path: Path) -> None:
    """Changing links and worksheet order must preserve all blind fields."""
    a = [observation("1", "3"), observation("2", "2", "i")]
    b = [observation("3", "3", "i"), observation("2", "2")]
    evidence = group("027", a, INVENTORY, Counter())
    flipped = group("027", b, INVENTORY, Counter())
    rows = prepare(list(evidence), evidence, INVENTORY, FORMS, "016")
    changed = prepare(list(flipped), flipped, INVENTORY, FORMS, "016")
    diagnostic = prepare(list(evidence), evidence, INVENTORY, FORMS, "016", True)
    assert [r["source_rank"] for r in rows] == ["1", "2"]
    assert [r["source_rank"] for r in diagnostic] == ["2", "1"]
    assert json.loads(rows[0]["candidate_mc_readings"]) == [
        {"reading_number": "3", "baxter": "p|u|去"},
        {"reading_number": "1", "baxter": "m|a|平"},
        {"reading_number": "2", "baxter": "m|a|平"},
    ]
    path = tmp_path / "test.csv"
    check_file(path, rows, False, True)
    check_file(path, rows, False, False)
    with pytest.raises(ValueError, match="mismatch"):
        check_file(path, changed, False, False)
    with pytest.raises(ValueError, match="Unpaired"):
        validate_paired(rows, changed)
    for left, right in zip(rows, changed, strict=True):
        assert left.pop("reference_mc_reading_numbers") != right.pop(
            "reference_mc_reading_numbers"
        )
        assert left == right


def test_head_roles_and_quarantine() -> None:
    """Keep existing roles, exclude conflicts, and split five new heads only once."""
    inventory = {c: ("1", "2") for c in "abcdefghij"}
    inventory.update({"x": ("1",), "y": ("2",)})
    keys = [Key(s, h, "m|a|22") for h in inventory for s in ("118", "120")]
    prior = {"a": TRAIN, "b": "dev", "c": "test", "d": "dev", "e": "test", "x": "dev"}
    roles = assign(keys, inventory, prior, {"d"})
    assert roles == assign(reversed(keys), inventory, prior, {"d"})
    assert roles == {
        "b": "dev",
        "c": "test",
        "e": "test",
        "f": "dev",
        "g": "dev",
        "h": "dev",
        "i": "test",
        "j": "dev",
        "y": TRAIN,
    }


@pytest.mark.parametrize(
    ("row", "expected_v2", "expected_v1"),
    [
        (
            {"C": "pʰ`", "D": "iɪʔ", "E": "4"},
            [(0, "pʰ|iɪʔ|4")],
            [(0, "pʰ`|iɪʔ|4")],
        ),
        (
            {"C": "p", "D": "\u0303ɪk/eʔ", "E": "5"},
            [(0, "p|ɪk|5"), (1, "p|eʔ|5")],
            [(0, "p|\u0303ɪk|5"), (1, "p|eʔ|5")],
        ),
        (
            {"C": "tʰ", "D": "\u0301ɔ", "E": "21"},
            [(0, "tʰ|ɔ|21")],
            [(0, "tʰ|\u0301ɔ|21")],
        ),
        (
            {"C": "ɦ", "D": "ɲ\u0300", "E": "113"},
            [(0, "ɦ|ɲ\u030d|113")],
            [(0, "ɦ|ɲ\u0300|113")],
        ),
        (
            {"C": "ɦ", "D": "ŋ/ŋ\u0300", "E": "231"},
            [(0, "ɦ|ŋ|231"), (1, "ɦ|ŋ\u030d|231")],
            [(0, "ɦ|ŋ|231"), (1, "ɦ|ŋ\u0300|231")],
        ),
        (
            {"C": "m/h/m", "D": "ãũ/0/ŋ", "E": "24"},
            [(0, "m|ãũ|24"), (2, "m|ŋ|24")],
            [(0, "m|ãũ|24"), (1, "h|0|24"), (2, "m|ŋ|24")],
        ),
    ],
)
def test_xxt_v2_typo_repairs_and_missing_rhyme_exclusion(
    row: Row,
    expected_v2: list[tuple[int, str]],
    expected_v1: list[tuple[int, str]],
) -> None:
    """Repair the five verified typos and drop rhyme=='0' in v2 while preserving v1 mode."""
    assert list(alternatives(row)) == expected_v2
    assert list(alternatives(row, clean_typos=False)) == expected_v1


def test_xxt_option_b_matched_locality_surveys() -> None:
    """Option B excludes Shaoxing (130) from matched localities while retaining v1 list."""
    assert LOCALITY_SURVEYS == ("118", "120", "130", "221", "222")
    assert MATCHED_LOCALITY_SURVEYS == ("118", "120", "221", "222")


def test_xxt_v2_freeze_has_zero_typos_and_option_b_localities() -> None:
    """Blindly verify xxt-v2 digests, typo cleanliness, Option B locals, and protected.json."""
    root = PRIVATE / "work/xxt-v2"
    if not root.exists():
        pytest.skip("Private XXT v2 freeze unavailable")
    manifest = json.loads((root / "manifest.json").read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 2
    assert manifest["clean_typos"] is True
    assert manifest["local_surveys"] == ["118", "120", "221", "222"]
    assert len(manifest["outputs"]) == 52
    assert sorted(p.name for p in (root / "local").iterdir() if p.is_dir()) == [
        "118",
        "120",
        "221",
        "222",
    ]
    assert not (root / "local/130").exists()
    assert (
        digest(DATA / "protected.json")
        == "72a98cb77c029b3d08f90d03591e39cff98eff54992275b66d52721e6b78be0d"
    )
    forbidden = ("pʰ`", "\u0303ɪk", "\u0301ɔ", "ɲ\u0300", "ŋ\u0300", "|0|")
    for rel, expected_sha in manifest["outputs"].items():
        path = root / rel
        assert digest(path) == expected_sha, rel
        with path.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                spelling = row["modern_spelling"]
                for bad in forbidden:
                    assert bad not in spelling, (rel, bad, spelling)
