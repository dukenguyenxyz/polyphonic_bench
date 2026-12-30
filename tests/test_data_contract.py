"""Check source validation, phonetic item ordering, and split inputs."""

from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import Counter
from collections.abc import Iterator, Mapping
from pathlib import Path
from types import MappingProxyType
from typing import get_args

import pytest

from sinitic.data.build import SplitGroup, SourceAttestations, _choose_test_characters, build, collect_attestations
from sinitic.data.dataset import read_labeled_poly_items, read_mono_items
from sinitic.data.io import JsonObject, file_hash, read_jsonl, write_csv, write_json, write_jsonl
from sinitic.data.localities import LOCALITY_VARIETIES, MATCHED_LOCALITY_TAGS, LocalityTag, is_locality_tag
from sinitic.data.modern_ipa import ipa_realizations
from sinitic.data.reading_forms import (
    SourceReadingForm,
    is_mandarin_shorthand,
    parse_reading_forms,
)
from sinitic.data.phonetic_normalization import parse_modern, split_onset
from sinitic.data.source_schema import MCReading, SourceEntry
from sinitic.data.validate_source import validate_source
from sinitic.data.varieties import TARGET_VARIETIES, Variety, is_variety


@pytest.fixture
def source_row() -> JsonObject:
    """Return a mutable source row for valid and deliberately malformed JSONL."""
    return {
        "character": "甲",
        "mc_readings": [{"reading_number": "1", "baxter": "ma"}, {"reading_number": "10", "baxter": "na"}],
        "pronunciation_groups": [{
            "pronunciation_group_number": 1, "rime_link_status": "linked", "mc_reading_numbers": ["10"],
            "readings": {"mandarin": "一", "cantonese": "ma1"}, "mandarin_pinyin": "yī",
        }],
    }


@pytest.mark.parametrize(("field", "value", "message"), [
    ("character", "", "Invalid Wiktionary character"),
    ("character", "甲乙", "Invalid Wiktionary character"),
    ("character", 1, "Invalid Wiktionary character"),
    ("reading_number", "１", "Invalid or duplicate MC reading"),
    ("reading_number", "1", "Invalid or duplicate MC reading"),
    ("reading_number", 10, "Invalid or duplicate MC reading"),
    ("baxter", None, "Invalid or duplicate MC reading"),
    ("pronunciation_group_number", True, "Invalid or duplicate pronunciation group"),
    ("pronunciation_group_number", 0, "Invalid or duplicate pronunciation group"),
    ("rime_link_status", "guessed", "Invalid MC reference"),
    ("mc_reading_numbers", ["１"], "Invalid MC reference"),
    ("mc_reading_numbers", [], "names an unknown MC reading"),
    ("mc_reading_numbers", ["11"], "names an unknown MC reading"),
    ("readings", {"unknown": "ma"}, "Invalid unknown reading"),
    ("readings", {"mandarin": None}, "Invalid mandarin reading"),
    ("readings", {"cantonese": "ma1"}, "Invalid resolved Mandarin Pinyin"),
    ("mandarin_pinyin", ["yī"], "Invalid resolved Mandarin Pinyin"),
])
def test_validate_source_rejects_malformed_fields(
    tmp_path: Path, source_row: JsonObject, field: str, value: object, message: str
) -> None:
    """Validate source rejects malformed fields."""
    if field == "character":
        target = source_row
    elif field in {"reading_number", "baxter"}:
        target = source_row["mc_readings"][1]
    else:
        target = source_row["pronunciation_groups"][0]
    target[field] = value
    path = tmp_path / "source.jsonl"
    write_jsonl(path, [source_row])

    with pytest.raises(ValueError, match=message):
        validate_source(path)


def test_validate_source_rejects_duplicate_characters_and_group_numbers(
    tmp_path: Path, source_row: JsonObject
) -> None:
    """Validate source rejects duplicate characters and group numbers."""
    path = tmp_path / "source.jsonl"
    write_jsonl(path, [source_row, source_row])
    with pytest.raises(ValueError, match="Duplicate Wiktionary character: 甲"):
        validate_source(path)

    source_row["pronunciation_groups"] *= 2
    write_jsonl(path, [source_row])
    with pytest.raises(ValueError, match="duplicate pronunciation group"):
        validate_source(path)


def test_validate_source_accepts_unlinked_and_mixed_pronunciation_groups(
    tmp_path: Path, source_row: JsonObject
) -> None:
    """Validate source accepts unlinked and mixed pronunciation groups."""
    source_row["pronunciation_groups"] += [
        {"pronunciation_group_number": number, "rime_link_status": status, "mc_reading_numbers": refs, "readings": {}}
        for number, (status, refs) in enumerate([
            ("unindexed_mc", []), ("missing_rime", ["11"]), ("no_mc_reference", []),
            ("unparsed_mc", ["10"]),
        ], 2)
    ]
    path = tmp_path / "source.jsonl"
    write_jsonl(path, [source_row])
    assert validate_source(path) == {"characters": 1, "mc_entries": 2, "pronunciation_groups": 5}


@pytest.mark.parametrize(("raw", "variety", "expected"), [
    (" /tw,zz: tān<!--\ncomment-->/note=skip|xm:thân/", "southern_min_hokkien", [
        SourceReadingForm("southern_min_hokkien", "tān", 0, "tw,zz: tān", ('tw', 'zz')), SourceReadingForm("southern_min_hokkien", "thân", 1, "xm:thân", ('xm',)),
    ]),
    ("sh,sz:1ma, ,2ma;wave=ignore|sx:3ma;sh:", "northern_wu", [
        SourceReadingForm("northern_wu", "1ma", 0, "sh,sz:1ma, ,2ma", ('sh', 'sz')),
        SourceReadingForm("northern_wu", "2ma", 1, "sh,sz:1ma, ,2ma", ('sh', 'sz')),
        SourceReadingForm("northern_wu", "3ma", 2, "sx:3ma", ('sx',)),
        SourceReadingForm("northern_wu", "sh:", 3, "sh:"),
    ]),
    ("mā,|má,2n=regional,ignored|ignored", "mandarin", [
        SourceReadingForm("mandarin", "mā", 0, "mā"), SourceReadingForm("mandarin", "má", 1, "má"),
    ]),
    ("ma1|2n=ignored,ma2", "cantonese", [
        SourceReadingForm("cantonese", "ma1", 0, "ma1"), SourceReadingForm("cantonese", "ma2", 1, "ma2"),
    ]),
])
def test_reading_forms_preserve_original_source_order_and_regions(
    raw: str, variety: Variety, expected: list[SourceReadingForm]
) -> None:
    """Reading forms preserve original source order and regions."""
    assert parse_reading_forms(raw, variety) == expected


def test_unknown_variety_empty_items_and_non_han_shorthand() -> None:
    """Unknown variety empty items and non han shorthand."""
    with pytest.raises(ValueError, match="No ordered phonetic-item parser"):
        parse_reading_forms("ma", "unknown")  # type: ignore[arg-type]
    assert parse_reading_forms("", "mandarin") == []
    assert [is_mandarin_shorthand(form) for form in ("甲", "神", "甲乙", "a", "")] == [
        True, True, False, False, False,
    ]
    assert split_onset("", ("t", "ts")) is None
    assert split_onset("tsa", ("t", "ts")) == ("ts", "a")


def test_split_selection_balances_variety_and_locality_quotas() -> None:
    """Balance overlapping groups at a fixed test size, with deterministic ties."""
    chars = sorted("甲乙丙丁戊己庚辛壬癸")
    shuffled = chars.copy()
    random.Random(42).shuffle(shuffled)
    coverage: dict[str, set[SplitGroup]] = {char: {"mandarin"} for char in chars}
    coverage[shuffled[0]].update({"cantonese", "northern_wu", "sh"})
    coverage[shuffled[1]].update({"northern_wu", "sh"})
    coverage[shuffled[2]].update({"cantonese", "northern_wu"})
    coverage[shuffled[3]].add("cantonese")
    coverage[shuffled[4]].add("northern_wu")

    heldout = _choose_test_characters(coverage, 42)

    assert len(heldout) == 2
    assert sum("cantonese" in coverage[char] for char in heldout) == 1
    assert sum("northern_wu" in coverage[char] for char in heldout) == 1
    assert all("sh" not in coverage[char] for char in heldout)
    assert _choose_test_characters(dict(reversed(coverage.items())), 42) == heldout
    assert _choose_test_characters({}, 42) == set()
    assert _choose_test_characters({chars[0]: coverage[chars[0]]}, 42) == set()
    assert len(_choose_test_characters({char: coverage[char] for char in chars[:2]}, 42)) == 1


def test_output_writer_preserves_existing_csv_and_cleans_up_after_failed_rows(tmp_path: Path) -> None:
    """Output writer preserves existing CSV and cleans up after failed rows."""
    path = tmp_path / "output" / "rows.csv"
    write_csv(path, ("value",), [{"value": "原"}])

    def bad_rows() -> Iterator[dict[str, str]]:
        """Yield one CSV row before simulating a failed producer."""
        yield {"value": "partial"}
        raise RuntimeError("interrupted")

    with pytest.raises(RuntimeError, match="interrupted"):
        write_csv(path, ("value",), bad_rows())
    assert path.read_text(encoding="utf-8") == "value\n原\n"
    assert list(path.parent.iterdir()) == [path]

    source = path.parent / "source.jsonl"
    source.write_text('\n {"character":"甲"}\n\n{"character":"乙"}\n', encoding="utf-8")
    assert read_jsonl(source) == [{"character": "甲"}, {"character": "乙"}]


def test_variety_and_locality_registries_match_their_types() -> None:
    """Every declared variety and locality is recognized with its exact identifier."""
    assert get_args(Variety) == TARGET_VARIETIES
    assert set(get_args(LocalityTag)) == set(LOCALITY_VARIETIES)
    assert tuple(LOCALITY_VARIETIES.items()) == (
        ("tw", "southern_min_hokkien"), ("xm", "southern_min_hokkien"),
        ("qz", "southern_min_hokkien"), ("zz", "southern_min_hokkien"),
        ("sh", "northern_wu"), ("sz", "northern_wu"), ("sx", "northern_wu"),
    )
    assert all(is_variety(variety) for variety in TARGET_VARIETIES)
    assert all(is_locality_tag(locality) for locality in LOCALITY_VARIETIES)
    assert MATCHED_LOCALITY_TAGS == ("xm", "zz", "sh", "sz")
    assert all(is_locality_tag(locality) for locality in MATCHED_LOCALITY_TAGS)


@pytest.mark.parametrize("value", ["", "hakka", "TW", " tw ", "Mandarin", "mandarin "])
def test_domain_identifiers_reject_unknown_or_noncanonical_strings(value: str) -> None:
    """Case, spaces, and unsupported values do not create new domain identifiers."""
    assert is_variety(value) is False
    assert is_locality_tag(value) is False


def test_collect_attestations_preserves_link_status_and_locality_scope() -> None:
    """Merge indexed and unindexed attestations without spreading them across localities."""
    row: SourceEntry = {
        "character": "甲",
        "mc_readings": [MCReading("1", "ma"), MCReading("2", "na")],
        "pronunciation_groups": [
            {"pronunciation_group_number": 2, "rime_link_status": "linked", "mc_reading_numbers": ["2"],
             "readings": {"southern_min_hokkien": "tw:tān", "mandarin": "甲"}, "mandarin_pinyin": "jiǎ"},
            {"pronunciation_group_number": 3, "rime_link_status": "unindexed_mc", "mc_reading_numbers": ["1"],
             "readings": {"southern_min_hokkien": "xm,sx:tān", "northern_wu": "sh,sx:1ma,2ma"}},
            {"pronunciation_group_number": 1, "rime_link_status": "linked", "mc_reading_numbers": ["1"],
             "readings": {"southern_min_hokkien": "tw:tān"}},
        ],
    }
    pooled, local = collect_attestations([row])

    hokkien: tuple[str, Variety] = ("甲", "southern_min_hokkien")
    assert pooled[hokkien]["tān"] == SourceAttestations((1, 0), {"1", "2"}, True, {"tw", "xm", "sx"})
    assert not pooled[hokkien]["tān"].has_scorable_references
    assert local["tw"][hokkien]["tān"] == SourceAttestations((1, 0), {"1", "2"}, localities={"tw"})
    assert local["tw"][hokkien]["tān"].has_scorable_references
    assert local["xm"][hokkien]["tān"] == SourceAttestations((3, 0), set(), True, {"xm"})
    assert not local["xm"][hokkien]["tān"].has_scorable_references
    assert pooled["甲", "mandarin"] == {"jiǎ": SourceAttestations((2, 0), {"2"})}
    for tag in ("sh", "sx"):
        assert local[tag]["甲", "northern_wu"] == {
            "1ma": SourceAttestations((3, 0), set(), True, {tag}),
            "2ma": SourceAttestations((3, 1), set(), True, {tag}),
        }
    assert local["sz"] == {}
    assert collect_attestations([]) == ({}, {tag: {} for tag in LOCALITY_VARIETIES})


def test_collect_attestations_applies_wiktionary_locality_groups() -> None:
    row: SourceEntry = {
        "character": "甲",
        "mc_readings": [MCReading("1", "ma"), MCReading("2", "na")],
        "pronunciation_groups": [
            {"pronunciation_group_number": 1, "rime_link_status": "linked", "mc_reading_numbers": ["1"],
             "readings": {"southern_min_hokkien": "ml,qz:tân", "northern_wu": "5khuaon5,6ma"}},
            {"pronunciation_group_number": 2, "rime_link_status": "linked", "mc_reading_numbers": ["2"],
             "readings": {"southern_min_hokkien": "tw:thân", "northern_wu": "sz:1ma;jx:3Bkhon"}},
        ],
    }
    _, local = collect_attestations([row])

    mainland_tags: tuple[LocalityTag, ...] = ("xm", "qz", "zz")
    for tag in mainland_tags:
        assert local[tag]["甲", "southern_min_hokkien"] == {"tân": SourceAttestations((1, 0), {"1"}, localities={tag})}
    assert local["tw"]["甲", "southern_min_hokkien"] == {"thân": SourceAttestations((2, 0), {"2"}, localities={"tw"})}
    assert local["sh"]["甲", "northern_wu"] == {
        "5khuaon5": SourceAttestations((1, 0), {"1"}, localities={"sh"}),
        "6ma": SourceAttestations((1, 1), {"1"}, localities={"sh"}),
    }
    assert local["sz"]["甲", "northern_wu"] == {"1ma": SourceAttestations((2, 0), {"2"}, localities={"sz"})}


def test_json_writers_accept_read_only_mappings_and_publish_after_success(tmp_path: Path) -> None:
    """Serialize mapping inputs and retain a finished file if a later write fails."""
    row: Mapping[str, object] = MappingProxyType({"reference": ["2", "10"], "character": "甲"})
    json_path = tmp_path / "reports" / "row.json"
    lines_path = json_path.with_suffix(".jsonl")
    write_json(json_path, row)
    write_jsonl(lines_path, iter([row]))
    assert json_path.read_text(encoding="utf-8") == (
        '{\n  "character": "甲",\n  "reference": [\n    "2",\n    "10"\n  ]\n}\n'
    )
    original = '{"character": "甲", "reference": ["2", "10"]}\n'
    assert lines_path.read_text(encoding="utf-8") == original
    assert read_jsonl(lines_path) == [row]

    with pytest.raises(TypeError, match="not JSON serializable"):
        write_jsonl(lines_path, iter([row, {"invalid": object()}]))
    assert lines_path.read_text(encoding="utf-8") == original
    assert set(lines_path.parent.iterdir()) == {json_path, lines_path}


def test_build_filters_multisyllabic_and_unsupported_hokkien_readings(tmp_path: Path) -> None:
    """Drop multisyllabic readings, Hokkien light-tone '--', unmapped tags, and missing POJ finals."""
    source = tmp_path / "readings.jsonl"
    write_jsonl(
        source,
        [
            {
                "character": "又",
                "mc_readings": [{"reading_number": "1", "baxter": "hjuwH"}],
                "pronunciation_groups": [
                    {
                        "pronunciation_group_number": 1,
                        "rime_link_status": "linked",
                        "mc_reading_numbers": ["1"],
                        "readings": {
                            "mandarin": "yòu,yòuyòuyòu",
                            "cantonese": "jau6,gau2 gung1",
                            "southern_min_hokkien": "tw:--ê/tw:tān/sx:siā/xm:ere",
                        },
                        "mandarin_pinyin": "yòu,yòuyòuyòu",
                    }
                ],
            }
        ],
    )
    output = tmp_path / "prepared"
    build(source, output)
    anchors = read_mono_items(output / "train-monophonic.csv")
    assert {(row.variety, row.modern_spelling) for row in anchors} == {
        ("mandarin", "yòu"),
        ("cantonese", "jau6"),
        ("southern_min_hokkien", "tān"),
    }


def test_build_deduplicates_cantonese_changed_tone_in_train_only(tmp_path: Path) -> None:
    """Deduplicate Cantonese changed-tone train pairs while preserving unique train and poly rows."""
    source = tmp_path / "readings.jsonl"
    write_jsonl(
        source,
        [
            {
                "character": "丸",
                "mc_readings": [{"reading_number": "1", "baxter": "hwan"}],
                "pronunciation_groups": [
                    {
                        "pronunciation_group_number": 1,
                        "rime_link_status": "linked",
                        "mc_reading_numbers": ["1"],
                        "readings": {"cantonese": "jyun4-2,jyun4"},
                    }
                ],
            },
            {
                "character": "人",
                "mc_readings": [{"reading_number": "1", "baxter": "nyin"}],
                "pronunciation_groups": [
                    {
                        "pronunciation_group_number": 1,
                        "rime_link_status": "linked",
                        "mc_reading_numbers": ["1"],
                        "readings": {"cantonese": "jan4,jan4-2,jan4-1"},
                    }
                ],
            },
            {
                "character": "到",
                "mc_readings": [{"reading_number": "1", "baxter": "tawH"}],
                "pronunciation_groups": [
                    {
                        "pronunciation_group_number": 1,
                        "rime_link_status": "linked",
                        "mc_reading_numbers": ["1"],
                        "readings": {"cantonese": "dou6-2"},
                    }
                ],
            },
            {
                "character": "長",
                "mc_readings": [
                    {"reading_number": "1", "baxter": "drjang"},
                    {"reading_number": "2", "baxter": "trjangX"},
                ],
                "pronunciation_groups": [
                    {
                        "pronunciation_group_number": 1,
                        "rime_link_status": "linked",
                        "mc_reading_numbers": ["1"],
                        "readings": {"cantonese": "coeng4,coeng4-2"},
                    }
                ],
            },
            {
                "character": "乙",
                "mc_readings": [
                    {"reading_number": "1", "baxter": "ma"},
                    {"reading_number": "2", "baxter": "na"},
                ],
                "pronunciation_groups": [
                    {
                        "pronunciation_group_number": 1,
                        "rime_link_status": "linked",
                        "mc_reading_numbers": ["1"],
                        "readings": {"cantonese": "ma1"},
                    }
                ],
            },
        ],
    )
    output = tmp_path / "prepared"
    build(source, output)
    anchors = read_mono_items(output / "train-monophonic.csv")
    assert [(row.character, row.modern_spelling) for row in anchors] == [
        ("丸", "jyun4"),
        ("人", "jan4"),
        ("到", "dou6-2"),
    ]
    poly = read_labeled_poly_items(output / "dev.csv") + read_labeled_poly_items(output / "test.csv")
    cheung = [row.item.modern_spelling for row in poly if row.item.character == "長"]
    assert cheung == ["coeng4", "coeng4-2"]


def test_rebuilt_wiktionary_datasets_have_complete_lua_ipa_and_clean_canto_dedup() -> None:
    """Blindly verify 100% Lua-IPA coverage, Cantonese train dedup, and frozen 225-char test split."""
    root = Path(__file__).resolve().parents[1] / "datasets" / "wiktionary"
    manifest_path = root / "manifest.json"
    if not manifest_path.is_file():
        pytest.skip("Rebuilt Wiktionary manifest unavailable")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    assert manifest["schema_version"] == 2
    assert manifest["matched_localities_option_b"] == ["xm", "zz", "sh", "sz"]
    assert len(manifest["outputs"]) == 24

    for rel, expected_sha in manifest["outputs"].items():
        path = root / rel
        assert file_hash(path) == expected_sha, rel
        with path.open(encoding="utf-8", newline="") as stream:
            rows = list(csv.DictReader(stream))
        assert len(rows) == manifest["counts"][rel]["rows"], rel
        for row in rows:
            syllable, reason = parse_modern(row["modern_spelling"], row["variety"])  # type: ignore[arg-type]
            assert syllable is not None and not reason, (rel, row["modern_spelling"], reason)
            assert ipa_realizations(syllable, row["variety"], row["locality"]), (  # type: ignore[arg-type]
                rel,
                row["character"],
                row["variety"],
                row["modern_spelling"],
                row["locality"],
            )

    with (root / "train-monophonic.csv").open(encoding="utf-8", newline="") as stream:
        train_rows = list(csv.DictReader(stream))
    canto_counts: Counter[tuple[str, str, object]] = Counter()
    canto_changed_train = []
    for row in train_rows:
        if row["variety"] == "cantonese":
            syllable, _ = parse_modern(row["modern_spelling"], "cantonese")
            canto_counts[(row["character"], row["mc_baxter"], syllable)] += 1
            if "-" in row["modern_spelling"]:
                canto_changed_train.append(row["modern_spelling"])
    assert all(count == 1 for count in canto_counts.values())
    assert len(canto_changed_train) == 2

    with (root / "dev.csv").open(encoding="utf-8", newline="") as stream:
        dev_rows = list(csv.DictReader(stream))
    with (root / "test.csv").open(encoding="utf-8", newline="") as stream:
        test_rows = list(csv.DictReader(stream))
    dev_chars = sorted({row["character"] for row in dev_rows})
    test_chars = sorted({row["character"] for row in test_rows})
    assert len(dev_chars) == 899
    assert len(test_chars) == 225
    assert set(dev_chars).isdisjoint(test_chars)
    assert (
        hashlib.sha256("".join(dev_chars).encode("utf-8")).hexdigest()
        == "fe9b27c6a536bc30508f8754bcfcfd543840c128ac41556d10374011aa6923be"
    )
    assert (
        hashlib.sha256("".join(test_chars).encode("utf-8")).hexdigest()
        == "2cf501cdcfe24efcfefcc8cb6e6c4566d8f46167609b23441c90a6d39f064a42"
    )
    assert sum(row["variety"] == "cantonese" and "-" in row["modern_spelling"] for row in dev_rows) == 32
    assert sum(row["variety"] == "cantonese" and "-" in row["modern_spelling"] for row in test_rows) == 5
