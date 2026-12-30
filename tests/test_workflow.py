"""Exercise the trusted dataset and every public fit/evaluation path offline."""

from __future__ import annotations

import csv
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import cast

import pytest

from sinitic.__main__ import main
from sinitic.data.build import build, item_id
from sinitic.data.dataset import (
    MONO_ITEM_FIELDS,
    LABELED_POLY_ITEM_FIELDS,
    MonoItem,
    MCReading,
    PolyItem,
    LabeledPolyItem,
    read_mono_items,
    read_labeled_poly_items,
)
from sinitic.data.io import JsonObject, read_csv, read_jsonl, write_csv, write_jsonl
from sinitic.data.source_schema import PronunciationGroup, MCReferenceStatus
from sinitic.data.validate_source import validate_source
from sinitic.data.varieties import TARGET_VARIETIES, Variety
from sinitic.evaluation import PredictedLinks, Predictor, evaluate
from sinitic.methods import copar, pick_one

FORMS = dict(zip(TARGET_VARIETIES, ("mā", "ma1", "ma", "1ma")))


@pytest.fixture
def dataset(tmp_path: Path) -> tuple[Path, Path, Path]:
    """Write a small prepared dataset and return the train, development, and test paths."""
    train = tmp_path / "train-monophonic.csv"
    dev = tmp_path / "dev.csv"
    test = tmp_path / "test.csv"
    anchors = [
        MonoItem(item_id(character, variety, form), character, variety, form, "ma")
        for character in "甲乙丙丁戊己庚辛壬癸"
        for variety, form in FORMS.items()
    ]
    write_csv(train, MONO_ITEM_FIELDS, (asdict(anchor) for anchor in anchors))
    for path, character in ((dev, "山"), (test, "工")):
        rows = []
        for variety, form in FORMS.items():
            rows.append({
                "item_id": item_id(character, variety, form), "character": character,
                "variety": variety, "modern_spelling": form, "source_rank": 1,
                "candidate_mc_readings": json.dumps([{"reading_number": "1", "baxter": "ma"}]),
                "reference_mc_reading_numbers": '["1"]',
            })
        write_csv(path, LABELED_POLY_ITEM_FIELDS, rows)
    return train, dev, test


def _source_character(
    character: str, readings: list[tuple[str, str]], *groups: PronunciationGroup
) -> JsonObject:
    """Build a source entry from a character, numbered readings, and groups."""
    return {
        "character": character,
        "mc_readings": [{"reading_number": number, "baxter": baxter} for number, baxter in readings],
        "pronunciation_groups": list(groups),
    }


def _source_group(
    number: int, *references: str, status: MCReferenceStatus = "linked", **readings: str
) -> PronunciationGroup:
    """Build a group with the supplied status, references, and variety spellings."""
    return {
        "pronunciation_group_number": number,
        "rime_link_status": status,
        "mc_reading_numbers": list(references),
        "readings": cast(dict[Variety, str], readings),
    }


@pytest.mark.parametrize("legacy_group_number", [False, True])
def test_source_check_and_build(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
    legacy_group_number: bool,
) -> None:
    """Source check and build."""
    source = tmp_path / "datasets" / "wiktionary" / "readings.jsonl"
    rows = [
        _source_character("甲", [("1", "ma")], _source_group(1, "1", mandarin="mā")),
        _source_character(
            "乙", [("2", "ma"), ("10", "me")],
            _source_group(1, "2", mandarin="mǎ"),
            _source_group(2, "10", mandarin="mā"),
            _source_group(3, status="unindexed_mc", mandarin="mà"),
        ),
        _source_character("丙", [("1", "ma"), ("2", "me")], _source_group(1, "1", mandarin="mā")),
    ]
    if legacy_group_number:
        for row in rows:
            for pronunciation_group in row["pronunciation_groups"]:
                pronunciation_group["group_number"] = pronunciation_group.pop("pronunciation_group_number")
    write_jsonl(source, rows)
    monkeypatch.chdir(tmp_path)
    monkeypatch.setattr(sys, "argv", ["sinitic", "validate-source"])
    main()
    assert json.loads(capsys.readouterr().out) == {"characters": 3, "mc_entries": 5, "pronunciation_groups": 5}

    destination = tmp_path / "prepared"
    monkeypatch.setattr(sys, "argv", ["sinitic", "build-data", "--output-dir", str(destination)])
    main()
    sizes = json.loads(capsys.readouterr().out)
    assert set(sizes) == {"train-monophonic.csv", "dev.csv", "test.csv", "localities"}
    assert [anchor.character for anchor in read_mono_items(destination / "train-monophonic.csv")] == ["甲"]
    dev = read_labeled_poly_items(destination / "dev.csv")
    test = read_labeled_poly_items(destination / "test.csv")
    assert {row.item.character for row in dev}.isdisjoint(row.item.character for row in test)
    group = [row for row in dev + test if row.item.character == "乙"]
    assert [row.item.modern_spelling for row in group] == ["mǎ", "mā"]
    assert group[0].item.candidate_mc_readings == (MCReading("2", "ma"), MCReading("10", "me"))
    assert group[1].reference_mc_reading_numbers == {"10"}
    assert pick_one.predict([row.item for row in reversed(group)]) == {group[0].item.item_id: {"2"}}

    rows[1]["pronunciation_groups"][1]["mc_reading_numbers"] = ["99"]
    write_jsonl(source, rows)
    with pytest.raises(ValueError, match="unknown MC reading"):
        validate_source(source)


def test_legacy_prepared_headers_read_the_same_items(
    dataset: tuple[Path, Path, Path], tmp_path: Path,
) -> None:
    """Read both generations of training and evaluation CSV headers."""
    train, dev, _ = dataset
    old_train, old_dev = tmp_path / "old-train.csv", tmp_path / "old-dev.csv"
    old_train.write_text(train.read_text().replace("modern_spelling,", "phonetic_item,", 1))
    old_dev.write_text(dev.read_text().replace(
        "modern_spelling,candidate_mc_readings,", "phonetic_item,mc_candidates,", 1,
    ))
    assert read_mono_items(old_train) == read_mono_items(train)
    assert read_labeled_poly_items(old_dev) == read_labeled_poly_items(dev)


def test_evaluator_projects_blind_items(dataset: tuple[Path, Path, Path], tmp_path: Path) -> None:
    """Evaluator projects blind items."""
    def predict(items: list[PolyItem]) -> PredictedLinks:
        """Check the supplied blind items and return fixture links."""
        assert all(isinstance(item, PolyItem) for item in items)
        return pick_one.predict(items)

    result = evaluate(predict, dataset[2], tmp_path / "evaluation")
    assert result["overall"]["f1"] == 1
    with (tmp_path / "evaluation" / "predictions.csv").open() as stream:
        assert len(list(csv.DictReader(stream))) == len(FORMS)


def test_copar_fit_and_eval(dataset: tuple[Path, Path, Path], tmp_path: Path) -> None:
    """CoPaR fit and eval."""
    pytest.importorskip("lingrex")
    train, dev, test = dataset
    model_dir = tmp_path / "copar"
    fit = copar.fit(read_mono_items(train), read_labeled_poly_items(dev), model_dir)
    assert all(settings["f1"] == 1 for settings in fit["development"].values())
    assert all(
        fold["held_out_characters"] == 1 for fold in fit["mono_holdout"].values()
    )
    assert all(
        fold["components"]["tone"]["top_1_accuracy"] == 1
        for fold in fit["mono_holdout"].values()
    )
    assert evaluate(copar.load(model_dir), test, tmp_path / "test")["overall"]["f1"] == 1


@pytest.mark.parametrize("bidirectional", (False, True))
@pytest.mark.parametrize("split_distance", (False, True))
def test_reflex_fit_and_eval(
    bidirectional: bool, split_distance: bool, dataset: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    """Reflex fit and eval."""
    torch = pytest.importorskip("torch")

    from sinitic.methods import reflex

    torch.set_num_threads(1)
    train, dev, test = dataset
    model_dir = tmp_path / "reflex"
    fit = reflex.fit(read_mono_items(train), read_labeled_poly_items(dev), model_dir,
                     bidirectional=bidirectional, epochs=1, hidden=8, split_distance=split_distance,
                     phonetic_lambda=1.0)
    expected = "modern-ipa-dump-20261101" if split_distance else "modern-ipa-clts-joined-v1"
    assert fit["distance_metric"] == expected
    assert torch.load(model_dir / "model.pt", weights_only=True)["distance_metric"] == expected
    assert fit["best_epoch"] == 1
    predictor = reflex.load(model_dir, bidirectional=bidirectional)
    assert evaluate(predictor, test, tmp_path / "test")["overall"]["f1"] == 1


def test_localities_keep_only_same_group_links_and_pooled_character_splits(tmp_path: Path) -> None:
    """Localities keep only same group links and pooled character splits."""
    source = tmp_path / "readings.jsonl"
    write_jsonl(source, [
        _source_character(
            "甲", [("1", "ma")],
            _source_group(1, "1", southern_min_hokkien="tw:ma", northern_wu="sh,sz:1ma,6ma"),
        ),
        _source_character(
            "乙", [("1", "ma"), ("2", "me")],
            _source_group(1, "1", southern_min_hokkien="tw"),
            _source_group(2, "1", southern_min_hokkien="tw,zz:ma", northern_wu="sh,sz:1ma,6ma"),
            _source_group(3, "2", southern_min_hokkien="xm:ma", northern_wu="sx:1ma"),
            _source_group(4, status="unindexed_mc", southern_min_hokkien="ma", northern_wu="1ma"),
        ),
        _source_character("丙", [("1", "ma"), ("2", "me")], _source_group(1, "1", mandarin="mā")),
    ])
    output = tmp_path / "prepared"
    build(source, output)
    splits = ("dev.csv", "test.csv")
    shared_split = next(
        name for name in splits
        if any(row.item.character == "乙" for row in read_labeled_poly_items(output / name))
    )
    # The unprefixed, unindexed occurrence of 1ma also applies to Shanghai.
    pooled_wu = [row for row in read_labeled_poly_items(output / shared_split)
                 if row.item.character == "乙" and row.item.variety == "northern_wu"]
    assert [(row.item.modern_spelling, row.reference_mc_reading_numbers) for row in pooled_wu] == [("6ma", frozenset({"1"}))]
    for tag, expected, forms in (
        ("tw", {"1"}, {"ma"}), ("zz", {"1"}, {"ma"}), ("xm", {"2"}, {"ma"}),
        ("sh", {"1"}, {"6ma"}), ("sz", {"1"}, {"1ma", "6ma"}), ("sx", {"2"}, {"1ma"}),
    ):
        directory = output / "localities" / tag
        rows = read_labeled_poly_items(directory / shared_split)
        assert rows and all(row.item.character == "乙" for row in rows)
        assert {row.item.modern_spelling for row in rows} == forms
        assert all(row.reference_mc_reading_numbers == expected for row in rows)
        assert not read_labeled_poly_items(directory / next(name for name in splits if name != shared_split))


def test_build_balances_characters_scorable_only_in_a_locality(tmp_path: Path) -> None:
    """Count locality-only characters toward the shared test size and locality quota."""
    source = tmp_path / "readings.jsonl"
    candidates = [("1", "ma"), ("2", "me")]
    write_jsonl(source, [
        *(_source_character(char, candidates, _source_group(1, "1", mandarin="mā"))
          for char in "甲乙丙丁戊"),
        *(_source_character(
            char, candidates,
            _source_group(1, "1", southern_min_hokkien="tw:ma"),
            _source_group(2, status="unindexed_mc", southern_min_hokkien="xm:ma"),
        ) for char in "己庚辛壬癸"),
    ])
    output = tmp_path / "prepared"

    counts = build(source, output)

    assert (counts["dev.csv"], counts["test.csv"]) == (4, 1)
    taiwanese = counts["localities"]["tw"]
    assert (taiwanese["dev.csv"], taiwanese["test.csv"]) == (4, 1)
    assert counts["localities"]["xm"]["test.csv"] == 0


def test_build_splits_wu_alternatives_and_excludes_mandarin_notes(tmp_path: Path) -> None:
    """Build splits Wu alternatives and excludes Mandarin notes."""
    source = tmp_path / "readings.jsonl"
    write_jsonl(source, [
        _source_character(
            "客", [("1", "khaek")],
            _source_group(1, "1", mandarin="kè,qiě,2n=Beijing dialect, colloquial",
                          northern_wu="7khaq,7kheq"),
        ),
        _source_character(
            "爭", [("1", "tsreang"), ("2", "tsreangH")],
            _source_group(1, "2", northern_wu="sh,sz:1tsan, 1tsen;cm:1tsaon"),
            _source_group(2, "1", northern_wu="sh:5tsan"),
        ),
        _source_character(
            "帖", [("1", "thep")],
            _source_group(1, "1", mandarin="tiě,tiè,2nb=Taiwan,2nc=in {{m|zh|名帖}}"),
        ),
    ])
    output = tmp_path / "prepared"
    build(source, output)

    anchors = read_mono_items(output / "train-monophonic.csv")
    assert {(row.character, row.modern_spelling, row.mc_baxter) for row in anchors} == {
        ("客", "kè", "khaek"), ("客", "qiě", "khaek"),
        ("客", "7khaq", "khaek"), ("客", "7kheq", "khaek"),
        ("帖", "tiě", "thep"), ("帖", "tiè", "thep"),
    }

    def links_by_rank(directory: Path) -> list[tuple[str, int, frozenset[str]]]:
        """Read labeled split rows and return spellings, ranks, and reference sets."""
        return [
            (row.item.modern_spelling, row.item.source_rank, row.reference_mc_reading_numbers)
            for name in ("dev.csv", "test.csv") for row in read_labeled_poly_items(directory / name)
        ]

    assert links_by_rank(output) == [
        ("1tsan", 1, frozenset({"2"})), ("1tsen", 2, frozenset({"2"})),
        ("1tsaon", 3, frozenset({"2"})), ("5tsan", 4, frozenset({"1"})),
    ]
    assert links_by_rank(output / "localities" / "sh") == [
        ("1tsan", 1, frozenset({"2"})), ("1tsen", 2, frozenset({"2"})), ("5tsan", 3, frozenset({"1"})),
    ]
    assert links_by_rank(output / "localities" / "sz") == [
        ("1tsan", 1, frozenset({"2"})), ("1tsen", 2, frozenset({"2"})),
    ]


@pytest.mark.parametrize(("variety", "form", "expected"), (
    ("cantonese", "jyun4-2", ("j", "yun", "4")),
    ("mandarin", "ê", ("ZERO", "ê", "5")),
    ("mandarin", "ê̄", ("ZERO", "ê", "1")),
    ("mandarin", "ế", ("ZERO", "ê", "2")),
    ("mandarin", "ê̌", ("ZERO", "ê", "3")),
    ("mandarin", "ề", ("ZERO", "ê", "4")),
    ("northern_wu", "0va", ("v", "a", "0")),
    ("northern_wu", "5khuaon5", ("kh", "uaon", "5")),
    ("southern_min_hokkien", "--ni", ("n", "i", "light")),
    ("southern_min_hokkien", "--lo͘h", ("l", "ooh", "light")),
    ("southern_min_hokkien", "chăng", ("ch", "ang", "9")),
))
def test_shared_pronunciation_rules(
    variety: Variety, form: str, expected: tuple[str, str, str] | None
) -> None:
    """Shared pronunciation rules."""
    from sinitic.data.phonetic_normalization import parse_modern

    result, reason = parse_modern(form, variety)
    assert not reason and result is not None
    assert result.tokens == expected



def test_shared_locality_comparison_uses_same_references_and_different_train_items(
    dataset: tuple[Path, Path, Path], tmp_path: Path
) -> None:
    """Shared locality comparison uses same references and different anchors."""
    from sinitic.locality_benchmark import compare

    train, dev, test = dataset
    data_dir = train.parent
    local = data_dir / "localities" / "tw"
    local.mkdir(parents=True)
    hokkien = "southern_min_hokkien"
    pooled = [row for row in read_mono_items(train) if row.variety == hokkien]
    write_csv(local / train.name, MONO_ITEM_FIELDS, [asdict(pooled[0])])
    for source in (dev, test):
        with source.open() as stream:
            rows = [row for row in csv.DictReader(stream) if row["variety"] == hokkien]
        write_csv(local / source.name, LABELED_POLY_ITEM_FIELDS, rows)

    observed = []

    def fit(
        anchors: list[MonoItem], dev_rows: list[LabeledPolyItem], model_dir: Path, responses: Path | None
    ) -> None:
        """Record the supplied anchor count and development IDs for each comparison fit."""
        observed.append((len(anchors), [row.item.item_id for row in dev_rows]))

    def load(model_dir: Path, output_dir: Path, responses: Path | None) -> Predictor:
        """Return the baseline predictor for either comparison regime."""
        return pick_one.predict

    result = compare(data_dir, tmp_path / "comparison", fit=fit, load=load,
                     tags=["tw"], needs_dev=True)
    assert [count for count, _ in observed] == [len(pooled), 1]
    assert observed[0][1] == observed[1][1]
    assert [row["test_items"] for row in result] == [1, 1]
    assert [row["link_micro_f1"] for row in result] == [1, 1]


@pytest.mark.parametrize(("method", "pronunciation_module", "needs_dev"), [
    ("2", "reflex", True), ("3", "copar", True), ("5", "reflex", True),
])
def test_cli_fits_and_evaluates_registered_methods(
    dataset: tuple[Path, Path, Path], tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], method: str, pronunciation_module: str, needs_dev: bool,
) -> None:
    """CLI fits and evaluates registered methods."""
    from importlib import import_module
    from unittest.mock import Mock

    if pronunciation_module == "reflex":
        pytest.importorskip("torch")
    implementation = import_module(f"sinitic.methods.{pronunciation_module}")
    fit = Mock(return_value={"fitted": True})
    load = Mock(return_value=pick_one.predict)
    monkeypatch.setattr(implementation, "fit", fit)
    monkeypatch.setattr(implementation, "load", load)
    train, dev, test = dataset
    model_dir = tmp_path / "model"
    output = tmp_path / "evaluation"
    monkeypatch.chdir(tmp_path)
    argv = ["sinitic", "fit", method, str(train)]
    if needs_dev:
        argv.append(str(dev))
    argv += ["--model-dir", str(model_dir), "--seed", "0", "--batch-size", "3", "--epochs", "2"]
    monkeypatch.setattr(sys, "argv", argv)
    main()
    assert json.loads(capsys.readouterr().out) == {"fitted": True}
    fit.assert_called_once()
    assert fit.call_args.args == (
        (read_mono_items(train), read_labeled_poly_items(dev), model_dir) if needs_dev
        else (read_mono_items(train), model_dir)
    )
    if pronunciation_module == "reflex":
        assert fit.call_args.kwargs["bidirectional"] == (method == "5")
        assert (fit.call_args.kwargs["epochs"], fit.call_args.kwargs["batch_size"],
                fit.call_args.kwargs["seed"]) == (2, 3, 0)
    monkeypatch.setattr(sys, "argv", [
        "sinitic", "eval", method, str(test), "--model-dir", str(model_dir), "--output-dir", str(output),
    ])
    main()
    assert json.loads(capsys.readouterr().out)["overall"]["f1"] == 1.0
    assert (output / "predictions.csv").is_file()
    if pronunciation_module == "reflex":
        load.assert_called_once_with(model_dir, bidirectional=method == "5")
    else:
        load.assert_called_once_with(model_dir)


@pytest.mark.parametrize(("argv", "message"), [
    (["fit", "1", "train.csv"], "Pick-One has no fit stage"),
    (["fit", "3", "train.csv"], "needs a development CSV"),
    (["fit", "6", "train.csv", "dev.csv"], "is retired and not included in this repository"),
    (["fit", "2", "train.csv", "dev.csv", "--epochs", "0"], "Must be a positive integer"),
])
def test_cli_rejects_invalid_fit_inputs(
    argv: list[str],
    message: str,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """CLI rejects invalid fit inputs."""
    monkeypatch.setattr(sys, "argv", ["sinitic", *argv])
    with pytest.raises(SystemExit) as error:
        main()
    assert error.value.code == 2
    assert message in capsys.readouterr().err


def test_locality_cli_can_run_without_training_files(
    dataset: tuple[Path, Path, Path],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """LocalityTag CLI can run without training files."""
    _, _, test = dataset
    local = tmp_path / "localities" / "tw"
    with test.open() as stream:
        rows = [row for row in csv.DictReader(stream) if row["variety"] == "southern_min_hokkien"]
    write_csv(local / "test.csv", LABELED_POLY_ITEM_FIELDS, rows)
    results = tmp_path / "results"
    argv = ["sinitic", "compare-localities", "1", "--data-dir", str(tmp_path), "--output-dir",
            str(results), "--tag", "tw", "--tag", "tw"]
    monkeypatch.setattr(sys, "argv", argv)
    main()
    report = json.loads(capsys.readouterr().out)

    assert [row["training_pool"] for row in report] == ["none"]
    assert all(row["locality"] == "tw" and row["test_items"] == 1 and row["link_micro_f1"] == 1.0
               for row in report)
    assert (results / "comparison.csv").is_file()


def test_locality_cli_defaults_to_option_b_matched_cities(
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Default compare-localities runs target the 4 Option B matched cities."""
    monkeypatch.setattr(sys, "argv", ["sinitic", "compare-localities", "1", "--dry-run"])
    main()
    plan = json.loads(capsys.readouterr().out)
    assert plan["locality_tag"] == ["xm", "zz", "sh", "sz"]
