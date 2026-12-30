"""Exercise correspondence counts, held-out validation, and link calibration."""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from sinitic.data.dataset import MonoItem, MCReading, PolyItem, LabeledPolyItem
from sinitic.data.phonetic_normalization import Syllable
from sinitic.data.varieties import Variety
from sinitic.evaluation import ScoredLink
from sinitic.methods import copar, copar_multivariety

MANDARIN: Variety = "mandarin"
CANTONESE: Variety = "cantonese"
MC_MA = Syllable("m", "a", "level")
MODERN_MA = Syllable("m", "a", "1")


@pytest.fixture
def onset_table() -> copar.CorrespondenceTable:
    """Return onset counts with two observations of m and one of n."""
    return {
        "pairs": {"m": {"m": 2}, "n": {"n": 1}},
        "mc_totals": {"m": 2, "n": 1},
        "modern_totals": {"m": 2, "n": 1},
        "total": 3,
    }


def test_parse_training_pairs_groups_valid_pairs_and_counts_both_failure_sides() -> None:
    """Parse anchors groups valid pairs and counts both failure sides."""
    rows = [
        MonoItem("a", "甲", MANDARIN, "mā", "ma"),
        MonoItem("b", "甲", CANTONESE, "ma1", "ma"),
        MonoItem("c", "乙", MANDARIN, "", "ma"),
        MonoItem("d", "丙", CANTONESE, "ma1", "!"),
        MonoItem("e", "丁", MANDARIN, "", "!"),
        MonoItem("f", "戊", MANDARIN, "má", "ma"),
    ]

    pairs, skipped = copar._parse_training_pairs(rows)

    assert pairs == {
        MANDARIN: [("甲", MC_MA, MODERN_MA), ("戊", MC_MA, Syllable("m", "a", "2"))],
        CANTONESE: [("甲", MC_MA, MODERN_MA)],
    }
    assert skipped == {"invalid_baxter_notation": 2, "no_item": 1}


@pytest.mark.parametrize(("mandarin_spelling", "inferred"), [("mā", 1), ("dè", 0)])
def test_joint_copar_uses_other_variety_to_complete_correspondences(
    tmp_path: Path, mandarin_spelling: str, inferred: int,
) -> None:
    """A matching Mandarin anchor changes the Cantonese count without changing Cantonese data."""
    pytest.importorskip("lingrex")
    rows = [
        MonoItem("c1", "甲", CANTONESE, "ma1", "ma"),
        MonoItem("m1", "甲", MANDARIN, "mā", "ma"),
        MonoItem("m2", "乙", MANDARIN, mandarin_spelling, "ma"),
    ]
    report = copar_multivariety.fit(rows, [], tmp_path)
    model = json.loads((tmp_path / "model.json").read_text(encoding="utf-8"))

    assert report["parsed_pairs_by_variety"][CANTONESE] == 1
    assert report["inferred_sites_by_variety"][CANTONESE] == dict.fromkeys(
        ("onset", "rhyme", "tone"), inferred,
    )
    assert model["models"][CANTONESE]["i"]["pairs"] == {"m": {"m": 1 + inferred}}


def test_joint_copar_leaves_disagreeing_target_components_unfilled(tmp_path: Path) -> None:
    """Keep observed tone counts when compatible joint patterns suggest different tones."""
    pytest.importorskip("lingrex")
    rows = [
        MonoItem("c1", "甲", CANTONESE, "ma1", "ma"),
        MonoItem("m1", "甲", MANDARIN, "mā", "ma"),
        MonoItem("c2", "乙", CANTONESE, "ma2", "ma"),
        MonoItem("m2", "乙", MANDARIN, "mā", "ma"),
        MonoItem("m3", "丙", MANDARIN, "mā", "ma"),
    ]
    report = copar_multivariety.fit(rows, [], tmp_path)

    assert report["inferred_sites_by_variety"][CANTONESE] == {"onset": 1, "rhyme": 1, "tone": 0}


def test_joint_wordlist_preserves_distinct_forms_without_aligning_them_arbitrarily(tmp_path: Path) -> None:
    """Keep alternate pronunciations as observed pairs and omit them from completion."""
    wordlist = tmp_path / "joint.tsv"
    alternate = Syllable("m", "a", "2")
    eligible = copar_multivariety._write_joint_wordlist(wordlist, {
        MANDARIN: [("甲", MC_MA, MODERN_MA), ("甲", MC_MA, alternate)],
        CANTONESE: [("甲", MC_MA, MODERN_MA), ("乙", MC_MA, MODERN_MA)],
    })

    rows = wordlist.read_text(encoding="utf-8").splitlines()[1:]
    assert [row.split("\t")[-1] for row in rows] == ["1", "1", "2", "2", "3", "3", "4", "4"]
    assert eligible == {4}


@pytest.mark.parametrize("rows", [[], [MonoItem("a", "甲", MANDARIN, "mā", "!")]])
def test_learn_rejects_training_without_usable_pairs(rows: list[MonoItem]) -> None:
    """Learn rejects training without usable pairs."""
    with pytest.raises(ValueError, match="No CoPaR-compatible training pairs"):
        copar.learn(rows)


def test_write_wordlist_encodes_alignment_and_keeps_repeated_characters_distinct(tmp_path: Path) -> None:
    """Write wordlist encodes alignment and keeps repeated characters distinct."""
    path = tmp_path / "anchors.tsv"
    copar._write_wordlist(path, MANDARIN, [
        ("甲", MC_MA, MODERN_MA),
        ("甲", MC_MA, Syllable("m", "a", "2")),
    ])

    assert path.read_text(encoding="utf-8").splitlines() == [
        "# Wordlist", "", "# DATA",
        "ID\tDOCULECT\tCONCEPT\tSEGMENTS\tALIGNMENT\tSTRUCTURE\tCROSSIDS",
        "#",
        "1\tMC\t甲\tm a level\tm a level\ti n t\t1",
        "2\tmandarin\t甲\tm a 1\tm a 1\ti n t\t1",
        "3\tMC\t甲\tm a level\tm a level\ti n t\t2",
        "4\tmandarin\t甲\tm a 2\tm a 2\ti n t\t2",
    ]


def test_learn_excludes_every_heldout_pair_before_refitting_on_all_pairs() -> None:
    """Learn excludes every heldout pair before refitting on all pairs."""
    pytest.importorskip("lingrex")
    anchors = [
        MonoItem("a", "甲", MANDARIN, "mā", "ma"),
        MonoItem("b", "丙", MANDARIN, "mā", "ma"),
        MonoItem("c", "丁", MANDARIN, "nā", "na"),
        MonoItem("d", "乙", MANDARIN, "nā", "ma"),
        MonoItem("e", "乙", MANDARIN, "má", "na"),
        MonoItem("f", "甲", CANTONESE, "ma1", "ma"),
        MonoItem("g", "乙", "northern_wu", "1ma", "ma"),
        MonoItem("h", "戊", MANDARIN, "", "ma"),
    ]

    models, report = copar.learn(anchors)

    assert report["parsed_pairs_by_variety"] == {MANDARIN: 5, CANTONESE: 1, "northern_wu": 1}
    assert report["mono_parse_failures"] == {"no_item": 1}
    assert set(report["mono_holdout"]) == {MANDARIN}
    fold = report["mono_holdout"][MANDARIN]
    assert (fold["held_out_characters"], fold["held_out_pairs"]) == (1, 2)
    assert fold["components"]["onset"] == pytest.approx({
        "top_1_accuracy": 0,
        "mean_negative_log_likelihood": -(math.log(1 / 6) + math.log(10 / 27)) / 2,
        "mc_context_coverage": 1,
    })
    assert models[MANDARIN]["onset"] == {
        "pairs": {"m": {"m": 2, "n": 1}, "n": {"m": 1, "n": 1}},
        "mc_totals": {"m": 3, "n": 2},
        "modern_totals": {"m": 3, "n": 2},
        "total": 5,
    }
    assert models[MANDARIN]["tone"]["pairs"] == {"level": {"1": 4, "2": 1}}
    assert all(table["total"] == 5 for table in models[MANDARIN].values())


@pytest.mark.parametrize(("pattern", "message"), [
    (("m", "-"), "incomplete"),
    (("Ø", "m"), "incomplete"),
    (("m", "m"), "lost aligned sites"),
])
def test_cluster_rejects_incomplete_or_missing_sites(
    pattern: tuple[str, str], message: str, monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Cluster rejects incomplete or missing sites."""
    lingrex_copar = pytest.importorskip("lingrex.copar")

    class ClusterResult:
        """Simulate CoPaR clustering with the test’s correspondence pattern."""
        cols = [MANDARIN, "MC"]

        def __init__(self, path: str, **kwargs: object) -> None:
            """Initialize an empty cluster result for a fake CoPaR wordlist."""
            self.clusters: dict[tuple[str, tuple[str, str]], list[int]] = {}

        def get_sites(self) -> None:
            """Accept the site extraction call used by the CoPaR adapter."""
            pass

        def cluster_sites(self) -> None:
            """Expose one fixture correspondence pattern for the error checks."""
            self.clusters = {("i", pattern): [1]}

    monkeypatch.setattr(lingrex_copar, "CoPaR", ClusterResult)
    with pytest.raises(ValueError, match=message):
        copar._cluster(MANDARIN, [("甲", MC_MA, MODERN_MA)], tmp_path)


def test_cluster_requires_at_least_one_pair(tmp_path: Path) -> None:
    """Cluster requires at least one pair."""
    pytest.importorskip("lingrex.copar")
    with pytest.raises(ValueError, match="No CoPaR-compatible training pairs for mandarin"):
        copar._cluster(MANDARIN, [], tmp_path)


@pytest.mark.parametrize(("source", "target", "conditional", "prior"), [
    ("m", "m", 7 / 9, 5 / 9),
    ("m", "n", 1 / 6, 1 / 3),
    ("m", "p", 1 / 18, 1 / 9),
    ("k", "m", 5 / 9, 5 / 9),
    ("k", "p", 1 / 9, 1 / 9),
])
def test_conditional_and_component_score_back_off_to_the_modern_prior(
    onset_table: copar.CorrespondenceTable, source: str, target: str, conditional: float, prior: float,
) -> None:
    """Conditional and component score back off to the modern prior."""
    assert copar._conditional(onset_table, source, target, 2.0) == pytest.approx((conditional, prior))
    assert copar._component_score(onset_table, source, target, 2.0) == round(
        math.log(conditional / prior), 10
    )


def test_heldout_metrics_measure_unseen_contexts_and_break_prediction_ties() -> None:
    """Heldout metrics measure unseen contexts and break prediction ties."""
    tied: copar.CorrespondenceTable = {
        "pairs": {"m": {"m": 1, "n": 1}},
        "mc_totals": {"m": 2},
        "modern_totals": {"m": 1, "n": 1},
        "total": 2,
    }
    pairs = [
        ("甲", Syllable("m", "m", "m"), Syllable("n", "n", "n")),
        ("乙", Syllable("k", "k", "k"), Syllable("p", "p", "p")),
    ]

    metrics = copar._heldout_metrics(dict.fromkeys(("onset", "rhyme", "tone"), tied), pairs)

    assert set(metrics) == {"onset", "rhyme", "tone"}
    for component in metrics.values():
        assert component == pytest.approx({
            "top_1_accuracy": 0.5,
            "mean_negative_log_likelihood": -(math.log(13 / 28) + math.log(1 / 7)) / 2,
            "mc_context_coverage": 0.5,
        })


@pytest.mark.parametrize(("scores", "gold_numbers", "expected"), [
    ([], {"1"}, (None, 0.0, 0.0, 0.0)),
    ([("x", "1", 0.8)], set(), (None, 0.0, 0.0, 0.0)),
    ([("x", "2", 0.8)], {"1"}, (None, 0.0, 0.0, 0.0)),
    ([("x", "1", 0.8), ("x", "2", 0.8)], {"1"}, (0.8, 2 / 3, 0.5, 1.0)),
    ([("x", "2", 0.8), ("x", "1", 0.8)], {"1"}, (0.8, 2 / 3, 0.5, 1.0)),
    ([("x", "2", -0.5), ("x", "3", 0.8), ("x", "1", 0.1)], {"1", "2"}, (-0.5, 0.8, 2 / 3, 1.0)),
    ([("x", "1", 0.8), ("x", "2", 0.1), ("x", "3", 0.1), ("x", "4", 0.1)],
     {"1", "2"}, (0.8, 2 / 3, 1.0, 0.5)),
])
def test_best_threshold_respects_score_ties_missing_links_and_precision(
    scores: list[ScoredLink], gold_numbers: set[str], expected: tuple[float | None, float, float, float],
) -> None:
    """Best threshold respects score ties missing links and precision."""
    result = copar._select_score_threshold(scores, {"x": gold_numbers}, len(gold_numbers))
    threshold, f1, precision, recall = expected
    assert result == dict(threshold=threshold, f1=f1, precision=precision, recall=recall)


def test_calibrate_and_load_keep_supported_links_and_skip_unusable_inputs(
    tmp_path: Path, onset_table: copar.CorrespondenceTable
) -> None:
    """Calibrate and load keep supported links and skip unusable inputs."""
    models: copar.CorrespondenceModels = {MANDARIN: {
        "onset": onset_table,
        "rhyme": {"pairs": {"a": {"a": 3}}, "mc_totals": {"a": 3}, "modern_totals": {"a": 3}, "total": 3},
        "tone": {"pairs": {"level": {"1": 3}}, "mc_totals": {"level": 3}, "modern_totals": {"1": 3}, "total": 3},
    }}
    models[CANTONESE] = models[MANDARIN]
    items = [
        PolyItem("usable", "甲", MANDARIN, "mā",
             (MCReading("1", "ma"), MCReading("2", "ma"), MCReading("3", "na"), MCReading("4", "!")), 1),
        PolyItem("bad-modern", "乙", MANDARIN, "!", (MCReading("1", "ma"),), 1),
        PolyItem("untuned", "丙", CANTONESE, "ma1", (MCReading("1", "ma"),), 1),
        PolyItem("unknown", "丁", "northern_wu", "1ma", (MCReading("1", "ma"),), 1),
    ]
    dev = [LabeledPolyItem(items[0], frozenset({"1", "2"}))]
    original_report: copar.TrainingReport = {"parsed_pairs_by_variety": {MANDARIN: 3, CANTONESE: 3}}

    report = copar.calibrate(models, dev, tmp_path, original_report)
    model = json.loads((tmp_path / "model.json").read_text(encoding="utf-8"))

    assert report == json.loads((tmp_path / "fit-summary.json").read_text(encoding="utf-8"))
    assert report["parsed_pairs_by_variety"] == original_report["parsed_pairs_by_variety"]
    assert report["development"][MANDARIN] == {
        "threshold": pytest.approx((math.log(7 / 5) + 2 * math.log(38 / 35)) / 3),
        "alpha": 2.0, "f1": 1.0, "precision": 1.0, "recall": 1.0,
    }
    assert model["models"] == {
        variety: {"i": tables["onset"], "n": tables["rhyme"], "t": tables["tone"]}
        for variety, tables in models.items()
    }
    assert model["thresholds"][CANTONESE] is None
    assert model["smoothing_alpha"] == {MANDARIN: 2.0, CANTONESE: 2.0}
    predict = copar.load(tmp_path)
    assert predict(items) == {"usable": {"1", "2"}}
    assert predict([]) == {}


@pytest.mark.parametrize(("preferred_alpha", "other_scores"), [
    (0.5, [("x", "3", 0.9), ("x", "1", 0.1)]),
    (8.0, [("x", "1", 0.9), ("x", "2", 0.9), ("x", "3", 0.9), ("x", "4", 0.9)]),
])
def test_tune_prioritizes_f1_then_precision_over_preferred_smoothing(
    preferred_alpha: float, other_scores: list[ScoredLink], monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Tune prioritizes F1 then precision over preferred smoothing."""
    item = PolyItem("x", "甲", MANDARIN, "mā", (), 1)

    def score(items: list[PolyItem], tables: copar.ComponentTables, alpha: float) -> list[ScoredLink]:
        """Return fixture scores for a smoothing setting after checking the requested item."""
        assert items == [item]
        return [("x", "1", 0.8)] if alpha == preferred_alpha else other_scores

    monkeypatch.setattr(copar, "_scores", score)
    settings = copar._tune({MANDARIN: {}}, [LabeledPolyItem(item, frozenset({"1", "2"}))])

    assert settings[MANDARIN] == {
        "threshold": 0.8, "alpha": preferred_alpha,
        "f1": 2 / 3, "precision": 1.0, "recall": 0.5,
    }
