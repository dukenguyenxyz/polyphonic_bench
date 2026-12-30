"""Regression tests for CLTS phonetic distance, XXT data hygiene, and bootstrap scoring."""

from __future__ import annotations

import json
import runpy
import sys
from pathlib import Path

import pytest

from sinitic.bootstrap import (
    ClusterItem,
    bootstrap_multiseed_paired_difference,
    bootstrap_multiseed_system,
    bootstrap_paired_difference,
    bootstrap_system,
)
from sinitic.data.io import write_csv
from sinitic.methods import reflex
from sinitic.methods.clts_distance import (
    WeightProfile,
    _load_bipa,
    clts_ipa_distance,
    encode_clts_sound,
    resolve_clts_data_dir,
)

REPO = Path(__file__).resolve().parents[1]
ALL_PROFILES: tuple[WeightProfile, ...] = ("eq30", "vbal37", "bal40")


@pytest.mark.parametrize("profile", ALL_PROFILES)
def test_consonant_neutral_midpoint_eliminates_vowel_quadrangle_bias(
    profile: WeightProfile,
) -> None:
    """Consonants sit at (0.5, 0.5) so d(k, i) == d(k, ɑ) and d(p, i) == d(p, ɑ)."""
    pytest.importorskip("pyclts")
    bipa = _load_bipa(resolve_clts_data_dir())
    vec_k = encode_clts_sound(bipa["k"])
    assert vec_k[-2:] == (0.5, 0.5)

    assert clts_ipa_distance("k", "i", weight_profile=profile) == pytest.approx(
        clts_ipa_distance("k", "ɑ", weight_profile=profile)
    )
    assert clts_ipa_distance("p", "i", weight_profile=profile) == pytest.approx(
        clts_ipa_distance("p", "ɑ", weight_profile=profile)
    )


def test_xxt_builder_repairs_double_tilde_typos() -> None:
    """Zhangzhou duplicate-tilde aĩ̃ is repaired in build_data.py and absent in xxt-v2."""
    from sinitic.xxt import build_data

    assert build_data.TYPO_RHYME_REPAIRS["a\u0129\u0303"] == "a\u0129"
    assert build_data.TYPO_RHYME_REPAIRS["ai\u0303\u0303"] == "a\u0129"
    xxt_v2 = REPO / "_private/benchmark/work/xxt-v2"
    if xxt_v2.is_dir():
        for csv_path in xxt_v2.rglob("*.csv"):
            text = csv_path.read_text(encoding="utf-8")
            assert "\u0129\u0303" not in text, f"Double tilde in {csv_path}"
            assert "i\u0303\u0303" not in text, f"Double tilde in {csv_path}"


def test_active_manifest_digests_and_non_overlapping_scoring(
    tmp_path: Path,
) -> None:
    """score.py loads dataset manifest hashes and variants.py scores non-overlapping items."""
    from sinitic.liu_reverse_lookup import score as score_mod, variants as variants_mod

    manifest = json.loads((REPO / "datasets/wiktionary/manifest.json").read_text(encoding="utf-8"))
    active = score_mod.active_dataset_hashes(REPO / "datasets/wiktionary")
    assert active["test.csv"] == manifest["outputs"]["test.csv"]
    assert active["dev.csv"] == manifest["outputs"]["dev.csv"]

    split_csv = tmp_path / "dev.csv"
    rows = [
        {
            "item_id": "id1",
            "character": "漢",
            "variety": "mandarin",
            "modern_spelling": "han4",
            "candidate_mc_readings": json.dumps(
                [{"reading_number": "1", "baxter": "xanH"}, {"reading_number": "2", "baxter": "kanH"}]
            ),
            "candidate_mc_count": "2",
            "reference_mc_reading_numbers": '["1"]',
            "reference_mc_count": "1",
            "source_rank": "1",
        },
        {
            "item_id": "id2",
            "character": "字",
            "variety": "mandarin",
            "modern_spelling": "zi4",
            "candidate_mc_readings": json.dumps(
                [{"reading_number": "1", "baxter": "dzijH"}, {"reading_number": "2", "baxter": "tsijH"}]
            ),
            "candidate_mc_count": "2",
            "reference_mc_reading_numbers": '["1"]',
            "reference_mc_count": "1",
            "source_rank": "1",
        },
    ]
    write_csv(split_csv, tuple(rows[0].keys()), rows)
    payload = variants_mod.score_non_overlapping(
        split_csv,
        {"id1": {"1"}, "id2": {"1"}},
        {"id1"},
        tmp_path / "eval",
        tmp_path / "summary.json",
    )
    assert payload["full_items"] == 2
    assert payload["overlap_excluded_items"] == 1
    assert payload["non_overlapping_items"] == 1
    assert payload["metrics"]["overall"]["f1"] == pytest.approx(1.0)


def test_multiseed_shared_character_bootstrap_and_downstream_delta() -> None:
    """Multi-seed paired bootstrap supports 3-seed vs 1-run deterministic comparisons."""
    base_run = [
        ClusterItem("i1", "甲", "mandarin", 1, 0, 0, True),
        ClusterItem("i2", "乙", "mandarin", 0, 1, 1, False),
        ClusterItem("i3", "丙", "cantonese", 1, 0, 0, True),
    ]
    seed_runs = [
        base_run,
        [
            ClusterItem("i1", "甲", "mandarin", 1, 0, 0, True),
            ClusterItem("i2", "乙", "mandarin", 1, 0, 0, True),
            ClusterItem("i3", "丙", "cantonese", 1, 0, 0, True),
        ],
        [
            ClusterItem("i1", "甲", "mandarin", 1, 0, 0, True),
            ClusterItem("i2", "乙", "mandarin", 1, 0, 0, True),
            ClusterItem("i3", "丙", "cantonese", 0, 1, 1, False),
        ],
    ]
    s1 = bootstrap_system(base_run, n_resamples=200, seed=42)
    ms1 = bootstrap_multiseed_system([base_run], n_resamples=200, seed=42)
    assert ms1["metrics"]["f1"]["point"] == pytest.approx(s1["metrics"]["f1"]["point"])
    assert ms1["metrics"]["f1"]["ci_low"] == pytest.approx(s1["metrics"]["f1"]["ci_low"])
    assert ms1["metrics"]["f1"]["cross_seed_sd"] == 0.0

    paired = bootstrap_multiseed_paired_difference(
        seed_runs, [base_run], n_resamples=300, seed=42
    )
    assert paired["n_seeds_a"] == 3
    assert paired["n_seeds_b"] == 1
    assert paired["system_a"]["f1"]["cross_seed_sd"] > 0.0
    assert paired["system_b"]["f1"]["cross_seed_sd"] == 0.0
    assert paired["difference"]["f1"]["point"] == pytest.approx(
        paired["system_a"]["f1"]["point"] - paired["system_b"]["f1"]["point"]
    )
    p1 = bootstrap_paired_difference(seed_runs[1], base_run, n_resamples=200, seed=42)
    mp1 = bootstrap_multiseed_paired_difference([seed_runs[1]], [base_run], n_resamples=200, seed=42)
    assert mp1["difference"]["f1"]["ci_high"] == pytest.approx(p1["difference"]["f1"]["ci_high"])

    from sinitic import run_downstream_reconstruction as recon
    b_rows = {("甲", "1"): {"exact": 0.0}, ("乙", "1"): {"exact": 1.0}, ("丙", "1"): {"exact": 0.0}}
    c1 = {("甲", "1"): {"exact": 1.0}, ("乙", "1"): {"exact": 1.0}, ("丙", "1"): {"exact": 0.0}}
    c2 = {("甲", "1"): {"exact": 1.0}, ("乙", "1"): {"exact": 1.0}, ("丙", "1"): {"exact": 1.0}}
    res = recon.paired_multiseed_delta([b_rows, b_rows], [c1, c2], "exact", 200)
    assert res["n_seeds"] == 2.0
    assert res["delta"] == pytest.approx(0.5)
    assert res["cross_seed_sd"] > 0.0
    assert res["lower_95"] <= res["delta"] <= res["upper_95"]


def test_reflex_packaging_and_cutoff_fast_path() -> None:
    """Verify pyproject reflex deps and include_pooled=False parity."""

    pyproject = (REPO / "pyproject.toml").read_text(encoding="utf-8")
    assert "sinopy==0.3.4" in pyproject.split("reflex =")[1].splitlines()[0]
    assert "numpy>=1.26,<3" in pyproject.split("reflex =")[1].splitlines()[0]

    scores = [
        ("i1", "1", 0.1, 0.1),
        ("i1", "2", 0.8, 0.7),
        ("i2", "1", 0.2, 0.2),
        ("i2", "2", 0.9, 0.9),
    ]
    refs = {"i1": {"1"}, "i2": {"1"}}
    var_map = {"i1": "mandarin", "i2": "cantonese"}
    with_pooled = reflex._choose_cutoffs_by_variety(
        scores, refs, var_map, True, cutoff_mode="fine-0.005", include_pooled=True
    )
    without_pooled = reflex._choose_cutoffs_by_variety(
        scores, refs, var_map, True, cutoff_mode="fine-0.005", include_pooled=False
    )
    assert with_pooled["development_metrics"] == without_pooled["development_metrics"]
    assert with_pooled["cutoffs_by_variety"] == without_pooled["cutoffs_by_variety"]
