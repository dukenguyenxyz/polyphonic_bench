"""Verify the CLTS v2 30-dim vectorizer, offline catalog, blind coverage, and legacy replay."""

from __future__ import annotations

import csv
import json
import sqlite3
from contextlib import closing
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest

from sinitic.data.baxter_ipa import baxter_to_clts_components
from sinitic.data.dataset import MCReading, PolyItem
from sinitic.data.modern_ipa import ipa_realizations
from sinitic.data.phonetic_normalization import Syllable, parse_baxter, parse_modern
from sinitic.downstream import target_tokens
from sinitic.methods import phonetic_distance as distance
from sinitic.methods.clts_distance import (
    CLTS_DATA_ENV,
    DEFAULT_CLTS_DIR,
    FEATURE_NAMES,
    WEIGHT_PROFILES,
    WeightProfile,
    _load_bipa,
    clts_catalog_metadata,
    clts_ipa_distance,
    clts_segmental_distance,
    clts_tokens,
    clts_vectors,
    encode_clts_sound,
    normalize_wiktionary_component,
    normalize_xxt_component,
    resolve_clts_data_dir,
    scan_ipa_segments,
    verify_clts_catalog,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
DATASETS_DIR = REPO_ROOT / "datasets" / "wiktionary"
ALL_PROFILES: tuple[WeightProfile, ...] = ("eq30", "vbal37", "bal40")


def test_offline_clts_catalog_resolution_metadata_and_verification(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Resolve explicit -> SINITIC_CLTS_DATA -> default and fail fast when absent."""
    pytest.importorskip("pyclts")
    catalog_dir = resolve_clts_data_dir()

    if DEFAULT_CLTS_DIR.is_dir():
        monkeypatch.delenv(CLTS_DATA_ENV, raising=False)
        assert resolve_clts_data_dir() == DEFAULT_CLTS_DIR.resolve()
    else:
        monkeypatch.delenv(CLTS_DATA_ENV, raising=False)
        with pytest.raises(FileNotFoundError, match=CLTS_DATA_ENV):
            resolve_clts_data_dir()

    metadata = verify_clts_catalog(catalog_dir)
    assert metadata["version"] == "2.3.0"
    assert metadata["name"] == "cldf-clts/clts"
    assert metadata["archive_sha256"] == (
        "d1a15607f88e1ae197da651907341377a2c5756c07315a7a2fbf57e77b76fff8"
    )
    assert metadata["manifest_sha256"] is not None and len(metadata["manifest_sha256"]) == 64
    assert metadata["file_count"] == 88
    monkeypatch.setenv(CLTS_DATA_ENV, str(catalog_dir))
    assert clts_catalog_metadata() == metadata

    missing = tmp_path / "missing-clts"
    monkeypatch.setenv(CLTS_DATA_ENV, str(missing))
    with pytest.raises(FileNotFoundError, match=CLTS_DATA_ENV):
        resolve_clts_data_dir()

    # Explicit path takes precedence over a broken environment variable.
    assert resolve_clts_data_dir(catalog_dir) == catalog_dir


def test_weight_profile_totals_and_hand_computed_distances() -> None:
    """Check profile sums (30, 37, 40) and hand-computed stop and vowel distances."""
    pytest.importorskip("pyclts")
    assert len(FEATURE_NAMES) == 30
    assert sum(WEIGHT_PROFILES["eq30"]) == 30.0
    assert sum(WEIGHT_PROFILES["vbal37"]) == 37.0
    assert sum(WEIGHT_PROFILES["bal40"]) == 40.0

    # On bal40: d(p, b) = 2/40 = 0.05; d(p, k) = 4/40 = 0.10 = 2 * d(p, b).
    assert clts_ipa_distance("p", "b", weight_profile="bal40") == pytest.approx(0.05)
    assert clts_ipa_distance("p", "k", weight_profile="bal40") == pytest.approx(0.10)
    assert clts_ipa_distance("p", "k", weight_profile="bal40") > clts_ipa_distance(
        "p", "b", weight_profile="bal40"
    )
    # On bal40: d(i, a) = 4 * (12/14) / 40 = 3/35; d(i, u) = (4*0.8 + 2*1.0) / 40 = 0.13.
    assert clts_ipa_distance("i", "a", weight_profile="bal40") == pytest.approx(3 / 35)
    assert clts_ipa_distance("i", "u", weight_profile="bal40") == pytest.approx(0.13)
    # On vbal37: d(i, a) = (24/7) / 37; d(i, u) = 5.2 / 37.
    assert clts_ipa_distance("i", "a", weight_profile="vbal37") == pytest.approx((24 / 7) / 37)
    assert clts_ipa_distance("i", "u", weight_profile="vbal37") == pytest.approx(5.2 / 37)


def test_unhandled_feature_guard_raises_value_error() -> None:
    """Fail fast on any unrecognized CLTS sound type or non-None featuredict key/value."""
    fake_bad_type = SimpleNamespace(type=lambda: "diphthong", name="ai", featuredict={})
    with pytest.raises(ValueError, match="Unsupported CLTS sound type"):
        encode_clts_sound(fake_bad_type)

    fake_bad_key = SimpleNamespace(
        type=lambda: "consonant",
        name="synthetic click",
        featuredict={"phonation": "voiceless", "place": "bilabial", "manner": "stop", "ejection": "ejective"},
    )
    with pytest.raises(ValueError, match="Unhandled CLTS consonant feature ejection"):
        encode_clts_sound(fake_bad_key)

    fake_bad_val = SimpleNamespace(
        type=lambda: "vowel",
        name="synthetic ultra-long vowel",
        featuredict={"height": "close", "centrality": "front", "roundedness": "unrounded", "duration": "ultra-long"},
    )
    with pytest.raises(ValueError, match="Unhandled CLTS vowel feature duration"):
        encode_clts_sound(fake_bad_val)


@pytest.mark.parametrize("profile", ALL_PROFILES)
def test_critical_phonetic_contrasts_and_affricate_invariance(profile: WeightProfile) -> None:
    """Preserve all critical phonetic contrasts and unify affricate orthographies."""
    pytest.importorskip("pyclts")
    dist = lambda a, b: clts_ipa_distance(a, b, weight_profile=profile)

    for left, right in (
        ("ɿ", "ʮ"),
        ("ʅ", "ʯ"),
        ("ɹ̩", "ɹ̩ʷ"),
        ("e", "e̞"),
        ("a", "ä"),
        ("t", "t̚"),
        ("p", "p̚"),
        ("k", "k̚"),
        ("ȵ", "ɲ"),
        ("n̠ʲ", "ȵ"),
        ("n̠ʲ", "ɲ"),
        ("p", "b̥"),
        ("b", "b̥"),
    ):
        value = dist(left, right)
        assert value is not None and value > 0.0, (profile, left, right, value)

    # Devoiced lenis b̥ sits midway between p and b.
    assert dist("p", "b̥") == pytest.approx(dist("b", "b̥"))
    assert dist("p", "b̥") < dist("p", "b")

    # Affricate orthography invariance across untied, tied, and ligated forms.
    for left, right in (
        ("ts", "t͡s"),
        ("ts", "ʦ"),
        ("tʂ", "ʈ͡ʂ"),
        ("tʂ", "ʈʂ"),
        ("tɕ", "t͡ɕ"),
        ("tɕ", "ʨ"),
        ("dz", "d͡z"),
        ("dz", "ʣ"),
        ("dʑ", "d͡ʑ"),
        ("dʐ", "ɖ͡ʐ"),
        ("tʃ", "t͡ʃ"),
        ("dʒ", "d͡ʒ"),
        ("ɡ", "g"),
        ("ɡ̊", "ɡ̥"),
        ("ŋ̍", "ŋ̩"),
        ("ẽ̞", "ẽ̞"),
        ("ɚ", "ə˞"),
    ):
        assert dist(left, right) == 0.0, (profile, left, right)


@pytest.mark.parametrize("profile", ALL_PROFILES)
def test_strict_monotonic_vowel_ordering(profile: WeightProfile) -> None:
    """Check strict monotonicity along height and centrality axes for all 3 weight profiles."""
    pytest.importorskip("pyclts")
    dist = lambda a, b: clts_ipa_distance(a, b, weight_profile=profile)

    assert 0.0 < dist("e", "e̞") < dist("e", "ɛ") < dist("e", "a")
    assert 0.0 < dist("a", "ä") < dist("a", "ɑ")
    assert 0.0 < dist("i", "ɪ") < dist("i", "e") < dist("i", "ɛ") < dist("i", "a")
    assert 0.0 < dist("u", "ʊ") < dist("u", "o") < dist("u", "ɔ") < dist("u", "ɒ")


@pytest.mark.parametrize("malformed", ["?", "i?", "a0", "?ʯ", "\u0303ɪk", "t\u0361", "\u0361s", "ʰa"])
def test_malformed_inputs_and_boundary_safety(malformed: str) -> None:
    """Reject malformed strings and orphaned boundary modifiers while allowing glide shifts."""
    pytest.importorskip("pyclts")
    assert clts_vectors(malformed) is None
    assert clts_ipa_distance(malformed, malformed) is None
    assert clts_segmental_distance((malformed, "a"), ("k", "a")) is None

    assert clts_segmental_distance(("kj", "a"), ("k", "ja")) == 0.0
    assert clts_segmental_distance(("h", ""), ("", "h")) == 0.0
    assert clts_segmental_distance(("t", "ʰa"), ("tʰ", "a")) is None
    assert clts_segmental_distance(("", ""), ("", "")) is None


def test_wiktionary_blind_input_coverage_and_baxter_inventory() -> None:
    """Verify 100% blind coverage on all Phase 1 Wiktionary splits and all 3,317 Baxter forms."""
    pytest.importorskip("pyclts")
    pytest.importorskip("sinopy")
    csv_paths = sorted(DATASETS_DIR.glob("*.csv")) + sorted(
        (DATASETS_DIR / "localities").glob("*/*.csv")
    )
    assert len(csv_paths) == 24

    baxter_forms: set[str] = set()
    wiki_segments: set[str] = set()
    for path in csv_paths:
        is_locality = "localities" in path.parts
        with path.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                # Strict RSG §12 blindness: read input columns only, never reference links.
                variety = row["variety"]
                spelling = row["modern_spelling"]
                locality = row.get("locality", "") or (path.parent.name if is_locality else "")
                syllable, reason = parse_modern(spelling, variety)
                assert syllable is not None, (path.name, spelling, variety, reason)
                assert distance.clts_joined_score(syllable, syllable, variety, locality) == 0.0, (
                    path.name,
                    spelling,
                    variety,
                    locality,
                )
                for _, onset, rhyme in ipa_realizations(syllable, variety, locality):
                    for part in (onset, rhyme):
                        segs = scan_ipa_segments(normalize_wiktionary_component(part))
                        assert segs is not None, (path.name, part)
                        wiki_segments.update(segs)
                if "mc_baxter" in row:
                    baxter_forms.add(row["mc_baxter"])
                else:
                    candidates = json.loads(row["candidate_mc_readings"])
                    baxter_forms.update(c["baxter"] for c in candidates)

    assert len(baxter_forms) == 3317
    tokenized: set[tuple[str, ...]] = set()
    for form in sorted(baxter_forms):
        syllable, reason = parse_baxter(form)
        assert syllable is not None, (form, reason)
        segmental, tone = baxter_to_clts_components(form)
        assert tone == syllable.tone, form
        assert clts_vectors(segmental, profile="none") is not None, (form, segmental)
        assert distance.clts_joined_score(syllable, syllable, None, "") == 0.0, form
        tokenized.add(target_tokens(form))
    assert len(tokenized) == 3317
    assert len(wiki_segments) >= 100


def test_zero_feature_collisions_across_combined_inventory_all_profiles() -> None:
    """Assert 0 vector collisions across all canonical CLTS sounds in Wiktionary+Baxter+XXT+Zhou."""
    pytest.importorskip("pyclts")
    pytest.importorskip("sinopy")
    bipa = _load_bipa(resolve_clts_data_dir())
    segments: set[str] = {
        "i", "ɪ", "e", "e̞", "ɛ", "a", "ä", "ɑ", "ɒ", "ɔ", "o", "ʊ", "u", "ʏ", "y",
        "ɿ", "ʅ", "ʮ", "ʯ", "ɹ̩", "ɻ̩", "ɹ̩ʷ", "ɻ̩ʷ", "ɚ",
        "p", "b", "b̥", "p̚", "t", "t̚", "k", "k̚", "ɡ", "ɡ̊", "ȵ", "ɲ", "n̠ʲ", "ŋ", "ŋ̍", "ɲ̍", "ɥ", "ʔ",
    }

    # Wiktionary + Baxter inputs (blind to reference labels).
    baxter_forms: set[str] = set()
    for path in sorted(DATASETS_DIR.glob("*.csv")) + sorted(
        (DATASETS_DIR / "localities").glob("*/*.csv")
    ):
        is_locality = "localities" in path.parts
        with path.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                syllable, _ = parse_modern(row["modern_spelling"], row["variety"])
                assert syllable is not None
                loc = row.get("locality", "") or (path.parent.name if is_locality else "")
                for _, onset, rhyme in ipa_realizations(syllable, row["variety"], loc):
                    for part in (onset, rhyme):
                        segs = scan_ipa_segments(normalize_wiktionary_component(part))
                        assert segs is not None
                        segments.update(segs)
                if "mc_baxter" in row:
                    baxter_forms.add(row["mc_baxter"])
                else:
                    baxter_forms.update(
                        c["baxter"] for c in json.loads(row["candidate_mc_readings"])
                    )
    for form in baxter_forms:
        segmental, _ = baxter_to_clts_components(form)
        segs = scan_ipa_segments(segmental)
        assert segs is not None
        segments.update(segs)

    # XXT v2 inputs when private cohort is present.
    xxt_v2 = REPO_ROOT / "benchmark" / "work" / "xxt-v2"
    if (xxt_v2 / "manifest.json").is_file():
        outputs = json.loads((xxt_v2 / "manifest.json").read_text(encoding="utf-8"))["outputs"]
        for name in outputs:
            path = xxt_v2 / name
            is_zhou = name.startswith(("main/", "local/")) or path.parent.name == "016"
            with path.open(encoding="utf-8", newline="") as stream:
                for row in csv.DictReader(stream):
                    forms = [row["modern_spelling"]]
                    if is_zhou:
                        if "mc_baxter" in row:
                            forms.append(row["mc_baxter"])
                        else:
                            forms.extend(
                                c["baxter"] for c in json.loads(row["candidate_mc_readings"])
                            )
                    for form in forms:
                        onset, rhyme, _ = form.split("|")
                        for part in (onset, rhyme):
                            segs = scan_ipa_segments(normalize_xxt_component(part))
                            assert segs is not None
                            segments.update(segs)

    # Zhou-016 raw DB when available.
    db_path = REPO_ROOT / "benchmark" / "data" / "sources.sqlite"
    if db_path.is_file():
        with closing(sqlite3.connect(f"file:{db_path}?mode=ro", uri=True)) as db:
            for (payload,) in db.execute(
                "SELECT payload FROM raw WHERE source='xxt' AND survey='016'"
            ):
                row = json.loads(payload)
                if not row.get("C") or not row.get("D"):
                    continue
                for part in (row["C"], row["D"]):
                    segs = scan_ipa_segments(normalize_xxt_component(part))
                    assert segs is not None
                    segments.update(segs)

    by_name: dict[str, Any] = {}
    for seg in sorted(segments):
        sound = bipa[seg]
        assert sound.type() in ("consonant", "vowel"), (seg, sound.type())
        by_name[str(sound.name)] = sound

    vectors_by_name = {name: encode_clts_sound(sound) for name, sound in by_name.items()}
    assert len(set(vectors_by_name.values())) == len(by_name)

    # Verify zero pairwise zero-distance collisions across all 3 weight profiles.
    canonical_graphemes = sorted({str(sound.s) for sound in by_name.values()})
    assert len(canonical_graphemes) == len(by_name)
    for profile in ALL_PROFILES:
        weights = WEIGHT_PROFILES[profile]
        weighted_vectors = {
            tuple(w * x for w, x in zip(weights, vec))
            for vec in vectors_by_name.values()
        }
        assert len(weighted_vectors) == len(by_name), profile


def test_legacy_panphon_checkpoints_replay_bit_identically(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Preserve bit-exact PanPhon arithmetic and checkpoint replay across all metric IDs."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("panphon")
    pytest.importorskip("pyclts")
    from sinitic.methods import reflex, reflex_network as net

    # Direct bit-exact arithmetic check on _feature_edit(feature_span=2.0).
    a = distance._vectors("t͡sʰä")
    b = distance._vectors("pʰɑ")
    assert a is not None and b is not None
    expected = sum(abs(x - y) for x, y in zip(a[0], b[0])) / (2 * len(a[0]))
    assert distance._feature_edit([a[0]], [b[0]]) == expected
    assert distance._feature_edit([a[0]], [b[0]], feature_span=2.0, weights=None) == expected

    mc = Syllable("m", "a", "level")
    modern = Syllable("m", "a", "1")
    vocab = net.Vocabulary.from_training_pairs([net.ParsedTrainingPair("甲", "mandarin", mc, modern)])
    model = net.FormNetworks(len(vocab.tokens), 4, False)
    monkeypatch.setattr(net, "predict", lambda *args: [(Syllable("n", "a", "1"), "")])
    item = PolyItem("a", "甲", "mandarin", "mā", (MCReading("1", "ma"),), 1)

    for metric in (
        None,
        "modern-ipa-dump-20261101",
        "modern-ipa-joined-v1",
        "modern-ipa-clts-joined-v1",
        "modern-ipa-clts-eq30-v1",
        "modern-ipa-clts-vbal37-v1",
    ):
        ckpt_dir = tmp_path / (metric or "legacy-none")
        ckpt_dir.mkdir()
        saved: dict[str, Any] = {
            "state_dict": model.state_dict(),
            "hidden": 4,
            "vocab": vocab.tokens,
            "bidirectional": False,
            "cutoffs": {"forward_cutoff": 0.10, "reverse_cutoff": None},
        }
        if metric is not None:
            saved["distance_metric"] = metric
        torch.save(saved, ckpt_dir / "model.pt")
        links = reflex.load(ckpt_dir, bidirectional=False)([item])
        if metric is None:
            assert links == {}
        else:
            assert links == {"a": {"1"}}, metric


def test_reflex_fit_accepts_explicit_distance_metric_and_rejects_conflicts(
    tmp_path: Path,
) -> None:
    """Allow explicit CLTS/PanPhon metric IDs and reject conflicting flags."""
    torch = pytest.importorskip("torch")
    pytest.importorskip("pyclts")
    from sinitic.data.dataset import LabeledPolyItem, MonoItem
    from sinitic.methods import reflex

    torch.set_num_threads(1)
    train = [
        MonoItem(f"m{i}", ch, "mandarin", "mā", "ma")
        for i, ch in enumerate("甲乙丙丁")
    ]
    dev = [
        LabeledPolyItem(
            PolyItem("d1", "山", "mandarin", "mā", (MCReading("1", "ma"),), 1),
            frozenset({"1"}),
        )
    ]
    with pytest.raises(ValueError, match="Cannot combine"):
        reflex.fit(
            train, dev, tmp_path / "bad-combo",
            bidirectional=False, epochs=1, hidden=4,
            split_distance=True, distance_metric="modern-ipa-clts-eq30-v1",
        )
    with pytest.raises(ValueError, match="Unknown distance metric"):
        reflex.fit(
            train, dev, tmp_path / "bad-name",
            bidirectional=False, epochs=1, hidden=4,
            distance_metric="nonexistent-metric",
        )

    report = reflex.fit(
        train, dev, tmp_path / "eq30",
        bidirectional=False, epochs=1, hidden=4,
        distance_metric="modern-ipa-clts-eq30-v1",
    )
    assert report["distance_metric"] == "modern-ipa-clts-eq30-v1"
    saved = torch.load(tmp_path / "eq30" / "model.pt", weights_only=True)
    assert saved["distance_metric"] == "modern-ipa-clts-eq30-v1"

