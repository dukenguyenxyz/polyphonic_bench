"""Verify XXT CLTS v2 scoring, blind xxt-v2 + Zhou-016 coverage, staging, and legacy replay."""

from __future__ import annotations

import csv
import json
import sqlite3
from contextlib import closing
from pathlib import Path

import pytest

from sinitic.xxt.build_data import DATA
from sinitic.data.io import file_hash
from sinitic.methods.clts_distance import (
    CLTS_DATA_ENV,
    clts_ipa_distance,
    verify_clts_catalog,
)
from sinitic.xxt.xxt_adapter import (
    clts_joined_score,
    clts_joined_score_eq30,
    clts_joined_score_vbal37,
    components,
    historical_tokens,
    install,
    joined_score,
    original_score,
    parse,
    split_score,
    xxt_to_clts_ipa,
)


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        ("ZERO", ""),
        ("0", ""),
        ("ᴇ", "e\u031e"),
        ("uᴇ", "ue\u031e"),
        ("A", "ä"),
        ("Aʔ", "äʔ"),
        ("Ãɲ", "ä\u0303ɲ"),
        ("iA\u0303ɲ", "iä\u0303ɲ"),
        ("Y", "ʏ"),
        # Native CLTS symbols remain completely untouched.
        ("ɿ", "ɿ"),
        ("ʅ", "ʅ"),
        ("ʮ", "ʮ"),
        ("ʯ", "ʯ"),
        ("ȵ", "ȵ"),
        ("ɲ̍", "ɲ̍"),
        ("ŋ̍", "ŋ̍"),
        ("ts", "ts"),
        ("tʂ", "tʂ"),
        ("tɕ", "tɕ"),
        ("dz", "dz"),
        ("dʑ", "dʑ"),
        ("dʐ", "dʐ"),
    ],
)
def test_xxt_minimal_clts_normalization(raw: str, expected: str) -> None:
    """Apply only approved XXT Sinological mappings and keep native CLTS symbols intact."""
    assert xxt_to_clts_ipa(raw) == expected


def test_xxt_clts_contrasts_boundary_safety_and_reverse_scoring() -> None:
    """Verify XXT CLTS modern and reverse Zhou-016 scoring across all 3 weight profiles."""
    pytest.importorskip("pyclts")
    left = parse("kj|A|51")[0]
    right = parse("k|jä|24")[0]
    for scorer in (clts_joined_score, clts_joined_score_eq30, clts_joined_score_vbal37):
        assert scorer(left, right, "northern_wu", "") == pytest.approx(0.15)
        assert scorer(left, right, None, "") == pytest.approx(0.15)

        # Native contrasts preserved on both modern and Zhou-016 reverse directions.
        assert scorer(parse("ȵ|i|平")[0], parse("ɲ|i|平")[0], None, "") > 0.0
        assert scorer(parse("ZERO|ɿ|55")[0], parse("ZERO|ʮ|55")[0], "mandarin", "") > 0.0
        assert scorer(parse("ZERO|ʅ|55")[0], parse("ZERO|ʯ|55")[0], "mandarin", "") > 0.0
        assert scorer(parse("p|e|55")[0], parse("p|ᴇ|55")[0], "northern_wu", "") > 0.0

        # Unligated vs ligated affricates have zero distance.
        assert scorer(parse("ts|a|55")[0], parse("t͡s|a|55")[0], None, "") == 0.0
        assert scorer(parse("tʂ|a|55")[0], parse("ʈ͡ʂ|a|55")[0], None, "") == 0.0
        assert scorer(parse("tɕ|a|55")[0], parse("t͡ɕ|a|55")[0], None, "") == 0.0

        # Malformed or orphaned boundary diacritics return None.
        assert scorer(parse("t|ʰa|55")[0], parse("tʰ|a|55")[0], "mandarin", "") is None
        assert scorer(parse("k|?A|51")[0], right, "northern_wu", "") is None

    # Historical tokens preserve native ȵ and unify affricates cleanly.
    assert historical_tokens("ȵ|i|平") == ("ȵ", "i", "平")
    assert historical_tokens("tsʰ|ɑŋ|平") == ("tsʰ", "ɑ", "ŋ", "平")
    assert historical_tokens("tʂ|ɑŋ|平") == ("ʈʂ", "ɑ", "ŋ", "平")


def test_xxt_v2_blind_coverage_all_52_files() -> None:
    """Verify 100% blind CLTS coverage across all 52 files in benchmark/work/xxt-v2/."""
    pytest.importorskip("pyclts")
    root = DATA.parent / "work" / "xxt-v2"
    if not root.exists():
        pytest.skip("Private xxt-v2 cohort unavailable")
    outputs = json.loads((root / "manifest.json").read_text(encoding="utf-8"))["outputs"]
    assert len(outputs) == 52

    modern: set[str] = set()
    historical: set[str] = set()
    for name, digest in outputs.items():
        path = root / name
        assert file_hash(path) == digest, name
        is_zhou = name.startswith(("main/", "local/")) or path.parent.name == "016"
        with path.open(encoding="utf-8", newline="") as stream:
            for row in csv.DictReader(stream):
                # Strict RSG §12 blindness: input columns only, never reference labels.
                modern.add(row["modern_spelling"])
                if is_zhou:
                    if "mc_baxter" in row:
                        historical.add(row["mc_baxter"])
                    else:
                        candidates = json.loads(row["candidate_mc_readings"])
                        historical.update(c["baxter"] for c in candidates)

    assert modern and historical
    for form in sorted(modern):
        syllable, _ = parse(form)
        assert clts_joined_score(syllable, syllable, "mandarin", "") == 0.0, form
    for form in sorted(historical):
        syllable, _ = parse(form)
        assert clts_joined_score(syllable, syllable, None, "") == 0.0, form
        tokens = historical_tokens(form)
        assert tokens and tokens[-1] == syllable.tone, form


def test_zhou_016_complete_sqlite_coverage() -> None:
    """Verify 100% native CLTS coverage on all 25,519 complete Zhou-016 entries."""
    pytest.importorskip("pyclts")
    source = DATA / "sources.sqlite"
    if not source.is_file():
        pytest.skip("Private XXT source database unavailable")
    complete = 0
    with closing(sqlite3.connect(f"file:{source}?mode=ro", uri=True)) as db:
        for (payload,) in db.execute(
            "SELECT payload FROM raw WHERE source='xxt' AND survey='016'"
        ):
            row = json.loads(payload)
            onset, rhyme = row.get("C"), row.get("D")
            if not onset or not rhyme:
                continue
            complete += 1
            syllable, _ = parse(f"{'ZERO' if onset == '0' else onset}|{rhyme}|平")
            assert clts_joined_score(syllable, syllable, None, "") == 0.0, (onset, rhyme)
            assert historical_tokens(f"{'ZERO' if onset == '0' else onset}|{rhyme}|平")
    assert complete == 25519


def test_xxt_install_registers_clts_and_preserves_legacy_panphon_scorers(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Register XXT CLTS default and stress-test scorers while preserving v1/v2/joined-v1."""
    pytest.importorskip("torch")
    from sinitic import downstream
    from sinitic.methods import copar, reflex

    monkeypatch.setattr(copar, "parse_baxter", copar.parse_baxter)
    monkeypatch.setattr(copar, "parse_modern", copar.parse_modern)
    monkeypatch.setattr(reflex, "parse_baxter", reflex.parse_baxter)
    monkeypatch.setattr(reflex, "parse_modern", reflex.parse_modern)
    monkeypatch.setattr(reflex, "JOINED_METRIC", reflex.JOINED_METRIC)
    monkeypatch.setattr(reflex, "SPLIT_METRIC", reflex.SPLIT_METRIC)
    monkeypatch.setattr(reflex, "SCORERS", dict(reflex.SCORERS))
    monkeypatch.setattr(downstream, "target_tokens", downstream.target_tokens)

    install()
    assert reflex.JOINED_METRIC == "xxt-zhou-016-clts-joined-v1"
    assert reflex.SPLIT_METRIC == "xxt-zhou-016-v2"
    assert set(reflex.SCORERS) == {
        "xxt-zhou-016-clts-joined-v1",
        "xxt-zhou-016-clts-eq30-v1",
        "xxt-zhou-016-clts-vbal37-v1",
        "xxt-zhou-016-joined-v1",
        "xxt-zhou-016-v2",
        "xxt-zhou-016-v1",
    }
    assert reflex.SCORERS["xxt-zhou-016-joined-v1"] is joined_score
    assert reflex.SCORERS["xxt-zhou-016-v2"] is split_score
    assert reflex.SCORERS["xxt-zhou-016-v1"] is original_score


def test_zhou_ipa_preserves_tone_and_zero() -> None:
    """Reject romanized Baxter inputs and retain Zhou segment and tone distinctions."""
    assert historical_tokens("ɖ|iɑŋ|平") == ("ɖ", "i", "ɑ", "ŋ", "平")
    assert historical_tokens("ȵ|i|平") != historical_tokens("ɳ|i|平")
    one = parse("ZERO|ɑ|35")[0]
    two = parse("ZERO|ɑ|51")[0]
    assert components(one, two)["total"] == pytest.approx(0.15)
    assert components(one, parse("ZERO|?|35")[0]) is None
    with pytest.raises(ValueError):
        parse("drjang")
