"""Check the spelling changes used before converting Baxter readings to IPA."""

from __future__ import annotations

import pytest

from sinitic.data.baxter_ipa import (
    baxter_to_clts_components,
    normalize_for_panphon,
    wiktionary_2014_to_1992,
    wiktionary_2014_to_ipa,
)


@pytest.mark.parametrize(
    ("form", "expected"),
    [
        ("ma", "ma"),
        ("kea", "kɛɨ"),
        ("keaX", "kɛɨX"),
        ("keaH", "kɛɨH"),
        ("keat", "kɛt"),
        ("beangX", "bɛngX"),
        ("tsrhae", "tsrhæ"),
        ("'aek", "ʔæk"),
        ("'j+nX", "ʔjɨnX"),
        ("'jw+jH", "ʔjwɨjH"),
    ],
)
def test_wiktionary_2014_to_1992(form: str, expected: str) -> None:
    """Wiktionary 2014 to 1992."""
    assert wiktionary_2014_to_1992(form) == expected


@pytest.mark.parametrize("form", ["", " ma", "ma\n", "Ma", "ma1", "kɛɨ", "maXH", "mXa"])
def test_wiktionary_2014_to_1992_rejects_unsupported_notation(form: str) -> None:
    """Wiktionary 2014 to 1992 rejects unsupported notation."""
    with pytest.raises(ValueError, match="Unsupported Wiktionary Baxter form"):
        wiktionary_2014_to_1992(form)


def test_panphon_keeps_affricates_as_single_segments() -> None:
    """Verify legacy normalize_for_panphon still keeps affricates as single segments."""
    panphon = pytest.importorskip("panphon")
    ipa = normalize_for_panphon("ʦʰaʥi")
    assert panphon.FeatureTable().ipa_segs(ipa) == ["t͡sʰ", "a", "d͡ʑ", "i"]


def test_baxter_ipa_maps_jw_medial_to_labio_palatal_glide_and_preserves_alveolo_palatal_nasal() -> None:
    """Regression test: jw renders as consonant glide ɥ (not vowel y) and ȵ is preserved."""
    pytest.importorskip("sinopy")
    assert wiktionary_2014_to_ipa("kjwa") == "kɥa¹"
    assert wiktionary_2014_to_ipa("'jw+jH") == "ʔɥɨj³"
    assert baxter_to_clts_components("kjwa") == ("kɥa", "level")
    assert baxter_to_clts_components("nyin") == ("ȵin", "level")
    assert baxter_to_clts_components("tsrhak") == ("t͡ʂʰak", "checked")
