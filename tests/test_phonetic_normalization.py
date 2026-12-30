"""Test pronunciation splitting and diagnostics for malformed forms."""

from __future__ import annotations

import pytest

from sinitic.data.phonetic_normalization import (
    HOKKIEN_TONES,
    MANDARIN_TONES,
    ZERO_ONSET,
    ModernFailure,
    Syllable,
    normalize_modern_spelling,
    parse_baxter,
    parse_modern,
    strip_diacritics,
)
from sinitic.data.varieties import TARGET_VARIETIES, Variety


@pytest.mark.parametrize(
    ("form", "expected"),
    [
        ("ma", Syllable("m", "a", "level")),
        ("kaeX", Syllable("k", "ae", "rising")),
        ("ket", Syllable("k", "et", "checked")),
        ("kip", Syllable("k", "ip", "checked")),
        ("kwok", Syllable("k", "wok", "checked")),
        ("kuwH", Syllable("k", "uw", "departing")),
        ("kjuwng", Syllable("k", "juwng", "level")),
        ("ngjuwng", Syllable("ng", "juwng", "level")),
        ("tsyhe", Syllable("tsyh", "e", "level")),
        ("a", Syllable(ZERO_ONSET, "a", "level")),
        ("  aH\t\n", Syllable(ZERO_ONSET, "a", "departing")),
        ("+", Syllable(ZERO_ONSET, "PLUS", "level")),
        ("'j+j", Syllable("'", "jPLUSj", "level")),
        ("'j+nX", Syllable("'", "jPLUSn", "rising")),
        ("kj+nH", Syllable("k", "jPLUSn", "departing")),
    ],
)
def test_parse_baxter_splits_onset_rhyme_and_tone(form: str, expected: Syllable) -> None:
    """Parse Baxter splits onset rhyme and tone."""
    assert parse_baxter(form) == (expected, "")


@pytest.mark.parametrize(
    "form",
    ["", " \t\n", "Ma", "mā", "ma1", "ma-", "ma ka", "ma\nka", "’ja", "mXa", "maXH", "X"],
)
def test_parse_baxter_rejects_invalid_notation(form: str) -> None:
    """Parse Baxter rejects invalid notation."""
    assert parse_baxter(form) == (None, "invalid_baxter_notation")


@pytest.mark.parametrize("form", ["ng", "ngX", "ngH", "'"])
def test_parse_baxter_rejects_stems_without_a_nucleus(form: str) -> None:
    """Parse Baxter rejects stems without a nucleus."""
    assert parse_baxter(form) == (None, "unparsed_baxter_syllable")


@pytest.mark.parametrize(
    ("variety", "form", "expected"),
    [
        ("mandarin", " ZHĀNG ", ("zh", "ang", "1")),
        ("mandarin", "chéng", ("ch", "eng", "2")),
        ("mandarin", "nǚ", ("n", "v", "3")),
        ("mandarin", "lu\u0308\u0300", ("l", "v", "4")),
        ("mandarin", "lüe", ("l", "ve", "5")),
        ("mandarin", "àn", (ZERO_ONSET, "an", "4")),
        ("mandarin", "bê̄", ("b", "ê", "1")),
        ("mandarin", "nê̌", ("n", "ê", "3")),
        ("mandarin", "m̄", (ZERO_ONSET, "m", "1")),
        ("mandarin", "ńg", (ZERO_ONSET, "ng", "2")),
        ("mandarin", "hng", ("h", "ng", "5")),
        ("cantonese", " GWAA1 ", ("gw", "aa", "1")),
        ("cantonese", "kwai2", ("kw", "ai", "2")),
        ("cantonese", "aa3", (ZERO_ONSET, "aa", "3")),
        ("cantonese", "m4", (ZERO_ONSET, "m", "4")),
        ("cantonese", "ng5", (ZERO_ONSET, "ng", "5")),
        ("cantonese", "ngok6", ("ng", "ok", "6")),
        ("cantonese", "gaak3-2", ("g", "aak", "3")),
        ("cantonese", " GAA1-6 ", ("g", "aa", "1")),
        ("cantonese", "gaa6-1", ("g", "aa", "6")),
        ("southern_min_hokkien", "chhia", ("chh", "ia", "1")),
        ("southern_min_hokkien", "á", (ZERO_ONSET, "a", "2")),
        ("southern_min_hokkien", "khì", ("kh", "i", "3")),
        ("southern_min_hokkien", "tap", ("t", "ap", "4")),
        ("southern_min_hokkien", "put", ("p", "ut", "4")),
        ("southern_min_hokkien", "kek", ("k", "ek", "4")),
        ("southern_min_hokkien", "sahⁿ", ("s", "ahnn", "4")),
        ("southern_min_hokkien", "sa̍hⁿ", ("s", "ahnn", "8")),
        ("southern_min_hokkien", "--sahⁿ", ("s", "ahnn", "light")),
        ("southern_min_hokkien", "keh", ("k", "eh", "4")),
        ("southern_min_hokkien", "tân", ("t", "an", "5")),
        ("southern_min_hokkien", "goǎi", ("g", "oai", "6")),
        ("southern_min_hokkien", "m̄", (ZERO_ONSET, "m", "7")),
        ("southern_min_hokkien", "chia̍h", ("ch", "iah", "8")),
        ("southern_min_hokkien", "hŏng", ("h", "ong", "9")),
        ("southern_min_hokkien", "chăng", ("ch", "ang", "9")),
        ("southern_min_hokkien", "--hŏng", ("h", "ong", "light")),
        ("southern_min_hokkien", "chőng", ("ch", "ong", "9")),
        ("southern_min_hokkien", " --BŌE ", ("b", "oe", "light")),
        ("southern_min_hokkien", "ngô͘", ("ng", "oo", "5")),
        ("southern_min_hokkien", "chiⁿ", ("ch", "inn", "1")),
        ("southern_min_hokkien", "n̂g", (ZERO_ONSET, "ng", "5")),
        ("southern_min_hokkien", "ngh", (ZERO_ONSET, "ngh", "4")),
        ("southern_min_hokkien", "pn̄g", ("p", "ng", "7")),
        ("northern_wu", " 0VA0 ", ("v", "a", "0")),
        ("northern_wu", "1tshan", ("tsh", "an", "1")),
        ("northern_wu", "2ng", (ZERO_ONSET, "ng", "2")),
        ("northern_wu", "3gnian", ("gn", "ian", "3")),
        ("northern_wu", "4gn", (ZERO_ONSET, "gn", "4")),
        ("northern_wu", "4n", (ZERO_ONSET, "n", "4")),
        ("northern_wu", "5m", (ZERO_ONSET, "m", "5")),
        ("northern_wu", "6nga", ("ng", "a", "6")),
        ("northern_wu", "7eq", (ZERO_ONSET, "eq", "7")),
        ("northern_wu", "8gheq8", ("gh", "eq", "8")),
        ("northern_wu", "3Bkhon", ("kh", "on", "3B")),
        ("northern_wu", "3Bchin", ("ch", "in", "3B")),
        ("northern_wu", "1aen5", (ZERO_ONSET, "aen", "1-5")),
        ("northern_wu", "0kaq7", ("k", "aq", "0-7")),
        ("northern_wu", "3Bkhon3", ("kh", "on", "3B-3")),
    ],
)
def test_parse_modern_splits_onset_rhyme_and_tone(
    variety: Variety, form: str, expected: tuple[str, str, str]
) -> None:
    """Parse modern splits onset rhyme and tone."""
    assert parse_modern(form, variety) == (Syllable(*expected), "")


@pytest.mark.parametrize("variety", TARGET_VARIETIES)
@pytest.mark.parametrize("form", ["", " \t\n"])
def test_parse_modern_rejects_empty_forms(variety: Variety, form: str) -> None:
    """Parse modern rejects empty forms."""
    assert parse_modern(form, variety) == (None, "no_item")


@pytest.mark.parametrize(
    ("variety", "form", "reason"),
    [
        ("mandarin", "ma3", "non_syllabic_notation"),
        ("mandarin", "不", "non_syllabic_notation"),
        ("mandarin", "variant in Taiwan", "non_syllabic_notation"),
        ("mandarin", "shíkè", "conflicting_tone_marks"),
        ("mandarin", "yòuyòuyòuyòu", "conflicting_tone_marks"),
        ("mandarin", "māmā", "conflicting_tone_marks"),
        ("mandarin", "mä", "unsupported_diaeresis"),
        ("mandarin", "mã", "unsupported_diacritic"),
        ("mandarin", "\u0301", "empty_syllable"),
        ("cantonese", "ngaa", "invalid_jyutping"),
        ("cantonese", "ngaa0", "invalid_jyutping"),
        ("cantonese", "sik9", "invalid_jyutping"),
        ("cantonese", "gaak3-7", "invalid_jyutping"),
        ("cantonese", "ſaa1-2", "invalid_jyutping"),
        ("cantonese", "Kaa1-2", "invalid_jyutping"),
        ("cantonese", "gau2 gung1", "invalid_jyutping"),
        ("southern_min_hokkien", "tāi-kiat", "non_syllabic_notation"),
        ("southern_min_hokkien", "-- ni", "non_syllabic_notation"),
        ("southern_min_hokkien", "ka4", "non_syllabic_notation"),
        ("southern_min_hokkien", "á̀", "conflicting_tone_marks"),
        ("southern_min_hokkien", "áá", "conflicting_tone_marks"),
        ("southern_min_hokkien", "tântân", "conflicting_tone_marks"),
        ("southern_min_hokkien", "a͘", "unsupported_o_dot"),
        ("southern_min_hokkien", "mã", "unsupported_diacritic"),
        ("southern_min_hokkien", "\u030d", "empty_syllable"),
        ("northern_wu", "va0", "invalid_wu_notation"),
        ("northern_wu", "9va", "invalid_wu_notation"),
        ("northern_wu", "3B", "invalid_wu_notation"),
        ("northern_wu", "0kaq9", "invalid_wu_notation"),
        ("northern_wu", "0ſa0", "invalid_wu_notation"),
        ("northern_wu", "0Ka0", "invalid_wu_notation"),
        ("northern_wu", "1tsan,1tsen", "invalid_wu_notation"),
        ("northern_wu", "5a yi6", "invalid_wu_notation"),
    ],
)
def test_parse_modern_reports_invalid_notation(
    variety: Variety, form: str, reason: ModernFailure
) -> None:
    """Parse modern reports invalid notation."""
    assert parse_modern(form, variety) == (None, reason)


def test_parse_modern_rejects_unknown_variety() -> None:
    """Parse modern rejects unknown variety."""
    with pytest.raises(ValueError, match="Unknown variety: hakka"):
        parse_modern("ma", "hakka")  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("variety", "form", "expected"),
    [
        ("mandarin", " Lǚ ", "Lǚ"),
        ("cantonese", " GAAK3-2 ", "GAAK3-2"),
        ("cantonese", "ſaa1-2", "ſaa1-2"),
        ("southern_min_hokkien", "CHĂNG", "CHA\u030bNG"),
        ("southern_min_hokkien", "tăi", "tăi"),
        ("southern_min_hokkien", "--ho\u0306ng", "--ho\u030bng"),
        ("northern_wu", " 0VA0 ", "0VA"),
        ("northern_wu", "5khuaon5", "5khuaon"),
        ("northern_wu", "0kaq7", "0kaq7"),
        ("northern_wu", "3Bkhon3B", "3Bkhon"),
        ("northern_wu", "0ſa0", "0ſa0"),
    ],
)
def test_normalize_modern_spelling(variety: Variety, form: str, expected: str) -> None:
    """Normalize modern spelling."""
    assert normalize_modern_spelling(form, variety) == expected
    assert normalize_modern_spelling(expected, variety) == expected


@pytest.mark.parametrize(
    ("form", "tone_marks", "hokkien"),
    [
        ("yòuyòuyòuyòu", MANDARIN_TONES, False),
        ("māmā", MANDARIN_TONES, False),
        ("mámá", MANDARIN_TONES, False),
        ("áá", HOKKIEN_TONES, True),
        ("tântân", HOKKIEN_TONES, True),
    ],
)
def test_strip_diacritics_rejects_repeated_identical_tone_marks(
    form: str, tone_marks: dict[str, str], hokkien: bool
) -> None:
    """Reject multisyllabic forms carrying repeated identical tone marks."""
    assert strip_diacritics(form, tone_marks, hokkien=hokkien) == (
        None,
        None,
        "conflicting_tone_marks",
    )
