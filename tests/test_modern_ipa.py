"""Reference examples for the notation-specific segment and locality rules."""

import pytest

from sinitic.data.modern_ipa import modern_ipa
from sinitic.data.phonetic_normalization import Syllable, parse_modern
from sinitic.methods.phonetic_distance import components


@pytest.mark.parametrize(
    "variety, tag, raw, lect, expected",
    [
        ("mandarin", "", "bā", "mandarin", ("p", "ä", "1")),
        ("mandarin", "", "cǐ", "mandarin", ("t͡sʰ", "ɹ̩", "3")),
        ("mandarin", "", "zhī", "mandarin", ("ʈ͡ʂ", "ɻ̩", "1")),
        ("mandarin", "", "lǜ", "mandarin", ("l", "y", "4")),
        ("mandarin", "", "quán", "mandarin", ("t͡ɕʰ", "y̯ɛn", "2")),
        ("cantonese", "", "joeng6-2", "cantonese", ("j", "œːŋ", "6")),
        ("cantonese", "", "ngok6", "cantonese", ("ŋ", "ɔːk̚", "6")),
        ("cantonese", "", "ng5", "cantonese", ("", "ŋ̍", "5")),
        ("southern_min_hokkien", "xm", "pe̍h", "Xiamen", ("p", "eʔ", "8")),
        ("southern_min_hokkien", "qz", "o͘", "Quanzhou", ("", "ɔ", "1")),
        ("southern_min_hokkien", "zz", "eⁿ", "Zhangzhou", ("", "ɛ̃", "1")),
        ("southern_min_hokkien", "tw", "má", "Taipei", ("m", "ã", "2")),
        ("northern_wu", "sh", "1ka", "sh", ("k", "a", "1")),
        ("northern_wu", "sz", "1ka", "sz", ("k", "ɑ", "1")),
        ("northern_wu", "sx", "1gn", "sx", ("", "ɲ̩", "1")),
    ],
)
def test_single_syllable(variety, tag, raw, lect, expected):
    assert modern_ipa(raw, variety, tag)[lect].tokens == expected


def test_taiwan_and_unsupported_localities():
    assert modern_ipa("o", "southern_min_hokkien", "tw") == {
        "Taipei": Syllable("", "o", "1"),
        "Kaohsiung": Syllable("", "ɤ", "1"),
    }
    assert modern_ipa("1ka", "northern_wu", "unsupported") == {}
    assert modern_ipa("!", "cantonese") == {}


def test_panphon_distance_respects_place_and_preserves_tone():
    pytest.importorskip("panphon")
    forms = [parse_modern(raw, "mandarin")[0] for raw in ("bā", "mā", "cā", "bà")]
    bm, bc, tone = [components(forms[0], other, "mandarin") for other in forms[1:]]
    assert 0 < bm["onset"] < bc["onset"] < 1
    assert tone == {"onset": 0, "rhyme": 0, "tone": 1, "total": 0.15}
    assert components(Syllable("b", "xyz", "1"), forms[0], "mandarin") is None


def test_unlisted_panphon_diacritics_remain_scorable():
    pytest.importorskip("panphon")
    for raw, variety, tag in [("ba", "mandarin", ""), ("1syu", "northern_wu", "sz")]:
        form, _ = parse_modern(raw, variety)
        assert components(form, form, variety, tag)["total"] == 0


def test_pooled_locality_metadata_and_same_lect_comparisons(tmp_path):
    import json
    from sinitic.data.dataset import read_mono_items

    source = tmp_path / "wiktionary"
    source.mkdir()
    (source / "readings.jsonl").write_text(
        json.dumps(
            {
                "character": "甲",
                "pronunciation_groups": [
                    {"readings": {"northern_wu": "sh,sz:1ka;unsupported:1ma"}}
                ],
            }
        )
        + "\n"
    )
    path = tmp_path / "train-monophonic.csv"
    path.write_text(
        "item_id,character,variety,modern_spelling,mc_baxter\n"
        "1,甲,northern_wu,1ka,ka\n2,甲,northern_wu,1ma,ma\n"
    )
    a, b = read_mono_items(path)
    assert a.locality == "sh,sz" and b.locality == "unsupported"
    assert set(modern_ipa(a.modern_spelling, a.variety, a.locality)) == {"sh", "sz"}
    assert modern_ipa(b.modern_spelling, b.variety, b.locality) == {}


def test_taiwan_distance_averages_only_matching_lects():
    pytest.importorskip("panphon")
    left, right = (parse_modern(s, "southern_min_hokkien")[0] for s in ("o", "o͘"))
    def score(tag):
        return components(left, right, "southern_min_hokkien", tag)["rhyme"]
    assert score("tp") != score("kh")
    assert score("tw") == pytest.approx((score("tp") + score("kh")) / 2)


@pytest.mark.parametrize("variety,tag,raw,onset,rhyme", [
    ("mandarin", "", "ěr", "ˀ", "ɤɻ"),
    ("mandarin", "", "ài", "ˀ", "aɪ̯"),
    ("northern_wu", "cm", "0ueq", "ɦ", "uəʔ"),
    ("northern_wu", "hz", "7tsueq", "t͡s", "ɹ̩ʷəʔ"),
    ("northern_wu", "hz", "1chien", "t͡ɕʰ", "iẽ̞"),
    ("northern_wu", "nb", "7syuq", "s", "ɹ̩ʷœʔ"),
    ("northern_wu", "xs", "4er", "", "ɚ"),
])
def test_dump_reference_segments_are_scorable(variety, tag, raw, onset, rhyme):
    result = modern_ipa(raw, variety, tag)[tag or variety]
    assert (result.onset, result.rhyme) == (onset, rhyme)
    pytest.importorskip("panphon")
    form, _ = parse_modern(raw, variety)
    assert components(form, form, variety, tag)["total"] == 0


def test_hokkien_display_policy_and_mixed_localities():
    assert modern_ipa("bēr", "southern_min_hokkien", "sx") == {}
    assert modern_ipa("--ah", "southern_min_hokkien", "tw") == {}
    assert set(modern_ipa("o", "southern_min_hokkien", "tw,tc")) == {"Taipei", "Kaohsiung"}
    assert set(modern_ipa("o", "southern_min_hokkien", "xmd")) == {"Xiamen-d"}
