"""Guard the reconstruction comparison's entry, coverage, and model-input contracts."""

from dataclasses import replace

import pytest

from sinitic.data.dataset import LabeledPolyItem, MCReading, PolyItem
from sinitic.data.varieties import Variety
from sinitic.downstream import (
    Daughter,
    ReconstructionGroup,
    character_key,
    match_coverage,
    partition_dev,
    polyphonic_groups,
    prediction_record,
    target_tokens,
)


def test_a_shared_modern_form_is_preserved_in_distinct_numbered_groups() -> None:
    """Retain both links even when the two numbered MC entries share a spelling."""
    candidates = (MCReading("1", "dan"), MCReading("2", "dan"))
    item = PolyItem("cantonese", "彈", "cantonese", "daan6", candidates, 1)
    groups = polyphonic_groups([item], {item.item_id: {"1", "2"}}, multi_link_items={item.item_id})
    assert [group.key for group in groups] == [("彈", "1"), ("彈", "2")]
    assert [group.daughters[0].item_id for group in groups] == ["cantonese", "cantonese"]
    assert all(group.daughters[0].multi_link for group in groups)
    with pytest.raises(ValueError, match="Invalid MC candidate"):
        polyphonic_groups([item], {item.item_id: {"3"}})


def test_matching_keeps_common_variety_slots_and_method_specific_forms() -> None:
    """Use the first eligible form for each shared slot without replacing model links with references."""
    def daughter(variety: Variety, spelling: str, rank: int = 1) -> Daughter:
        """Create a distinct input with an explicit ordering for the coverage fixture."""
        return Daughter(spelling, variety, spelling, rank)

    mandarin = daughter("mandarin", "tán")
    first = daughter("cantonese", "daan6")
    alternate = daughter("cantonese", "taan4", 2)
    hokkien = daughter("southern_min_hokkien", "tân")
    reference = ReconstructionGroup("彈", "1", "dan", (mandarin, first, alternate, hokkien))
    copar = replace(reference, daughters=(mandarin, alternate))
    pick_one = replace(reference, daughters=(mandarin, first))
    matched = match_coverage({"reference": [reference], "copar": [copar], "pick-one": [pick_one]}, 2)
    assert matched == {"reference": [pick_one], "copar": [copar], "pick-one": [pick_one]}


def test_dev_partition_keeps_compatibility_forms_together() -> None:
    """Assign all varieties and Unicode compatibility forms of a character to one fold."""
    rows = [LabeledPolyItem(
        PolyItem(str(index), character, "cantonese", "daan6", (MCReading("1", "dan"),), 1),
        frozenset({"1"}),
    ) for index, character in enumerate("豈豈一二三四五六七八九十")]
    folds = partition_dev(rows, 42)
    assert sum(map(len, folds)) == len(rows)
    keys = [{character_key(row.item.character) for row in fold} for fold in folds]
    assert all(keys[i].isdisjoint(keys[j]) for i, j in ((0, 1), (1, 2), (0, 2)))
    assert character_key("豈") == character_key("豈")


def test_reconstruction_scoring_counts_tone_edits_and_hides_targets_from_inputs() -> None:
    """Keep a tone error visible and do not encode entry IDs or MC spellings for inference."""
    pytest.importorskip("torch")
    pytest.importorskip("sinopy")
    pytest.importorskip("pyclts")
    from sinitic.methods.reconstruction import Vocabulary, encode

    group = ReconstructionGroup("彈", "1", "dan", (Daughter("m", "mandarin", "tán", 1),))
    other = replace(group, character="但", reading_number="2", baxter="danH")
    vocab = Vocabulary.fit([group, other])
    assert encode(group, vocab, training=False) == encode(other, vocab, training=False)
    assert encode(group, vocab, training=True).target != encode(other, vocab, training=True).target
    score = prediction_record(group, target_tokens(other.baxter))
    assert score["exact"] == 0
    assert score["phoneme_edit_distance"] == 1
    assert score["normalized_phoneme_edit_distance"] == 0.25
    assert target_tokens("nyin") == ("ȵ", "i", "n", "¹")
    assert target_tokens("kjwa") == ("k", "ɥ", "a", "¹")
