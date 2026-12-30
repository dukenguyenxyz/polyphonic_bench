"""Component distances for modern IPA, Baxter tokens and legacy checkpoints."""

from __future__ import annotations

from collections.abc import Callable, Sequence
from functools import lru_cache
from typing import TypeAlias, TypedDict, overload

from sinitic.data.baxter_ipa import baxter_to_clts_components
from sinitic.data.modern_ipa import ipa_realizations
from sinitic.data.phonetic_normalization import ZERO_ONSET, Syllable
from sinitic.data.varieties import Variety
from sinitic.methods.clts_distance import (
    DEFAULT_WEIGHT_PROFILE,
    WeightProfile,
    clts_segmental_distance,
    weighted_feature_edit,
)


class ComponentDistances(TypedDict):
    """Store onset, rhyme, and tone distances and their weighted total, all in [0, 1]."""

    onset: float
    rhyme: float
    tone: float
    total: float


VOWELS = {
    "i": (0.0, 0.0, 0.0), "v": (0.0, 0.0, 1.0),
    "u": (0.0, 1.0, 1.0), "e": (0.5, 0.0, 0.0),
    "o": (0.5, 1.0, 1.0), "a": (1.0, 0.5, 0.0),
    "+": (0.5, 0.5, 0.0),
}
LABIAL = {"b", "p", "ph", "m", "f", "v", "bh"}
CORONAL = {"d", "t", "th", "n", "l", "s", "z", "c", "ts", "tsh",
           "dz", "dh", "r"}
PALATAL = {"j", "q", "x", "y", "zh", "ch", "sh", "dzh", "chh"}
VELAR = {"g", "k", "kh", "h", "ng", "gh", "gw", "kw", "w"}
NASALS = {"m", "n", "ng"}
FRICATIVES = {"f", "v", "s", "z", "x", "sh", "h", "gh"}
APPROXIMANTS = {"l", "r", "j", "y", "w"}


def normalized_edit(left: str, right: str) -> float:
    """Return Levenshtein distance divided by the longer string's length."""
    if left == right:
        return 0.0
    previous = list(range(len(right) + 1))
    for i, a in enumerate(left, 1):
        current = [i]
        for j, b in enumerate(right, 1):
            current.append(min(current[-1] + 1, previous[j] + 1,
                               previous[j - 1] + (a != b)))
        previous = current
    return previous[-1] / max(len(left), len(right), 1)


def onset_features(onset: str) -> tuple[str, str, bool, bool]:
    """Describe an onset by place, manner, voicing and aspiration."""
    if onset == "ZERO":
        return "zero", "zero", False, False
    if onset in LABIAL:
        place = "labial"
    elif onset in CORONAL:
        place = "coronal"
    elif onset in PALATAL:
        place = "palatal"
    elif onset in VELAR:
        place = "velar"
    else:
        place = "other"
    if onset in NASALS:
        manner = "nasal"
    elif onset in FRICATIVES:
        manner = "fricative"
    elif onset in APPROXIMANTS:
        manner = "approximant"
    elif onset.endswith(("s", "sh", "zh", "ch")):
        manner = "affricate"
    else:
        manner = "stop"
    voiced = onset in {"b", "d", "g", "m", "n", "ng", "l", "r", "v",
                       "z", "j", "w", "y", "bh", "dh", "gh", "dz", "dzh"}
    aspirated = onset.endswith("h") and onset not in {"h", "sh", "zh", "gh"}
    return place, manner, voiced, aspirated


def onset_distance(left: str, right: str) -> float:
    """Combine articulatory features and edit distance for two onsets."""
    if left == right:
        return 0.0
    features_left, features_right = onset_features(left), onset_features(right)
    feature_cost = sum(a != b for a, b in zip(features_left, features_right)) / 4
    return 0.75 * feature_cost + 0.25 * normalized_edit(left, right)


def coda(rhyme: str) -> str:
    """Return the recognized final consonant, or the open-rhyme category."""
    for ending in ("ng", "nn", "p", "t", "k", "m", "n", "h", "w", "j"):
        if rhyme.endswith(ending):
            return ending
    return "open"


def vowel(rhyme: str) -> tuple[float, float, float] | None:
    """Return the first recognized vowel's feature vector, or None for an unknown vowel."""
    for character in rhyme:
        if character in VOWELS:
            return VOWELS[character]
    return None


def rhyme_distance(left: str, right: str) -> float:
    """Combine edit, vowel feature and coda differences for two rhymes."""
    if left == right:
        return 0.0
    a, b = vowel(left), vowel(right)
    vowel_cost = (sum(abs(x - y) for x, y in zip(a, b)) / 3
                  if a is not None and b is not None else 1.0)
    coda_cost = 0.0 if coda(left) == coda(right) else 1.0
    return (0.5 * normalized_edit(left, right) +
            0.25 * vowel_cost + 0.25 * coda_cost)


def _legacy_components(left: Syllable, right: Syllable) -> ComponentDistances:
    """Return onset, rhyme, tone and total distances for two normalized syllables."""
    onset = onset_distance(left.onset, right.onset)
    rhyme = rhyme_distance(left.rhyme, right.rhyme)
    tone = float(left.tone != right.tone)
    return {"onset": onset, "rhyme": rhyme, "tone": tone,
            "total": 0.35 * onset + 0.5 * rhyme + 0.15 * tone}


@lru_cache(maxsize=1)
def _features():
    from panphon import FeatureTable
    return FeatureTable()


# Each entry names a composite segment, its PanPhon base and one positive feature.
CompositeSegments: TypeAlias = tuple[tuple[str, str, str], ...]
_COMPOSITES: CompositeSegments = (("ɹ̩ʷ", "ɹʷ", "syl"), ("ẽ̞", "e̞", "nas"))


@lru_cache(maxsize=8192)
def _vectors(ipa: str, extra: CompositeSegments = ()) -> list[list[int]] | None:
    """Return complete PanPhon vectors or None for an unrecognized IPA component."""
    # PanPhon lacks a release feature. Normalize release and syllabicity
    # notation explicitly; reject any remaining unrecognized segment/mark.
    ipa = ipa.replace("̚", "").replace("̍", "̩").replace("g", "ɡ")
    ipa = ipa.replace("n̠ʲ", "ɲ").replace("ɚ", "ə˞").replace("ˀ", "ʔ")
    table = _features()
    # These single segments have compositional features but no entry in
    # PanPhon 0.22.2. Apply the diacritic to the attested base vector.
    for symbol, base, feature in _COMPOSITES + extra:
        if symbol in ipa:
            prefix, _, suffix = ipa.partition(symbol)
            before, after = _vectors(prefix, extra), _vectors(suffix, extra)
            if before is None or after is None:
                return None
            vector = table.word_to_vector_list(base, numeric=True)[0]
            vector[table.names.index(feature)] = 1
            return [*before, vector, *after]
    if ipa.endswith(("̥", "̊")) and table.seg_known(ipa[:-1]):
        vector = table.word_to_vector_list(ipa[:-1], numeric=True)[0]
        vector[table.names.index("voi")] = -1
        return [vector]
    if not table.validate_word(ipa):
        return None
    return table.word_to_vector_list(ipa, numeric=True)


@lru_cache(maxsize=65536)
def _ipa_distance(
    left: str, right: str, *, extra: CompositeSegments = ()
) -> float | None:
    """Align IPA segments with unit gaps and normalized feature differences."""
    a, b = _vectors(left, extra), _vectors(right, extra)
    if a is None or b is None:
        return None
    return _feature_edit(a, b)


def _feature_edit(
    a: Sequence[Sequence[float]],
    b: Sequence[Sequence[float]],
    *,
    feature_span: float = 2.0,
    weights: Sequence[float] | None = None,
) -> float:
    """Align complete feature sequences, normalising by the longer length.

    Defaults to ``feature_span=2.0`` and unweighted dimensions so frozen PanPhon
    ``{-1, 0, +1}`` replay remains bit-for-bit identical; CLTS ``[0, 1]`` callers
    pass ``feature_span=1.0`` and optional dimension weights.
    """
    if weights is None and feature_span == 2.0:
        previous = list(range(len(b) + 1))
        for i, x in enumerate(a, 1):
            current = [i]
            for j, y in enumerate(b, 1):
                cost = sum(abs(f - g) for f, g in zip(x, y)) / (2 * len(x))
                current.append(min(previous[j] + 1, current[-1] + 1, previous[j - 1] + cost))
            previous = current
        return previous[-1] / max(1, len(a), len(b))
    return weighted_feature_edit(a, b, feature_span=feature_span, weights=weights)


@overload
def components(left: Syllable, right: Syllable, variety: None = None, locality: str = "") -> ComponentDistances: ...


@overload
def components(left: Syllable, right: Syllable, variety: Variety, locality: str = "") -> ComponentDistances | None: ...


def components(left: Syllable, right: Syllable, variety: Variety | None = None,
               locality: str = "") -> ComponentDistances | None:
    """Score modern forms within matched lects. Omitted variety selects the Baxter/legacy metric."""
    if variety is None:
        return _legacy_components(left, right)
    targets = {lect: (o, r) for lect, o, r in ipa_realizations(right, variety, locality)}
    onsets, rhymes = [], []
    for lect, onset, rhyme in ipa_realizations(left, variety, locality):
        if lect in targets:
            o = _ipa_distance(onset, targets[lect][0])
            r = _ipa_distance(rhyme, targets[lect][1])
            if o is not None and r is not None:
                onsets.append(o)
                rhymes.append(r)
    if not onsets:
        return None
    onset, rhyme = sum(onsets) / len(onsets), sum(rhymes) / len(rhymes)
    tone = float(left.tone != right.tone)
    return {"onset": onset, "rhyme": rhyme, "tone": tone,
            "total": 0.35 * onset + 0.5 * rhyme + 0.15 * tone}


# Arguments are prediction, observation, modern variety (None for MC), and locality.
Scorer: TypeAlias = Callable[[Syllable, Syllable, Variety | None, str], float | None]


@lru_cache(maxsize=65536)
def segmental_distance(
    left: tuple[str, str], right: tuple[str, str], extra: CompositeSegments = ()
) -> float | None:
    """Parse each IPA field completely, then allow edits across the medial boundary."""
    sequences = []
    for onset, rhyme in (left, right):
        initial, final = _vectors(onset, extra), _vectors(rhyme, extra)
        if initial is None or final is None or not (initial or final):
            return None
        sequences.append(initial + final)
    return _feature_edit(*sequences)


def split_score(
    left: Syllable, right: Syllable, variety: Variety | None, locality: str
) -> float | None:
    """Score using the previously calibrated component weights."""
    result = components(left, right, variety, locality)
    return result["total"] if result is not None else None


def joined_score(
    left: Syllable, right: Syllable, variety: Variety | None, locality: str
) -> float | None:
    """Average PanPhon joined edits over shared lects, keeping historical scoring fixed."""
    if variety is None:
        return _legacy_components(left, right)["total"]
    targets = {lect: (o, r) for lect, o, r in ipa_realizations(right, variety, locality)}
    values = []
    for lect, onset, rhyme in ipa_realizations(left, variety, locality):
        if lect in targets:
            value = segmental_distance((onset, rhyme), targets[lect])
            if value is not None:
                values.append(value)
    if not values:
        return None
    return 0.85 * (sum(values) / len(values)) + 0.15 * (left.tone != right.tone)


@lru_cache(maxsize=8192)
def _baxter_syllable_ipa(onset: str, rhyme: str) -> str | None:
    """Recover CLTS-native segmental IPA for a parsed Baxter (onset, rhyme) pair."""
    stem = ("" if onset == ZERO_ONSET else onset) + rhyme.replace("PLUS", "+")
    try:
        segmental, _ = baxter_to_clts_components(stem)
    except ValueError:
        return None
    return segmental


def make_clts_joined_score(weight_profile: WeightProfile = DEFAULT_WEIGHT_PROFILE) -> Scorer:
    """Build a Wiktionary CLTS joined-edit scorer for both modern and reverse MC directions."""

    def score(
        left: Syllable, right: Syllable, variety: Variety | None, locality: str
    ) -> float | None:
        """Score modern lects or reverse Baxter MC forms using weighted CLTS joined edits."""
        if variety is None:
            left_ipa = _baxter_syllable_ipa(left.onset, left.rhyme)
            right_ipa = _baxter_syllable_ipa(right.onset, right.rhyme)
            if left_ipa is None or right_ipa is None:
                return None
            cost = clts_segmental_distance(
                ("", left_ipa), ("", right_ipa), profile="none", weight_profile=weight_profile
            )
            if cost is None:
                return None
            return 0.85 * cost + 0.15 * (left.tone != right.tone)
        targets = {lect: (o, r) for lect, o, r in ipa_realizations(right, variety, locality)}
        values: list[float] = []
        for lect, onset, rhyme in ipa_realizations(left, variety, locality):
            if lect in targets:
                value = clts_segmental_distance(
                    (onset, rhyme),
                    targets[lect],
                    profile="wiktionary",
                    weight_profile=weight_profile,
                )
                if value is not None:
                    values.append(value)
        if not values:
            return None
        return 0.85 * (sum(values) / len(values)) + 0.15 * (left.tone != right.tone)

    return score


clts_joined_score: Scorer = make_clts_joined_score("bal40")
clts_joined_score_eq30: Scorer = make_clts_joined_score("eq30")
clts_joined_score_vbal37: Scorer = make_clts_joined_score("vbal37")
