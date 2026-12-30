"""Bind isolated XXT workers to native triplets without changing the Wiktionary package."""

from __future__ import annotations

import unicodedata
from functools import lru_cache

from sinitic.data.phonetic_normalization import Syllable
from sinitic.methods import phonetic_distance as distance
from sinitic.methods.clts_distance import (
    DEFAULT_WEIGHT_PROFILE,
    WeightProfile,
    clts_segmental_distance,
    clts_tokens,
    normalize_xxt_component,
)


def parse(text: str, variety: str = "") -> tuple[Syllable, str]:
    """Decode a versioned XXT onset, rhyme and tone field, rejecting partial forms."""
    parts = text.split("|")
    if len(parts) != 3 or not all(parts):
        raise ValueError(f"Malformed XXT field {text!r}")
    return Syllable(*parts), ""


# PanPhon 0.22.2 has the bases but lacks these combinations of diacritics.
XXT_COMPOSITES: distance.CompositeSegments = (("ɻ̩ʷ", "ɻʷ", "syl"), ("ä̃", "ä", "nas"))
_SYMBOLS = str.maketrans({
    "ȵ": "ɲ", "ɿ": "ɹ̩", "ʅ": "ɻ̩", "ʮ": "ɹ̩ʷ", "ʯ": "ɻ̩ʷ",
    "A": "ä", "Ã": "ä̃", "ᴇ": "e̞",
})
# Restrict irregular marks and provisional interpretations to observed components.
_COMPONENTS = {
    "ZERO": "", "0": "",  # Explicit empty slots, including 222 h|0|24.
    "Y": "ʏ",  # Approximation for the Wu rhyme after v in surveys 120 and 130.
    "aĩ̃": "aĩ", "̃ɪk": "ɪ̃k",  # Duplicate or displaced nasalization.
    "ɲ̀": "ɲ̩", "ŋ̀": "ŋ̩",  # Syllabic nasal rhymes. Tone is a separate field.
    "pʰ`": "pʰ", "́ɔ": "ɔ",
}


@lru_cache(maxsize=2048)
def xxt_to_panphon_ipa(token: str) -> str:
    """Approximate one native onset or rhyme for distance, retaining unknown marks.

    The XXT scorer composes two extra PanPhon vectors for stacked diacritics.
    Raw spelling, identity, tone and model tokens always use the source form.
    """
    normalized = unicodedata.normalize("NFC", token)
    if normalized in _COMPONENTS:
        return _COMPONENTS[normalized]
    return normalized.translate(_SYMBOLS)


# Existing imports in the staged historical distractor builder use this name.
ipa = xxt_to_panphon_ipa


def component_distance(left: str, right: str) -> float | None:
    """Compare two raw XXT components, returning None on incomplete parsing."""
    return distance._ipa_distance(
        xxt_to_panphon_ipa(left), xxt_to_panphon_ipa(right), extra=XXT_COMPOSITES
    )


def components(
    left: Syllable, right: Syllable, variety: str | None = None, locality: str = ""
) -> dict[str, float] | None:
    """Apply paper weights to native IPA in both directions, keeping missing costs unknown."""
    onset = component_distance(left.onset, right.onset)
    rhyme = component_distance(left.rhyme, right.rhyme)
    if onset is None or rhyme is None:
        return None
    tone = float(left.tone != right.tone)
    return dict(
        onset=onset,
        rhyme=rhyme,
        tone=tone,
        total=0.35 * onset + 0.50 * rhyme + 0.15 * tone,
    )


@lru_cache(maxsize=2048)
def xxt_to_clts_ipa(token: str) -> str:
    """Apply approved minimal XXT symbol mappings for CLTS without redundant IPA rewrites."""
    return normalize_xxt_component(token)


@lru_cache(maxsize=None)
def historical_tokens(form: str) -> tuple[str, ...]:
    """Segment the two Zhou-016 components into canonical CLTS tokens, keeping tone and ȵ."""
    syllable, _ = parse(form)
    tokens: list[str] = []
    for part in (syllable.onset, syllable.rhyme):
        if part in ("ZERO", "0"):
            continue
        segments = clts_tokens(part, profile="xxt")
        if not segments:
            raise ValueError(f"Unparsed historical component: {part!r}")
        tokens.extend(segments)
    return (*tokens, syllable.tone)


def split_score(
    left: Syllable, right: Syllable, variety: str | None, locality: str
) -> float | None:
    """Replay v2 scoring with the extended conversion table."""
    result = components(left, right, variety, locality)
    return result["total"] if result is not None else None


def original_score(
    left: Syllable, right: Syllable, variety: str | None, locality: str
) -> float | None:
    """Replay v1 cutoffs with just the original zero-onset and nasal conversions."""
    def original(token: str) -> str:
        """Convert one token as in the frozen XXT study."""
        return "" if token == "ZERO" else token.replace("ȵ", "ɲ")

    onset = distance._ipa_distance(original(left.onset), original(right.onset))
    rhyme = distance._ipa_distance(original(left.rhyme), original(right.rhyme))
    if onset is None or rhyme is None:
        return None
    return 0.35 * onset + 0.50 * rhyme + 0.15 * (left.tone != right.tone)


def joined_score(
    left: Syllable, right: Syllable, variety: str | None, locality: str
) -> float | None:
    """Repair native fields before a single modern edit. Keep Zhou scoring fixed."""
    if variety is None:
        return split_score(left, right, variety, locality)
    cost = distance.segmental_distance(
        (ipa(left.onset), ipa(left.rhyme)),
        (ipa(right.onset), ipa(right.rhyme)),
        XXT_COMPOSITES,
    )
    if cost is None:
        return None
    return 0.85 * cost + 0.15 * (left.tone != right.tone)


def make_clts_joined_score(
    weight_profile: WeightProfile = DEFAULT_WEIGHT_PROFILE,
) -> distance.Scorer:
    """Build an XXT CLTS joined-edit scorer for both modern and Zhou-016 reverse forms."""

    def score(
        left: Syllable, right: Syllable, variety: str | None, locality: str
    ) -> float | None:
        """Score modern or Zhou-016 syllables with native CLTS segments and 0.15 tone cost."""
        cost = clts_segmental_distance(
            (left.onset, left.rhyme),
            (right.onset, right.rhyme),
            profile="xxt",
            weight_profile=weight_profile,
        )
        if cost is None:
            return None
        return 0.85 * cost + 0.15 * (left.tone != right.tone)

    return score


clts_joined_score: distance.Scorer = make_clts_joined_score("bal40")
clts_joined_score_eq30: distance.Scorer = make_clts_joined_score("eq30")
clts_joined_score_vbal37: distance.Scorer = make_clts_joined_score("vbal37")


def install() -> None:
    """Install XXT input hooks for this dedicated process before importing train drivers."""
    from sinitic import downstream
    from sinitic.methods import copar, reflex

    for module in (copar, reflex):
        module.parse_baxter = parse
        module.parse_modern = parse
    reflex.JOINED_METRIC = "xxt-zhou-016-clts-joined-v1"
    reflex.SPLIT_METRIC = "xxt-zhou-016-v2"
    reflex.SCORERS = {
        reflex.JOINED_METRIC: clts_joined_score,
        "xxt-zhou-016-clts-eq30-v1": clts_joined_score_eq30,
        "xxt-zhou-016-clts-vbal37-v1": clts_joined_score_vbal37,
        "xxt-zhou-016-joined-v1": joined_score,
        reflex.SPLIT_METRIC: split_score,
        "xxt-zhou-016-v1": original_score,
    }
    downstream.target_tokens = historical_tokens
