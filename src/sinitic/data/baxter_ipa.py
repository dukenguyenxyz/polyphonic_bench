"""Wiktionary Baxter 2014 to SinoPy IPA via Wiktionary's 1992 notation.

Wiktionary's 1992-to-2014 mapping is not generally invertible: final ɛ and
ɛɨ both map to ea. In its final inventory, however, unclosed ea is the 佳
final ɛɨ, while ea followed by a coda is ɛ plus that coda. This adapter is
specific to that inventory, not a general converter for arbitrary strings.
"""
import re
from functools import lru_cache
from typing import cast

_FORM = re.compile(r"[a-z+']+[XH]?")
_TONE_BY_SUPERSCRIPT: dict[str, str] = {
    "¹": "level",
    "²": "rising",
    "³": "departing",
    "⁴": "checked",
}


def wiktionary_2014_to_1992(form: str) -> str:
    """Convert a Wiktionary Baxter 2014 form to the older notation used by SinoPy."""
    if not _FORM.fullmatch(form):
        raise ValueError(f'Unsupported Wiktionary Baxter form: {form!r}')
    # ea at the end of the stem is 佳 (ɛɨ); before a coda it is ɛ.
    stem, tone = (form[:-1], form[-1]) if form.endswith(('X', 'H')) else (form, '')
    stem = re.sub(r'ea$', 'ɛɨ', stem)
    stem = stem.replace('ea', 'ɛ').replace('ae', 'æ').replace('+', 'ɨ').replace("'", 'ʔ')
    return stem + tone


def wiktionary_2014_to_ipa(form: str) -> str:
    """Render a Wiktionary Baxter form as IPA through the 1992 notation and SinoPy."""
    from sinopy import baxter2ipa

    source = wiktionary_2014_to_1992(form)
    # SinoPy maps tsrh and tsh to the same alveolar affricate; Wiktionary
    # distinguishes the retroflex initial tsrh. Its ordered replacements also
    # change jw -> y -> j, losing rounding; preserve the labio-palatal glide ɥ.
    protected = source.replace('tsrh', '¤').replace('jw', '§')
    ipa = cast(str, baxter2ipa(protected))
    return ipa.replace('¤', 't͡ʂʰ').replace('§', 'ɥ')


@lru_cache(maxsize=8192)
def baxter_to_clts_components(form: str) -> tuple[str, str]:
    """Convert a Wiktionary Baxter 2014 form to CLTS-native segmental IPA and MC tone.

    Strips the trailing category superscript (``¹²³⁴``) into its named tone category
    (``level``, ``rising``, ``departing``, ``checked``) without lossy PanPhon rewrites
    such as ``ȵ -> ɲ``.

    Raises:
        ValueError: If the Baxter spelling is unsupported or lacks a tone superscript.
    """
    ipa = wiktionary_2014_to_ipa(form)
    if len(ipa) < 2 or ipa[-1] not in _TONE_BY_SUPERSCRIPT:
        raise ValueError(f'Baxter IPA missing category tone superscript: {form!r} -> {ipa!r}')
    return ipa[:-1], _TONE_BY_SUPERSCRIPT[ipa[-1]]


# Input: SinoPy IPA (str). Output: an IPA string normalized for PanPhon.
def normalize_for_panphon(ipa: str) -> str:
    """Normalize SinoPy's symbols, keeping each affricate as one segment.

    ȵ → ɲ is an approximation; the other substitutions disambiguate
    notation or use an explicit retroflex stop. Keep original IPA for audit.
    """
    ipa = ipa.replace('t͡ʂ', 'ʈ͡ʂ').replace('d͡ʐ', 'ɖ͡ʐ')
    substitutions: dict[str, str | int | None] = {
        'ȵ': 'ɲ', 'g': 'ɡ', 'ʦ': 't͡s', 'ʣ': 'd͡z',
        'ʧ': 't͡ʃ', 'ʤ': 'd͡ʒ', 'ʨ': 't͡ɕ', 'ʥ': 'd͡ʑ',
    }
    return ipa.translate(str.maketrans(substitutions))
