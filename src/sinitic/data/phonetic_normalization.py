"""Parse prepared English Wiktionary readings for Sinitic's models.

The inputs follow the source conventions for Hanyu Pinyin (Mandarin),
Jyutping (Cantonese), extended Pe̍h-ōe-jī (Hokkien), Wugniu (Northern Wu),
and Baxter 2014 (Middle Chinese). The parsers target single written syllables
and perform limited notation checks. Template
parameters, locality labels, and Han shorthand are handled during extraction
and dataset preparation.

Prepared readings are stored in source spelling. Prompt callers use
``normalize_modern_spelling`` for two spelling adjustments. The parsers
produce Sinitic's internal onset, rhyme, and tone tokens. See
``docs/pronunciation-standards.md`` for source links, examples, and coverage.
"""

from __future__ import annotations

import re
import unicodedata
from dataclasses import dataclass
from typing import Literal, TypeAlias

from sinitic.data.varieties import Variety

# A component label identifies the onset, rhyme (including coda), or tone.
Component: TypeAlias = Literal["onset", "rhyme", "tone"]
COMPONENTS: tuple[Component, Component, Component] = ("onset", "rhyme", "tone")

# CoPaR structures and saved rule targets use these compact component codes.
ALIGNMENT_COMPONENT_CODES: dict[Component, str] = {"onset": "i", "rhyme": "n", "tone": "t"}
COMPONENT_BY_ALIGNMENT_CODE = {code: component for component, code in ALIGNMENT_COMPONENT_CODES.items()}
ZERO_ONSET = "ZERO"
# Wiktionary's Module:ltc-pron/baxter initials in 2014 spelling, plus an empty initial.
BAXTER_ONSETS = (
    "tsrh", "tsyh", "dzr", "dzy", "trh", "tsh", "tsr", "tsy",
    "dr", "dz", "kh", "ng", "nr", "ny", "ph", "sr", "sy", "th", "tr", "ts", "zr", "zy",
    "b", "d", "g", "h", "k", "l", "m", "n", "p", "s", "t", "x", "y", "z", "'",
    "",
)
# Written finals from the same module, including its coronal, labial, and
# palatal variants. This set also allows bare "+" and extra ie/wie finals.
BAXTER_RHYMES = frozenset("""
    + +j +n +t a ae aej aek aem aen aeng aep aet aew aewk aewng aj ak am an ang ap at aw
    e ea eaj eak eam ean eang eap eat ej ek em en eng ep et ew
    i ie iej iek iem ien ieng iep iet iew ij ik im in ing ip it iw
    j+j j+n j+t ja jae jaek jaem jaeng jaep jak jang je jej jek jem jen jeng jep jet jew
    jie jiej jiek jiem jien jieng jiep jiet jiew jij jim jin jip jit jiw
    jo joj jom jon jop jot jowk jowng ju jun jut juw juwk juwng
    jw+j jwa jwaek jwaeng jwak jwang jwe jwej jwek jwen jweng jwet
    jwie jwiej jwiek jwien jwieng jwiet jwij jwin jwit jwoj jwon jwot
    o oj ok om on ong op ot owk owng u un ut uw uwk uwng
    w+j wa wae waej waek waen waeng waet waj wak wan wang wat
    we wea weaj weak wean weang weat wej wek wen weng wet
    wie wiej wiek wien wieng wiet wij wik win wit woj wok won wong wot
""".split())
MANDARIN_ONSETS = (
    "zh", "ch", "sh", "b", "p", "m", "f", "d", "t", "n", "l",
    "g", "k", "h", "j", "q", "x", "r", "z", "c", "s", "y", "w",
)
CANTONESE_ONSETS = (
    "gw", "kw", "ng", "b", "p", "m", "f", "d", "t", "n", "l",
    "g", "k", "h", "z", "c", "s", "j", "w",
)
HOKKIEN_ONSETS = (
    "chh", "tsh", "kh", "ph", "th", "ng", "ch", "ts", "b", "p",
    "m", "d", "t", "n", "l", "g", "k", "h", "s", "j", "r",
)
WU_ONSETS = (
    "tsh", "dzh", "dz", "ts", "gh", "gn", "kh", "ph", "th", "ng", "sh",
    "ch", "zh", "bh", "dh", "b", "p", "m", "d", "t", "n", "l",
    "g", "k", "h", "s", "z", "c", "j", "w", "y", "v", "f", "r",
)
SYLLABIC_RHYMES: dict[Variety, set[str]] = {
    "mandarin": {"m", "n", "ng"},
    "cantonese": {"m", "ng"},
    "southern_min_hokkien": {"m", "mh", "ng", "ngh"},
    "northern_wu": {"m", "n", "ng", "gn"},
}
MANDARIN_TONES = {"\u0304": "1", "\u0301": "2", "\u030c": "3", "\u0300": "4"}
HOKKIEN_TONES = {
    "\u0301": "2", "\u0300": "3", "\u0302": "5", "\u0304": "7",
    "\u030d": "8", "\u030c": "6", "\u030b": "9",
}
CANTONESE_FORM = re.compile(r"([a-z]+)([1-6])(?:-[1-6])?", re.ASCII | re.IGNORECASE)
WU_FORM = re.compile(r"([0-8][A-Z]*)([a-z]+)([0-8][A-Z]*)?")
# Accept uppercase syllables without mistaking a bare tone qualifier for an onset.
WU_UPPERCASE_FORM = re.compile(r"([0-8])([A-Z]*[AEIOUY][A-Z]*|M|N|NG|GN)([0-8])?")


@dataclass(frozen=True)
class Syllable:
    """Store three internal tokens for one written syllable.

    The onset uses ``ZERO_ONSET`` for an empty initial, the rhyme includes
    the coda, and the tone uses the parser's variety-specific encoding.
    """
    onset: str
    rhyme: str
    tone: str

    @property
    # Input: this Syllable. Output: onset, rhyme and tone (tuple of str).
    def tokens(self) -> tuple[str, str, str]:
        """Return the onset, rhyme and tone in model component order."""
        return self.onset, self.rhyme, self.tone


def split_onset(letters: str, onsets: tuple[str, ...]) -> tuple[str, str] | None:
    """Split off the first matching onset, or return None when no admissible split exists."""
    for onset in sorted(onsets, key=lambda item: (-len(item), item)):
        if letters.startswith(onset) and letters[len(onset):]:
            return onset, letters[len(onset):]
    if letters:
        return ZERO_ONSET, letters
    return None


# Diagnostic codes for invalid letters and marks in modern romanizations.
DiacriticFailure: TypeAlias = Literal[
    "unsupported_diaeresis", "unsupported_o_dot", "unsupported_diacritic",
    "non_syllabic_notation", "conflicting_tone_marks",
]
# Diagnostics for a Baxter spelling, including correctly spelled stems with no nucleus.
BaxterFailure: TypeAlias = Literal["invalid_baxter_notation", "unparsed_baxter_syllable"]
# Diagnostics for an absent or unsupported modern pronunciation.
ModernFailure: TypeAlias = DiacriticFailure | Literal[
    "no_item", "invalid_jyutping", "invalid_wu_notation", "empty_syllable", "unparsed_syllable",
]
# Successful parses always pair the normalized syllable with an empty diagnostic.
ParsedSyllable: TypeAlias = tuple[Syllable, Literal[""]]


def parse_baxter(form: str) -> ParsedSyllable | tuple[None, BaxterFailure]:
    """Split a Wiktionary Baxter 2014 spelling into onset, rhyme, and tone.

    Match the longest listed initial that leaves a listed written final,
    keeping rhyme glides with the final. The inventories are checked
    independently of attestation. Encode ``+`` as ``PLUS`` and retain the ASCII
    apostrophe as an onset. ``X`` and ``H`` give ``rising`` and ``departing``.
    An unmarked stem ending in ``p``, ``t``, or ``k`` is ``checked``. Other
    unmarked stems are ``level``.

    The few-shot IPA adapter in ``sinitic.data.baxter_ipa`` converts the
    spelling to Baxter 1992 for SinoPy's ``baxter2ipa()``.
    Return the syllable and an empty diagnostic on success, or None and the
    reason the spelling was rejected.
    """
    raw = (form or "").strip()
    if not re.fullmatch(r"[a-z+']+[XH]?", raw):
        return None, "invalid_baxter_notation"
    if raw.endswith("X"):
        tone, stem = "rising", raw[:-1]
    elif raw.endswith("H"):
        tone, stem = "departing", raw[:-1]
    else:
        stem = raw
        tone = "checked" if stem.endswith(("p", "t", "k")) else "level"
    for onset in BAXTER_ONSETS:
        if stem.startswith(onset) and (rhyme := stem[len(onset):]) in BAXTER_RHYMES:
            return Syllable(onset or ZERO_ONSET, rhyme.replace("+", "PLUS"), tone), ""
    return None, "unparsed_baxter_syllable"


def strip_diacritics(form: str, tone_marks: dict[str, str],
                     *, hokkien: bool = False
                     ) -> tuple[str, str | None, Literal[""]] | tuple[None, None, DiacriticFailure]:
    """Return letters, optional tone, and diagnostic for a romanized form.

    Reject any form containing more than one tone diacritic (identical or
    distinct) with ``conflicting_tone_marks`` so multisyllabic Pinyin/POJ
    strings cannot pass as a single syllable.
    """
    tones: list[str] = []
    letters: list[str] = []
    for char in unicodedata.normalize("NFD", form.lower()):
        if char in tone_marks:
            tones.append(tone_marks[char])
        elif char == "\u0308" and not hokkien:
            if letters and letters[-1] == "u":
                letters[-1] = "v"  # pinyin ü
            else:
                return None, None, "unsupported_diaeresis"
        elif char == "\u0358" and hokkien:
            if letters and letters[-1] == "o":
                letters[-1] = "oo"  # Pe̍h-ōe-jī o-dot
            else:
                return None, None, "unsupported_o_dot"
        elif char == "ⁿ" and hokkien:
            letters.append("nn")
        elif unicodedata.combining(char):
            return None, None, "unsupported_diacritic"
        elif "a" <= char <= "z":
            letters.append(char)
        else:
            return None, None, "non_syllabic_notation"
    if len(tones) > 1:
        return None, None, "conflicting_tone_marks"
    return "".join(letters), tones[0] if tones else None, ""


def normalize_modern_spelling(form: str, variety: Variety) -> str:
    """Trim whitespace and apply Sinitic's prompt spelling adjustments.

    Remove an identical trailing Wugniu tone label, including any qualifier.
    Replace the breve with a double acute in the POJ forms ``chăng`` and
    ``hŏng``, preserving case and any attached ``--``. Unicode NFC for
    prepared dataset forms is applied by ``reading_forms`` upstream.
    """
    raw = (form or "").strip()
    if variety == "northern_wu":
        match = WU_FORM.fullmatch(raw) or WU_UPPERCASE_FORM.fullmatch(raw)
        if match and match[1] == match[3]:
            return raw[:match.start(3)]
    if variety == "southern_min_hokkien":
        prefix = "--" if re.match(r"--[^\s-]", raw) else ""
        spelling = unicodedata.normalize("NFC", raw[len(prefix):])
        if spelling.lower() in {"chăng", "hŏng"}:
            return prefix + unicodedata.normalize("NFD", spelling).replace("\u0306", "\u030b")
    return raw


def parse_modern(form: str, variety: Variety) -> ParsedSyllable | tuple[None, ModernFailure]:
    """Extract internal tokens from one prepared modern syllable.

    Pinyin tone marks map to ``1``–``4`` and an unmarked form to ``5``.
    The rhyme keeps ``ê`` and encodes ``ü`` as ``v``. Written ``y`` and ``w``
    can serve as onsets.

    Jyutping uses digits ``1``–``6``. For a form like ``joeng6-2``, the
    component tone is the base ``6``. Prompt spelling retains both digits.

    POJ maps tone marks to ``2``, ``3``, and ``5``–``9``. An unmarked
    checked ending (``p``, ``t``, ``k``, or ``h``) gives ``4`` and other
    unmarked forms give ``1``. Attached ``--`` gives ``light``. Dotted
    ``o͘`` and superscript ``ⁿ`` become ``oo`` and ``nn`` in the tokens.

    Wugniu expects a leading digit in ``0``–``8`` and accepts a trailing
    tone. It retains uppercase tone qualifiers and joins distinct labels
    in source order, as in ``1aen5`` becoming the tone token ``1-5``.

    The split uses the longest listed onset that leaves a rhyme, with
    exceptions for standalone syllabic consonants. It checks spelling shape
    and does not validate the full syllable inventory or split word forms.

    Return the syllable and an empty diagnostic on success, or None and
    the diagnostic code for a rejected spelling.
    """
    raw = normalize_modern_spelling(form, variety)
    if not raw:
        return None, "no_item"
    onsets: tuple[str, ...]
    reason: DiacriticFailure | Literal[""]
    if variety == "mandarin":
        decomposed = unicodedata.normalize("NFD", raw.lower())
        onset, nucleus, tone_mark = decomposed.partition("e\u0302")
        if nucleus and (not onset or onset in MANDARIN_ONSETS):
            if not tone_mark or tone_mark in MANDARIN_TONES:
                return Syllable(onset or ZERO_ONSET, "ê", MANDARIN_TONES.get(tone_mark, "5")), ""
        letters, tone, reason = strip_diacritics(raw, MANDARIN_TONES)
        onsets = MANDARIN_ONSETS
        tone = tone or "5"
    elif variety == "cantonese":
        match = CANTONESE_FORM.fullmatch(raw)
        if not match:
            return None, "invalid_jyutping"
        # Correspondence models use the base tone. Prompts keep both tones.
        letters, tone = match[1].lower(), match[2]
        reason = ""
        onsets = CANTONESE_ONSETS
    elif variety == "southern_min_hokkien":
        light_tone = bool(re.match(r"--[^\s-]", raw))
        spelling = raw[2:] if light_tone else raw
        letters, tone, reason = strip_diacritics(spelling, HOKKIEN_TONES, hokkien=True)
        if light_tone:
            tone = "light"
        else:
            checked = spelling.lower().removesuffix("ⁿ").endswith(("p", "t", "k", "h"))
            tone = tone or ("4" if checked else "1")
        onsets = HOKKIEN_ONSETS
    elif variety == "northern_wu":
        match = WU_FORM.fullmatch(raw) or WU_UPPERCASE_FORM.fullmatch(raw)
        if not match:
            return None, "invalid_wu_notation"
        leading, spelling, trailing = match.groups()
        letters = spelling.lower()
        tone = f"{leading}-{trailing}" if trailing else leading
        reason = ""
        onsets = WU_ONSETS
    else:
        raise ValueError(f"Unknown variety: {variety}")
    if reason:
        return None, reason
    if not letters:
        return None, "empty_syllable"
    if letters in SYLLABIC_RHYMES[variety]:
        return Syllable(ZERO_ONSET, letters, tone), ""
    result = split_onset(letters, onsets)
    if result is None or not re.fullmatch(r"[a-z]+", result[1]):
        return None, "unparsed_syllable"
    onset, rhyme = result
    return Syllable(onset, rhyme, tone), ""
