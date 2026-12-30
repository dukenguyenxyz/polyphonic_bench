"""Citation-form segmental IPA for the four modern single-syllable notations.

Tone stays in the source category used by the models. Hokkien and Wu may
have several realizations: the keys identify the lect for each realization.
"""

import re
from functools import lru_cache

from sinitic.data import modern_ipa_tables as t
from sinitic.data.phonetic_normalization import MANDARIN_ONSETS, Syllable, ZERO_ONSET, parse_modern
from sinitic.data.varieties import Variety

HOKKIEN = {
    "tw": ("Taipei", "Kaohsiung"),
    "xm": ("Xiamen",),
    "qz": ("Quanzhou",),
    "zz": ("Zhangzhou",),
    "ml": ("Xiamen", "Quanzhou", "Zhangzhou"),
}
for tag, lect in t.POJ_LECTS.items():
    HOKKIEN[tag] = (lect,)
for qualifier in ("", "v", "d", "r"):
    HOKKIEN["tw" + qualifier] = ("Taipei", "Kaohsiung")
    HOKKIEN["tw" + qualifier + "t"] = ("Taipei",)
    HOKKIEN["tw" + qualifier + "k"] = ("Kaohsiung",)


def _pinyin(initial: str, final: str, tone: str) -> tuple[str, str] | None:
    if initial and initial not in MANDARIN_ONSETS:
        return None
    final = final.replace("v", "ü")
    if initial == "y":
        if final.startswith("u"):
            final = "ü" + final[1:]
        elif not final.startswith("i"):
            final = "i" + final
        initial = ""
    elif initial == "w":
        final = final if final.startswith("u") else "u" + final
        initial = ""
    elif initial in ("j", "q", "x") and final.startswith("u"):
        final = "ü" + final[1:]
    elif initial in ("b", "p", "m", "f") and final == "o":
        final = "uo"

    if final == "i" and initial in ("zh", "ch", "sh", "r", "z", "c", "s"):
        final = "ɨ"
    final = {
        "iu": "iou",
        "ui": "uei",
        "iong": "üŋ",
        "ueng": "uŋ",
        "ie": "iê",
        "üe": "üê",
        "uen": "un",
    }.get(final, final)
    final = final.replace("ao", "au").replace("ng", "ŋ")
    # Standard independent er syllable. Productive erhua needs its own rules.
    rhyme = {"i": "i", "u": "u", "in": "in", "iŋ": "iŋ", "er": "ɤɻ"}.get(
        final, t.PY_FINAL.get(final)
    )
    if rhyme is None:
        return None
    onset = {"zh": "ʈ͡ʂ", "ch": "ʈ͡ʂʰ", "sh": "ʂ"}.get(
        initial, t.PY_INITIAL.get(initial, initial)
    )
    if initial in ("z", "c", "s") and final == "ɨ":
        rhyme = "ɹ̩"
    if initial == "r" and final == "ɨ":
        onset = ""
    if not initial:
        if final.startswith(("a", "e", "ê", "o")):
            onset = "ˀ"
        for glide, consonant in (("i̯", "j"), ("u̯", "w"), ("y̯", "ɥ")):
            if rhyme.startswith(glide):
                onset, rhyme = consonant, rhyme[len(glide) :]
                break
    if tone == "5":
        onset = t.PY_NEUTRAL.get(onset, onset)
        rhyme = re.sub("ɤ$", "ə", rhyme)
    return onset, rhyme


def _jyutping(initial: str, final: str) -> tuple[str, str] | None:
    if initial not in t.YUE_INITIAL:
        return None
    if final in ("m", "ng") and initial in ("", "h"):
        return t.YUE_INITIAL[initial], {"m": "m̩", "ng": "ŋ̍"}[final]
    final = {
        "ei": "eri",
        "eoi": "eoy",
        "ing": "irng",
        "ik": "irk",
        "ou": "oru",
        "ung": "urng",
        "uk": "urk",
    }.get(final, final)
    match = re.fullmatch(r"(y?[aeiou][aeor]?)(ng|[iuymnptk]?)", final)
    if not match:
        return None
    nucleus, coda = match.groups()
    if nucleus not in t.YUE_NUCLEUS:
        return None
    return t.YUE_INITIAL[initial], t.YUE_NUCLEUS[nucleus] + t.YUE_CODA[coda]


def _poj(initial: str, final: str, lect: str) -> tuple[str, str] | None:
    initial = {"ts": "ch", "tsh": "chh"}.get(initial, initial)
    final = final.replace("oo", "o͘").replace("nn", "ⁿ")
    local_nasality = lect not in ("Singapore", "Penang", "Philippines")
    if local_nasality and initial in ("m", "n", "ng") and final not in ("m", "mh", "ng", "ngh"):
        if "ⁿ" in final or re.search(r"(?<!͘)o[h]?$", final):
            return None
        final = re.sub("͘(h?)$", r"\1", final)
        final = re.sub("ee(h?)$", r"e\1", final) + "ⁿ"
    if lect == "Longyan":
        final = final.removesuffix("h")
    if local_nasality and initial in ("b", "l", "g") and ("ⁿ" in final or final.startswith(("m", "n"))):
        return None
    onset = t.POJ_INITIAL.get(f"{lect}-{initial}", t.POJ_INITIAL.get(initial))
    rhyme = t.POJ_FINAL.get(f"{lect}-{final}", t.POJ_FINAL.get(final))
    return (onset, rhyme) if onset is not None and rhyme is not None else None


def _wugniu(initial: str, final: str, tone: str, lect: str) -> tuple[str, str] | None:
    spelling = initial + final
    if lect == "hz":
        spelling = re.sub(r"^([td]?[sz]h?u)(?=[aeonq])", r"\1w", spelling)
    # Wugniu's y/w prefixes and syllabic nasals precede normal initial parsing.
    prefix = "" if lect == "cm" else "gh"
    spelling = re.sub("^yi?", prefix + "i", spelling)
    spelling = re.sub("^wu?", prefix + "u", spelling)
    syllabics = {"m": "m̩", "n": "n̩", "ng": "ŋ̍"}
    if lect == "sx":
        syllabics["gn"] = "ɲ̩"
    match = re.fullmatch(r"([td]?[pbmfvtdnlszcjghk][hng]?)(.+)", spelling)
    initial, final = match.groups() if match and spelling not in syllabics else ("", spelling)
    onset = t.WU_INITIAL_OVERRIDE[lect].get(initial, t.WU_INITIAL.get(initial))
    rhyme = syllabics.get(final) if not initial and final in syllabics else t.WU_FINAL[lect].get(final)
    if onset is None or onset == "?" or rhyme is None:
        return None
    if lect == "cm" and (not initial or re.match(r"^g?[mnl]", initial)):
        onset = ("ʔ" if tone.split("-")[0] in ("1", "3", "5", "7") else "ɦ") + onset
    return onset, rhyme


@lru_cache(maxsize=32768)
def ipa_realizations(
    form: Syllable, variety: Variety, locality: str = ""
) -> tuple[tuple[str, str, str], ...]:
    """Return immutable (lect, IPA onset, IPA rhyme) triples for supported realizations."""
    initial = "" if form.onset == ZERO_ONSET else form.onset
    final = form.rhyme
    if variety == "mandarin":
        readings = [(variety, _pinyin(initial, final, form.tone))]
    elif variety == "cantonese":
        readings = [(variety, _jyutping(initial, final))]
    elif variety == "southern_min_hokkien":
        if form.tone == "light":
            return ()  # The dump suppresses IPA for POJ spellings with --.
        tags = locality.split(",") if locality else ("ml", "tw")
        lects = tuple(
            dict.fromkeys(lect for tag in tags for lect in HOKKIEN.get(tag, ()))
        )
        readings = [(lect, _poj(initial, final, lect)) for lect in lects]
    elif variety == "northern_wu":
        lects = tuple(lect for lect in (locality or "sh").split(",") if lect in t.WU_FINAL)
        readings = [(lect, _wugniu(initial, final, form.tone, lect)) for lect in lects]
    else:
        raise ValueError(f"Unknown modern variety: {variety}")
    return tuple((lect, *reading) for lect, reading in readings if reading is not None)


def modern_ipa(
    spelling: str, variety: Variety, locality: str = ""
) -> dict[str, Syllable]:
    """Convert a source spelling to IPA components plus its original tone category."""
    form, _ = parse_modern(spelling, variety)
    if form is None:
        return {}
    return {
        lect: Syllable(onset, rhyme, form.tone)
        for lect, onset, rhyme in ipa_realizations(form, variety, locality)
    }
