"""Offline CLTS v2.3.0 30-dimensional segment vectorizer and weighted feature-edit engine.

This module replaces PanPhon for new Sinitic phonetic-distance calculations while
remaining strictly offline (zero network calls) and deterministic. Every accepted
segment must resolve in CLTS BIPA as a ``consonant`` or ``vowel`` via the
``sound.type()`` method, and every active ``sound.featuredict`` entry must be
explicitly handled so unseen features fail fast rather than silently colliding.
"""

from __future__ import annotations

import json
import os
import unicodedata
from collections.abc import Sequence
from functools import lru_cache
from pathlib import Path
from typing import Any, Literal, TypeAlias, TypedDict

from sinitic.data.io import file_hash

# Environment variable overriding the vendored offline CLTS catalog path.
CLTS_DATA_ENV: str = "SINITIC_CLTS_DATA"
# Default repo-relative location of the vendored cldf-clts/clts v2.3.0 catalog.
DEFAULT_CLTS_DIR: Path = (
    Path(__file__).resolve().parents[3] / "datasets" / "external" / "clts-2.3.0"
)

# Supported feature weight profiles for Phase 4 dev stress testing and production.
WeightProfile: TypeAlias = Literal["eq30", "vbal37", "bal40"]
# Supported distance-only input normalization profiles.
NormalizationProfile: TypeAlias = Literal["none", "wiktionary", "xxt"]
# One 30-dimensional [0, 1] articulatory feature vector.
FeatureVector: TypeAlias = tuple[float, ...]

# Ordered names of the 30 [0, 1] dimensions (28 binary + 2 ordinal vowel axes).
FEATURE_NAMES: tuple[str, ...] = (
    "is_vowel",
    "syllabic",
    "sonorant",
    "continuant",
    "frication",
    "sibilant",
    "nasal",
    "lateral",
    "rhotic_or_trill",
    "implosive",
    "voiced",
    "voiceless",
    "aspirated",
    "unreleased",
    "long",
    "labial",
    "labiodental",
    "coronal",
    "anterior",
    "distributed",
    "dorsal",
    "palatal",
    "postvelar",
    "glottal",
    "rounded_or_labialized",
    "palatalized",
    "cons_retracted",
    "cons_advanced",
    "vowel_height",
    "vowel_centrality",
)


def _weights(overrides: dict[str, float]) -> tuple[float, ...]:
    """Build a 30-element weight tuple defaulting unspecified dimensions to 1.0."""
    unknown = set(overrides) - set(FEATURE_NAMES)
    if unknown:
        raise ValueError(f"Unknown CLTS feature weight names: {sorted(unknown)}")
    return tuple(overrides.get(name, 1.0) for name in FEATURE_NAMES)


# Named dimension weight profiles (Variant A = eq30, B = vbal37, C = bal40 default).
WEIGHT_PROFILES: dict[WeightProfile, tuple[float, ...]] = {
    "eq30": _weights({}),
    "vbal37": _weights({
        "vowel_height": 4.0,
        "vowel_centrality": 4.0,
        "rounded_or_labialized": 2.0,
    }),
    "bal40": _weights({
        "vowel_height": 4.0,
        "vowel_centrality": 4.0,
        "labial": 2.0,
        "coronal": 2.0,
        "dorsal": 2.0,
        "rounded_or_labialized": 2.0,
    }),
}
DEFAULT_WEIGHT_PROFILE: WeightProfile = "bal40"

# Affricate bases ordered longest-first so tied/untied/ligated forms scan as one segment.
_AFFRICATE_BASES: tuple[str, ...] = (
    "t\u0361s", "d\u0361z",
    "t\u0361\u0255", "d\u0361\u0291",
    "\u0288\u0361\u0282", "\u0256\u0361\u0290",
    "t\u0361\u0282", "d\u0361\u0290",
    "t\u0361\u0283", "d\u0361\u0292",
    "ts", "dz",
    "t\u0255", "d\u0291",
    "\u0288\u0282", "\u0256\u0290",
    "t\u0282", "d\u0290",
    "t\u0283", "d\u0292",
    "\u02a6", "\u02a3", "\u02a8", "\u02a5", "\u02a7", "\u02a4",
)
# Tie bars must only appear inside a recognized tied affricate base.
_TIE_BARS: frozenset[str] = frozenset({"\u0361", "\u035c"})
# IPA spacing modifiers that attach to the preceding atomic segment.
_SPACING_MODIFIERS: frozenset[str] = frozenset({"ʰ", "ʲ", "ʷ", "ː", "̚", "˞"})

# Allowed non-None featuredict keys and values per CLTS sound type (fail-fast guard).
_CONSONANT_ALLOWED_FEATURES: dict[str, frozenset[str]] = {
    "phonation": frozenset({"voiced", "voiceless"}),
    "voicing": frozenset({"devoiced"}),
    "manner": frozenset({
        "stop", "affricate", "fricative", "nasal",
        "approximant", "trill", "tap", "implosive",
    }),
    "place": frozenset({
        "bilabial", "labio-dental", "dental", "alveolar", "post-alveolar",
        "alveolo-palatal", "retroflex", "palatal", "velar", "uvular",
        "pharyngeal", "glottal", "labio-velar", "labio-palatal",
    }),
    "airstream": frozenset({"sibilant", "lateral"}),
    "aspiration": frozenset({"aspirated"}),
    "release": frozenset({"unreleased"}),
    "syllabicity": frozenset({"syllabic"}),
    "labialization": frozenset({"labialized"}),
    "palatalization": frozenset({"palatalized"}),
    "nasalization": frozenset({"nasalized"}),
    "duration": frozenset({"long"}),
    "relative_articulation": frozenset({"retracted", "advanced"}),
    "friction": frozenset({"with-friction"}),
}

_VOWEL_ALLOWED_FEATURES: dict[str, frozenset[str]] = {
    "height": frozenset({
        "close", "near-close", "close-mid", "mid",
        "open-mid", "near-open", "open",
    }),
    "centrality": frozenset({
        "front", "near-front", "central", "near-back", "back",
    }),
    "roundedness": frozenset({"rounded", "unrounded"}),
    "syllabicity": frozenset({"non-syllabic"}),
    "nasalization": frozenset({"nasalized"}),
    "duration": frozenset({"long"}),
    "friction": frozenset({"with-friction"}),
    "rhotacization": frozenset({"rhotacized"}),
    "raising": frozenset({"raised", "lowered"}),
    "relative_articulation": frozenset({
        "advanced", "retracted", "centralized", "mid-centralized",
    }),
    "voicing": frozenset({"devoiced"}),
}

_VOWEL_HEIGHT: dict[str, float] = {
    "close": 1.0 / 14.0,
    "near-close": 3.0 / 14.0,
    "close-mid": 5.0 / 14.0,
    "mid": 7.0 / 14.0,
    "open-mid": 9.0 / 14.0,
    "near-open": 11.0 / 14.0,
    "open": 13.0 / 14.0,
}

_VOWEL_CENTRALITY: dict[str, float] = {
    "front": 0.10,
    "near-front": 0.20,
    "central": 0.50,
    "near-back": 0.80,
    "back": 0.90,
}


class CltsCatalogMetadata(TypedDict):
    """Describe the resolved offline CLTS catalog for run manifests and audits."""

    path: str
    name: str
    version: str
    archive_sha256: str | None
    manifest_sha256: str | None
    file_count: int | None


def resolve_clts_data_dir(clts_data_dir: Path | str | None = None) -> Path:
    """Resolve and validate the offline CLTS catalog directory with zero network calls.

    Resolution order:
    1. Explicit ``clts_data_dir`` argument.
    2. ``SINITIC_CLTS_DATA`` environment variable (when non-empty).
    3. Vendored repository default ``datasets/external/clts-2.3.0``.

    Raises:
        FileNotFoundError: If the resolved directory or its ``data/`` and ``pkg/``
            subtrees are absent.
    """
    if clts_data_dir is not None:
        candidate = Path(clts_data_dir)
    elif env_dir := os.environ.get(CLTS_DATA_ENV, "").strip():
        candidate = Path(env_dir)
    else:
        candidate = DEFAULT_CLTS_DIR
    resolved = candidate.resolve()
    if not (
        resolved.is_dir()
        and (resolved / "data" / "sounds.tsv").is_file()
        and (resolved / "pkg" / "transcriptionsystems" / "bipa" / "consonants.tsv").is_file()
    ):
        raise FileNotFoundError(
            f"Offline CLTS catalog not found at {resolved} "
            f"(expected data/sounds.tsv and pkg/transcriptionsystems/bipa/consonants.tsv; "
            f"set {CLTS_DATA_ENV} or vendor datasets/external/clts-2.3.0)"
        )
    return resolved


def clts_catalog_metadata(clts_data_dir: Path | str | None = None) -> CltsCatalogMetadata:
    """Return version, path, and SHA-256 provenance for the resolved offline CLTS catalog."""
    catalog_dir = resolve_clts_data_dir(clts_data_dir)
    manifest_path = catalog_dir / "manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        return {
            "path": str(catalog_dir),
            "name": str(manifest.get("name", "cldf-clts/clts")),
            "version": str(manifest.get("version", "unknown")),
            "archive_sha256": manifest.get("archive_sha256"),
            "manifest_sha256": file_hash(manifest_path),
            "file_count": manifest.get("file_count"),
        }
    return {
        "path": str(catalog_dir),
        "name": "cldf-clts/clts",
        "version": "unknown",
        "archive_sha256": None,
        "manifest_sha256": None,
        "file_count": None,
    }


def verify_clts_catalog(clts_data_dir: Path | str | None = None) -> CltsCatalogMetadata:
    """Verify every file hash listed in ``manifest.json`` and return catalog metadata.

    Raises:
        FileNotFoundError: If the catalog or ``manifest.json`` or any listed file is missing.
        ValueError: If any file digest disagrees with ``manifest.json``.
    """
    catalog_dir = resolve_clts_data_dir(clts_data_dir)
    manifest_path = catalog_dir / "manifest.json"
    if not manifest_path.is_file():
        raise FileNotFoundError(f"Missing CLTS manifest: {manifest_path}")
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    files = manifest.get("files")
    if not isinstance(files, dict) or not files:
        raise ValueError(f"CLTS manifest has no file hashes: {manifest_path}")
    for relative, expected in files.items():
        target = catalog_dir / relative
        if not target.is_file():
            raise FileNotFoundError(f"Missing CLTS catalog file: {target}")
        actual = file_hash(target)
        if actual != expected:
            raise ValueError(
                f"CLTS catalog checksum mismatch for {relative}: "
                f"expected {expected}, got {actual}"
            )
    return clts_catalog_metadata(catalog_dir)


@lru_cache(maxsize=4)
def _load_bipa(catalog_dir: Path) -> Any:
    """Load and cache the pyclts BIPA transcription system from a local catalog directory."""
    from pyclts import CLTS

    return CLTS(str(catalog_dir)).bipa


def normalize_wiktionary_component(text: str) -> str:
    """Apply the approved minimal Wiktionary symbol mapping (only ``ˀ -> ʔ``)."""
    return text.replace("\u02c0", "\u0294")


def normalize_xxt_component(text: str) -> str:
    """Apply the approved minimal XXT symbol mappings without redundant IPA rewrites.

    Maps empty slot tokens (``ZERO``, ``0``) to ``""`` and the four approved
    Sinological letters ``ᴇ -> e̞``, ``Ã / Ã -> ä̃``, ``A -> ä``, ``Y -> ʏ``.
    Native CLTS symbols (``ɿ, ʅ, ʮ, ʯ, ȵ, ɲ̍, ŋ̍`` and unligated affricates) pass untouched.
    """
    if text in ("ZERO", "0"):
        return ""
    return (
        text.replace("ᴇ", "e\u031e")
        .replace("\u00c3", "ä\u0303")
        .replace("A\u0303", "ä\u0303")
        .replace("A", "ä")
        .replace("Y", "ʏ")
    )


def normalize_component(text: str, profile: NormalizationProfile = "none") -> str:
    """Apply the requested distance-only symbol normalization profile to one component."""
    if profile == "none":
        return text
    if profile == "wiktionary":
        return normalize_wiktionary_component(text)
    if profile == "xxt":
        return normalize_xxt_component(text)
    raise ValueError(f"Unknown CLTS normalization profile: {profile!r}")


def scan_ipa_segments(text: str) -> tuple[str, ...] | None:
    """Split an IPA component into atomic segments using longest-match affricate bases.

    Keeps vowel sequences split into atomic vowels rather than CLTS diphthongs,
    attaches following non-tie-bar combining marks and IPA spacing modifiers, and
    returns ``None`` on leading orphaned diacritics or stray tie bars.
    """
    if not text:
        return ()
    segments: list[str] = []
    index = 0
    length = len(text)
    while index < length:
        char = text[index]
        if (
            char in _TIE_BARS
            or char in _SPACING_MODIFIERS
            or unicodedata.category(char) == "Mn"
        ):
            return None
        matched: str | None = None
        for affricate in _AFFRICATE_BASES:
            if text.startswith(affricate, index):
                matched = affricate
                break
        if matched is not None:
            end = index + len(matched)
        else:
            end = index + 1
            if end < length and text[end] in _TIE_BARS:
                return None
        while end < length:
            nxt = text[end]
            if nxt in _TIE_BARS:
                return None
            if unicodedata.category(nxt) == "Mn" or nxt in _SPACING_MODIFIERS:
                end += 1
            else:
                break
        segments.append(text[index:end])
        index = end
    return tuple(segments)


def encode_clts_sound(sound: Any) -> FeatureVector:
    """Encode a validated CLTS BIPA ``consonant`` or ``vowel`` as a 30-dim [0, 1] vector.

    Args:
        sound: A ``pyclts`` sound object returned by ``bipa[grapheme]``.

    Returns:
        A 30-tuple of floats in ``[0.0, 1.0]`` matching ``FEATURE_NAMES``.

    Raises:
        ValueError: If ``sound.type()`` is not ``"consonant"`` or ``"vowel"``, or if
            ``sound.featuredict`` contains any unrecognized non-``None`` key or value.
    """
    sound_type = sound.type()
    if sound_type not in ("consonant", "vowel"):
        raise ValueError(f"Unsupported CLTS sound type {sound_type!r} for {sound!r}")

    featuredict: dict[str, str | None] = sound.featuredict
    allowed = (
        _CONSONANT_ALLOWED_FEATURES
        if sound_type == "consonant"
        else _VOWEL_ALLOWED_FEATURES
    )
    active: dict[str, str] = {}
    for key, value in featuredict.items():
        if value is None:
            continue
        allowed_values = allowed.get(key)
        if allowed_values is None or value not in allowed_values:
            raise ValueError(
                f"Unhandled CLTS {sound_type} feature {key}={value!r} "
                f"for sound {getattr(sound, 'name', repr(sound))!r}"
            )
        active[key] = value

    is_vowel = sound_type == "vowel"
    manner = active.get("manner", "")
    place = active.get("place", "")
    airstream = active.get("airstream", "")
    voicing = active.get("voicing", "")
    phonation = active.get("phonation", "")
    rel_art = active.get("relative_articulation", "")

    if is_vowel:
        syllabic = 0.0 if active.get("syllabicity") == "non-syllabic" else 1.0
        sonorant = 1.0
        continuant = 1.0
        frication = 1.0 if active.get("friction") == "with-friction" else 0.0
        voiced = 1.0
        voiceless = 1.0 if voicing == "devoiced" else 0.0
        rounded_or_labialized = 1.0 if active.get("roundedness") == "rounded" else 0.0
        cons_retracted = 0.0
        cons_advanced = 0.0

        height = _VOWEL_HEIGHT[active["height"]]
        raising = active.get("raising")
        if raising == "raised":
            height = max(0.0, height - 1.0 / 14.0)
        elif raising == "lowered":
            height = min(1.0, height + 1.0 / 14.0)
        if rel_art == "mid-centralized":
            height = (height + 0.5) / 2.0

        centrality = _VOWEL_CENTRALITY[active["centrality"]]
        if rel_art == "advanced":
            centrality = max(0.0, centrality - 0.05)
        elif rel_art == "retracted":
            centrality = min(1.0, centrality + 0.05)
        elif rel_art == "centralized":
            centrality = centrality + 0.625 * (0.50 - centrality)
        elif rel_art == "mid-centralized":
            centrality = (centrality + 0.50) / 2.0
    else:
        syllabic = 1.0 if active.get("syllabicity") == "syllabic" else 0.0
        sonorant = 1.0 if manner in {"nasal", "approximant", "trill", "tap"} else 0.0
        continuant = 1.0 if manner in {"fricative", "approximant", "trill"} else 0.0
        frication = (
            1.0
            if manner in {"fricative", "affricate"}
            or active.get("friction") == "with-friction"
            else 0.0
        )
        voiced = 1.0 if (phonation == "voiced" or voicing == "devoiced") else 0.0
        voiceless = 1.0 if (phonation == "voiceless" or voicing == "devoiced") else 0.0
        rounded_or_labialized = (
            1.0 if active.get("labialization") == "labialized" else 0.0
        )
        cons_retracted = 1.0 if rel_art == "retracted" else 0.0
        cons_advanced = 1.0 if rel_art == "advanced" else 0.0
        # Place consonants at the neutral center of the vowel quadrangle so C-V
        # distances are symmetric across close/open and front/back vowels (SC-07).
        height = 0.5
        centrality = 0.5

    return (
        1.0 if is_vowel else 0.0,
        syllabic,
        sonorant,
        continuant,
        frication,
        1.0 if airstream == "sibilant" else 0.0,
        1.0 if (manner == "nasal" or active.get("nasalization") == "nasalized") else 0.0,
        1.0 if airstream == "lateral" else 0.0,
        1.0 if (manner in {"trill", "tap"} or active.get("rhotacization") == "rhotacized") else 0.0,
        1.0 if manner == "implosive" else 0.0,
        voiced,
        voiceless,
        1.0 if active.get("aspiration") == "aspirated" else 0.0,
        1.0 if active.get("release") == "unreleased" else 0.0,
        1.0 if active.get("duration") == "long" else 0.0,
        1.0 if place in {"bilabial", "labio-dental", "labio-velar", "labio-palatal"} else 0.0,
        1.0 if place == "labio-dental" else 0.0,
        1.0 if place in {"dental", "alveolar", "post-alveolar", "alveolo-palatal", "retroflex"} else 0.0,
        1.0 if place in {"dental", "alveolar"} else 0.0,
        1.0 if place in {"dental", "post-alveolar", "alveolo-palatal"} else 0.0,
        1.0 if place in {"alveolo-palatal", "palatal", "velar", "uvular", "labio-velar", "labio-palatal"} else 0.0,
        1.0 if place in {"alveolo-palatal", "palatal", "labio-palatal"} else 0.0,
        1.0 if place in {"uvular", "pharyngeal"} else 0.0,
        1.0 if place in {"glottal", "pharyngeal"} else 0.0,
        rounded_or_labialized,
        1.0 if active.get("palatalization") == "palatalized" else 0.0,
        cons_retracted,
        cons_advanced,
        height,
        centrality,
    )


@lru_cache(maxsize=8192)
def _cached_clts_vectors(
    ipa: str, profile: NormalizationProfile, catalog_dir: Path
) -> tuple[FeatureVector, ...] | None:
    """Resolve and encode all atomic segments of one IPA component against a cached catalog."""
    normalized = normalize_component(ipa, profile)
    segments = scan_ipa_segments(normalized)
    if segments is None:
        return None
    if not segments:
        return ()
    bipa = _load_bipa(catalog_dir)
    vectors: list[FeatureVector] = []
    for segment in segments:
        sound = bipa[segment]
        if sound.type() not in ("consonant", "vowel"):
            return None
        vectors.append(encode_clts_sound(sound))
    return tuple(vectors)


def clts_vectors(
    ipa: str,
    *,
    profile: NormalizationProfile = "none",
    clts_data_dir: Path | str | None = None,
) -> tuple[FeatureVector, ...] | None:
    """Return complete 30-dim CLTS vectors for one IPA component, or None if invalid.

    An empty component (or XXT ``ZERO`` / ``0``) returns an empty tuple ``()``.
    Any malformed sequence or non-consonant/non-vowel CLTS token returns ``None``.
    """
    catalog_dir = resolve_clts_data_dir(clts_data_dir)
    return _cached_clts_vectors(ipa, profile, catalog_dir)


@lru_cache(maxsize=8192)
def _cached_clts_tokens(
    ipa: str, profile: NormalizationProfile, catalog_dir: Path
) -> tuple[str, ...] | None:
    """Return canonical CLTS BIPA graphemes for one IPA component, or None if invalid."""
    normalized = normalize_component(ipa, profile)
    segments = scan_ipa_segments(normalized)
    if segments is None:
        return None
    if not segments:
        return ()
    bipa = _load_bipa(catalog_dir)
    tokens: list[str] = []
    for segment in segments:
        sound = bipa[segment]
        if sound.type() not in ("consonant", "vowel"):
            return None
        # Validate feature coverage consistently with vector encoding.
        encode_clts_sound(sound)
        tokens.append(str(sound.s))
    return tuple(tokens)


def clts_tokens(
    ipa: str,
    *,
    profile: NormalizationProfile = "none",
    clts_data_dir: Path | str | None = None,
) -> tuple[str, ...] | None:
    """Return canonical CLTS BIPA atomic segment tokens for one IPA component, or None."""
    catalog_dir = resolve_clts_data_dir(clts_data_dir)
    return _cached_clts_tokens(ipa, profile, catalog_dir)


def weighted_feature_edit(
    a: Sequence[Sequence[float]],
    b: Sequence[Sequence[float]],
    *,
    feature_span: float = 1.0,
    weights: Sequence[float] | None = None,
) -> float:
    """Align complete feature sequences with unit gaps and normalized weighted substitution cost.

    Args:
        a: First sequence of equal-length feature vectors.
        b: Second sequence of equal-length feature vectors.
        feature_span: Maximum per-dimension difference (``1.0`` for CLTS ``[0, 1]``,
            ``2.0`` for legacy PanPhon ``{-1, 0, +1}``).
        weights: Optional per-dimension positive weights. When omitted, all dimensions
            receive equal weight ``1.0``.

    Returns:
        Normalized edit distance in ``[0.0, 1.0]``.
    """
    if weights is not None:
        weight_sum = sum(weights)
        if weight_sum <= 0:
            raise ValueError("Feature weights must sum to a positive value")
        denom = feature_span * weight_sum
    else:
        denom = 0.0

    previous: list[float] = [float(j) for j in range(len(b) + 1)]
    for i, x in enumerate(a, 1):
        current: list[float] = [float(i)]
        if weights is None:
            local_denom = feature_span * len(x)
            for j, y in enumerate(b, 1):
                cost = sum(abs(f - g) for f, g in zip(x, y)) / local_denom
                current.append(min(previous[j] + 1.0, current[-1] + 1.0, previous[j - 1] + cost))
        else:
            for j, y in enumerate(b, 1):
                cost = sum(w * abs(f - g) for w, f, g in zip(weights, x, y)) / denom
                current.append(min(previous[j] + 1.0, current[-1] + 1.0, previous[j - 1] + cost))
        previous = current
    return previous[-1] / max(1, len(a), len(b))


@lru_cache(maxsize=65536)
def _cached_clts_ipa_distance(
    left: str,
    right: str,
    profile: NormalizationProfile,
    weight_profile: WeightProfile,
    catalog_dir: Path,
) -> float | None:
    """Compute cached weighted CLTS edit distance between two single IPA strings."""
    a = _cached_clts_vectors(left, profile, catalog_dir)
    b = _cached_clts_vectors(right, profile, catalog_dir)
    if a is None or b is None:
        return None
    return weighted_feature_edit(
        a, b, feature_span=1.0, weights=WEIGHT_PROFILES[weight_profile]
    )


def clts_ipa_distance(
    left: str,
    right: str,
    *,
    profile: NormalizationProfile = "none",
    weight_profile: WeightProfile = DEFAULT_WEIGHT_PROFILE,
    clts_data_dir: Path | str | None = None,
) -> float | None:
    """Return weighted CLTS feature-edit distance in ``[0, 1]`` for two IPA strings, or None."""
    if weight_profile not in WEIGHT_PROFILES:
        raise ValueError(f"Unknown CLTS weight profile: {weight_profile!r}")
    catalog_dir = resolve_clts_data_dir(clts_data_dir)
    return _cached_clts_ipa_distance(left, right, profile, weight_profile, catalog_dir)


@lru_cache(maxsize=65536)
def _cached_clts_segmental_distance(
    left: tuple[str, str],
    right: tuple[str, str],
    profile: NormalizationProfile,
    weight_profile: WeightProfile,
    catalog_dir: Path,
) -> float | None:
    """Parse onset and rhyme independently, then align joined CLTS vector sequences."""
    sequences: list[tuple[FeatureVector, ...]] = []
    for onset, rhyme in (left, right):
        initial = _cached_clts_vectors(onset, profile, catalog_dir)
        final = _cached_clts_vectors(rhyme, profile, catalog_dir)
        if initial is None or final is None or not (initial or final):
            return None
        sequences.append(initial + final)
    return weighted_feature_edit(
        sequences[0],
        sequences[1],
        feature_span=1.0,
        weights=WEIGHT_PROFILES[weight_profile],
    )


def clts_segmental_distance(
    left: tuple[str, str],
    right: tuple[str, str],
    *,
    profile: NormalizationProfile = "none",
    weight_profile: WeightProfile = DEFAULT_WEIGHT_PROFILE,
    clts_data_dir: Path | str | None = None,
) -> float | None:
    """Parse each IPA field completely, then allow weighted CLTS edits across the boundary.

    Returns ``None`` if either component is malformed, unsupported in CLTS, or both
    onset and rhyme are empty.
    """
    if weight_profile not in WEIGHT_PROFILES:
        raise ValueError(f"Unknown CLTS weight profile: {weight_profile!r}")
    catalog_dir = resolve_clts_data_dir(clts_data_dir)
    return _cached_clts_segmental_distance(left, right, profile, weight_profile, catalog_dir)
