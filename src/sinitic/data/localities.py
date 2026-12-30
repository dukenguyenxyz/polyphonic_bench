"""Resolve Wiktionary locality tags for the benchmark datasets."""

from typing import Literal, TypeAlias, TypeGuard

from sinitic.data.varieties import Variety

# The locality tags published as individual experiment datasets.
LocalityTag: TypeAlias = Literal["tw", "xm", "qz", "zz", "sh", "sz", "sx"]

LOCALITY_VARIETIES: dict[LocalityTag, Variety] = {
    "tw": "southern_min_hokkien",
    "xm": "southern_min_hokkien",
    "qz": "southern_min_hokkien",
    "zz": "southern_min_hokkien",
    "sh": "northern_wu",
    "sz": "northern_wu",
    "sx": "northern_wu",
}
MAINLAND_HOKKIEN: tuple[LocalityTag, ...] = ("xm", "qz", "zz")
# Option B: the four matched cities present in both Wiktionary and XXT with >=30 test items each.
MATCHED_LOCALITY_TAGS: tuple[LocalityTag, ...] = ("xm", "zz", "sh", "sz")


def is_locality_tag(tag: str) -> TypeGuard[LocalityTag]:
    """Check whether a source tag identifies a published locality dataset."""
    return tag in LOCALITY_VARIETIES


def benchmark_localities(variety: Variety, source_tags: tuple[str, ...]) -> tuple[LocalityTag, ...]:
    """Resolve source tags to the published localities using Wiktionary's conventions."""
    if variety == "northern_wu" and not source_tags:
        return ("sh",)
    localities = {
        tag for tag in source_tags
        if is_locality_tag(tag) and LOCALITY_VARIETIES[tag] == variety
    }
    if variety == "southern_min_hokkien" and "ml" in source_tags:
        localities.update(MAINLAND_HOKKIEN)
    return tuple(sorted(localities))


def source_localities(variety: Variety, tags: tuple[str, ...]) -> tuple[str, ...]:
    """Expand the unprefixed Wu and POJ source conventions for IPA lookup."""
    if tags:
        return tags
    if variety == "northern_wu":
        return ("sh",)
    if variety == "southern_min_hokkien":
        return ("ml", "tw")
    return ()
