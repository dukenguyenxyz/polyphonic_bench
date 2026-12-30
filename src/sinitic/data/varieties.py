"""Canonical variety identifiers and their display names."""

from typing import Literal, TypeAlias, TypeGuard

# The four modern varieties supported by the datasets, models, and prompts.
Variety: TypeAlias = Literal["mandarin", "cantonese", "southern_min_hokkien", "northern_wu"]

VARIETY_NAMES: dict[Variety, str] = {
    "mandarin": "普通話",
    "cantonese": "廣州粵語",
    "southern_min_hokkien": "閩南語（泉漳片）",
    "northern_wu": "北部吳語",
}

# Ordering is part of the dataset and prediction output contracts.
TARGET_VARIETIES = tuple(VARIETY_NAMES)


def is_variety(value: str) -> TypeGuard[Variety]:
    """Check whether a string is a supported modern variety identifier."""
    return value in TARGET_VARIETIES
