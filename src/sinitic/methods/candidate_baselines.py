"""Link controls that use only indexed candidate entries."""

from collections import defaultdict
from collections.abc import Iterator
from itertools import groupby
from random import Random

from sinitic.data.dataset import PolyItem
from sinitic.data.varieties import Variety
from sinitic.evaluation import PredictedLinks, collect_links


def all_candidates(items: list[PolyItem]) -> PredictedLinks:
    """Return every numbered candidate for each target reading with candidates."""
    return {
        item.item_id: {entry.reading_number for entry in item.candidate_mc_readings}
        for item in items if item.candidate_mc_readings
    }


def first_mc_per_target(items: list[PolyItem]) -> PredictedLinks:
    """Return the lowest numeric candidate for each target reading with candidates."""
    return {
        item.item_id: {
            min((entry.reading_number for entry in item.candidate_mc_readings), key=int)
        }
        for item in items if item.candidate_mc_readings
    }



def _source_group(item: PolyItem) -> tuple[str, Variety]:
    """Identify the character and variety whose candidates are compared."""
    return item.character, item.variety


def _groups(items: list[PolyItem]) -> Iterator[list[PolyItem]]:
    """Yield candidate-bearing targets by character and variety in source order."""
    ordered = sorted(
        (item for item in items if item.candidate_mc_readings),
        key=lambda item: (_source_group(item), item.source_rank, item.item_id),
    )
    for _, group in groupby(ordered, _source_group):
        yield list(group)


def _candidate_numbers(item: PolyItem) -> list[str]:
    """Return each distinct candidate number in numeric order."""
    return sorted(
        {entry.reading_number for entry in item.candidate_mc_readings},
        key=lambda number: (int(number), number),
    )


def _targets_by_candidate(group: list[PolyItem]) -> dict[str, list[str]]:
    """Index each MC candidate's eligible target IDs in source order."""
    targets: defaultdict[str, list[str]] = defaultdict(list)
    for item in group:
        for number in _candidate_numbers(item):
            targets[number].append(item.item_id)
    return dict(sorted(targets.items(), key=lambda entry: (int(entry[0]), entry[0])))


def first_target_per_mc(items: list[PolyItem]) -> PredictedLinks:
    """For each numbered MC entry, link its first eligible target in source order."""
    return collect_links(
        (targets[0], number)
        for group in _groups(items)
        for number, targets in _targets_by_candidate(group).items()
    )


def random_pick_one(items: list[PolyItem], *, seed: int) -> PredictedLinks:
    """Sample one target per group, then one of its candidates, both uniformly."""
    rng = Random(seed)
    predictions: PredictedLinks = {}
    for group in _groups(items):
        item = rng.choice(group)
        predictions[item.item_id] = {rng.choice(_candidate_numbers(item))}
    return predictions


def random_mc_per_target(items: list[PolyItem], *, seed: int) -> PredictedLinks:
    """Sample one candidate independently and uniformly for each eligible target."""
    rng = Random(seed)
    return {
        item.item_id: {rng.choice(_candidate_numbers(item))}
        for group in _groups(items) for item in group
    }


def random_target_per_mc(items: list[PolyItem], *, seed: int) -> PredictedLinks:
    """Sample one eligible target uniformly and independently for each MC entry."""
    rng = Random(seed)
    return collect_links(
        (rng.choice(targets), number)
        for group in _groups(items)
        for number, targets in _targets_by_candidate(group).items()
    )


RANDOM_CONTROLS = {
    "random-pick-one": random_pick_one,
    "random-mc-per-target": random_mc_per_target,
    "random-target-per-mc": random_target_per_mc,
}
