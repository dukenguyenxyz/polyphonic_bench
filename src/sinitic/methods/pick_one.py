"""Link the first listed modern pronunciation to the lowest MC reading number."""

from sinitic.data.dataset import PolyItem
from sinitic.data.varieties import Variety
from sinitic.evaluation import PredictedLinks


def predict(items: list[PolyItem]) -> PredictedLinks:
    """Link each character and variety's first item to its lowest numeric reading."""
    seen: set[tuple[str, Variety]] = set()
    predictions: PredictedLinks = {}
    for item in sorted(items, key=lambda row: (row.source_rank, row.item_id)):
        pair = (item.character, item.variety)
        if pair in seen:
            continue

        seen.add(pair)
        lowest = min(
            (candidate.reading_number for candidate in item.candidate_mc_readings),
            key=int,
        )
        predictions[item.item_id] = {lowest}

    return predictions
