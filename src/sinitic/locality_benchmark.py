"""Compare local and pooled training pools on the same locality test items."""

from collections import defaultdict
from collections.abc import Callable
from pathlib import Path
from typing import Literal, TypeAlias, TypedDict

from sinitic.data.dataset import MonoItem, LabeledPolyItem, read_mono_items, read_labeled_poly_items
from sinitic.data.io import write_csv
from sinitic.data.localities import LOCALITY_VARIETIES, LocalityTag
from sinitic.data.varieties import Variety
from sinitic.evaluation import Predictor, evaluate

# Fit a method with mono items, development items, an output path, and optional replay.
Fit: TypeAlias = Callable[[list[MonoItem], list[LabeledPolyItem], Path, Path | None], object]
# Load predictions from a model path, evaluation path, and optional replay.
Load: TypeAlias = Callable[[Path, Path, Path | None], Predictor]
# MonoItem pool used by a locality run, with none for methods without a fit step.
TrainingRegime: TypeAlias = Literal["none", "pooled", "local"]


class LocalityComparisonRow(TypedDict):
    """Store one locality and training regime's evaluation counts and metrics."""

    locality: LocalityTag
    variety: Variety
    training_pool: TrainingRegime
    test_characters: int
    test_items: int
    link_micro_f1: float
    exact_item_set_accuracy: float


def compare(
    data_dir: Path, output_dir: Path, *, fit: Fit | None, load: Load,
    needs_dev: bool, tags: list[LocalityTag], responses_dir: Path | None = None,
    replay_training: bool = False,
) -> list[LocalityComparisonRow]:
    """Compare training pools for requested tags and return the rows written to CSV.

    Read splits from data_dir and place fit and test artifacts under output_dir.
    """
    train_items_by_variety: defaultdict[Variety, list[MonoItem]] = defaultdict(list)
    if fit is not None and not replay_training:
        for item in read_mono_items(data_dir / "train-monophonic.csv"):
            train_items_by_variety[item.variety].append(item)

    comparison: list[LocalityComparisonRow] = []
    for tag in tags:
        variety = LOCALITY_VARIETIES[tag]
        dataset = data_dir / "localities" / tag
        test = dataset / "test.csv"
        test_items = read_labeled_poly_items(test)
        test_characters = len({row.item.character for row in test_items})
        dev_items = read_labeled_poly_items(dataset / "dev.csv") if needs_dev else []
        regimes: dict[TrainingRegime, list[MonoItem]]
        if fit is None:
            regimes = {"none": []}
        elif replay_training:
            regimes = {"pooled": [], "local": []}
        else:
            regimes = {
                "pooled": train_items_by_variety[variety],
                "local": read_mono_items(dataset / "train-monophonic.csv"),
            }

        for training_pool, train_items in regimes.items():
            run = output_dir / tag / training_pool
            model_dir = run / "model"
            responses = None
            if responses_dir is not None:
                replay = responses_dir / tag / training_pool
                responses = replay / "responses.jsonl"
                saved_test_responses = replay / "test" / "responses.jsonl"
                if not responses.is_file() and saved_test_responses.is_file():
                    responses = saved_test_responses
            if fit is not None and not replay_training:
                fit(train_items, dev_items, model_dir, responses)
            predictor = load(model_dir, run / "test", responses)
            scores = evaluate(predictor, test, run / "test")["overall"]
            comparison.append({
                "locality": tag, "variety": variety, "training_pool": training_pool,
                "test_characters": test_characters, "test_items": len(test_items),
                "link_micro_f1": scores["f1"], "exact_item_set_accuracy": scores["exact_item_set_accuracy"],
            })

    write_csv(output_dir / "comparison.csv", (
        "locality", "variety", "training_pool", "test_characters", "test_items",
        "link_micro_f1", "exact_item_set_accuracy",
    ), comparison)
    return comparison
