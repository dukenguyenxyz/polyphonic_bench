"""Cover the single-choice generator's ranking, diversity, and prompt contracts."""

import random

import pytest

from sinitic.data.dataset import MonoItem
from sinitic.data.io import sha256_text
from sinitic.methods import reverse_lookup_data as lookup


def _item(character: str, modern: str, historical: str) -> MonoItem:
    """Build one Mandarin item keyed by its fixture character."""
    return MonoItem(character, character, "mandarin", modern, historical)


def test_question_pool_uses_nearest_unambiguous_attested_distractors() -> None:
    """Exclude a closer homophone and pick known nearest CLTS bal40 onset contrasts."""
    pytest.importorskip("pyclts")
    pytest.importorskip("sinopy")
    pool, _ = lookup._question_pool([
        _item("㐭", "lǐn", "limX"),
        _item("品", "pǐn", "phimX"),
        _item("甚", "shèn", "dzimX"),
        _item("任", "rèn", "nrimX"),
        _item("審", "lǐn", "simX"),
        _item("朕", "zhèn", "drimX"),
        _item("錦", "jǐn", "kimX"),
    ])
    anchor = next(q for q in pool if q.item.character == "㐭" and q.contrast == "onset")
    assert [form for _, form in anchor.distractors] == ["drimX", "nrimX", "dzimX"]
    assert [distance for distance, _ in anchor.distractors] == pytest.approx(
        [1 / 30, 1 / 30, 1 / 24], abs=1e-12
    )


def test_validation_sampling_covers_targets_before_repeating() -> None:
    """Backfill a scarce validation contrast with varied targets and contexts."""
    pool = [
        lookup.ContrastQuestion(
            _item(f"{target}{i}", "x", "limX"),
            "x", "rhyme", target, (f"context-{i}", "rising"), (),
        )
        for target in ("a", "e", "im") for i in range(5)
    ]
    selected = lookup._sample(pool, "validation", random.Random(42))
    assert len(selected) == 10
    assert len({q.item.character for q in selected}) == 10
    for position in (0, 3, 6):
        assert {q.target for q in selected[position:position + 3]} == {"a", "e", "im"}


def test_render_selected_aligns_messages_choices_and_audit() -> None:
    """Keep anchor identity out of the prompt and record the exact selected answer."""
    item = _item("㐭", "lǐn", "limX")
    question = lookup.ContrastQuestion(
        item, "lǐn", "onset", "l", ("im", "rising"),
        ((1 / 18, "drimX"), (1 / 18, "simX"), (1 / 16, "nrimX")),
    )
    (rendered,) = lookup._render_selected([question], "train", 42, random.Random(42))
    prompt, answer = rendered["messages"]
    assert "㐭" not in prompt["content"]
    assert prompt["content"] == lookup.render_question(
        "mandarin", "lǐn", [option["baxter"] for option in rendered["options"]]
    )
    assert rendered["prompt_sha256"] == sha256_text(prompt["content"])
    gold = next(option for option in rendered["options"] if option["distance"] == 0)
    assert answer == {"role": "assistant", "content": f"{gold['label']}. limX"}
    assert answer["content"] == rendered["gold_answer"]
