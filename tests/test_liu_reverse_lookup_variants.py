"""Exercise strict matched answers and verify IPA locality constraints."""

from pathlib import Path
import runpy

import pytest

from sinitic.data.dataset import MCReading, PolyItem

SCRIPTS = Path(__file__).resolve().parents[1] / "src/sinitic/liu_reverse_lookup"


@pytest.fixture
def variants() -> dict[str, object]:
    """Load the polyphonic supervision ablation helper module."""
    return runpy.run_path(str(SCRIPTS / "variants.py"))


@pytest.mark.parametrize(("answer", "stop", "status"), [
    ('["B","A"]', "stop", "selected"),
    ('["B","A"]', "length", "truncated"),
    ('["B","B"]', "stop", "duplicate-option"),
    ('["Z"]', "stop", "unknown-option"),
    ('"B"', "stop", "invalid-list"),
    ('["B"] explanation', "stop", "invalid-json"),
    ('[]', "stop", "empty-set"),
])
def test_json_set_parser_reports_outcomes_and_caps_by_display_order(
    variants: dict[str, object], answer: str, stop: str, status: str,
) -> None:
    """Score recognized JSON only and choose the displayed-first returned option."""
    question = {
        "item_id": "x", "prompt_sha256": "prompt",
        "choices": [{"answer": "A. ma", "reading_number": "2"},
                    {"answer": "B. na", "reading_number": "1"}],
    }
    replies = {"x": {"prompt_sha256": "prompt", "response": answer, "finish_reason": stop}}
    links, capped, outcomes = variants["decode_matched"]([question], replies, single=False)
    assert outcomes == {"x": status}
    assert links == ({"x": {"1", "2"}} if status == "selected" else {})
    assert capped == ({"x": {"2"}} if status == "selected" else {})
    if status == "selected":
        assert variants["decode_matched"]([question], replies, single=True)[2] == {
            "x": "too-many-options",
        }


def test_ipa_requires_a_supported_unambiguous_source_locality(
    variants: dict[str, object],
) -> None:
    """An untagged Wu reading cannot inherit the converter's Shanghai fallback."""
    item = PolyItem("x", "彈", "northern_wu", "1tan", (MCReading("1", "dan"),), 1)
    raw_key = item.character, item.variety, item.modern_spelling
    ipa_row = variants["ipa_row"]
    assert ipa_row(item, {}, {}) == "missing-or-ambiguous-source-tag"
    assert ipa_row(item, {raw_key: {"", "sh"}}, {}) == "missing-or-ambiguous-source-tag"
    assert isinstance(ipa_row(item, {raw_key: {"sh"}}, {}), str)


def test_shared_cap_validates_full_canonical_option_list(
    variants: dict[str, object],
) -> None:
    """Reject a token limit that is too small to emit all options plus EOS."""
    runner = runpy.run_path(str(SCRIPTS / "run.py"))

    class FakeTokenizer:
        """Model a byte-level tokenizer for the canonical ASCII answer."""

        def encode(self, text: str, *, add_special_tokens: bool) -> list[int]:
            """Use one token per ASCII byte."""
            return list(text.encode("ascii"))

    rows = [{"item_id": "x", "messages": [{"role": "user", "content": "A. ma\nB. na"}]}]
    runner["check_generation_budget"](FakeTokenizer(), rows, 10)
    with pytest.raises(ValueError, match="exceeds generation cap"):
        runner["check_generation_budget"](FakeTokenizer(), rows, 9)


def test_matched_seed_summary_requires_one_frozen_design(
    variants: dict[str, object], tmp_path: Path,
) -> None:
    """Aggregate matched confirmation seeds and reject cohort swaps and duplicate seeds."""
    from sinitic.data.io import read_csv, write_json

    inputs = []
    for seed, value in zip((42, 43, 44), (0.25, 0.50, 0.75), strict=True):
        path = tmp_path / f"{seed}.json"
        inputs.append(path)
        write_json(path, {
            "schema_version": 1, "protocol": variants["MATCHED_PROTOCOL"],
            "stage": "confirmation", "split_sha256": variants["TEST_SHA256"],
            "design_sha256": "design", "training_seed": seed,
            "variant_manifests": {
                arm: {"arm": arm, "training_seed": seed, "protocol": variants["MATCHED_PROTOCOL"],
                      "prompts_sha256": "prompts", "max_new_tokens": variants["MATCHED_MAX_NEW_TOKENS"],
                      "questions_sha256": {"train": "fit", "validation": "dev"}, "smoke": False,
                      "model_revision": variants["MODEL_REVISION"], "shuffle_seed": 42}
                for arm in ("single", "multi")
            },
            "scores": {
                arm: {stratum: dict.fromkeys(variants["METRICS"], value + shift)
                      for stratum in ("overall", "single-link", "multi-link")}
                for arm, shift in (("single", 0), ("multi", 0.125), ("multi-capped-at-one", 0))
            },
        })
    output = tmp_path / "summary.csv"
    aggregate = variants["aggregate_matched"]
    aggregate(inputs, output)
    summary = {(row["comparison"], row["stratum"], row["statistic"]): row for row in read_csv(output)}
    assert float(summary["single", "overall", "mean"]["f1"]) == 0.5
    assert float(summary["single", "multi-link", "sample-sd"]["f1"]) == 0.25
    assert float(summary["multi-minus-single", "single-link", "mean"]["f1"]) == 0.125
    with pytest.raises(ValueError, match="Duplicate seed"):
        aggregate([inputs[0], inputs[1], inputs[0]], tmp_path / "duplicate.csv")
    import json

    wrong = json.loads(inputs[-1].read_bytes())
    wrong["design_sha256"] = "other"
    write_json(inputs[-1], wrong)
    with pytest.raises(ValueError, match="Different confirmation design"):
        aggregate(inputs, tmp_path / "wrong.csv")
