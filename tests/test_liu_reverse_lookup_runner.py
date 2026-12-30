"""Check that the maintained Liu-style runner separates input and scoring data."""

import json
import subprocess
import sys
from pathlib import Path

import pytest

from sinitic.data.io import file_hash, write_json, write_jsonl

RUNNER = Path(__file__).resolve().parents[1] / "src/sinitic/liu_reverse_lookup/run.py"


def test_check_data_rejects_corrupted_training_export(tmp_path: Path) -> None:
    """Reject changed questions before setup imports GPU or training libraries."""
    row = {"messages": [
        {"role": "user", "content": "Which Middle Chinese reading?"},
        {"role": "assistant", "content": "C. ma"},
    ]}
    counts = {"train": 100, "validation": 10}
    digests = {}
    for fold, count in counts.items():
        path = tmp_path / f"{fold}.jsonl"
        write_jsonl(path, [row] * count)
        digests[path.name] = file_hash(path)
    write_json(tmp_path / "summary.json", {
        "schema_version": 1, "counts_by_fold": counts, "output_sha256": digests,
    })
    command = [sys.executable, str(RUNNER), "check-data", str(tmp_path)]
    valid = subprocess.run(command, check=True, capture_output=True, text=True)
    assert json.loads(valid.stdout) == counts

    with (tmp_path / "train.jsonl").open("a", encoding="utf-8") as stream:
        stream.write("\n")
    changed = subprocess.run(command, check=False, capture_output=True, text=True)
    assert changed.returncode != 0
    assert "Training export checksum mismatch" in changed.stderr


def test_score_rejects_a_wrong_prompt_digest() -> None:
    """Check that saved responses cannot be silently joined to new option orders."""
    import runpy

    scorer = RUNNER.with_name("score.py")
    decode = runpy.run_path(str(scorer))["decode"]
    rows = [{
        "item_id": "item",
        "prompt": "One test prompt",
        "prompt_sha256": "expected",
        "choices": [{"answer": "A. ma", "reading_number": "2"}],
        "display_collision": False,
    }]
    replies = {"item": {"response": "A. ma", "finish_reason": "stop", "prompt_sha256": "wrong"}}
    with pytest.raises(ValueError, match="Prompt digest mismatch"):
        decode(rows, replies)
    replies["item"]["prompt_sha256"] = "expected"
    assert decode(rows, replies) == ({"item": {"2"}}, {"item": "selected"})


def test_smoke_scoring_requires_the_pinned_development_subset(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Allow short-run replies only in the explicit frozen-development workflow."""
    import runpy

    from sinitic.data.io import sha256_text

    root = RUNNER.parents[3]
    monkeypatch.setenv("PYTHONPATH", str(root / "src"))
    scorer = [sys.executable, str(RUNNER.with_name("score.py"))]
    dev = root / "datasets/wiktionary/dev.csv"
    test = root / "datasets/wiktionary/test.csv"
    prompts = tmp_path / "prompts.jsonl"
    subprocess.run([*scorer, "export", str(dev), str(prompts), "--smoke-dev"],
                   check=True, capture_output=True, text=True)
    blind = [json.loads(line) for line in prompts.read_text().splitlines()]
    assert len(blind) == 16
    assert all(set(row) == {"item_id", "messages"} and len(row["messages"]) == 1
               for row in blind)
    replies = tmp_path / "replies.jsonl"
    write_jsonl(replies, [
        {
            "item_id": row["item_id"],
            "prompt_sha256": sha256_text(row["messages"][0]["content"]),
            "response": "",
            "finish_reason": "stop",
        }
        for row in blind
    ])
    completion = tmp_path / "completed.json"
    write_json(completion, {
        "schema_version": 1, "training_seed": 42, "smoke": True,
        "adapter_sha256": "fixture", "items": 16, "replies_sha256": file_hash(replies),
        "model_revision": "b968826d9c46dd6066d109eabc6255188de91218",
    })
    output = tmp_path / "scores"
    request = [str(replies), str(completion), str(output)]
    subprocess.run([*scorer, "score", str(dev), *request, "--smoke-dev"],
                   check=True, capture_output=True, text=True)
    report = json.loads((output / "supplemental.json").read_bytes())
    assert report["smoke"] is True
    assert report["evaluated_items"] == 16
    assert report["outcomes"] == {"selected": 0, "invalid": 16, "truncated": 0}

    wrong_split = subprocess.run([*scorer, "score", str(test), *request, "--smoke-dev"],
                                 check=False, capture_output=True, text=True)
    assert wrong_split.returncode != 0
    assert "requires the frozen Variety-Level dev.csv" in wrong_split.stderr
    subset = tmp_path / "dev-smoke.csv"
    runpy.run_path(scorer[-1])["write_dev_smoke"](dev, subset)
    wrong_mode = subprocess.run([*scorer, "score", str(subset), *request],
                                check=False, capture_output=True, text=True)
    assert wrong_mode.returncode != 0
    assert "Completion manifest does not match" in wrong_mode.stderr
