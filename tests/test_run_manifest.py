"""Tests for unified RSG §12 run-manifest.json schema, provenance, and CLI emission."""

from __future__ import annotations

import json
import sys
from dataclasses import asdict
from pathlib import Path

import pytest

from sinitic.__main__ import main as cli_main
from sinitic.data.build import item_id
from sinitic.data.dataset import LABELED_POLY_ITEM_FIELDS, MONO_ITEM_FIELDS, MonoItem
from sinitic.data.io import file_hash, write_csv
from sinitic.data.varieties import TARGET_VARIETIES
from sinitic.run_manifest import (
    MANIFEST_FILENAME,
    MANIFEST_SCHEMA_VERSION,
    REQUIRED_MANIFEST_FIELDS,
    build_run_manifest,
    utc_now_iso,
    validate_run_manifest,
    write_run_manifest,
)

FORMS = dict(zip(TARGET_VARIETIES, ("mā", "ma1", "ma", "1ma")))


def test_build_and_validate_run_manifest_contract(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """RSG §12 manifest records required fields, PBS job ID, CLTS catalog, and digests."""
    monkeypatch.setenv("PBS_JOBID", "12345.scheduler.test")
    started = utc_now_iso()
    manifest = build_run_manifest(
        run_id="unit-test-run",
        method="forward",
        variant="lambda-0",
        stage="fit",
        split="train+dev",
        status="completed",
        command=["sinitic", "fit", "forward"],
        settings={
            "distance_metric": "modern-ipa-clts-joined-v1",
            "cutoff_mode": "fine-0.005",
            "epochs": 25,
            "phonetic_lambda": 0.0,
        },
        seeds={"train": 42},
        started_at_utc=started,
        completed_at_utc=utc_now_iso(),
        elapsed_seconds=0.123,
        input_sha256={"train": "a" * 64},
        output_sha256={"model.pt": "b" * 64},
        artifacts={"model.pt": "model.pt"},
    )
    assert REQUIRED_MANIFEST_FIELDS.issubset(manifest.keys())
    assert manifest["schema_version"] == MANIFEST_SCHEMA_VERSION
    assert manifest["compute"]["pbs_job_id"] == "12345.scheduler.test"
    assert manifest["clts_catalog"] is not None
    assert manifest["clts_catalog"]["version"] == "2.3.0"
    assert manifest["environment"]["packages"]["pyclts"] is not None

    dest = write_run_manifest(tmp_path, manifest)
    assert dest == tmp_path / MANIFEST_FILENAME
    loaded = json.loads(dest.read_text(encoding="utf-8"))
    validate_run_manifest(loaded)

    # Reject invalid status, negative duration, or missing fields
    with pytest.raises(ValueError, match="Invalid manifest status"):
        validate_run_manifest({**loaded, "status": "unknown"})
    with pytest.raises(ValueError, match="elapsed_seconds"):
        validate_run_manifest({**loaded, "elapsed_seconds": -1.0})
    incomplete = dict(loaded)
    incomplete.pop("input_sha256")
    with pytest.raises(ValueError, match="missing required fields"):
        validate_run_manifest(incomplete)


def test_cli_fit_and_eval_emit_verified_run_manifests(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    """sinitic fit and sinitic eval emit RSG §12 run-manifest.json with exact file hashes."""
    pytest.importorskip("torch")
    train = tmp_path / "train-monophonic.csv"
    dev = tmp_path / "dev.csv"
    test = tmp_path / "test.csv"
    anchors = [
        MonoItem(item_id(ch, variety, form), ch, variety, form, "ma")
        for ch in "甲乙丙丁戊己"
        for variety, form in FORMS.items()
    ]
    write_csv(train, MONO_ITEM_FIELDS, (asdict(a) for a in anchors))
    for path, ch in ((dev, "山"), (test, "工")):
        write_csv(
            path,
            LABELED_POLY_ITEM_FIELDS,
            [
                {
                    "item_id": item_id(ch, variety, form),
                    "character": ch,
                    "variety": variety,
                    "modern_spelling": form,
                    "source_rank": 1,
                    "candidate_mc_readings": json.dumps([{"reading_number": "1", "baxter": "ma"}]),
                    "reference_mc_reading_numbers": '["1"]',
                }
                for variety, form in FORMS.items()
            ],
        )

    model_dir = tmp_path / "model"
    eval_dir = tmp_path / "eval"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "sinitic",
            "fit",
            "forward",
            str(train),
            str(dev),
            "--epochs",
            "1",
            "--hidden",
            "8",
            "--cutoff-mode",
            "exact",
            "--model-dir",
            str(model_dir),
        ],
    )
    cli_main()
    capsys.readouterr()

    fit_manifest = json.loads((model_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    validate_run_manifest(fit_manifest)
    assert fit_manifest["stage"] == "fit"
    assert fit_manifest["method"] == "forward"
    assert fit_manifest["settings"]["cutoff_mode"] == "exact"
    assert fit_manifest["settings"]["distance_metric"] == "modern-ipa-clts-joined-v1"
    assert fit_manifest["input_sha256"]["train"] == file_hash(train)
    assert fit_manifest["input_sha256"]["dev"] == file_hash(dev)
    assert fit_manifest["output_sha256"]["model.pt"] == file_hash(model_dir / "model.pt")
    assert fit_manifest["output_sha256"]["fit-summary.json"] == file_hash(
        model_dir / "fit-summary.json"
    )

    monkeypatch.setattr(
        sys,
        "argv",
        [
            "sinitic",
            "eval",
            "forward",
            str(test),
            "--model-dir",
            str(model_dir),
            "--output-dir",
            str(eval_dir),
        ],
    )
    cli_main()
    capsys.readouterr()

    eval_manifest = json.loads((eval_dir / MANIFEST_FILENAME).read_text(encoding="utf-8"))
    validate_run_manifest(eval_manifest)
    assert eval_manifest["stage"] == "eval"
    assert eval_manifest["settings"]["cutoff_mode"] == "exact"
    assert eval_manifest["input_sha256"]["test"] == file_hash(test)
    assert eval_manifest["output_sha256"]["metrics.json"] == file_hash(eval_dir / "metrics.json")
    assert eval_manifest["output_sha256"]["items.csv"] == file_hash(eval_dir / "items.csv")
