"""Rebuild the datasets from the pinned English Wiktionary snapshot."""

import shutil
import sys
from pathlib import Path
from tempfile import TemporaryDirectory
from typing import Literal, TypeAlias, TypedDict
from urllib.request import Request, urlopen

from sinitic.data.build import BuildCounts, build
from sinitic.data.io import file_hash
from sinitic.data.source_schema import SourceCounts
from sinitic.data.validate_source import validate_source

SNAPSHOT_FILENAME = "enwiktionary-latest-pages-articles.xml.bz2"
SNAPSHOT_URL = (
    "https://dumps.wikimedia.your.org/enwiktionary/20261101/"
    "enwiktionary-20261101-pages-articles.xml.bz2"
)
SNAPSHOT_SHA256 = "ae476c69023c5cf20389497529bcb55928826174140225f89e0c9241b234cc94"


# Whether the verified snapshot was already present or fetched for this run.
SnapshotStatus: TypeAlias = Literal["verified_cached", "downloaded"]


class RebuildReport(TypedDict):
    """Report verified snapshot availability, source counts, and per-split CSV counts."""

    snapshot: SnapshotStatus
    source: SourceCounts
    splits: BuildCounts


def rebuild(dump: Path, output_dir: Path) -> RebuildReport:
    """Verify the original dump and regenerate the source JSONL and split CSVs."""
    from sinitic.data.extract_wiktionary import extract

    snapshot_status = ensure_snapshot(dump)
    output_dir.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output_dir) as temporary:
        staging = Path(temporary)
        source = staging / "readings.jsonl"
        extract(dump, source)
        source_counts = validate_source(source)
        splits = build(source, staging)

        files = sorted(path for path in staging.rglob("*.csv"))
        for path in [source, *files]:
            target = output_dir / path.relative_to(staging)
            target.parent.mkdir(parents=True, exist_ok=True)
            path.replace(target)
    return {"snapshot": snapshot_status, "source": source_counts, "splits": splits}


def ensure_snapshot(path: Path) -> SnapshotStatus:
    """Reuse a verified local dump or download and verify the original snapshot."""
    if path.exists():
        _verify_snapshot(path)
        print("Verified local Wiktionary snapshot", file=sys.stderr, flush=True)
        return "verified_cached"

    print("Downloading the 1 November 2026 Wiktionary snapshot", file=sys.stderr, flush=True)
    path.parent.mkdir(parents=True, exist_ok=True)
    request = Request(SNAPSHOT_URL, headers={"User-Agent": "sinitic/2.0 (Wiktionary dataset rebuild)"})
    with TemporaryDirectory(dir=path.parent) as temporary:
        downloaded = Path(temporary) / path.name
        with urlopen(request, timeout=60) as response, downloaded.open("wb") as stream:
            shutil.copyfileobj(response, stream, length=1024 * 1024)
        _verify_snapshot(downloaded)
        downloaded.replace(path)
    return "downloaded"


def _verify_snapshot(path: Path) -> None:
    """Raise ValueError unless the supplied archive matches the pinned SHA-256 digest."""
    checksum = file_hash(path)
    if checksum != SNAPSHOT_SHA256:
        raise ValueError(
            f"Wiktionary snapshot SHA-256 mismatch for {path}. "
            f"Expected {SNAPSHOT_SHA256}, got {checksum}."
        )
