"""Shared CSV and JSON helpers for experiment inputs and outputs."""

from __future__ import annotations

import csv
import hashlib
import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, TextIO, TypeAlias, cast

# An unvalidated JSON object. Narrow its fields at the consuming file boundary.
JsonObject: TypeAlias = dict[str, Any]


def read_csv(path: Path) -> list[dict[str, str]]:
    """Read a UTF-8 CSV into a list of string-valued rows."""
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def read_jsonl(path: Path) -> list[JsonObject]:
    """Read the JSON records on nonblank UTF-8 lines in file order."""
    with path.open(encoding="utf-8") as stream:
        return [cast(JsonObject, json.loads(line)) for line in stream if line.strip()]


def write_jsonl(path: Path, rows: Iterable[Mapping[str, object]]) -> None:
    """Write records as sorted-key UTF-8 JSON lines, creating parent directories."""
    with _output(path) as stream:
        for row in rows:
            stream.write(json.dumps(dict(row), ensure_ascii=False, sort_keys=True) + "\n")


def write_json(path: Path, value: Mapping[str, object]) -> None:
    """Write an indented UTF-8 JSON object, creating parent directories."""
    with _output(path) as stream:
        json.dump(dict(value), stream, ensure_ascii=False, indent=2, sort_keys=True)
        stream.write("\n")


def file_hash(path: Path) -> str:
    """Return the SHA-256 digest of a file's bytes using bounded reads."""
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def sha256_text(value: str) -> str:
    """Return the SHA-256 hexadecimal digest of text encoded as UTF-8."""
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def write_csv(path: Path, fields: Sequence[str], rows: Iterable[Mapping[str, object]]) -> None:
    """Write UTF-8 rows in the supplied column order."""
    with _output(path) as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


@contextmanager
def _output(path: Path) -> Iterator[TextIO]:
    """Yield a UTF-8 text stream and publish it at path after a successful write."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(
        mode="w", encoding="utf-8", newline="", dir=path.parent, delete=False
    ) as stream:
        temporary = Path(stream.name)
        try:
            yield cast(TextIO, stream)
            stream.close()
            temporary.replace(path)
        finally:
            temporary.unlink(missing_ok=True)
