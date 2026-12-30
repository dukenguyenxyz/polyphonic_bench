"""Verify offline release manifest checksums and Wiktionary First-pair replay."""

from pathlib import Path

from sinitic.verify_release import verify_release

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_verify_release_passes_offline() -> None:
    """Published Wiktionary manifest digests and First-pair scores verify cleanly."""
    verify_release(REPO_ROOT)
