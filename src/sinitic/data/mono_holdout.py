"""Keep the mono item holdout consistent across methods and localities."""

from sinitic.data.io import sha256_text


def is_mono_holdout_character(character: str) -> bool:
    """Assign a character to the mono holdout when its first 32 SHA-256 bits divide by 10."""
    return int(sha256_text(character)[:8], 16) % 10 == 0
