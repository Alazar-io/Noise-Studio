"""Checksum verification and audio file validation for resources."""

from __future__ import annotations

import hashlib
from collections.abc import Iterable
from pathlib import Path

from noise_studio.exceptions import ChecksumMismatchError

AUDIO_EXTENSIONS: frozenset[str] = frozenset({".wav", ".flac", ".ogg", ".aiff", ".aif", ".au", ".mp3"})


def compute_sha256(path: str | Path, *, chunk_size: int = 1024 * 1024) -> str:
    """Compute lowercase hexadecimal SHA-256 digest for a file."""
    file_path = Path(path)
    if not file_path.is_file():
        raise FileNotFoundError(f"Cannot hash missing file: {file_path}")
    digest = hashlib.sha256()
    with file_path.open("rb") as fh:
        while True:
            chunk = fh.read(chunk_size)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def verify_sha256(path: str | Path, expected_sha256: str) -> str:
    """Verify a file's SHA-256 checksum, raising ChecksumMismatchError on mismatch."""
    actual = compute_sha256(path)
    expected = expected_sha256.strip().lower()
    if actual != expected:
        raise ChecksumMismatchError(
            f"SHA-256 mismatch for {path}: expected {expected}, got {actual}."
        )
    return actual


def scan_audio_files(
    root_dir: str | Path,
    *,
    extensions: Iterable[str] = AUDIO_EXTENSIONS,
) -> list[Path]:
    """Recursively find sorted audio files under ``root_dir``."""
    root = Path(root_dir)
    if not root.exists():
        return []
    if root.is_file():
        return [root]
    allowed = {ext.lower() if ext.startswith(".") else f".{ext.lower()}" for ext in extensions}
    files = [p for p in root.rglob("*") if p.is_file() and p.suffix.lower() in allowed]
    files.sort()
    return files
