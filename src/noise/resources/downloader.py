"""Resumable HTTP downloader and safe archive extraction utilities."""

from __future__ import annotations

import shutil
import tarfile
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

from noise.exceptions import ResourceDownloadError
from noise.resources.validation import verify_sha256
from noise.utils.logging import get_logger

_logger = get_logger(__name__)


def _is_within_directory(base: Path, target: Path) -> bool:
    try:
        base_resolved = base.resolve()
        target_resolved = target.resolve()
        return base_resolved == target_resolved or base_resolved in target_resolved.parents
    except OSError:
        return False


def download_file(
    url: str,
    dest_path: str | Path,
    *,
    expected_sha256: str | None = None,
    timeout: float = 60.0,
    chunk_size: int = 64 * 1024,
    resume: bool = True,
) -> Path:
    """Download ``url`` to ``dest_path`` with optional Range resume and SHA-256 verification."""
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    part_path = dest.with_name(dest.name + ".part")

    existing_bytes = part_path.stat().st_size if (resume and part_path.is_file()) else 0
    headers = {"User-Agent": "noise-audio/0.1.0"}
    if existing_bytes > 0:
        headers["Range"] = f"bytes={existing_bytes}-"

    req = urllib.request.Request(url, headers=headers)
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            status = getattr(resp, "status", 200)
            if status == 206 and existing_bytes > 0:
                mode = "ab"
                _logger.info("Resuming download %s from byte %d.", url, existing_bytes)
            else:
                mode = "wb"
                existing_bytes = 0

            with part_path.open(mode) as out_fh:
                while True:
                    chunk = resp.read(chunk_size)
                    if not chunk:
                        break
                    out_fh.write(chunk)
    except urllib.error.HTTPError as exc:
        if exc.code == 416 and part_path.is_file() and existing_bytes > 0:
            # Range not satisfiable can indicate complete file; proceed to verify
            _logger.debug("HTTP 416 on %s; verifying existing .part file.", url)
        else:
            raise ResourceDownloadError(f"HTTP error {exc.code} downloading {url}: {exc.reason}") from exc
    except Exception as exc:
        raise ResourceDownloadError(f"Failed to download {url}: {exc}") from exc

    if expected_sha256:
        verify_sha256(part_path, expected_sha256)

    shutil.move(str(part_path), str(dest))
    return dest


def extract_archive(archive_path: str | Path, target_dir: str | Path) -> Path:
    """Safely extract a ``.zip`` or ``.tar*`` archive into ``target_dir``."""
    arc = Path(archive_path)
    out_dir = Path(target_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    name_lower = arc.name.lower()

    if name_lower.endswith(".zip"):
        with zipfile.ZipFile(arc, "r") as zf:
            for zip_member in zf.infolist():
                member_target = out_dir / zip_member.filename
                if not _is_within_directory(out_dir, member_target):
                    raise ResourceDownloadError(
                        f"Unsafe path traversal detected in zip member: {zip_member.filename}"
                    )
            zf.extractall(out_dir)
    elif name_lower.endswith((".tar.gz", ".tgz", ".tar", ".tar.bz2", ".tar.xz")):
        with tarfile.open(arc, "r:*") as tf:
            for tar_member in tf.getmembers():
                member_target = out_dir / tar_member.name
                if not _is_within_directory(out_dir, member_target):
                    raise ResourceDownloadError(
                        f"Unsafe path traversal detected in tar member: {tar_member.name}"
                    )
            tf.extractall(out_dir, filter="data")
    else:
        raise ResourceDownloadError(f"Unsupported archive format: {arc.name}")

    return out_dir


def download_hf_snapshot(repo_id: str, target_dir: str | Path, **kwargs: Any) -> Path:
    """Download a Hugging Face Hub dataset snapshot if ``huggingface_hub`` is installed."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise ImportError(
            "Downloading Hugging Face resources requires 'huggingface-hub'. "
            "Install with: pip install noise-audio[hf]"
        ) from exc

    local_dir = Path(target_dir)
    local_dir.mkdir(parents=True, exist_ok=True)
    snapshot_download(
        repo_id=repo_id,
        repo_type="dataset",
        local_dir=str(local_dir),
        **kwargs,
    )
    return local_dir
