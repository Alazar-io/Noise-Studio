"""Resumable HTTP downloader, single-file Hugging Face retrieval, and safe archive extraction."""

from __future__ import annotations

import shutil
import tarfile
import threading
import time
import urllib.error
import urllib.request
import zipfile
from pathlib import Path
from typing import Any

from noise_studio.exceptions import (
    ChecksumMismatchError,
    ResourceDownloadError,
    ResourceNotFoundError,
)
from noise_studio.resources.validation import verify_sha256
from noise_studio.utils.logging import get_logger

_logger = get_logger(__name__)
_LOCK_GUARD = threading.Lock()
_HUB_FILE_LOCKS: dict[tuple[str, str | None, str], threading.Lock] = {}


def _get_hub_lock(repo_id: str, revision: str | None, filename: str) -> threading.Lock:
    key = (repo_id, revision, filename)
    with _LOCK_GUARD:
        lock = _HUB_FILE_LOCKS.get(key)
        if lock is None:
            lock = threading.Lock()
            _HUB_FILE_LOCKS[key] = lock
        return lock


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
    headers = {"User-Agent": "noise-studio/0.2.0rc1"}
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
            _logger.debug("HTTP 416 on %s; verifying existing .part file.", url)
        else:
            raise ResourceDownloadError(
                f"HTTP error {exc.code} downloading {url}: {exc.reason}"
            ) from exc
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


def download_hf_file(
    repo_id: str,
    filename: str,
    *,
    revision: str | None = None,
    cache_dir: str | Path | None = None,
    token: str | None = None,
    local_files_only: bool = False,
    force_download: bool = False,
    expected_sha256: str | None = None,
    max_retries: int = 2,
) -> Path:
    """Retrieve a single file from a Hugging Face dataset repository via ``hf_hub_download``."""
    try:
        from huggingface_hub import hf_hub_download
        from huggingface_hub.errors import (
            EntryNotFoundError,
            HfHubHTTPError,
            LocalEntryNotFoundError,
            RepositoryNotFoundError,
            RevisionNotFoundError,
        )
    except ImportError as exc:
        raise ImportError(
            "Retrieving hosted Hugging Face resources requires 'huggingface-hub'. "
            "Install with: pip install noise-studio[huggingface]"
        ) from exc

    cache_arg = str(Path(cache_dir).expanduser().resolve()) if cache_dir is not None else None
    file_lock = _get_hub_lock(repo_id, revision, filename)

    def _fetch(use_force: bool) -> Path:
        last_os_err: OSError | None = None
        for attempt in range(max_retries + 1):
            try:
                local_file = hf_hub_download(
                    repo_id=repo_id,
                    filename=filename,
                    repo_type="dataset",
                    revision=revision,
                    cache_dir=cache_arg,
                    token=token,
                    local_files_only=local_files_only,
                    force_download=use_force,
                )
                return Path(local_file)
            except LocalEntryNotFoundError as exc:
                raise ResourceNotFoundError(
                    f"Resource file {filename!r} from {repo_id}@{revision or 'main'} is not cached "
                    "locally and offline mode is enabled (or Hub is unreachable)."
                ) from exc
            except (EntryNotFoundError, RepositoryNotFoundError, RevisionNotFoundError) as exc:
                raise ResourceNotFoundError(
                    f"Could not find {filename!r} in Hugging Face dataset {repo_id!r} "
                    f"(revision={revision!r}): {exc}"
                ) from exc
            except HfHubHTTPError as exc:
                status = getattr(getattr(exc, "response", None), "status_code", None)
                if status in (401, 403):
                    raise ResourceDownloadError(
                        f"Authentication required or denied accessing {repo_id!r}. "
                        "Provide a valid HF_TOKEN or NoiseConfig.hub_token."
                    ) from exc
                raise ResourceDownloadError(
                    f"Hugging Face Hub HTTP error retrieving {filename!r} from {repo_id!r}: {exc}"
                ) from exc
            except OSError as exc:
                last_os_err = exc
                if attempt < max_retries and not local_files_only:
                    time.sleep(0.05 * (attempt + 1))
                    continue
                raise ResourceDownloadError(
                    f"Network or I/O error retrieving {filename!r} from {repo_id!r}: {exc}"
                ) from exc
        raise ResourceDownloadError(
            f"Network or I/O error retrieving {filename!r} from {repo_id!r}: {last_os_err}"
        )

    with file_lock:
        resolved_path = _fetch(force_download)
        if expected_sha256:
            try:
                verify_sha256(resolved_path, expected_sha256)
            except ChecksumMismatchError:
                if not force_download and not local_files_only:
                    _logger.warning(
                        "Cached file %s failed SHA-256 verification; retrying with force_download=True.",
                        resolved_path,
                    )
                    resolved_path = _fetch(True)
                    verify_sha256(resolved_path, expected_sha256)
                else:
                    raise
        return resolved_path


def download_hf_snapshot(repo_id: str, target_dir: str | Path, **kwargs: Any) -> Path:
    """Download a Hugging Face Hub dataset snapshot if ``huggingface_hub`` is installed."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise ImportError(
            "Downloading Hugging Face resources requires 'huggingface-hub'. "
            "Install with: pip install noise-studio[hf]"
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
