"""QA tests for metadata catalog validation, streaming retries, concurrency, and caching."""

from __future__ import annotations

import hashlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from noise_studio.exceptions import (
    ChecksumMismatchError,
    ResourceDownloadError,
    ResourceNotFoundError,
)
from noise_studio.resources.downloader import download_hf_file
from noise_studio.resources.hub import HubCatalog
from noise_studio.resources.manager import ResourceManager
from noise_studio.utils.audio_io import save_audio


def _sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def test_catalog_detects_duplicates_and_malformed_rows(tmp_path: Path) -> None:
    bad_csv = tmp_path / "metadata_dups.csv"
    bad_csv.write_text(
        "recording_id,dataset,file_name,taxonomy_main,taxonomy_subcategory,taxonomy_sound_class\n"
        "rec1,ESC-50,audio/esc50/animals/a.wav,environmental,animals,dog\n"
        "rec1,ESC-50,audio/esc50/animals/b.wav,environmental,animals,dog\n"
        "rec2,ESC-50,audio/esc50/animals/a.wav,environmental,animals,cat\n"
        "rec_missing_path,ESC-50,,environmental,animals,cat\n",
        encoding="utf-8",
    )

    cat = HubCatalog.from_csv_file(bad_csv, repo_id="test/repo", revision="rev1", strict=False)
    report = cat.validate(strict=False)
    assert report["valid"] is False
    assert "rec1" in report["duplicate_ids"]
    assert "audio/esc50/animals/a.wav" in report["duplicate_paths"]
    assert 5 in report["malformed_rows"]

    with pytest.raises(ValueError, match="failed integrity validation"):
        HubCatalog.from_csv_file(bad_csv, repo_id="test/repo", revision="rev1", strict=True)

    # Missing required path/file_name columns raises ValueError
    broken_csv = tmp_path / "missing_cols.csv"
    broken_csv.write_text("recording_id,dataset\nr1,ESC-50\n", encoding="utf-8")
    with pytest.raises(ValueError, match="missing 'file_name' or 'path'"):
        HubCatalog.from_csv_file(broken_csv, repo_id="test/repo", revision="rev1")


def test_hf_network_retry_and_corrupt_cache_recovery(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    good_file = tmp_path / "good.wav"
    save_audio(good_file, np.linspace(-0.2, 0.2, 800, dtype=np.float32), 16000)
    good_sha = _sha256(good_file)

    bad_file = tmp_path / "truncated.wav"
    bad_file.write_bytes(b"RIFFbad")

    attempts = {"count": 0}

    def flaky_hf_download(**kwargs: Any) -> str:
        attempts["count"] += 1
        if attempts["count"] == 1:
            raise ConnectionError("Temporary network drop")
        if attempts["count"] == 2 and not kwargs.get("force_download"):
            # Return partial/corrupt file first, clean file on forced redownload
            return str(bad_file)
        return str(good_file)

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", flaky_hf_download)

    out = download_hf_file(
        repo_id="AlazarW/noise-resources",
        filename="audio/esc50/rain/clip.wav",
        revision="rev",
        cache_dir=tmp_path / "hf_cache",
        expected_sha256=good_sha,
        max_retries=2,
    )
    assert out == good_file
    assert attempts["count"] == 3

    # When server still returns corrupt file on force retry, ChecksumMismatchError propagates
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda **kw: str(bad_file))
    with pytest.raises(ChecksumMismatchError):
        download_hf_file(
            repo_id="AlazarW/noise-resources",
            filename="audio/esc50/rain/clip.wav",
            revision="rev",
            cache_dir=tmp_path / "hf_cache",
            expected_sha256=good_sha,
            max_retries=1,
        )

    # Exhausting max_retries raises ResourceDownloadError
    monkeypatch.setattr(
        huggingface_hub,
        "hf_hub_download",
        lambda **kw: (_ for _ in ()).throw(ConnectionError("Offline")),
    )
    with pytest.raises(ResourceDownloadError, match="Network or I/O error"):
        download_hf_file(
            repo_id="AlazarW/noise-resources",
            filename="audio/esc50/rain/clip.wav",
            revision="rev",
            cache_dir=tmp_path / "hf_cache",
            max_retries=1,
        )


def test_concurrent_hf_download_thread_safety_and_cache_isolation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    src_file = tmp_path / "src.wav"
    save_audio(src_file, np.linspace(-0.3, 0.3, 1600, dtype=np.float32), 16000)
    expected = _sha256(src_file)
    cache_dest = tmp_path / "cache" / "cached.wav"

    def thread_hf_download(**kwargs: Any) -> str:
        cache_dest.parent.mkdir(parents=True, exist_ok=True)
        cache_dest.write_bytes(src_file.read_bytes())
        return str(cache_dest)

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", thread_hf_download)

    def worker() -> Path:
        return download_hf_file(
            repo_id="AlazarW/noise-resources",
            filename="audio/clip.wav",
            revision="rev",
            cache_dir=tmp_path / "cache",
            expected_sha256=expected,
        )

    with ThreadPoolExecutor(max_workers=6) as pool:
        results = list(pool.map(lambda _: worker(), range(6)))

    assert all(p == cache_dest for p in results)
    assert _sha256(cache_dest) == expected

    # Cache cleanup on ResourceManager does not delete unrelated sibling files
    unrelated = tmp_path / "unrelated_user_data.txt"
    unrelated.write_text("keep me", encoding="utf-8")
    rm = ResourceManager(cache_dir=tmp_path / "rm_cache")
    (rm._cache.cache_dir / "dummy").mkdir(parents=True, exist_ok=True)
    (rm._cache.cache_dir / "dummy" / "a.bin").write_bytes(b"123")
    rm.remove(None)
    assert unrelated.is_file()
    assert not rm.has_resource("does_not_exist")
    with pytest.raises(ResourceNotFoundError):
        rm.info("does_not_exist")
