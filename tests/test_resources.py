"""Tests for the resource registry, cache manager, downloader, and local registration."""

from __future__ import annotations

import functools
import http.server
import threading
import zipfile
from pathlib import Path

import pytest

import noise_studio
from noise_studio.exceptions import (
    ChecksumMismatchError,
    ResourceDownloadError,
    ResourceNotFoundError,
)
from noise_studio.resources.downloader import download_file, extract_archive
from noise_studio.resources.manager import ResourceManager
from noise_studio.resources.registry import ResourceSpec
from noise_studio.resources.validation import compute_sha256
from noise_studio.utils.audio_io import save_audio
from tests.conftest import make_sine


def test_resource_manager_list_info_and_custom_registration(
    tmp_path: Path, temp_audio_dir: Path
) -> None:
    mgr = ResourceManager(cache_dir=tmp_path / "cache")
    listing = mgr.list()
    names = {item["name"] for item in listing}
    assert {"musan", "rir", "esc50", "librispeech_dev_clean", "chime3_noise"}.issubset(names)

    musan_info = mgr.info("musan")
    assert musan_info["license"] == "CC-BY-4.0"
    assert musan_info["available"] is False

    mgr.register("my_noise", temp_audio_dir, category="noise", license="CC0-1.0")
    assert mgr.is_available("my_noise")
    files = mgr.get_files("my_noise")
    assert len(files) == 3

    # Persistence across ResourceManager instances
    mgr2 = ResourceManager(cache_dir=tmp_path / "cache")
    assert mgr2.is_available("my_noise")
    assert len(mgr2.get_files("my_noise")) == 3

    mgr2.unregister("my_noise")
    assert not mgr2.is_available("my_noise")


def test_add_noise_with_registered_resource(temp_audio_dir: Path, mono_sine) -> None:
    noise_studio.resources.register("office_noise_test", temp_audio_dir, category="noise", persist=False)
    try:
        aug = noise_studio.AddNoise(snr=10.0, resource="office_noise_test", seed=3)
        out = aug(mono_sine)
        assert out.num_samples == mono_sine.num_samples
        assert "office_noise_test" in out.history[0]["resources"]
    finally:
        noise_studio.resources.unregister("office_noise_test")


def test_download_checksum_resume_and_zip_extraction(tmp_path: Path) -> None:
    serve_dir = tmp_path / "server"
    serve_dir.mkdir()
    wav_src = tmp_path / "sample.wav"
    save_audio(wav_src, make_sine(300.0, 0.25, 16000), 16000)

    archive_path = serve_dir / "tiny_pack.zip"
    with zipfile.ZipFile(archive_path, "w") as zf:
        zf.write(wav_src, arcname="noise/sample.wav")

    good_sha = compute_sha256(archive_path)

    handler = functools.partial(http.server.SimpleHTTPRequestHandler, directory=str(serve_dir))
    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), handler)
    port = server.server_address[1]
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()

    try:
        url = f"http://127.0.0.1:{port}/tiny_pack.zip"
        mgr = ResourceManager(cache_dir=tmp_path / "cache")
        mgr._registry["tiny_pack"] = ResourceSpec(
            name="tiny_pack",
            category="noise",
            description="Synthetic test zip pack",
            source_url=url,
            license="MIT",
            download_type="archive",
            urls=(url,),
            sha256={"tiny_pack.zip": good_sha},
            subcategories={"noise": "noise"},
        )

        root_dir = mgr.download("tiny_pack")
        assert root_dir.is_dir()
        assert len(mgr.get_files("tiny_pack", category="noise")) == 1

        info = mgr.cache_info()
        assert "tiny_pack" in info["resources"]
        assert info["total_files"] >= 1

        freed = mgr.clear_cache("tiny_pack")
        assert freed > 0
        assert not mgr.is_available("tiny_pack")

        # Bad checksum must raise ChecksumMismatchError
        bad_dest = tmp_path / "bad.zip"
        with pytest.raises(ChecksumMismatchError):
            download_file(url, bad_dest, expected_sha256="0" * 64)
    finally:
        server.shutdown()
        server.server_close()


def test_zip_slip_protection(tmp_path: Path) -> None:
    malicious = tmp_path / "evil.zip"
    with zipfile.ZipFile(malicious, "w") as zf:
        zf.writestr("../../outside.txt", "nope")
    with pytest.raises(ResourceDownloadError):
        extract_archive(malicious, tmp_path / "extract")


def test_manual_and_unknown_resources(tmp_path: Path) -> None:
    mgr = ResourceManager(cache_dir=tmp_path / "cache")
    with pytest.raises(ResourceNotFoundError):
        mgr.info("does_not_exist")
    with pytest.raises(ResourceDownloadError):
        mgr.download("chime3_noise")
