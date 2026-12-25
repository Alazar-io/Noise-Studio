"""Offline tests for environmental noise dataset support (MUSAN, ESC-50, custom)."""

from __future__ import annotations

import csv
import http.server
import json
import tarfile
import threading
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import noise_studio
from noise_studio.augmentations.noise import compute_rms
from noise_studio.core.audio import Audio
from noise_studio.core.pipeline import Compose
from noise_studio.datasets import DatasetManifest
from noise_studio.exceptions import ResourceNotFoundError
from noise_studio.resources.categories import ResourceSelection
from noise_studio.resources.manager import ResourceManager
from noise_studio.resources.registry import BUILTIN_RESOURCES, ResourceSpec
from noise_studio.utils.audio_io import save_audio
from tests.conftest import make_sine


def _write_tone_wav(path: Path, freq: float, sr: int = 16000, dur: float = 0.5, channels: int = 1) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    wave = make_sine(freq, dur, sr, amplitude=0.25)
    if channels == 2:
        wave = np.stack([wave, wave * 0.7], axis=0)
    save_audio(path, wave, sr)


def _build_mock_esc50_zip(zip_path: Path, scratch_dir: Path) -> None:
    esc_root = scratch_dir / "ESC-50-master"
    audio_dir = esc_root / "audio"
    meta_dir = esc_root / "meta"
    audio_dir.mkdir(parents=True, exist_ok=True)
    meta_dir.mkdir(parents=True, exist_ok=True)

    rows = [
        ("1-1001-A-10.wav", 1, 10, "rain", True, 1001, "A", 44100, 1, 310.0),
        ("1-1002-A-16.wav", 1, 16, "wind", True, 1002, "A", 8000, 1, 370.0),
        ("1-1003-B-16.wav", 1, 16, "wind", True, 1003, "B", 16000, 2, 410.0),
        ("1-1004-A-43.wav", 1, 43, "car_horn", False, 1004, "A", 16000, 1, 520.0),
        ("1-1005-A-44.wav", 1, 44, "engine", False, 1005, "A", 16000, 1, 150.0),
        ("1-1006-A-32.wav", 1, 32, "keyboard_typing", False, 1006, "A", 16000, 1, 690.0),
        ("1-1007-A-36.wav", 1, 36, "vacuum_cleaner", False, 1007, "A", 16000, 1, 240.0),
        ("1-1008-A-11.wav", 1, 11, "sea_waves", True, 1008, "A", 16000, 1, 280.0),
        ("1-1009-A-22.wav", 1, 22, "clapping", False, 1009, "A", 16000, 1, 820.0),
        ("1-1010-A-0.wav", 1, 0, "dog", True, 1010, "A", 16000, 1, 910.0),
    ]

    with (meta_dir / "esc50.csv").open("w", encoding="utf-8", newline="") as fh:
        writer = csv.writer(fh)
        writer.writerow(["filename", "fold", "target", "category", "esc10", "src_file", "take"])
        for fname, fold, target, cat, esc10, src_file, take, sr, ch, freq in rows:
            _write_tone_wav(audio_dir / fname, freq=freq, sr=sr, dur=0.4, channels=ch)
            writer.writerow([fname, fold, target, cat, esc10, src_file, take])

    with zipfile.ZipFile(zip_path, "w") as zf:
        for p in sorted(esc_root.rglob("*")):
            if p.is_file():
                zf.write(p, arcname=p.relative_to(scratch_dir).as_posix())


def _build_mock_musan_tgz(tgz_path: Path, scratch_dir: Path) -> None:
    musan_root = scratch_dir / "musan"
    files = [
        ("noise/free-sound/noise-free-sound-0001.wav", 260.0),
        ("noise/sound-bible/noise-sound-bible-0002.wav", 330.0),
        ("speech/librivox/speech-librivox-0001.wav", 140.0),
        ("music/fma/music-fma-0001.wav", 440.0),
    ]
    for rel, freq in files:
        _write_tone_wav(musan_root / rel, freq=freq, sr=16000, dur=0.4)

    with tarfile.open(tgz_path, "w:gz") as tf:
        tf.add(musan_root, arcname="musan")


def test_builtin_registry_has_musan_and_esc50_metadata() -> None:
    mgr = ResourceManager(cache_dir=Path.cwd() / ".tmp_nonexistent_unused_cache")
    listing = {item["name"]: item for item in mgr.list()}
    assert "musan" in listing
    assert "esc50" in listing
    assert listing["musan"]["license"] == "CC-BY-4.0"
    assert listing["esc50"]["license"] == "CC-BY-NC-3.0"
    assert "wind" in mgr.categories("esc50")
    assert "traffic" in mgr.categories("esc50")
    assert "noise" in mgr.categories("musan")

    # Never available before explicit download
    assert not mgr.is_available("esc50")
    with pytest.raises(ResourceNotFoundError):
        mgr.get("esc50", category="wind")


def test_mocked_download_extract_and_category_filtering_for_esc50_and_musan(
    tmp_path: Path,
) -> None:
    serve_dir = tmp_path / "http"
    serve_dir.mkdir()
    esc_zip = serve_dir / "master.zip"
    musan_tgz = serve_dir / "musan.tar.gz"
    _build_mock_esc50_zip(esc_zip, tmp_path / "build_esc")
    _build_mock_musan_tgz(musan_tgz, tmp_path / "build_musan")

    class QuietHandler(http.server.SimpleHTTPRequestHandler):
        def __init__(self, *args: Any, **kwargs: Any) -> None:
            super().__init__(*args, directory=str(serve_dir), **kwargs)

        def log_message(self, format: str, *args: Any) -> None:
            pass

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), QuietHandler)
    port = server.server_address[1]
    threading.Thread(target=server.serve_forever, daemon=True).start()

    try:
        mgr = ResourceManager(cache_dir=tmp_path / "cache")
        esc_spec = BUILTIN_RESOURCES["esc50"]
        musan_spec = BUILTIN_RESOURCES["musan"]
        mgr.register_spec(
            ResourceSpec(
                **{
                    **esc_spec.to_dict(),
                    "urls": (f"http://127.0.0.1:{port}/master.zip",),
                    "subcategories": {k: tuple(v) if isinstance(v, list) else v for k, v in esc_spec.subcategories.items()},
                    "metadata_csv": esc_spec.metadata_csv,
                    "audio_subdirs": esc_spec.audio_subdirs,
                    "category_groups": esc_spec.category_groups,
                }
            )
        )
        mgr.register_spec(
            ResourceSpec(
                **{
                    **musan_spec.to_dict(),
                    "urls": (f"http://127.0.0.1:{port}/musan.tar.gz",),
                    "subcategories": musan_spec.subcategories,
                }
            )
        )

        mgr.download("esc50")
        mgr.download("musan")
        assert mgr.is_available("esc50")
        assert mgr.is_available("musan")

        # ESC-50 category filtering
        wind_sel = mgr.get("esc50", category="wind")
        assert isinstance(wind_sel, ResourceSelection)
        assert {p.name for p in wind_sel.files} == {"1-1002-A-16.wav", "1-1003-B-16.wav"}

        traffic_sel = mgr.get("esc50", category="traffic_noise")
        assert {p.name for p in traffic_sel.files} == {"1-1004-A-43.wav", "1-1005-A-44.wav"}

        indoor_sel = mgr.get("esc50", category="indoor_ambience")
        assert {p.name for p in indoor_sel.files} == {"1-1006-A-32.wav", "1-1007-A-36.wav"}

        water_sel = mgr.get("esc50", category="water")
        assert {p.name for p in water_sel.files} == {"1-1001-A-10.wav", "1-1008-A-11.wav"}

        rain_sel = mgr.get("esc50", category="rain")
        assert {p.name for p in rain_sel.files} == {"1-1001-A-10.wav"}

        specific = mgr.get("esc50", category="wind", filename="1-1002-A-16.wav")
        assert len(specific) == 1 and specific.files[0].name == "1-1002-A-16.wav"

        # MUSAN noise subset must NOT leak speech or music files
        musan_noise = mgr.get("musan", category="noise")
        assert {p.name for p in musan_noise.files} == {
            "noise-free-sound-0001.wav",
            "noise-sound-bible-0002.wav",
        }
        musan_fs = mgr.get("musan", category="free-sound")
        assert {p.name for p in musan_fs.files} == {"noise-free-sound-0001.wav"}

        # Missing / unsupported categories must raise ResourceNotFoundError, not fall back silently
        with pytest.raises(ResourceNotFoundError, match="Available categories"):
            mgr.get("esc50", category="crowd")
        with pytest.raises(ResourceNotFoundError, match="Available categories"):
            mgr.get("musan", category="wind")
        with pytest.raises(ResourceNotFoundError):
            mgr.get("esc50", category="wind", filename="does_not_exist.wav")
    finally:
        server.shutdown()
        server.server_close()


def test_add_noise_and_background_noise_with_resource_selection(
    tmp_path: Path, mono_sine: Audio, stereo_sine: Audio
) -> None:
    esc_dir = tmp_path / "esc_local"
    _build_mock_esc50_zip(tmp_path / "unused.zip", tmp_path / "extracted")
    extracted_root = tmp_path / "extracted" / "ESC-50-master"

    mgr = ResourceManager(cache_dir=tmp_path / "cache")
    mgr.register(
        "esc50_local",
        extracted_root,
        category="noise",
        license="CC-BY-NC-3.0",
        subcategories={"noise": "audio", "environmental": "audio"},
        metadata_csv="meta/esc50.csv",
        audio_subdirs="audio",
        category_groups={"traffic": ("car_horn", "engine"), "wind": ("wind",)},
        persist=False,
    )

    wind_env = mgr.get("esc50_local", category="wind")
    # Wind files include 8k mono (1-1002-A-16.wav) and 16k stereo (1-1003-B-16.wav), 0.4s vs 1.0s target
    aug = noise_studio.AddNoise(noise=wind_env, snr_db=12.0, prevent_clipping=False, seed=42)

    out_mono_1 = aug(mono_sine)
    out_mono_2 = aug(mono_sine)
    assert np.allclose(out_mono_1.samples, out_mono_2.samples)
    assert out_mono_1.num_samples == mono_sine.num_samples
    assert out_mono_1.sample_rate == mono_sine.sample_rate

    added = out_mono_1.samples - mono_sine.samples
    measured_snr = 20.0 * np.log10(compute_rms(mono_sine.samples) / compute_rms(added))
    assert measured_snr == pytest.approx(12.0, abs=0.05)

    # Stereo compatibility + BackgroundNoise alias
    bg_aug = noise_studio.BackgroundNoise(wind_env, snr_db=10.0, seed=7)
    out_stereo = bg_aug(stereo_sine)
    assert out_stereo.samples.shape == stereo_sine.samples.shape
    assert out_stereo.sample_rate == stereo_sine.sample_rate

    # Unused variable guard for esc_dir
    assert not esc_dir.exists()


def test_resource_selection_serialization_and_dataset_generator(
    tmp_path: Path, temp_audio_dir: Path, mono_sine: Audio
) -> None:
    env_dir = tmp_path / "custom_env"
    _write_tone_wav(env_dir / "traffic" / "road_1.wav", 200.0, sr=8000, dur=0.5)
    _write_tone_wav(env_dir / "wind" / "gust_1.wav", 350.0, sr=16000, dur=0.5)

    noise_studio.resources.register(
        "custom_env_test", env_dir, category="noise", license="CC0-1.0", persist=False
    )
    try:
        traffic_env = noise_studio.resources.get("custom_env_test", category="traffic")
        pipe = Compose(
            [
                noise_studio.AddNoise(noise=traffic_env, snr_db=15.0),
                noise_studio.BackgroundNoise(
                    resource="custom_env_test", category="wind", snr_db=12.0
                ),
            ],
            seed=99,
        )

        payload_str = pipe.to_json()
        payload = json.loads(payload_str)
        # Ensure no audio arrays/bytes are embedded in serialized pipeline JSON
        assert "data_b64" not in payload_str
        assert payload["params"]["transforms"][0]["params"]["resource"] == "custom_env_test"
        assert payload["params"]["transforms"][0]["params"]["resource_category"] == "traffic"

        reloaded = Compose.from_json(payload_str)
        out_orig = pipe(mono_sine)
        out_reloaded = reloaded(mono_sine)
        assert np.allclose(out_orig.samples, out_reloaded.samples)

        # DatasetGenerator provenance records resource ID cleanly
        ds_out = tmp_path / "ds_out"
        summary = noise_studio.DatasetGenerator(pipe, ds_out, seed=42, num_copies=1).generate(temp_audio_dir)
        assert summary.completed == 3
        entries = DatasetManifest(summary.manifest_path).read_all()
        assert all("custom_env_test" in e.resources for e in entries)
    finally:
        noise_studio.resources.unregister("custom_env_test")
