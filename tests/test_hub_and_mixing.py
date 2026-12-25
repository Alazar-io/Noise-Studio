"""Offline tests for Hugging Face Hub resource catalog, 6-category API, looping, and mixing."""

from __future__ import annotations

import builtins
import csv
import hashlib
import shutil
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

import noise_studio
from noise_studio.augmentations.mixing import (
    MixSources,
    apply_clipping_policy,
    compute_active_rms,
    fit_audio_duration,
)
from noise_studio.augmentations.reverb import Echo
from noise_studio.core.audio import Audio
from noise_studio.core.config import NoiseConfig, get_config, set_config
from noise_studio.core.pipeline import Compose
from noise_studio.datasets.generator import DatasetGenerator
from noise_studio.exceptions import (
    ChecksumMismatchError,
    ResourceDownloadError,
    ResourceNotFoundError,
)
from noise_studio.resources.downloader import download_hf_file
from noise_studio.resources.hub import HubCatalog
from noise_studio.resources.manager import ResourceManager
from noise_studio.utils.audio_io import save_audio


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _make_tone(
    freq_hz: float, duration_sec: float, sr: int = 16000, amp: float = 0.25
) -> np.ndarray:
    t = np.arange(int(round(duration_sec * sr)), dtype=np.float32) / float(sr)
    return (amp * np.sin(2.0 * np.pi * freq_hz * t)).astype(np.float32)


def _write_fake_hub_repo(root: Path) -> tuple[Path, Path, dict[str, Path]]:
    """Create a local mirror mimicking AlazarW/noise-resources structure + metadata.csv."""
    repo_dir = root / "fake_hf_repo"
    repo_dir.mkdir(parents=True, exist_ok=True)

    audio_specs = [
        (
            "esc50_rain_001",
            "esc50",
            "audio/esc50/natural_soundscapes_and_water/1-100032-A-10.wav",
            "environmental",
            "natural_soundscapes_and_water",
            "rain",
            ["rain", "nature"],
            44100,
            1,
            0.35,
            "non_commercial_only",
            "licenses/esc50.txt",
            _make_tone(310.0, 0.35, sr=44100, amp=0.2),
        ),
        (
            "esc50_dog_001",
            "esc50",
            "audio/esc50/animals/1-100032-A-0.wav",
            "environmental",
            "animals",
            "dog",
            ["dog", "animals"],
            44100,
            1,
            0.30,
            "non_commercial_only",
            "licenses/esc50.txt",
            _make_tone(420.0, 0.30, sr=44100, amp=0.2),
        ),
        (
            "esc50_siren_001",
            "esc50",
            "audio/esc50/exterior_urban/1-100032-A-42.wav",
            "environmental",
            "exterior_urban",
            "siren",
            ["siren", "urban"],
            16000,
            1,
            0.40,
            "non_commercial_only",
            "licenses/esc50.txt",
            _make_tone(650.0, 0.40, sr=16000, amp=0.25),
        ),
        (
            "musan_noise_fs_001",
            "musan",
            "audio/musan/noise/free-sound/noise-free-sound-0001.wav",
            "noise",
            "free_sound",
            "other",
            ["musan", "free_sound", "environmental"],
            16000,
            1,
            0.50,
            "permissive_attribution",
            "licenses/musan.txt",
            _make_tone(190.0, 0.50, sr=16000, amp=0.18),
        ),
        (
            "musan_music_cl_001",
            "musan",
            "audio/musan/music/hd-classical/music-hd-0001.wav",
            "music",
            "hd_classical",
            "classical",
            ["classical", "music"],
            16000,
            2,
            0.60,
            "permissive_attribution",
            "licenses/musan.txt",
            np.vstack([_make_tone(261.6, 0.60, sr=16000), _make_tone(329.6, 0.60, sr=16000)]),
        ),
        (
            "musan_speech_lv_001",
            "musan",
            "audio/musan/speech/librivox/speech-librivox-0001.wav",
            "speech",
            "librivox",
            "speech",
            ["speech", "librivox"],
            16000,
            1,
            0.45,
            "permissive_attribution",
            "licenses/musan.txt",
            _make_tone(180.0, 0.45, sr=16000, amp=0.22),
        ),
        (
            "musan_speech_us_001",
            "musan",
            "audio/musan/speech/us-gov/speech-us-gov-0001.wav",
            "speech",
            "us_gov",
            "speech",
            ["speech", "us_gov"],
            16000,
            1,
            0.45,
            "permissive_attribution",
            "licenses/musan.txt",
            _make_tone(215.0, 0.45, sr=16000, amp=0.22),
        ),
        (
            "musan_speech_lv_002",
            "musan",
            "audio/musan/speech/librivox/speech-librivox-0002.wav",
            "speech",
            "librivox",
            "speech",
            ["speech", "librivox"],
            16000,
            1,
            0.45,
            "permissive_attribution",
            "licenses/musan.txt",
            _make_tone(245.0, 0.45, sr=16000, amp=0.22),
        ),
    ]

    path_map: dict[str, Path] = {}
    metadata_csv = repo_dir / "metadata.csv"
    fieldnames = [
        "recording_id",
        "dataset",
        "file_name",
        "taxonomy_main",
        "taxonomy_subcategory",
        "taxonomy_sound_class",
        "tags",
        "sample_rate",
        "channels",
        "duration_seconds",
        "sha256",
        "license_status",
        "license_file",
        "source_name",
        "source_url",
    ]
    with metadata_csv.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for (
            rid,
            ds,
            rel_path,
            t_main,
            t_sub,
            t_cls,
            tags,
            sr,
            ch,
            dur,
            lic_status,
            lic_file,
            wav_arr,
        ) in audio_specs:
            full_path = repo_dir / rel_path
            full_path.parent.mkdir(parents=True, exist_ok=True)
            save_audio(full_path, wav_arr, sr)
            path_map[rel_path] = full_path
            writer.writerow(
                {
                    "recording_id": rid,
                    "dataset": ds,
                    "file_name": rel_path,
                    "taxonomy_main": t_main,
                    "taxonomy_subcategory": t_sub,
                    "taxonomy_sound_class": t_cls,
                    "tags": ",".join(tags),
                    "sample_rate": sr,
                    "channels": ch,
                    "duration_seconds": dur,
                    "sha256": _sha256_file(full_path),
                    "license_status": lic_status,
                    "license_file": lic_file,
                    "source_name": ds.upper(),
                    "source_url": f"https://example.org/{ds}",
                }
            )
    path_map["metadata.csv"] = metadata_csv
    return repo_dir, metadata_csv, path_map


@pytest.fixture
def fake_hub_env(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    """Configure global NOISE config and mock huggingface_hub.hf_hub_download locally."""
    repo_dir, metadata_csv, path_map = _write_fake_hub_repo(tmp_path)
    cache_dir = tmp_path / "noise_cache"
    hub_cache_dir = tmp_path / "hf_cache"
    cache_dir.mkdir()
    hub_cache_dir.mkdir()

    download_calls: list[dict[str, Any]] = []
    snapshot_called = {"value": False}

    def fake_hf_hub_download(
        *,
        repo_id: str,
        filename: str,
        repo_type: str = "dataset",
        revision: str | None = None,
        cache_dir: str | Path | None = None,
        token: str | None = None,
        local_files_only: bool = False,
        force_download: bool = False,
    ) -> str:
        download_calls.append(
            {
                "repo_id": repo_id,
                "filename": filename,
                "revision": revision,
                "local_files_only": local_files_only,
                "force_download": force_download,
            }
        )
        assert repo_type == "dataset"
        assert cache_dir is not None
        cached_target = Path(cache_dir) / (revision or "main") / filename
        if cached_target.exists() and not force_download:
            return str(cached_target)
        if local_files_only:
            raise FileNotFoundError(f"Offline cache miss for {filename}")
        if filename not in path_map:
            raise FileNotFoundError(f"Missing entry on Hub: {filename}")
        cached_target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(path_map[filename], cached_target)
        return str(cached_target)

    def fake_snapshot_download(*args: Any, **kwargs: Any) -> str:
        snapshot_called["value"] = True
        raise AssertionError("snapshot_download must never be used for noise-resources")

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", fake_hf_hub_download)
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_snapshot_download)

    prev_cfg = get_config()
    test_cfg = NoiseConfig(
        cache_dir=cache_dir,
        hub_cache_dir=hub_cache_dir,
        hub_repo_id="AlazarW/noise-resources",
        hub_revision="pinned-test-rev",
        offline_mode=False,
    )
    set_config(test_cfg)

    # Reset singleton resource manager caches to isolate this test
    from noise_studio.resources.manager import resources

    resources._hub_catalogs.clear()
    try:
        yield {
            "repo_dir": repo_dir,
            "metadata_csv": metadata_csv,
            "path_map": path_map,
            "cache_dir": cache_dir,
            "hub_cache_dir": hub_cache_dir,
            "download_calls": download_calls,
            "snapshot_called": snapshot_called,
            "resources": resources,
        }
    finally:
        resources._hub_catalogs.clear()
        set_config(prev_cfg)


# ---------------------------------------------------------------------------
# Catalog, on-demand HF retrieval, caching, offline mode, errors
# ---------------------------------------------------------------------------


def test_hub_catalog_taxonomy_and_missing_queries(fake_hub_env: dict[str, Any]) -> None:
    cat = HubCatalog.from_csv_file(
        fake_hub_env["metadata_csv"],
        repo_id="AlazarW/noise-resources",
        revision="pinned-test-rev",
    )
    assert len(cat.recordings) == 8

    assert len(cat.resolve_query("environmental.rain")) == 1
    assert len(cat.resolve_query("environmental.animals.dog")) == 1
    assert len(cat.resolve_query("environmental.exterior_urban.siren")) == 1
    assert len(cat.resolve_query("environmental.other")) == 1  # MUSAN noise only
    assert len(cat.resolve_query("music.classical")) == 1
    assert len(cat.resolve_query("speech")) == 3
    assert len(cat.resolve_query("speech.librivox")) == 2
    assert len(cat.resolve_query("speech.us_gov")) == 1

    # Do not invent MUSAN noise rain or nonexistent music genres
    with pytest.raises(ResourceNotFoundError):
        cat.resolve_query("music.nonexistent_genre")
    with pytest.raises(ResourceNotFoundError):
        cat.resolve_query("environmental.nonexistent_class")


def test_on_demand_retrieval_cache_reuse_and_offline(fake_hub_env: dict[str, Any]) -> None:
    rm: ResourceManager = fake_hub_env["resources"]
    calls: list[dict[str, Any]] = fake_hub_env["download_calls"]

    # Discovery / browse only loads metadata.csv, zero audio downloads
    matches = rm.browse("environmental.rain")
    assert len(matches) == 1
    assert [c["filename"] for c in calls] == ["metadata.csv"]

    # Load single recording on demand
    rain = noise_studio.load("environmental.rain", seed=42)
    assert isinstance(rain, Audio)
    assert rain.metadata["resource_id"] == "esc50_rain_001"
    assert rain.metadata["revision"] == "pinned-test-rev"
    assert not fake_hub_env["snapshot_called"]["value"]

    downloaded_files = [c["filename"] for c in calls if c["filename"] != "metadata.csv"]
    assert downloaded_files == ["audio/esc50/natural_soundscapes_and_water/1-100032-A-10.wav"]

    # Offline cache reuse works when offline_mode=True
    set_config(
        NoiseConfig(
            cache_dir=fake_hub_env["cache_dir"],
            hub_cache_dir=fake_hub_env["hub_cache_dir"],
            hub_repo_id="AlazarW/noise-resources",
            hub_revision="pinned-test-rev",
            offline_mode=True,
        )
    )
    rain_cached = noise_studio.load("environmental.rain", seed=42)
    assert np.allclose(rain_cached.samples, rain.samples)

    # Uncached audio in offline mode fails clearly
    with pytest.raises((ResourceDownloadError, ResourceNotFoundError, FileNotFoundError)):
        noise_studio.load("environmental.animals.dog", seed=42)

    # Resource discovery & removal APIs
    assert "noise-resources" in rm.available()
    st = rm.status()
    assert st["hub_repo_id"] == "AlazarW/noise-resources"
    removed_bytes = rm.remove("noise-resources")
    assert isinstance(removed_bytes, int)


def test_hf_checksum_failure_and_optional_dependency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    bad_file = tmp_path / "bad.wav"
    save_audio(bad_file, _make_tone(200.0, 0.2), 16000)

    import huggingface_hub

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", lambda **kw: str(bad_file))

    with pytest.raises(ChecksumMismatchError):
        download_hf_file(
            repo_id="AlazarW/noise-resources",
            filename="audio/bad.wav",
            revision="pinned-rev",
            cache_dir=tmp_path,
            expected_sha256="0" * 64,
        )

    # Simulate missing huggingface_hub dependency cleanly
    real_import = builtins.__import__

    def guarded_import(name: str, *args: Any, **kwargs: Any) -> Any:
        if name == "huggingface_hub":
            raise ImportError("No module named 'huggingface_hub'")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", guarded_import)
    monkeypatch.delitem(sys.modules, "huggingface_hub", raising=False)
    with pytest.raises(ImportError, match="pip install noise-studio\\[huggingface\\]"):
        download_hf_file(
            repo_id="AlazarW/noise-resources",
            filename="audio/bad.wav",
            revision="pinned-rev",
            cache_dir=tmp_path,
        )


def test_hf_network_error_wrapping(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    import huggingface_hub

    def broken_download(**kwargs: Any) -> str:
        raise ConnectionError("Connection timed out")

    monkeypatch.setattr(huggingface_hub, "hf_hub_download", broken_download)
    with pytest.raises(ResourceDownloadError, match="Network or I/O error retrieving"):
        download_hf_file(
            repo_id="AlazarW/noise-resources",
            filename="metadata.csv",
            revision="pinned-rev",
            cache_dir=tmp_path,
        )


# ---------------------------------------------------------------------------
# Six Categories API: synthetic, room acoustics, channel effects, babble
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("kind", ["white", "pink", "brown", "gaussian"])
def test_synthetic_noise_generation_offline_reproducible(kind: str) -> None:
    a1 = noise_studio.generate(
        kind, duration=1.5, sample_rate=16000, num_channels=2, rms_level=0.1, seed=7
    )
    a2 = noise_studio.generate(
        kind, duration=1.5, sample_rate=16000, num_channels=2, rms_level=0.1, seed=7
    )
    assert a1.sample_rate == 16000
    assert a1.num_channels == 2
    assert a1.num_samples == 24000
    assert pytest.approx(a1.rms(), rel=1e-4) == 0.1
    assert np.allclose(a1.samples, a2.samples)


def test_room_acoustics_and_channel_effects_api(tmp_path: Path) -> None:
    target = Audio(samples=_make_tone(440.0, 1.0, sr=16000), sample_rate=16000)

    rev = noise_studio.apply("room.reverb", target, wet_dry=0.4, seed=1)
    echo = noise_studio.apply("room.echo", target, delay_ms=90.0, decay=0.4, num_echoes=3, seed=1)
    rir = Audio(samples=np.array([1.0, 0.0, 0.3, 0.0, 0.1], dtype=np.float32), sample_rate=16000)
    rir_out = noise_studio.apply("room.rir", target, impulse_response=rir, seed=1)

    assert rev.num_samples == target.num_samples
    assert echo.num_samples == target.num_samples
    assert rir_out.num_samples == target.num_samples

    # Echo serialization via Echo.from_dict
    e_round = Echo.from_dict(Echo(delay_ms=110.0, decay=0.5, num_echoes=2).to_dict())
    assert isinstance(e_round, Echo)
    assert e_round.num_echoes == 2

    for eff in (
        "channel.telephone",
        "channel.low_quality",
        "channel.clipping",
        "channel.resampling",
        "channel.quantization",
        "channel.bandpass",
        "channel.lowpass",
        "channel.highpass",
        "channel.microphone",
    ):
        out = noise_studio.apply(eff, target, seed=5)
        assert out.sample_rate == target.sample_rate
        assert out.num_samples == target.num_samples
        assert np.all(np.isfinite(out.samples))

    stereo = noise_studio.apply("channel.stereo", target)
    assert stereo.num_channels == 2
    mono = noise_studio.apply("channel.mono", stereo)
    assert mono.num_channels == 1


def test_generate_babble_hub_and_reproducibility(fake_hub_env: dict[str, Any]) -> None:
    b1 = noise_studio.generate_babble(
        speakers=3,
        duration=2.0,
        sample_rate=16000,
        reverb=0.2,
        rms_level=0.08,
        seed=99,
    )
    b2 = noise_studio.generate_babble(
        speakers=3,
        duration=2.0,
        sample_rate=16000,
        reverb=0.2,
        rms_level=0.08,
        seed=99,
    )
    assert b1.num_samples == 32000
    assert np.allclose(b1.samples, b2.samples)
    assert len(b1.metadata["speakers"]) == 3
    ids = [s["resource_id"] for s in b1.metadata["speakers"]]
    assert len(set(ids)) == 3  # Distinct speakers selected from 3-recording speech pool
    assert pytest.approx(b1.rms(), rel=1e-4) == 0.08


# ---------------------------------------------------------------------------
# Duration matching, looping, crossfading, cropping
# ---------------------------------------------------------------------------


def test_fit_audio_duration_looping_cropping_and_resampling() -> None:
    rng = np.random.default_rng(123)
    # Periodic 100 Hz tone over exact integer period (0.2 s at 16 kHz = 3200 samples)
    short = _make_tone(100.0, 0.2, sr=16000, amp=0.5)
    target_samples = 16000  # 1.0 s

    looped_xfade, meta = fit_audio_duration(
        short,
        source_sr=16000,
        target_sr=16000,
        target_channels=2,
        target_samples=target_samples,
        loop=True,
        loop_mode="crossfade",
        crossfade_sec=0.03,
        random_start=True,
        rng=rng,
    )
    assert looped_xfade.shape == (2, target_samples)
    assert meta["action"] == "looped"
    assert not np.any(np.isnan(looped_xfade))
    # Crossfaded signal should stay smooth (no massive sample-to-sample step discontinuities)
    max_diff = float(np.max(np.abs(np.diff(looped_xfade[0]))))
    assert max_diff < 0.05

    looped_fade, meta_fade = fit_audio_duration(
        short,
        source_sr=44100,
        target_sr=16000,
        target_channels=1,
        target_samples=8000,
        loop=True,
        loop_mode="fade",
        crossfade_sec=0.02,
        rng=np.random.default_rng(1),
    )
    assert looped_fade.shape == (1, 8000)
    assert meta_fade["resampled"] is True

    # Loop disabled: error vs pad_zero vs pad_edge
    with pytest.raises(ValueError, match="loop=False"):
        fit_audio_duration(
            short,
            source_sr=16000,
            target_sr=16000,
            target_channels=1,
            target_samples=target_samples,
            loop=False,
            short_policy="error",
        )
    padded_zero, _ = fit_audio_duration(
        short,
        source_sr=16000,
        target_sr=16000,
        target_channels=1,
        target_samples=target_samples,
        loop=False,
        short_policy="pad_zero",
        random_start=False,
    )
    assert padded_zero.shape == (1, target_samples)
    assert np.allclose(padded_zero[:, len(short) :], 0.0)

    # Cropping longer audio & ultra-short audio safety
    long_tone = _make_tone(200.0, 2.0, sr=16000)
    cropped, meta_crop = fit_audio_duration(
        long_tone,
        source_sr=16000,
        target_sr=16000,
        target_channels=1,
        target_samples=4000,
        rng=np.random.default_rng(7),
    )
    assert cropped.shape == (1, 4000)
    assert meta_crop["action"] == "cropped"

    tiny = np.array([0.1, -0.1, 0.05, -0.05], dtype=np.float32)
    tiny_loop, _ = fit_audio_duration(
        tiny,
        source_sr=16000,
        target_sr=16000,
        target_channels=1,
        target_samples=500,
        loop=True,
        loop_mode="crossfade",
    )
    assert tiny_loop.shape == (1, 500)


# ---------------------------------------------------------------------------
# Multi-source mixing, SNR & gain accuracy, clipping, serialization
# ---------------------------------------------------------------------------


def test_multi_source_mixing_snr_gain_clipping_and_provenance(fake_hub_env: dict[str, Any]) -> None:
    target = Audio(samples=_make_tone(440.0, 1.5, sr=16000, amp=0.3), sample_rate=16000)

    # 3+ mixed real + synthetic sources
    mixed1 = noise_studio.mix(
        audio=target,
        sources=[
            {"source": "environmental.rain", "snr_db": 10.0, "loop": True},
            {"source": "environmental.siren", "snr_db": 15.0, "loop": True, "lowpass_hz": 3000.0},
            {"source": "music.classical", "gain_db": -18.0, "loop": True},
            {"source": "pink", "snr_db": 20.0},
        ],
        clipping="limit",
        seed=2026,
    )
    mixed2 = noise_studio.mix(
        audio=target,
        sources=[
            {"source": "environmental.rain", "snr_db": 10.0, "loop": True},
            {"source": "environmental.siren", "snr_db": 15.0, "loop": True, "lowpass_hz": 3000.0},
            {"source": "music.classical", "gain_db": -18.0, "loop": True},
            {"source": "pink", "snr_db": 20.0},
        ],
        clipping="limit",
        seed=2026,
    )
    assert mixed1.num_samples == target.num_samples
    assert mixed1.sample_rate == target.sample_rate
    assert np.allclose(mixed1.samples, mixed2.samples)

    entry = mixed1.history[-1]
    assert entry["name"] == "MixSources"
    assert entry["params"]["num_sources"] == 4
    hub_srcs = [s for s in entry["params"]["sources"] if str(s["source"]).startswith("hub:")]
    assert len(hub_srcs) == 3
    assert all(s["revision"] == "pinned-test-rev" for s in hub_srcs)
    assert "esc50_rain_001" in (entry.get("resources") or [])

    # Cannot supply both snr_db and gain_db on the same source
    with pytest.raises(ValueError, match="both"):
        MixSources([{"source": "white", "snr_db": 10.0, "gain_db": -5.0}])

    # Single-source exact full_rms SNR check
    added = noise_studio.add_noise(target, noise="white", snr_db=6.0, clipping="none", seed=11)
    residual_noise = added.samples - target.samples
    measured_snr = 20.0 * np.log10(target.rms() / float(np.sqrt(np.mean(residual_noise**2))))
    assert pytest.approx(measured_snr, abs=0.05) == 6.0

    # Active-RMS SNR check on bursty signal (half silence, half active speech)
    half = _make_tone(300.0, 0.5, sr=16000, amp=0.4)
    burst = Audio(samples=np.concatenate([half, np.zeros_like(half)]), sample_rate=16000)
    added_active = noise_studio.add_noise(
        burst, noise="white", snr_db=10.0, snr_mode="active_rms", clipping="none", seed=3
    )
    res_noise = added_active.samples - burst.samples
    expected_noise_rms = compute_active_rms(burst.samples) / (10.0 ** (10.0 / 20.0))
    assert pytest.approx(float(np.sqrt(np.mean(res_noise**2))), rel=0.05) == expected_noise_rms

    # Silent input handled safely without NaN
    silent = Audio(samples=np.zeros(8000, dtype=np.float32), sample_rate=16000)
    silent_mix = noise_studio.mix(
        silent, sources=[{"source": "environmental.rain", "snr_db": 10.0}], seed=1
    )
    assert np.all(np.isfinite(silent_mix.samples))
    assert np.allclose(silent_mix.samples, 0.0)

    # Clipping policies
    hot = np.array([1.5, -1.5, 0.5], dtype=np.float64)
    clipped_arr, _ = apply_clipping_policy(hot, policy="clip", clip_peak=0.99)
    assert np.max(np.abs(clipped_arr)) == pytest.approx(0.99)
    limited_arr, _ = apply_clipping_policy(hot, policy="limit", clip_peak=0.99)
    assert np.max(np.abs(limited_arr)) == pytest.approx(0.99)


def test_pipeline_serialization_and_dataset_generator(
    fake_hub_env: dict[str, Any], tmp_path: Path
) -> None:
    sel = noise_studio.resources.get("noise-resources", category="environmental.rain")
    pipe = Compose(
        [
            noise_studio.AddNoise(noise=sel, snr_db=12.0),
            MixSources(
                [
                    {"source": "music.classical", "gain_db": -16.0},
                    {"source": "pink", "snr_db": 18.0},
                ]
            ),
            Echo(delay_ms=80.0, decay=0.3, num_echoes=2),
        ],
        seed=42,
    )
    json_str = pipe.to_json()
    reloaded = Compose.from_json(json_str)

    # No inline waveform arrays in serialized pipeline
    assert "audio/esc50" not in json_str

    in_dir = tmp_path / "inputs"
    out_dir = tmp_path / "outputs"
    in_dir.mkdir()
    save_audio(in_dir / "utt1.wav", _make_tone(300.0, 1.0, sr=16000, amp=0.25), 16000)

    sample = Audio.load(in_dir / "utt1.wav")
    out1 = pipe(sample)
    out2 = reloaded(sample)
    assert np.allclose(out1.samples, out2.samples)

    gen = DatasetGenerator(reloaded, out_dir, num_copies=1, seed=100)
    summary = gen.generate(in_dir)
    assert summary.completed == 1
    assert summary.failed == 0
    import json

    manifest_row = json.loads(summary.manifest_path.read_text(encoding="utf-8").splitlines()[0])
    assert manifest_row["status"] == "completed"
    assert "esc50_rain_001" in manifest_row["resources"]
