"""QA tests for sample-rate/channel compatibility, reproducibility, errors, and performance."""

from __future__ import annotations

import json
import time
import tracemalloc
from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

import noise_studio
from noise_studio.core.audio import Audio
from noise_studio.exceptions import AudioValidationError, ResourceNotFoundError
from noise_studio.utils.audio_io import save_audio


@pytest.mark.parametrize("target_sr", [8000, 16000, 22050, 44100, 48000])
@pytest.mark.parametrize("source_sr", [8000, 16000, 44100])
@pytest.mark.parametrize("target_ch,src_ch", [(1, 1), (1, 2), (2, 1), (2, 2)])
def test_sample_rate_and_channel_compatibility_matrix(
    target_sr: int, source_sr: int, target_ch: int, src_ch: int
) -> None:
    t_len = int(round(0.25 * target_sr))
    s_len = int(round(0.15 * source_sr))
    tgt_wave = 0.25 * np.sin(2.0 * np.pi * 440.0 * np.arange(t_len) / target_sr)
    src_wave = 0.20 * np.sin(2.0 * np.pi * 300.0 * np.arange(s_len) / source_sr)

    tgt_arr = (
        tgt_wave.astype(np.float32)
        if target_ch == 1
        else np.tile(tgt_wave, (2, 1)).astype(np.float32)
    )
    src_arr = (
        src_wave.astype(np.float32) if src_ch == 1 else np.tile(src_wave, (2, 1)).astype(np.float32)
    )

    target = Audio(samples=tgt_arr, sample_rate=target_sr)
    source = Audio(samples=src_arr, sample_rate=source_sr)

    mixed = noise_studio.mix(target, sources=[{"source": source, "snr_db": 10.0}], seed=7)
    assert mixed.sample_rate == target_sr
    assert mixed.num_channels == target_ch
    assert mixed.num_samples == t_len
    assert np.all(np.isfinite(mixed.samples))


def test_integer_pcm_canonical_normalization_and_reproducibility() -> None:
    # int16 +/- 16384 equals +/- 0.5 in float32 canonical [-1.0, 1.0] range
    pcm_i16 = np.array([16384, -16384, 0, 16384] * 400, dtype=np.int16)
    audio_i16 = Audio(samples=pcm_i16, sample_rate=16000)
    assert audio_i16.peak() == pytest.approx(0.5, abs=1e-4)

    pcm_u8 = np.array([192, 64, 128, 192] * 400, dtype=np.uint8)
    audio_u8 = Audio(samples=pcm_u8, sample_rate=16000)
    assert audio_u8.peak() == pytest.approx(0.5, abs=1e-2)

    # Full determinism with fixed seed vs change with different seed
    out_a = noise_studio.mix(audio_i16, sources=[{"source": "pink", "snr_db": 12.0}], seed=2026)
    out_b = noise_studio.mix(audio_i16, sources=[{"source": "pink", "snr_db": 12.0}], seed=2026)
    out_c = noise_studio.mix(audio_i16, sources=[{"source": "pink", "snr_db": 12.0}], seed=2027)
    assert np.allclose(out_a.samples, out_b.samples)
    assert not np.allclose(out_a.samples, out_c.samples)

    # Metadata must be JSON serializable
    json_payload = json.dumps(out_a.history)
    assert "MixSources" in json_payload


def test_error_handling_and_edge_cases(tmp_path: Path) -> None:
    # Corrupt / unsupported audio files
    corrupt = tmp_path / "corrupt.wav"
    corrupt.write_bytes(b"NOT_A_WAV_FILE")
    with pytest.raises((sf.LibsndfileError, AudioValidationError, OSError)):
        Audio.load(corrupt)

    unsupported = tmp_path / "bad.xyz"
    unsupported.write_bytes(b"data")
    with pytest.raises((sf.LibsndfileError, AudioValidationError, OSError)):
        Audio.load(unsupported)

    # Empty, bad SR, bad shape, invalid SNR/gain
    with pytest.raises(AudioValidationError):
        Audio(samples=np.array([], dtype=np.float32), sample_rate=16000)
    with pytest.raises(AudioValidationError):
        Audio(samples=np.ones(100, dtype=np.float32), sample_rate=0)
    with pytest.raises(AudioValidationError):
        Audio(samples=np.ones((1, 2, 100), dtype=np.float32), sample_rate=16000)

    good = Audio(samples=np.ones(1600, dtype=np.float32) * 0.2, sample_rate=16000)
    with pytest.raises(ValueError):
        noise_studio.add_noise(good, noise="white", snr_db=float("inf"))
    with pytest.raises(ValueError):
        noise_studio.add_noise(good, noise="white", gain_db=float("nan"))
    with pytest.raises(ValueError):
        noise_studio.add_noise(good, noise="white", loop_mode="invalid_mode")
    with pytest.raises(ResourceNotFoundError):
        noise_studio.resources.get("unknown_resource_xyz")

    # Invalid output destination / directory save attempt
    dir_target = tmp_path / "dir_not_file"
    dir_target.mkdir()
    with pytest.raises((sf.LibsndfileError, OSError, TypeError)):
        save_audio(dir_target, good.samples, 16000)

    dir_wav = tmp_path / "subdir.wav"
    dir_wav.mkdir()
    with pytest.raises((sf.LibsndfileError, OSError)):
        save_audio(dir_wav, good.samples, 16000)


def test_performance_and_memory_short_to_long_durations() -> None:
    sr = 16000
    short_noise = Audio(
        samples=(0.15 * np.sin(2.0 * np.pi * 300.0 * np.arange(sr) / sr)).astype(np.float32),
        sample_rate=sr,
    )

    timings: dict[float, float] = {}
    peaks_mb: dict[float, float] = {}

    for dur_sec in (5.0, 30.0, 300.0):  # 5 s, 30 s, 5 min
        n_samp = int(dur_sec * sr)
        t_wave = (
            0.25 * np.sin(2.0 * np.pi * 200.0 * np.arange(n_samp, dtype=np.float32) / sr)
        ).astype(np.float32)
        tgt = Audio(samples=t_wave, sample_rate=sr)

        tracemalloc.start()
        t0 = time.perf_counter()
        out = noise_studio.mix(
            tgt,
            sources=[
                {"source": short_noise, "snr_db": 12.0, "loop": True, "loop_mode": "crossfade"},
                {"source": "pink", "snr_db": 18.0},
                {"source": "white", "gain_db": -25.0},
            ],
            seed=42,
        )
        elapsed = time.perf_counter() - t0
        _, peak_bytes = tracemalloc.get_traced_memory()
        tracemalloc.stop()

        assert out.num_samples == n_samp
        timings[dur_sec] = elapsed
        peaks_mb[dur_sec] = peak_bytes / (1024.0 * 1024.0)

    # 5-minute 3-source mix must remain well under 15 s on CPU and bounded memory
    assert timings[300.0] < 15.0
    assert peaks_mb[300.0] < 512.0
