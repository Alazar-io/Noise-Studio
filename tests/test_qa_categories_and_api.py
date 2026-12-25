"""QA tests for NOISE public functional API and all six augmentation categories."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import noise_studio
from noise_studio.core.audio import Audio
from noise_studio.utils.audio_io import save_audio


def _make_speech_like(duration: float = 1.5, sr: int = 16000) -> np.ndarray:
    t = np.arange(int(round(duration * sr)), dtype=np.float32) / float(sr)
    sig = 0.5 * np.sin(2.0 * np.pi * 160.0 * t) + 0.3 * np.sin(2.0 * np.pi * 320.0 * t)
    env = 0.6 + 0.4 * np.sin(2.0 * np.pi * 2.5 * t)
    return (0.3 * sig * env).astype(np.float32)


def _high_vs_low_power_ratio(samples: np.ndarray, sr: int, split_hz: float) -> float:
    spec = np.abs(np.fft.rfft(samples.astype(np.float64))) ** 2
    freqs = np.fft.rfftfreq(len(samples), d=1.0 / sr)
    low = float(np.mean(spec[(freqs > 20.0) & (freqs < split_hz)]))
    high = float(np.mean(spec[freqs >= split_hz]))
    return high / max(low, 1e-18)


def test_public_api_imports_and_local_load(tmp_path: Path) -> None:
    wav_path = tmp_path / "target.wav"
    samples = _make_speech_like(1.0, 16000)
    save_audio(wav_path, samples, 16000)

    loaded = noise_studio.load(wav_path)
    assert isinstance(loaded, Audio)
    assert loaded.sample_rate == 16000
    assert loaded.num_samples == 16000

    # Missing local file path raises FileNotFoundError, not Hub category error
    with pytest.raises(FileNotFoundError):
        noise_studio.load(tmp_path / "missing_target.wav")
    with pytest.raises(FileNotFoundError):
        noise_studio.load("missing_target.wav")


def test_synthetic_noise_spectral_and_statistical_properties() -> None:
    sr = 16000
    dur = 2.0

    white = noise_studio.generate("white", duration=dur, sample_rate=sr, seed=10)
    pink = noise_studio.generate("pink", duration=dur, sample_rate=sr, seed=10)
    brown = noise_studio.generate("brown", duration=dur, sample_rate=sr, seed=10)
    gauss = noise_studio.generate("gaussian", duration=dur, sample_rate=sr, seed=10)

    for arr_audio in (white, pink, brown, gauss):
        assert arr_audio.num_samples == int(dur * sr)
        assert arr_audio.sample_rate == sr
        assert np.all(np.isfinite(arr_audio.samples))
        assert abs(float(np.mean(arr_audio.samples))) < 0.05

    # Spectral tilt ordering: brown concentrates low freq more than pink, which more than white
    r_white = _high_vs_low_power_ratio(white.samples, sr, 2000.0)
    r_pink = _high_vs_low_power_ratio(pink.samples, sr, 2000.0)
    r_brown = _high_vs_low_power_ratio(brown.samples, sr, 2000.0)
    assert r_white > 0.5
    assert r_pink < r_white * 0.5
    assert r_brown < r_pink * 0.5

    # Amplitude scaling & seed diversity
    amp_noise = noise_studio.generate("white", duration=1.0, sample_rate=sr, amplitude=0.25, seed=1)
    assert amp_noise.peak() == pytest.approx(0.25, abs=1e-5)

    other = noise_studio.generate("white", duration=dur, sample_rate=sr, seed=999)
    assert not np.allclose(white.samples, other.samples)

    for bad_kw in (
        {"kind": "purple"},
        {"kind": "white", "duration": 0.0},
        {"kind": "white", "sample_rate": -16000},
        {"kind": "white", "num_channels": 0},
        {"kind": "white", "rms_level": -0.1},
        {"kind": "white", "amplitude": float("nan")},
        {"kind": "white", "rms_level": 0.1, "amplitude": 0.2},
    ):
        with pytest.raises(ValueError):
            noise_studio.generate(**bad_kw)  # type: ignore[arg-type]


def test_room_acoustics_impulse_and_tail_validation() -> None:
    sr = 16000
    # Unit impulse at t=100ms in a 1-second canvas reveals echo and reverb tails cleanly
    impulse_arr = np.zeros(sr, dtype=np.float32)
    impulse_arr[1600] = 0.8
    impulse = Audio(samples=impulse_arr, sample_rate=sr)

    # Echo produces delayed peaks at 100ms + k * delay_ms (delay_ms=100ms -> sample 3200)
    echo_out = noise_studio.apply(
        "room.echo", impulse, delay_ms=100.0, decay=0.5, num_echoes=2, wet_dry=1.0
    )
    assert echo_out.num_samples == sr
    assert abs(float(echo_out.samples[3200])) == pytest.approx(0.4, abs=1e-3)
    assert abs(float(echo_out.samples[4800])) == pytest.approx(0.2, abs=1e-3)

    # User-provided RIR applies discrete tap accurately and preserves input length
    custom_rir = np.zeros(200, dtype=np.float32)
    custom_rir[0] = 1.0
    custom_rir[100] = 0.5
    rir_out = noise_studio.apply("room.rir", impulse, impulse_response=custom_rir, wet_dry=1.0)
    assert rir_out.num_samples == sr
    assert np.all(np.isfinite(rir_out.samples))
    assert abs(float(rir_out.samples[1700])) > 0.2

    # Reverb preserves length & adds tail energy after impulse
    rev_out = noise_studio.apply("room.reverb", impulse, rt60=0.4, wet_dry=0.8, seed=12)
    assert rev_out.num_samples == sr
    tail_rms = float(np.sqrt(np.mean(rev_out.samples[2000:6000] ** 2)))
    assert tail_rms > 1e-4

    with pytest.raises(ValueError):
        noise_studio.apply("room.echo", impulse, num_echoes=0)
    with pytest.raises(ValueError):
        noise_studio.apply("room.invalid", impulse)


def test_channel_effects_signal_changes_and_shapes() -> None:
    sr = 16000
    t = np.arange(sr, dtype=np.float32) / float(sr)
    # Sum of low (80 Hz), in-band (1000 Hz), and out-of-band high (6000 Hz) tones
    multi_tone = (
        0.25 * np.sin(2.0 * np.pi * 80.0 * t)
        + 0.25 * np.sin(2.0 * np.pi * 1000.0 * t)
        + 0.25 * np.sin(2.0 * np.pi * 6000.0 * t)
    ).astype(np.float32)
    audio = Audio(samples=multi_tone, sample_rate=sr)

    # Telephone attenuates 80 Hz and 6000 Hz significantly compared to 1000 Hz
    phone = noise_studio.apply("channel.telephone", audio)
    spec_in = np.abs(np.fft.rfft(multi_tone))
    spec_out = np.abs(np.fft.rfft(phone.samples))
    assert spec_out[6000] < spec_in[6000] * 0.05
    assert spec_out[80] < spec_in[80] * 0.1
    assert spec_out[1000] > spec_in[1000] * 0.5

    # Lowpass removes 6000 Hz while keeping 80 Hz and 1000 Hz
    lp = noise_studio.apply("channel.lowpass", audio, cutoff_hz=2500.0)
    assert np.abs(np.fft.rfft(lp.samples))[6000] < spec_in[6000] * 0.05

    # Quantization introduces finite quantization error while preserving duration
    quant = noise_studio.apply("channel.quantization", audio, bits=4, dither=False)
    assert quant.num_samples == audio.num_samples
    assert float(np.sqrt(np.mean((quant.samples - audio.samples) ** 2))) > 0.005

    # Clipping constrains peak below threshold
    hot = Audio(samples=0.9 * np.sin(2.0 * np.pi * 440.0 * t).astype(np.float32), sample_rate=sr)
    clipped = noise_studio.apply("channel.clipping", hot, mode="hard", threshold=0.3, drive_db=0.0)
    assert clipped.peak() == pytest.approx(0.3, abs=1e-5)

    # Resampling & codec (mulaw/alaw)
    resamp = noise_studio.apply("channel.resampling", audio, target_sr=8000, restore_sr=True)
    assert resamp.sample_rate == 16000
    assert resamp.num_samples == audio.num_samples

    codec = noise_studio.apply("channel.codec", audio, codec="mulaw")
    assert codec.num_samples == audio.num_samples
    assert np.all(np.isfinite(codec.samples))


def test_background_speech_and_babble_local_sources(tmp_path: Path) -> None:
    sr = 16000
    spks = [
        Audio(samples=_make_speech_like(1.2, sr), sample_rate=sr),
        Audio(
            samples=(0.25 * np.sin(2.0 * np.pi * 210.0 * np.arange(sr * 1.1) / sr)).astype(
                np.float32
            ),
            sample_rate=sr,
        ),
        Audio(
            samples=(0.25 * np.sin(2.0 * np.pi * 290.0 * np.arange(sr * 0.9) / sr)).astype(
                np.float32
            ),
            sample_rate=sr,
        ),
    ]
    babble = noise_studio.generate_babble(
        speakers=3,
        duration=2.0,
        sample_rate=sr,
        speech_sources=spks,
        reverb=0.25,
        rms_level=0.08,
        seed=2026,
    )
    assert babble.num_samples == 32000
    assert not babble.is_silent()
    assert babble.peak() <= 0.99
    assert babble.rms() == pytest.approx(0.08, rel=0.02)
    assert len(babble.metadata["speakers"]) == 3

    with pytest.raises(ValueError):
        noise_studio.generate_babble(speakers=0, speech_sources=spks)
