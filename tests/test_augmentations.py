"""Unit tests for environmental noise, waveform, filtering, reverb, and codec augmentations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import noise_studio
from noise_studio.augmentations.noise import (
    compute_rms,
    generate_brown_noise,
    generate_gaussian_noise,
    generate_pink_noise,
    generate_white_noise,
    mix_at_snr,
)
from noise_studio.core.audio import Audio
from noise_studio.utils.audio_io import save_audio


@pytest.mark.parametrize("target_snr", [-5.0, 0.0, 10.0, 25.0])
def test_snr_mathematical_correctness(target_snr: float, mono_sine: Audio) -> None:
    sig = mono_sine.samples * 0.2
    n_arr = generate_gaussian_noise(len(sig), rng=np.random.default_rng(7))
    mixed, info = mix_at_snr(sig, n_arr, target_snr, prevent_clipping=False)
    added_noise = mixed - sig
    actual_snr = 20.0 * np.log10(compute_rms(sig) / compute_rms(added_noise))
    assert actual_snr == pytest.approx(target_snr, abs=0.05)
    assert info["snr_db"] == pytest.approx(target_snr, abs=1e-4)


def test_noise_generators_and_recorded_noise(
    mono_sine: Audio,
    stereo_sine: Audio,
    silent_audio: Audio,
    tmp_path: Path,
) -> None:
    rng = np.random.default_rng(42)
    for gen_fn in (
        generate_white_noise,
        generate_gaussian_noise,
        generate_pink_noise,
        generate_brown_noise,
    ):
        arr = gen_fn(16000, num_channels=2, rng=rng)
        assert arr.shape == (2, 16000)
        assert compute_rms(arr) == pytest.approx(1.0, rel=0.05)

    # Silent input should not produce NaNs or raise by default
    silent_out = noise_studio.AddNoise(snr=10.0, noise_type="pink", seed=1)(silent_audio)
    assert np.all(np.isfinite(silent_out.samples))
    assert np.allclose(silent_out.samples, 0.0)

    # Recorded noise at a different sample rate & mono->stereo matching
    noise_file = tmp_path / "env_noise.wav"
    save_audio(noise_file, generate_pink_noise(8000, rng=rng) * 0.2, 8000)
    env_aug = noise_studio.AddNoise(snr=12.0, noise_paths=[noise_file], seed=5)
    out_mono = env_aug(mono_sine)
    out_stereo = env_aug(stereo_sine)
    assert out_mono.samples.shape == mono_sine.samples.shape
    assert out_stereo.samples.shape == stereo_sine.samples.shape


def test_volume_and_normalization(mono_sine: Audio, silent_audio: Audio) -> None:
    vol = noise_studio.Volume(min_gain=6.0, max_gain=6.0, seed=1)
    boosted = vol(mono_sine)
    expected_factor = 10.0 ** (6.0 / 20.0)
    assert boosted.rms() == pytest.approx(mono_sine.rms() * expected_factor, rel=1e-4)

    norm_rms = noise_studio.Normalize(mode="rms", target_db=-20.0)(mono_sine)
    assert norm_rms.rms() == pytest.approx(10.0 ** (-20.0 / 20.0), rel=1e-3)

    norm_silent = noise_studio.Normalize(mode="peak")(silent_audio)
    assert np.allclose(norm_silent.samples, 0.0)


def test_speed_pitch_and_time_stretch(mono_sine: Audio, stereo_sine: Audio) -> None:
    faster = noise_studio.SpeedPerturbation(speed=1.25, seed=3)(mono_sine)
    assert faster.sample_rate == mono_sine.sample_rate
    assert faster.num_samples == pytest.approx(mono_sine.num_samples / 1.25, abs=50)

    preserved = noise_studio.SpeedPerturbation(speed=1.25, preserve_duration=True, seed=3)(mono_sine)
    assert preserved.num_samples == mono_sine.num_samples

    stretched = noise_studio.TimeStretch(rate=0.8, seed=4)(stereo_sine)
    assert stretched.num_channels == 2
    assert stretched.num_samples == pytest.approx(stereo_sine.num_samples / 0.8, abs=50)

    pitched = noise_studio.PitchShift(semitones=3.0, seed=5)(mono_sine)
    assert pitched.num_samples == mono_sine.num_samples
    assert pitched.sample_rate == mono_sine.sample_rate
    # Pitch-shifted 440 Hz tone should shift dominant frequency upward (~523 Hz)
    fft_freqs = np.fft.rfftfreq(pitched.num_samples, d=1.0 / pitched.sample_rate)
    mag = np.abs(np.fft.rfft(pitched.samples))
    peak_freq = float(fft_freqs[int(np.argmax(mag))])
    assert peak_freq > 480.0


def test_frequency_filters(mono_sine: Audio) -> None:
    t = np.arange(16000, dtype=np.float32) / 16000.0
    two_tone = Audio(
        samples=(0.4 * np.sin(2 * np.pi * 200.0 * t) + 0.4 * np.sin(2 * np.pi * 4000.0 * t)).astype(
            np.float32
        ),
        sample_rate=16000,
    )

    lp = noise_studio.LowPassFilter(cutoff_hz=1000.0)(two_tone)
    freqs = np.fft.rfftfreq(lp.num_samples, 1.0 / 16000)
    lp_mag = np.abs(np.fft.rfft(lp.samples))
    low_bin = int(np.argmin(np.abs(freqs - 200.0)))
    high_bin = int(np.argmin(np.abs(freqs - 4000.0)))
    assert lp_mag[low_bin] > 10.0 * lp_mag[high_bin]

    hp = noise_studio.HighPassFilter(cutoff_hz=1500.0)(two_tone)
    hp_mag = np.abs(np.fft.rfft(hp.samples))
    assert hp_mag[high_bin] > 10.0 * hp_mag[low_bin]

    tel = noise_studio.TelephoneBand()(two_tone)
    assert tel.num_samples == two_tone.num_samples
    assert tel.sample_rate == 16000


def test_reverb_dry_and_rir_file(mono_sine: Audio, tmp_path: Path) -> None:
    dry_only = noise_studio.Reverb(wet_dry=0.0, seed=10)(mono_sine)
    assert np.allclose(dry_only.samples, mono_sine.samples, atol=1e-5)

    rir_arr = np.zeros(800, dtype=np.float32)
    rir_arr[0] = 1.0
    rir_arr[200] = 0.5
    rir_path = tmp_path / "room_rir.wav"
    save_audio(rir_path, rir_arr, 16000)

    wet_out = noise_studio.Reverb(rir_paths=[rir_path], wet_dry=0.8, seed=10)(mono_sine)
    assert wet_out.num_samples == mono_sine.num_samples
    assert not np.allclose(wet_out.samples, mono_sine.samples)
    assert wet_out.peak() <= 0.991


def test_recording_and_codec_simulations(mono_sine: Audio) -> None:
    mic = noise_studio.MicrophoneProfile("laptop")(mono_sine)
    assert mic.num_samples == mono_sine.num_samples

    clipped = noise_studio.Clipping(mode="hard", threshold=0.2)(mono_sine)
    assert clipped.peak() <= 0.2001

    quant = noise_studio.Quantization(bits=6, dither=False, seed=1)(mono_sine)
    assert quant.num_samples == mono_sine.num_samples

    sr_deg = noise_studio.SampleRateDegradation(target_sr=8000, restore_sr=True)(mono_sine)
    assert sr_deg.sample_rate == 16000
    assert sr_deg.num_samples == mono_sine.num_samples

    mulaw = noise_studio.CodecSimulation("mulaw")(mono_sine)
    alaw = noise_studio.CodecSimulation("alaw")(mono_sine)
    assert mulaw.num_samples == mono_sine.num_samples
    assert alaw.num_samples == mono_sine.num_samples

    with pytest.raises(ValueError):
        noise_studio.AddNoise(snr=(20.0, 5.0))
    with pytest.raises(ValueError):
        noise_studio.Volume(min_gain=6.0, max_gain=-6.0)
    with pytest.raises(ValueError):
        noise_studio.CodecSimulation("nonexistent_codec")
