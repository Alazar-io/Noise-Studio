"""Audit tests for SNR vs clipping policies and comprehensive Room Impulse Response handling."""

from __future__ import annotations

import numpy as np
import pytest

import noise_studio
from noise_studio.augmentations.noise import compute_rms
from noise_studio.core.audio import Audio
from noise_studio.exceptions import AudioValidationError


def _sine(freq: float, dur: float, sr: int = 16000, amp: float = 0.2) -> np.ndarray:
    t = np.arange(int(round(dur * sr)), dtype=np.float32) / float(sr)
    return (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


@pytest.mark.parametrize("policy", ["none", "limit", "normalize", "clip"])
def test_snr_across_all_clipping_policies_high_amp_and_multisource(policy: str) -> None:
    sr = 16000
    # High-amplitude target (peak=0.85) ensures limit/normalize/clip actively trigger!
    target = Audio(samples=_sine(250.0, 1.5, sr=sr, amp=0.85), sample_rate=sr)
    noise_1 = Audio(samples=_sine(630.0, 1.5, sr=sr, amp=0.40), sample_rate=sr)

    # Single source @ 10 dB SNR
    out = noise_studio.mix(
        target,
        sources=[{"source": noise_1, "snr_db": 10.0}],
        clipping=policy,
        clip_peak=0.99,
        seed=42,
    )
    assert np.all(np.isfinite(out.samples))
    info = out.history[-1]["params"]
    src_meta = info["sources"][0]

    # Individual & expected linear SNR before clipping
    target_rms = target.rms()
    expected_noise_rms = target_rms / (10.0 ** (10.0 / 20.0))
    scaled_noise = noise_1.samples.astype(np.float64) * float(src_meta["scale"])
    assert compute_rms(scaled_noise) == pytest.approx(expected_noise_rms, rel=1e-4)
    # Compare against ideal unclipped SNR = 10 dB
    snr_before = 20.0 * np.log10(target_rms / compute_rms(scaled_noise))
    assert snr_before == pytest.approx(10.0, abs=0.01)

    if policy == "none":
        assert out.peak() > 0.99
        residual = out.samples.astype(np.float64) - target.samples.astype(np.float64)
        snr_after = 20.0 * np.log10(target_rms / compute_rms(residual))
        assert snr_after == pytest.approx(10.0, abs=0.01)
    elif policy in ("limit", "normalize"):
        assert out.peak() <= 0.9901
        sf = float(info["scale_factor"])
        assert sf < 1.0
        # Uniform linear scaling preserves exact SNR even after limiting!
        scaled_target = target.samples.astype(np.float64) * sf
        residual = out.samples.astype(np.float64) - scaled_target
        snr_after = 20.0 * np.log10(compute_rms(scaled_target) / compute_rms(residual))
        assert snr_after == pytest.approx(10.0, abs=0.01)
        assert int(np.sum(np.abs(out.samples) > 0.9901)) == 0
    else:
        # Hard clip truncates peaks to clip_peak (nonlinear distortion; bounded by clip_peak)
        assert out.peak() == pytest.approx(0.99, abs=1e-4)
        assert info["hard_clipped"] is True


def test_multi_source_3_and_5_snr_aggregation_accuracy() -> None:
    sr = 16000
    target = Audio(samples=_sine(200.0, 2.0, sr=sr, amp=0.15), sample_rate=sr)

    # Orthogonal synthetic-frequency tones make independent & aggregate powers exact
    tones = [
        Audio(samples=_sine(freq, 2.0, sr=sr, amp=0.1), sample_rate=sr)
        for freq in (350.0, 530.0, 790.0, 1030.0, 1310.0)
    ]

    for count, snrs in [(3, [10.0, 15.0, 20.0]), (5, [10.0, 12.0, 15.0, 18.0, 22.0])]:
        out = noise_studio.mix(
            target,
            sources=[{"source": tones[i], "snr_db": snrs[i]} for i in range(count)],
            clipping="limit",
            seed=7,
        )
        residual = out.samples.astype(np.float64) - target.samples.astype(np.float64)
        # Expected combined uncorrelated SNR = -10 * log10(sum(10^(-snr_i/10)))
        expected_agg_snr = -10.0 * np.log10(sum(10.0 ** (-s / 10.0) for s in snrs))
        measured_agg_snr = 20.0 * np.log10(target.rms() / compute_rms(residual))
        assert measured_agg_snr == pytest.approx(expected_agg_snr, abs=0.05)


def test_rir_user_provided_edge_cases() -> None:
    sr = 16000
    dry_mono = Audio(samples=_sine(300.0, 0.5, sr=sr, amp=0.3), sample_rate=sr)
    dry_stereo = Audio(
        samples=np.vstack([_sine(300.0, 0.5, sr=sr, amp=0.3), _sine(450.0, 0.5, sr=sr, amp=0.3)]),
        sample_rate=sr,
    )

    # 1. Valid mono & 1-sample very short RIR
    short_rir = np.array([1.0], dtype=np.float32)
    out_short = noise_studio.apply("room.rir", dry_mono, impulse_response=short_rir, wet_dry=1.0)
    assert out_short.num_samples == dry_mono.num_samples
    assert np.allclose(out_short.samples, dry_mono.samples, atol=1e-4)

    # 2. True stereo RIR applies distinct impulses to L/R channels
    stereo_rir = np.zeros((2, 400), dtype=np.float32)
    stereo_rir[0, 0] = 1.0
    stereo_rir[1, 200] = 1.0  # R channel delayed relative to L
    out_st = noise_studio.apply(
        "room.rir", dry_stereo, impulse_response=stereo_rir, wet_dry=1.0, align_direct_path=True
    )
    assert out_st.num_channels == 2
    assert out_st.num_samples == dry_stereo.num_samples

    # 3. Different RIR sample rate (Audio @ 44100 Hz) resamples timing accurately vs 16000 Hz
    rir_44k = np.zeros(44100, dtype=np.float32)
    rir_44k[0] = 1.0
    rir_44k[4410] = 0.5  # 100 ms reflection @ 44.1 kHz
    impulse_16k = np.zeros(8000, dtype=np.float32)
    impulse_16k[0] = 0.8
    out_rs = noise_studio.apply(
        "room.rir",
        Audio(samples=impulse_16k, sample_rate=16000),
        impulse_response=Audio(samples=rir_44k, sample_rate=44100),
        wet_dry=1.0,
        normalize_energy=False,
    )
    # Peak reflection after direct path (sample 0) must land near 1600 samples (100 ms @ 16 kHz)
    tail_idx = int(np.argmax(np.abs(out_rs.samples[500:]))) + 500
    assert abs(tail_idx - 1600) <= 5

    # 4. Long RIR (> target length) preserves target length without error
    long_rir = np.exp(-np.linspace(0, 6, 32000)).astype(np.float32)
    out_long = noise_studio.apply("room.rir", dry_mono, impulse_response=long_rir, wet_dry=0.5)
    assert out_long.num_samples == dry_mono.num_samples
    assert np.all(np.isfinite(out_long.samples))

    # 5. Silent RIR leaves dry signal intact safely
    silent_rir = np.zeros(500, dtype=np.float32)
    out_silent = noise_studio.apply("room.rir", dry_mono, impulse_response=silent_rir, wet_dry=0.5)
    assert np.allclose(out_silent.samples, dry_mono.samples)

    # 6. Invalid RIR & invalid sample rate
    with pytest.raises(AudioValidationError):
        noise_studio.Reverb(rir=np.array([], dtype=np.float32))
    with pytest.raises(AudioValidationError):
        noise_studio.Reverb(rir=short_rir, rir_sample_rate=0)
