"""QA tests for exact duration matching, crossfade looping, multi-source mixing, and SNR."""

from __future__ import annotations

import numpy as np
import pytest

import noise_studio
from noise_studio.augmentations.mixing import apply_clipping_policy, fit_audio_duration
from noise_studio.core.audio import Audio


def _sine(freq: float, dur: float, sr: int = 16000, amp: float = 0.3) -> np.ndarray:
    t = np.arange(int(round(dur * sr)), dtype=np.float32) / float(sr)
    return (amp * np.sin(2.0 * np.pi * freq * t)).astype(np.float32)


@pytest.mark.parametrize(
    ("target_sec", "noise_sec", "expected_action"),
    [
        (10.0, 3.0, "looped"),
        (10.0, 10.0, "exact"),
        (10.0, 15.0, "cropped"),
        (10.0, 0.5, "looped"),
        (10.0, 10.5, "cropped"),
        (1.0, 5.0, "cropped"),
    ],
)
def test_duration_matching_matrix(
    target_sec: float, noise_sec: float, expected_action: str
) -> None:
    sr = 16000
    target_samples = int(round(target_sec * sr))
    src = _sine(250.0, noise_sec, sr=sr, amp=0.25)

    aligned, meta = fit_audio_duration(
        src,
        source_sr=sr,
        target_sr=sr,
        target_channels=1,
        target_samples=target_samples,
        loop=True,
        loop_mode="crossfade",
        crossfade_sec=0.04,
        random_start=True,
        rng=np.random.default_rng(42),
    )
    assert aligned.shape == (1, target_samples)
    assert np.all(np.isfinite(aligned))
    assert float(np.sqrt(np.mean(aligned**2))) > 0.05
    if expected_action != "exact":
        assert meta["action"] == expected_action
    else:
        assert meta["start_offset_samples"] == 0
        assert meta["loop_mode"] == "none"


def test_crossfade_seam_smoothness_with_random_start() -> None:
    sr = 16000
    # Non-periodic linear ramp where raw end (+0.8) -> start (-0.8) would jump by 1.6!
    ramp = np.linspace(-0.8, 0.8, 4000, dtype=np.float32)  # 0.25 s

    for xfade_sec in (0.0, 0.01, 0.05, 0.20):
        out_xfade, _ = fit_audio_duration(
            ramp,
            source_sr=sr,
            target_sr=sr,
            target_channels=1,
            target_samples=16000,
            loop=True,
            loop_mode="crossfade",
            crossfade_sec=xfade_sec,
            random_start=True,
            rng=np.random.default_rng(7),
        )
        assert out_xfade.shape == (1, 16000)
        max_jump = float(np.max(np.abs(np.diff(out_xfade[0]))))
        if xfade_sec >= 0.02:
            # Verify random_start did NOT leave an un-crossfaded wrap seam!
            assert max_jump < 0.02

    out_basic, _ = fit_audio_duration(
        ramp,
        source_sr=sr,
        target_sr=sr,
        target_channels=1,
        target_samples=16000,
        loop=True,
        loop_mode="basic",
        random_start=True,
        rng=np.random.default_rng(7),
    )
    assert float(np.max(np.abs(np.diff(out_basic[0])))) > 1.4

    with pytest.raises(ValueError, match="crossfade_sec"):
        fit_audio_duration(
            ramp,
            source_sr=sr,
            target_sr=sr,
            target_channels=1,
            target_samples=16000,
            crossfade_sec=-0.01,
        )


def test_loop_disabled_policies() -> None:
    sr = 16000
    short = _sine(300.0, 0.25, sr=sr, amp=0.3)

    with pytest.raises(ValueError, match="loop=False"):
        fit_audio_duration(
            short,
            source_sr=sr,
            target_sr=sr,
            target_channels=1,
            target_samples=16000,
            loop=False,
            short_policy="error",
        )

    p_zero, _ = fit_audio_duration(
        short,
        source_sr=sr,
        target_sr=sr,
        target_channels=1,
        target_samples=16000,
        loop=False,
        short_policy="pad_zero",
        random_start=False,
    )
    assert np.allclose(p_zero[:, len(short) :], 0.0)

    p_edge, _ = fit_audio_duration(
        short,
        source_sr=sr,
        target_sr=sr,
        target_channels=1,
        target_samples=16000,
        loop=False,
        short_policy="pad_edge",
        random_start=False,
    )
    assert np.allclose(p_edge[:, len(short) :], float(short[-1]))


def test_multi_source_mixing_2_3_5_sources_and_gains() -> None:
    sr = 16000
    target = Audio(samples=_sine(220.0, 2.0, sr=sr, amp=0.2), sample_rate=sr)
    srcs = [
        Audio(samples=_sine(330.0, 0.4, sr=sr, amp=0.1), sample_rate=sr),
        Audio(samples=_sine(440.0, 0.5, sr=sr, amp=0.1), sample_rate=sr),
        Audio(samples=_sine(550.0, 0.6, sr=sr, amp=0.1), sample_rate=sr),
        "pink",
        "brown",
    ]

    for k in (2, 3, 5):
        out = noise_studio.mix(
            target,
            sources=[{"source": s, "snr_db": 12.0} for s in srcs[:k]],
            clipping="limit",
            seed=2026,
        )
        assert out.num_samples == target.num_samples
        assert np.all(np.isfinite(out.samples))
        assert len(out.history[-1]["params"]["sources"]) == k

    # Direct gain-based mixing check (+6 dB, 0 dB, -12 dB) relative to silent target
    silent = Audio(samples=np.zeros(16000, dtype=np.float32), sample_rate=sr)
    unit_tone = Audio(samples=np.full(16000, 0.1, dtype=np.float32), sample_rate=sr)
    for g_db in (-12.0, 0.0, 6.0):
        mixed = noise_studio.mix(
            silent,
            sources=[{"source": unit_tone, "gain_db": g_db}],
            clipping="none",
            seed=1,
        )
        expected_amp = 0.1 * (10.0 ** (g_db / 20.0))
        assert float(np.mean(mixed.samples)) == pytest.approx(expected_amp, rel=1e-4)


@pytest.mark.parametrize("snr_db", [-5.0, 0.0, 5.0, 10.0, 20.0])
def test_snr_mathematical_accuracy_and_limiter_invariance(snr_db: float) -> None:
    sr = 16000
    target = Audio(samples=_sine(440.0, 1.5, sr=sr, amp=0.2), sample_rate=sr)

    out_unclipped = noise_studio.add_noise(target, noise="white", snr_db=snr_db, clipping="none", seed=42)
    residual = out_unclipped.samples - target.samples
    p_sig = float(np.mean(target.samples.astype(np.float64) ** 2))
    p_noise = float(np.mean(residual.astype(np.float64) ** 2))
    measured_snr = 10.0 * np.log10(p_sig / p_noise)
    assert measured_snr == pytest.approx(snr_db, abs=0.05)

    # Even when limiter scales down a hot mix, uniform scaling preserves signal-to-noise ratio!
    hot_target = Audio(samples=_sine(440.0, 1.5, sr=sr, amp=0.9), sample_rate=sr)
    out_limited = noise_studio.add_noise(
        hot_target, noise="white", snr_db=snr_db, clipping="limit", seed=42
    )
    assert out_limited.peak() <= 0.9901
    scale_factor = float(out_limited.history[-1]["params"]["scale_factor"])
    if scale_factor < 1.0:
        res_lim = out_limited.samples - hot_target.samples * scale_factor
        p_sig_s = float(np.mean((hot_target.samples * scale_factor) ** 2))
        p_noise_s = float(np.mean(res_lim**2))
        assert 10.0 * np.log10(p_sig_s / p_noise_s) == pytest.approx(snr_db, abs=0.05)


def test_clipping_silent_and_near_silent_edges() -> None:
    sr = 16000
    near_silent_sig = Audio(samples=np.full(8000, 1e-15, dtype=np.float32), sample_rate=sr)
    silent_noise = Audio(samples=np.zeros(8000, dtype=np.float32), sample_rate=sr)

    res1 = noise_studio.add_noise(near_silent_sig, noise="white", snr_db=10.0, seed=1)
    assert np.all(np.isfinite(res1.samples))

    normal_sig = Audio(samples=_sine(440.0, 0.5, sr=sr, amp=0.2), sample_rate=sr)
    res2 = noise_studio.add_noise(normal_sig, noise=silent_noise, snr_db=10.0, seed=1)
    assert np.allclose(res2.samples, normal_sig.samples)

    # Regression: in-memory Audio noise in AddNoise serializes/deserializes cleanly
    tone_noise = Audio(samples=_sine(200.0, 0.3, sr=sr, amp=0.2), sample_rate=sr)
    tx = noise_studio.AddNoise(noise=tone_noise, snr_db=10.0, seed=5)
    tx_round = noise_studio.AddNoise.from_dict(tx.to_dict())
    assert np.allclose(tx(normal_sig).samples, tx_round(normal_sig).samples)

    with pytest.raises(ValueError, match="clipping policy"):
        apply_clipping_policy(np.ones(10, dtype=np.float64), policy="invalid")
