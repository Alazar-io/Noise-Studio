"""Runnable example demonstrating NOISE's six categories, looping, and multi-source mixing."""

from __future__ import annotations

import numpy as np

import noise_studio


def main() -> None:
    sr = 16000
    t = np.arange(sr * 3, dtype=np.float32) / sr
    speech_like = noise_studio.Audio(
        samples=(0.25 * np.sin(2.0 * np.pi * 220.0 * t)).astype(np.float32),
        sample_rate=sr,
        transcript="sample speech utterance",
    )

    # Local synthetic noise (offline)
    pink = noise_studio.generate("pink", duration=0.5, sample_rate=sr, rms_level=0.08, seed=42)

    # Room acoustics & channel effects (local)
    with_reverb = noise_studio.apply("room.reverb", speech_like, wet_dry=0.35, seed=42)
    with_phone = noise_studio.apply("channel.telephone", with_reverb)

    # Multi-source mixing with short source looped smoothly via crossfade
    short_tone = noise_studio.Audio(
        samples=(0.15 * np.sin(2.0 * np.pi * 500.0 * t[: sr // 2])).astype(np.float32),
        sample_rate=sr,
    )
    mixed = noise_studio.mix(
        audio=with_phone,
        sources=[
            {"source": pink, "snr_db": 15.0, "loop": True, "loop_mode": "crossfade"},
            {"source": short_tone, "gain_db": -12.0, "loop": True},
            {"source": "brown", "snr_db": 18.0},
        ],
        clipping="limit",
        seed=2026,
    )
    print("Output shape:", mixed.samples.shape, "duration:", mixed.duration)
    print("Transcript still valid:", mixed.transcript_valid)
    print("Applied sources:", len(mixed.history[-1]["params"]["sources"]))

    # Note: To mix hosted recordings on demand from AlazarW/noise-resources:
    # mixed_real = noise_studio.mix(
    #     audio=speech_like,
    #     sources=[
    #         {"source": "environmental.rain", "snr_db": 12.0, "loop": True},
    #         {"source": "music.classical", "gain_db": -18.0, "loop": True},
    #     ],
    #     seed=2026,
    # )


if __name__ == "__main__":
    main()
