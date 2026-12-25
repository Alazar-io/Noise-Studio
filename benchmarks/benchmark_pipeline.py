"""Simple throughput benchmark for NOISE augmentation pipelines."""

from __future__ import annotations

import time

import numpy as np

import noise_studio


def main() -> None:
    sr = 16000
    duration_sec = 3.0
    t = np.arange(int(sr * duration_sec), dtype=np.float32) / sr
    audio = noise_studio.Audio(
        samples=(0.3 * np.sin(2.0 * np.pi * 440.0 * t)).astype(np.float32),
        sample_rate=sr,
        transcript="benchmark audio",
    )

    pipeline = noise_studio.Compose(
        [
            noise_studio.AddNoise(snr=(5, 20), noise_type="pink"),
            noise_studio.Volume(min_gain=-6, max_gain=6),
            noise_studio.LowPassFilter(cutoff_hz=(2500, 6000)),
            noise_studio.Reverb(wet_dry=(0.2, 0.6)),
        ],
        seed=42,
    )

    n_iters = 50
    start = time.perf_counter()
    for _ in range(n_iters):
        _ = pipeline(audio)
    elapsed = time.perf_counter() - start
    rtf = elapsed / (n_iters * duration_sec)
    print(f"Processed {n_iters} x {duration_sec:.1f}s clips in {elapsed:.3f}s (RTF={rtf:.4f}x)")


if __name__ == "__main__":
    main()
