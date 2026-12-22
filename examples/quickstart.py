"""Quickstart example demonstrating NOISE augmentation pipelines."""

import numpy as np

import noise


def main() -> None:
    sr = 16000
    t = np.arange(sr, dtype=np.float32) / sr
    clean = noise.Audio(
        samples=(0.3 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32),
        sample_rate=sr,
        transcript="hello world",
    )

    pipeline = noise.Compose(
        [
            noise.AddNoise(snr=(8, 18), noise_type="pink"),
            noise.Volume(min_gain=-3, max_gain=3),
            noise.Reverb(wet_dry=(0.2, 0.5)),
            noise.TelephoneBand(p=0.5),
        ],
        seed=42,
    )

    augmented = pipeline(clean)
    print(f"Duration: {augmented.duration:.2f}s | Transcript: {augmented.transcript!r}")
    for step in augmented.history:
        print(f" - {step['name']}: {step['params']}")


if __name__ == "__main__":
    main()
