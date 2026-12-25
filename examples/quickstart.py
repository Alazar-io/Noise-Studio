"""Quickstart example demonstrating NOISE augmentation pipelines."""

import numpy as np

import noise_studio


def main() -> None:
    sr = 16000
    t = np.arange(sr, dtype=np.float32) / sr
    clean = noise_studio.Audio(
        samples=(0.3 * np.sin(2 * np.pi * 440.0 * t)).astype(np.float32),
        sample_rate=sr,
        transcript="hello world",
    )

    pipeline = noise_studio.Compose(
        [
            noise_studio.AddNoise(snr=(8, 18), noise_type="pink"),
            noise_studio.Volume(min_gain=-3, max_gain=3),
            noise_studio.Reverb(wet_dry=(0.2, 0.5)),
            noise_studio.TelephoneBand(p=0.5),
        ],
        seed=42,
    )

    augmented = pipeline(clean)
    print(f"Duration: {augmented.duration:.2f}s | Transcript: {augmented.transcript!r}")
    for step in augmented.history:
        print(f" - {step['name']}: {step['params']}")


if __name__ == "__main__":
    main()
