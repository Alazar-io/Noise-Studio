"""Example: Generating an augmented offline ASR dataset with resume support."""

import tempfile
from pathlib import Path

import numpy as np

import noise_studio
from noise_studio.datasets import DatasetGenerator


def main() -> None:
    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        in_dir = tmp_path / "clean"
        in_dir.mkdir()
        out_dir = tmp_path / "augmented"

        sr = 16000
        t = np.arange(int(0.5 * sr), dtype=np.float32) / sr
        for i in range(3):
            wav = 0.3 * np.sin(2 * np.pi * (300 + i * 100) * t)
            wav_path = in_dir / f"utt_{i}.wav"
            noise_studio.save_audio(wav_path, wav, sr)
            wav_path.with_suffix(".txt").write_text(f"sample transcript {i}", encoding="utf-8")

        pipeline = noise_studio.Compose(
            [
                noise_studio.AddNoise(snr=(5, 15), noise_type="gaussian"),
                noise_studio.Volume(min_gain=-4, max_gain=4),
                noise_studio.Reverb(wet_dry=0.3),
            ]
        )

        generator = DatasetGenerator(pipeline, out_dir, seed=123, num_copies=2, resume=True)
        summary = generator.generate(in_dir)
        print("Generated:", summary)


if __name__ == "__main__":
    main()
