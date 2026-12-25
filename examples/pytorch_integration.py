"""Example: Using NOISE with PyTorch DataLoader for on-the-fly ASR augmentation."""

import tempfile
from pathlib import Path

import numpy as np

import noise_studio
from noise_studio.integrations.torch import AugmentedAudioDataset


def main() -> None:
    from torch.utils.data import DataLoader

    with tempfile.TemporaryDirectory() as tmp:
        tmp_path = Path(tmp)
        sr = 16000
        t = np.arange(int(0.5 * sr), dtype=np.float32) / sr

        items = []
        for idx in range(4):
            fpath = tmp_path / f"sample_{idx}.wav"
            wav = 0.3 * np.sin(2.0 * np.pi * (300 + idx * 50) * t)
            noise_studio.save_audio(fpath, wav, sr)
            items.append((fpath, f"example transcript {idx}"))

        pipeline = noise_studio.Compose(
            [
                noise_studio.AddNoise(snr=(5, 18), noise_type="pink"),
                noise_studio.Volume(min_gain=-3, max_gain=3),
            ]
        )

        dataset = AugmentedAudioDataset(
            items=items,
            transform=pipeline,
            sample_rate=sr,
            seed=42,
            deterministic_per_index=True,
            return_metadata=False,
        )
        loader = DataLoader(dataset, batch_size=2, shuffle=False)
        for batch_idx, batch in enumerate(loader):
            print(f"Batch {batch_idx}: shape={tuple(batch.shape)}, dtype={batch.dtype}")


if __name__ == "__main__":
    main()
