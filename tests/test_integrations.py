"""Tests for optional PyTorch and Hugging Face Datasets integrations."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest

import noise_studio
from noise_studio.integrations import (
    AugmentedAudioDataset,
    HFAudioAugmenter,
    TorchAudioTransform,
    augment_hf_dataset,
)
from tests.conftest import make_sine


def test_core_import_does_not_require_ml_frameworks() -> None:
    import subprocess
    import sys

    code = (
        "import sys, noise_studio; "
        "assert 'torch' not in sys.modules; "
        "assert 'datasets' not in sys.modules"
    )
    res = subprocess.run([sys.executable, "-c", code], check=True, capture_output=True, text=True)
    assert res.returncode == 0


def test_torch_transform_and_dataset(temp_audio_dir: Path) -> None:
    torch = pytest.importorskip("torch")
    from torch.utils.data import DataLoader

    pipeline = noise_studio.Compose([noise_studio.AddNoise(snr=12.0, noise_type="white"), noise_studio.Volume()])
    t_transform = TorchAudioTransform(pipeline, sample_rate=16000, seed=10)

    tensor_in = torch.from_numpy(make_sine(440.0, 0.5, 16000))
    tensor_out = t_transform(tensor_in)
    assert isinstance(tensor_out, torch.Tensor)
    assert tensor_out.shape == tensor_in.shape
    assert tensor_out.dtype == tensor_in.dtype

    files = [(p, p.with_suffix(".txt").read_text(encoding="utf-8")) for p in sorted(temp_audio_dir.glob("*.wav"))]
    ds = AugmentedAudioDataset(
        files,
        transform=pipeline,
        sample_rate=16000,
        seed=42,
        deterministic_per_index=True,
    )
    assert len(ds) == 3
    sample_a = ds[0]
    sample_b = ds[0]
    assert torch.allclose(sample_a["waveform"], sample_b["waveform"])
    assert sample_a["transcript"] == "utterance 0"

    loader = DataLoader(
        AugmentedAudioDataset(files, transform=pipeline, sample_rate=16000, return_metadata=False),
        batch_size=2,
    )
    batch = next(iter(loader))
    assert batch.shape[0] == 2


def test_huggingface_dataset_integration() -> None:
    datasets = pytest.importorskip("datasets")

    ds = datasets.Dataset.from_dict(
        {
            "audio": [
                {"array": make_sine(300.0, 0.5, 16000), "sampling_rate": 16000},
                {"array": make_sine(500.0, 0.5, 16000), "sampling_rate": 16000},
            ],
            "text": ["one", "two"],
        }
    )

    pipeline = noise_studio.Compose([noise_studio.AddNoise(snr=10.0, noise_type="pink")])
    aug_ds = augment_hf_dataset(ds, pipeline, seed=123, batch_size=2)
    assert len(aug_ds) == 2
    assert aug_ds[0]["text"] == "one"
    assert aug_ds[0]["transcript_valid"] is True
    assert len(aug_ds[0]["audio"]["array"]) == 8000

    # Also test direct HFAudioAugmenter single-example call
    augmenter = HFAudioAugmenter(pipeline, seed=123)
    single = augmenter.augment_example(ds[0], index=0)
    assert np.allclose(single["audio"]["array"], aug_ds[0]["audio"]["array"])
