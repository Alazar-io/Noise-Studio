"""Optional PyTorch integration for on-the-fly and dataset audio augmentation."""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np

from noise_studio.core.audio import Audio
from noise_studio.core.base import BaseAugmentation
from noise_studio.core.random import derive_seed, make_rng
from noise_studio.utils.audio_io import load_audio


def _require_torch() -> Any:
    try:
        import torch
    except ImportError as exc:
        raise ImportError(
            "PyTorch integration requires 'torch'. Install with: pip install noise-studio[torch]"
        ) from exc
    return torch


class TorchAudioTransform:
    """Wrap a NOISE augmentation pipeline for PyTorch ``Tensor`` waveforms."""

    def __init__(
        self,
        transform: BaseAugmentation,
        *,
        sample_rate: int = 16000,
        seed: int | None = None,
    ) -> None:
        _require_torch()
        self.transform = transform
        self.sample_rate = int(sample_rate)
        self.seed = seed

    def __call__(
        self,
        waveform: Any,
        sample_rate: int | None = None,
        *,
        rng: np.random.Generator | int | None = None,
    ) -> Any:
        torch = _require_torch()
        sr = sample_rate if sample_rate is not None else self.sample_rate
        effective_rng = rng if rng is not None else self.seed

        if isinstance(waveform, torch.Tensor):
            orig_device = waveform.device
            orig_dtype = waveform.dtype
            np_arr = waveform.detach().cpu().numpy()
            augmented = self.transform(np_arr, sample_rate=sr, rng=effective_rng)
            out_tensor = torch.from_numpy(np.ascontiguousarray(augmented))
            return out_tensor.to(device=orig_device, dtype=orig_dtype)

        return self.transform(waveform, sample_rate=sr, rng=effective_rng)


class AugmentedAudioDataset:
    """PyTorch-compatible Dataset applying NOISE augmentations on the fly.

    Accepts a sequence of file paths or ``(path, transcript)`` tuples.
    Can also be passed directly to ``torch.utils.data.DataLoader``.
    """

    def __init__(
        self,
        items: Sequence[str | Path | tuple[str | Path, str | None]],
        transform: BaseAugmentation | None = None,
        *,
        sample_rate: int | None = 16000,
        mono: bool = True,
        seed: int | None = None,
        deterministic_per_index: bool = False,
        return_metadata: bool = True,
    ) -> None:
        _require_torch()
        self.items: list[tuple[Path, str | None]] = []
        for entry in items:
            if isinstance(entry, tuple):
                self.items.append((Path(entry[0]), entry[1]))
            else:
                self.items.append((Path(entry), None))
        self.transform = transform
        self.sample_rate = sample_rate
        self.mono = bool(mono)
        self.seed = seed
        self.deterministic_per_index = bool(deterministic_per_index)
        self.return_metadata = bool(return_metadata)

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, index: int) -> Any:
        torch = _require_torch()
        path, transcript = self.items[index]
        samples, sr = load_audio(path, target_sr=self.sample_rate, mono=self.mono)
        audio = Audio(
            samples=samples,
            sample_rate=sr,
            transcript=transcript,
            metadata={"source_path": str(path), "index": index},
        )

        if self.transform is not None:
            if self.deterministic_per_index and self.seed is not None:
                rng: np.random.Generator | None = make_rng(derive_seed(self.seed, index))
            elif self.seed is not None:
                rng = make_rng(self.seed)
            else:
                rng = None
            audio = self.transform(audio, rng=rng, record_history=self.return_metadata)

        tensor = torch.from_numpy(np.ascontiguousarray(audio.samples))
        if not self.return_metadata:
            return tensor

        return {
            "waveform": tensor,
            "sample_rate": audio.sample_rate,
            "transcript": audio.transcript,
            "transcript_valid": audio.transcript_valid,
            "speakers": audio.speakers,
            "history": audio.history,
        }
