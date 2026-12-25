"""Optional Hugging Face ``datasets`` integration."""

from __future__ import annotations

from typing import Any

import numpy as np

from noise_studio.core.audio import Audio
from noise_studio.core.base import BaseAugmentation
from noise_studio.core.random import derive_seed, make_rng


def _require_hf_datasets() -> Any:
    try:
        import datasets
    except ImportError as exc:
        raise ImportError(
            "Hugging Face integration requires 'datasets'. "
            "Install with: pip install noise-studio[hf]"
        ) from exc
    return datasets


class HFAudioAugmenter:
    """Adapter for augmenting Hugging Face ``datasets.Dataset`` Audio columns."""

    def __init__(
        self,
        transform: BaseAugmentation,
        *,
        audio_column: str = "audio",
        transcript_column: str | None = "text",
        seed: int | None = None,
    ) -> None:
        self.transform = transform
        self.audio_column = audio_column
        self.transcript_column = transcript_column
        self.seed = seed

    def augment_example(self, example: dict[str, Any], index: int | None = None) -> dict[str, Any]:
        """Augment a single Hugging Face dataset example dictionary."""
        audio_dict = example[self.audio_column]
        samples = np.asarray(audio_dict["array"], dtype=np.float32)
        sr = int(audio_dict["sampling_rate"])

        transcript = (
            example.get(self.transcript_column) if self.transcript_column is not None else None
        )
        audio_obj = Audio(samples=samples, sample_rate=sr, transcript=transcript)

        rng = (
            make_rng(derive_seed(self.seed, index if index is not None else 0))
            if self.seed is not None
            else None
        )
        augmented: Audio = self.transform(audio_obj, rng=rng, record_history=True)

        updated = dict(example)
        updated[self.audio_column] = {
            **audio_dict,
            "array": augmented.samples,
            "sampling_rate": augmented.sample_rate,
        }
        if self.transcript_column is not None:
            updated[self.transcript_column] = augmented.transcript
            updated["transcript_valid"] = augmented.transcript_valid
        return updated

    def __call__(self, batch: dict[str, list[Any]], indices: list[int] | None = None) -> dict[str, Any]:
        """Batched transform compatible with ``dataset.map(..., batched=True, with_indices=True)``."""
        audio_list = batch[self.audio_column]
        n = len(audio_list)
        out_audio: list[dict[str, Any]] = []
        out_transcripts: list[str | None] = []
        out_valid: list[bool] = []

        transcripts = (
            batch.get(self.transcript_column)
            if self.transcript_column is not None
            else None
        )

        for i in range(n):
            idx = indices[i] if indices is not None else i
            ex: dict[str, Any] = {self.audio_column: audio_list[i]}
            if self.transcript_column is not None and transcripts is not None:
                ex[self.transcript_column] = transcripts[i]
            res = self.augment_example(ex, index=idx)
            out_audio.append(res[self.audio_column])
            if self.transcript_column is not None:
                out_transcripts.append(res[self.transcript_column])
                out_valid.append(bool(res["transcript_valid"]))

        updated = dict(batch)
        updated[self.audio_column] = out_audio
        if self.transcript_column is not None and transcripts is not None:
            updated[self.transcript_column] = out_transcripts
            updated["transcript_valid"] = out_valid
        return updated


def augment_hf_dataset(
    dataset: Any,
    transform: BaseAugmentation,
    *,
    audio_column: str = "audio",
    transcript_column: str | None = "text",
    seed: int | None = None,
    batched: bool = True,
    batch_size: int = 16,
    num_proc: int | None = None,
) -> Any:
    """Apply a NOISE augmentation pipeline across a Hugging Face ``Dataset``."""
    _require_hf_datasets()
    augmenter = HFAudioAugmenter(
        transform,
        audio_column=audio_column,
        transcript_column=transcript_column,
        seed=seed,
    )
    return dataset.map(
        augmenter,
        batched=batched,
        batch_size=batch_size,
        with_indices=True,
        num_proc=num_proc,
    )
