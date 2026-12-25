"""Single-recording processor for deterministic dataset augmentation."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from noise_studio.core.audio import Audio
from noise_studio.core.base import BaseAugmentation
from noise_studio.core.random import derive_seed, make_rng
from noise_studio.datasets.manifest import DatasetItem, ManifestEntry


class AudioProcessor:
    """Process individual :class:`DatasetItem` inputs through an augmentation pipeline."""

    def __init__(
        self,
        pipeline: BaseAugmentation,
        *,
        target_sr: int | None = None,
        mono: bool = False,
        output_format: str = "wav",
        subtype: str | None = None,
    ) -> None:
        self.pipeline = pipeline
        self.target_sr = target_sr
        self.mono = bool(mono)
        self.output_format = output_format.lstrip(".")
        self.subtype = subtype

    def process_item(
        self,
        item: DatasetItem,
        output_dir: Path,
        *,
        copy_index: int,
        base_seed: int,
    ) -> ManifestEntry:
        """Load, augment, save, and build provenance metadata for one item copy."""
        output_id = (
            f"{item.recording_id}__aug_{copy_index:03d}"
            if copy_index > 0
            else f"{item.recording_id}__aug_000"
        )
        item_seed = derive_seed(base_seed, output_id)

        if item.relative_path is not None:
            rel_parent = item.relative_path.parent
            out_stem = f"{item.relative_path.stem}__aug_{copy_index:03d}.{self.output_format}"
            out_path = output_dir / "audio" / rel_parent / out_stem
        else:
            out_path = output_dir / "audio" / f"{output_id}.{self.output_format}"

        try:
            audio = Audio.load(
                item.audio_path,
                target_sr=self.target_sr,
                mono=self.mono,
                transcript=item.transcript,
                metadata=item.metadata,
            )
            rng = make_rng(item_seed)
            augmented: Audio = self.pipeline(audio, rng=rng, record_history=True)
            augmented.save(out_path, subtype=self.subtype)

            aug_names = [h["name"] for h in augmented.history]
            aug_params: list[dict[str, Any]] = [
                {"name": h["name"], **h.get("params", {})} for h in augmented.history
            ]
            used_resources: list[str] = []
            for h in augmented.history:
                for res in h.get("resources", []):
                    if res not in used_resources:
                        used_resources.append(res)

            return ManifestEntry(
                original_id=item.recording_id,
                output_id=output_id,
                original_path=str(item.audio_path),
                output_path=str(out_path),
                transcript=augmented.transcript,
                transcript_valid=augmented.transcript_valid,
                augmentations=aug_names,
                parameters=aug_params,
                seed=item_seed,
                sample_rate=augmented.sample_rate,
                num_channels=augmented.num_channels,
                duration=round(augmented.duration, 6),
                resources=used_resources,
                speakers=augmented.speakers,
                status="completed",
                error=None,
            )
        except Exception as exc:
            return ManifestEntry(
                original_id=item.recording_id,
                output_id=output_id,
                original_path=str(item.audio_path),
                output_path=None,
                transcript=item.transcript,
                transcript_valid=True,
                augmentations=[],
                parameters=[],
                seed=item_seed,
                sample_rate=None,
                num_channels=None,
                duration=None,
                resources=[],
                speakers=[],
                status="failed",
                error=f"{type(exc).__name__}: {exc}",
            )
