"""Streaming offline dataset augmentation generator with resume support."""

from __future__ import annotations

import csv
import json
from collections.abc import Callable, Iterable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from noise_studio.core.base import BaseAugmentation
from noise_studio.datasets.manifest import DatasetItem, DatasetManifest, ManifestEntry
from noise_studio.datasets.processor import AudioProcessor
from noise_studio.datasets.resume import ResumeTracker
from noise_studio.resources.validation import AUDIO_EXTENSIONS
from noise_studio.utils.logging import get_logger

_logger = get_logger(__name__)


@dataclass
class GenerationSummary:
    """Summary statistics from a :class:`DatasetGenerator` run."""

    total_attempted: int
    completed: int
    skipped_resumed: int
    failed: int
    manifest_path: Path
    output_dir: Path


def iter_directory_items(
    input_dir: str | Path,
    *,
    extensions: Iterable[str] = AUDIO_EXTENSIONS,
    read_sidecar_transcripts: bool = True,
) -> Iterator[DatasetItem]:
    """Lazily yield :class:`DatasetItem` records from an audio directory tree."""
    root = Path(input_dir).expanduser().resolve()
    if not root.is_dir():
        raise FileNotFoundError(f"Input directory not found: {root}")
    allowed = {ext.lower() if ext.startswith(".") else f".{ext.lower()}" for ext in extensions}

    for fpath in sorted(root.rglob("*")):
        if not fpath.is_file() or fpath.suffix.lower() not in allowed:
            continue
        rel = fpath.relative_to(root)
        rec_id = rel.with_suffix("").as_posix().replace("/", "__")
        transcript: str | None = None
        if read_sidecar_transcripts:
            txt_path = fpath.with_suffix(".txt")
            if txt_path.is_file():
                transcript = txt_path.read_text(encoding="utf-8").strip()
        yield DatasetItem(
            recording_id=rec_id,
            audio_path=fpath,
            transcript=transcript,
            relative_path=rel,
        )


def iter_manifest_items(
    manifest_path: str | Path,
    *,
    audio_key: str = "audio_path",
    id_key: str = "recording_id",
    transcript_key: str = "transcript",
    base_dir: str | Path | None = None,
) -> Iterator[DatasetItem]:
    """Lazily yield :class:`DatasetItem` records from a JSONL or CSV manifest."""
    mpath = Path(manifest_path).expanduser().resolve()
    if not mpath.is_file():
        raise FileNotFoundError(f"Dataset manifest not found: {mpath}")
    root = Path(base_dir).expanduser().resolve() if base_dir is not None else mpath.parent

    def _to_item(row: dict[str, Any], index: int) -> DatasetItem:
        raw_audio = row.get(audio_key) or row.get("path") or row.get("file")
        if not raw_audio:
            raise ValueError(f"Manifest row {index} missing audio path column {audio_key!r}.")
        audio_path = Path(str(raw_audio))
        if not audio_path.is_absolute():
            audio_path = (root / audio_path).resolve()
        rec_id = str(row.get(id_key) or row.get("id") or f"{audio_path.stem}_{index:06d}")
        transcript_val = row.get(transcript_key)
        transcript = str(transcript_val) if transcript_val is not None else None
        extra_meta = {
            k: v for k, v in row.items() if k not in {audio_key, id_key, transcript_key}
        }
        return DatasetItem(
            recording_id=rec_id,
            audio_path=audio_path,
            transcript=transcript,
            metadata=extra_meta,
        )

    if mpath.suffix.lower() == ".csv":
        with mpath.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            for idx, row in enumerate(reader):
                yield _to_item(row, idx)
    else:
        with mpath.open("r", encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                stripped = line.strip()
                if not stripped:
                    continue
                yield _to_item(json.loads(stripped), idx)


class DatasetGenerator:
    """Generate an augmented offline audio dataset with manifest provenance and resume support."""

    def __init__(
        self,
        pipeline: BaseAugmentation,
        output_dir: str | Path,
        *,
        seed: int = 42,
        target_sr: int | None = None,
        mono: bool = False,
        num_copies: int = 1,
        output_format: str = "wav",
        subtype: str | None = None,
        resume: bool = True,
        fail_fast: bool = False,
        on_progress: Callable[[ManifestEntry], None] | None = None,
    ) -> None:
        if num_copies < 1:
            raise ValueError(f"num_copies must be >= 1, got {num_copies}.")
        self.pipeline = pipeline
        self.output_dir = Path(output_dir).expanduser().resolve()
        self.seed = int(seed)
        self.num_copies = int(num_copies)
        self.resume = bool(resume)
        self.fail_fast = bool(fail_fast)
        self.on_progress = on_progress
        self.processor = AudioProcessor(
            pipeline=pipeline,
            target_sr=target_sr,
            mono=mono,
            output_format=output_format,
            subtype=subtype,
        )

    def generate(
        self,
        source: str | Path | Iterable[DatasetItem],
        *,
        manifest_path: str | Path | None = None,
        audio_key: str = "audio_path",
        id_key: str = "recording_id",
        transcript_key: str = "transcript",
    ) -> GenerationSummary:
        """Stream items from a directory, manifest file, or iterable and write augmented outputs."""
        self.output_dir.mkdir(parents=True, exist_ok=True)
        out_manifest_path = (
            Path(manifest_path).expanduser().resolve()
            if manifest_path is not None
            else self.output_dir / "manifest.jsonl"
        )
        manifest = DatasetManifest(out_manifest_path)
        tracker = ResumeTracker(out_manifest_path) if self.resume else None

        if isinstance(source, (str, Path)):
            src_path = Path(source).expanduser().resolve()
            if src_path.is_dir():
                items_iter: Iterable[DatasetItem] = iter_directory_items(src_path)
            elif src_path.is_file():
                items_iter = iter_manifest_items(
                    src_path,
                    audio_key=audio_key,
                    id_key=id_key,
                    transcript_key=transcript_key,
                )
            else:
                raise FileNotFoundError(f"Dataset source does not exist: {src_path}")
        else:
            items_iter = source

        total_attempted = 0
        completed = 0
        skipped_resumed = 0
        failed = 0

        for item in items_iter:
            for copy_idx in range(self.num_copies):
                output_id = f"{item.recording_id}__aug_{copy_idx:03d}"
                if tracker is not None and tracker.is_completed(output_id):
                    skipped_resumed += 1
                    continue

                total_attempted += 1
                entry = self.processor.process_item(
                    item,
                    self.output_dir,
                    copy_index=copy_idx,
                    base_seed=self.seed,
                )
                manifest.append(entry)

                if entry.status == "completed":
                    completed += 1
                    if tracker is not None:
                        tracker.mark_completed(entry.output_id)
                else:
                    failed += 1
                    _logger.warning(
                        "Failed augmenting %s (%s): %s",
                        item.recording_id,
                        output_id,
                        entry.error,
                    )
                    if self.fail_fast:
                        raise RuntimeError(
                            f"Dataset generation failed for {output_id}: {entry.error}"
                        )

                if self.on_progress is not None:
                    self.on_progress(entry)

        return GenerationSummary(
            total_attempted=total_attempted,
            completed=completed,
            skipped_resumed=skipped_resumed,
            failed=failed,
            manifest_path=out_manifest_path,
            output_dir=self.output_dir,
        )
