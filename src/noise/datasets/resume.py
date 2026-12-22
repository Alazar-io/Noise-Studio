"""Resume tracking for interrupted dataset generation runs."""

from __future__ import annotations

from pathlib import Path

from noise.datasets.manifest import DatasetManifest


class ResumeTracker:
    """Track completed ``output_id`` entries in an existing JSONL manifest."""

    def __init__(self, manifest_path: str | Path) -> None:
        self.manifest = DatasetManifest(manifest_path)
        self.completed_ids: set[str] = set()
        self.failed_ids: set[str] = set()
        self._load()

    def _load(self) -> None:
        if not self.manifest.path.is_file():
            return
        for entry in self.manifest.iter_entries():
            if entry.status == "completed":
                if entry.output_path and Path(entry.output_path).is_file():
                    self.completed_ids.add(entry.output_id)
                elif entry.output_path is None:
                    self.completed_ids.add(entry.output_id)
                self.failed_ids.discard(entry.output_id)
            elif entry.status == "failed":
                self.failed_ids.add(entry.output_id)

    def is_completed(self, output_id: str) -> bool:
        return output_id in self.completed_ids

    def mark_completed(self, output_id: str) -> None:
        self.completed_ids.add(output_id)
        self.failed_ids.discard(output_id)
