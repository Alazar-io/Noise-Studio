"""Dataset input records and augmented output JSONL manifest utilities."""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any


@dataclass
class DatasetItem:
    """Input recording specification for offline dataset augmentation."""

    recording_id: str
    audio_path: Path
    transcript: str | None = None
    relative_path: Path | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass
class ManifestEntry:
    """Provenance record for one generated augmented audio example."""

    original_id: str
    output_id: str
    original_path: str
    output_path: str | None
    transcript: str | None
    transcript_valid: bool
    augmentations: list[str]
    parameters: list[dict[str, Any]]
    seed: int
    sample_rate: int | None
    num_channels: int | None
    duration: float | None
    resources: list[str] = field(default_factory=list)
    speakers: list[dict[str, Any]] = field(default_factory=list)
    status: str = "completed"
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), ensure_ascii=False)

    @classmethod
    def from_dict(cls, data: dict[str, Any]) -> ManifestEntry:
        return cls(
            original_id=str(data["original_id"]),
            output_id=str(data["output_id"]),
            original_path=str(data["original_path"]),
            output_path=data.get("output_path"),
            transcript=data.get("transcript"),
            transcript_valid=bool(data.get("transcript_valid", True)),
            augmentations=list(data.get("augmentations", [])),
            parameters=list(data.get("parameters", [])),
            seed=int(data["seed"]),
            sample_rate=data.get("sample_rate"),
            num_channels=data.get("num_channels"),
            duration=data.get("duration"),
            resources=list(data.get("resources", [])),
            speakers=list(data.get("speakers", [])),
            status=str(data.get("status", "completed")),
            error=data.get("error"),
        )


class DatasetManifest:
    """Streaming JSONL manifest reader and writer."""

    def __init__(self, path: str | Path) -> None:
        self.path = Path(path)

    def append(self, entry: ManifestEntry) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as fh:
            fh.write(entry.to_json() + "\n")

    def iter_entries(self) -> Iterator[ManifestEntry]:
        if not self.path.is_file():
            return
        with self.path.open("r", encoding="utf-8") as fh:
            for line in fh:
                stripped = line.strip()
                if not stripped:
                    continue
                yield ManifestEntry.from_dict(json.loads(stripped))

    def read_all(self) -> list[ManifestEntry]:
        return list(self.iter_entries())
