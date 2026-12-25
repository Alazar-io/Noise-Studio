"""Hugging Face Hub resource catalog parsing and taxonomy indexing."""

from __future__ import annotations

import csv
import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from noise_studio.exceptions import ResourceNotFoundError


def _parse_optional_int(raw: Any) -> int | None:
    if raw is None or raw == "":
        return None
    try:
        return int(round(float(raw)))
    except (TypeError, ValueError):
        return None


def _parse_optional_float(raw: Any) -> float | None:
    if raw is None or raw == "":
        return None
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def _parse_tags(raw_tags: str, raw_json_tags: str) -> tuple[str, ...]:
    items: list[str] = []
    if raw_json_tags:
        try:
            parsed = json.loads(raw_json_tags)
            if isinstance(parsed, list):
                items.extend(str(x).strip().lower() for x in parsed if str(x).strip())
        except json.JSONDecodeError:
            pass
    if raw_tags:
        for part in raw_tags.split(","):
            norm = part.strip().lower()
            if norm and norm not in items:
                items.append(norm)
    return tuple(items)


@dataclass(frozen=True)
class HubRecording:
    """Single audio recording metadata record from ``AlazarW/noise-resources``."""

    recording_id: str
    dataset: str
    repo_path: str
    taxonomy_main: str
    taxonomy_subcategory: str
    taxonomy_sound_class: str
    tags: tuple[str, ...] = ()
    sample_rate: int | None = None
    channels: int | None = None
    duration_seconds: float | None = None
    sha256: str = ""
    license_status: str = ""
    license_file: str = ""
    source_collection: str = ""
    source_relative_path: str = ""
    variant: str = ""
    extra: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "recording_id": self.recording_id,
            "dataset": self.dataset,
            "repo_path": self.repo_path,
            "taxonomy_main": self.taxonomy_main,
            "taxonomy_subcategory": self.taxonomy_subcategory,
            "taxonomy_sound_class": self.taxonomy_sound_class,
            "tags": list(self.tags),
            "sample_rate": self.sample_rate,
            "channels": self.channels,
            "duration_seconds": self.duration_seconds,
            "sha256": self.sha256,
            "license_status": self.license_status,
            "license_file": self.license_file,
            "source_collection": self.source_collection,
            "source_relative_path": self.source_relative_path,
            "variant": self.variant,
        }


class HubCatalog:
    """In-memory index over ``metadata.csv`` / ``metadata/manifest.csv`` without audio downloads."""

    def __init__(
        self,
        recordings: list[HubRecording],
        *,
        repo_id: str,
        revision: str,
        duplicate_ids: tuple[str, ...] = (),
        duplicate_paths: tuple[str, ...] = (),
        malformed_rows: tuple[int, ...] = (),
    ) -> None:
        self.repo_id = repo_id
        self.revision = revision
        self.recordings: tuple[HubRecording, ...] = tuple(
            sorted(recordings, key=lambda r: (r.recording_id, r.repo_path))
        )
        self.duplicate_ids: tuple[str, ...] = tuple(sorted(set(duplicate_ids)))
        self.duplicate_paths: tuple[str, ...] = tuple(sorted(set(duplicate_paths)))
        self.malformed_rows: tuple[int, ...] = tuple(malformed_rows)

        self._by_id: dict[str, HubRecording] = {}
        self._by_path: dict[str, HubRecording] = {}
        dup_ids: list[str] = list(self.duplicate_ids)
        dup_paths: list[str] = list(self.duplicate_paths)
        for rec in self.recordings:
            if rec.recording_id in self._by_id:
                dup_ids.append(rec.recording_id)
            else:
                self._by_id[rec.recording_id] = rec
            if rec.repo_path in self._by_path:
                dup_paths.append(rec.repo_path)
            else:
                self._by_path[rec.repo_path] = rec
            if rec.repo_path.startswith("audio/"):
                self._by_path.setdefault(rec.repo_path[len("audio/") :], rec)
        self.duplicate_ids = tuple(sorted(set(dup_ids)))
        self.duplicate_paths = tuple(sorted(set(dup_paths)))

    def validate(self, *, strict: bool = True) -> dict[str, Any]:
        """Return catalog integrity findings and optionally raise on duplicates/malformed rows."""
        report: dict[str, Any] = {
            "total_recordings": len(self.recordings),
            "duplicate_ids": list(self.duplicate_ids),
            "duplicate_paths": list(self.duplicate_paths),
            "malformed_rows": list(self.malformed_rows),
            "valid": (
                not self.duplicate_ids and not self.duplicate_paths and not self.malformed_rows
            ),
        }
        if strict and not report["valid"]:
            raise ValueError(
                f"Catalog {self.repo_id}@{self.revision} failed integrity validation: "
                f"duplicate_ids={report['duplicate_ids']}, "
                f"duplicate_paths={report['duplicate_paths']}, "
                f"malformed_rows={report['malformed_rows']}."
            )
        return report

    @classmethod
    def from_csv_file(
        cls,
        csv_path: str | Path,
        *,
        repo_id: str,
        revision: str,
        strict: bool = False,
    ) -> HubCatalog:
        path = Path(csv_path)
        if not path.is_file():
            raise FileNotFoundError(f"Catalog CSV not found: {path}")

        records: list[HubRecording] = []
        malformed_rows: list[int] = []
        with path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            fieldnames = set(reader.fieldnames or ())
            if "file_name" not in fieldnames and "path" not in fieldnames:
                raise ValueError(
                    f"Malformed catalog CSV {path}: missing 'file_name' or 'path' column."
                )
            for row_idx, row in enumerate(reader, start=2):
                repo_path = (row.get("file_name") or "").strip()
                if not repo_path:
                    raw_path = (row.get("path") or "").strip().lstrip("/")
                    if not raw_path:
                        malformed_rows.append(row_idx)
                        continue
                    repo_path = raw_path if raw_path.startswith("audio/") else f"audio/{raw_path}"

                rec_id = (row.get("recording_id") or "").strip()
                if not rec_id:
                    rec_id = Path(repo_path).stem

                t_main = (
                    (row.get("taxonomy_main") or row.get("top_level_category") or "")
                    .strip()
                    .lower()
                )
                t_sub = (row.get("taxonomy_subcategory") or "").strip().lower()
                t_cls = (
                    (
                        row.get("taxonomy_sound_class")
                        or row.get("category")
                        or row.get("primary_category")
                        or ""
                    )
                    .strip()
                    .lower()
                )

                records.append(
                    HubRecording(
                        recording_id=rec_id,
                        dataset=(row.get("dataset") or "").strip(),
                        repo_path=repo_path,
                        taxonomy_main=t_main,
                        taxonomy_subcategory=t_sub,
                        taxonomy_sound_class=t_cls,
                        tags=_parse_tags(row.get("tags") or "", row.get("taxonomy_tags") or ""),
                        sample_rate=_parse_optional_int(row.get("sample_rate")),
                        channels=_parse_optional_int(row.get("channels")),
                        duration_seconds=_parse_optional_float(row.get("duration_seconds")),
                        sha256=(row.get("sha256") or "").strip().lower(),
                        license_status=(row.get("license_status") or "").strip(),
                        license_file=(row.get("license_file") or "").strip(),
                        source_collection=(row.get("source_collection") or "").strip(),
                        source_relative_path=(row.get("source_relative_path") or "").strip(),
                        variant=(row.get("variant") or "").strip(),
                    )
                )

        if not records:
            raise ValueError(f"Catalog CSV {path} contained zero recordings.")
        cat = cls(
            records,
            repo_id=repo_id,
            revision=revision,
            malformed_rows=tuple(malformed_rows),
        )
        if strict:
            cat.validate(strict=True)
        return cat

    def __len__(self) -> int:
        return len(self.recordings)

    def get_by_id(self, recording_id: str) -> HubRecording | None:
        return self._by_id.get(recording_id)

    def get_by_path(self, repo_path: str) -> HubRecording | None:
        norm = repo_path.replace("\\", "/").lstrip("/")
        return self._by_path.get(norm)

    def datasets(self) -> list[str]:
        return sorted({r.dataset for r in self.recordings if r.dataset})

    def categories(self) -> list[str]:
        """List supported top-level and dotted taxonomy query keys present in the catalog."""
        keys: set[str] = set()
        for r in self.recordings:
            if r.taxonomy_main in ("environmental", "noise"):
                keys.add("environmental")
                if r.taxonomy_main == "noise":
                    keys.add("noise")
                    keys.add("environmental.noise")
                if r.taxonomy_subcategory:
                    keys.add(f"environmental.{r.taxonomy_subcategory}")
                if r.taxonomy_sound_class:
                    keys.add(f"environmental.{r.taxonomy_sound_class}")
                if r.taxonomy_subcategory and r.taxonomy_sound_class:
                    keys.add(f"environmental.{r.taxonomy_subcategory}.{r.taxonomy_sound_class}")
            elif r.taxonomy_main:
                keys.add(r.taxonomy_main)
                if r.taxonomy_subcategory:
                    keys.add(f"{r.taxonomy_main}.{r.taxonomy_subcategory}")
                if r.taxonomy_sound_class and r.taxonomy_sound_class != "speech_recording":
                    keys.add(f"{r.taxonomy_main}.{r.taxonomy_sound_class}")
        return sorted(keys)

    def filter(
        self,
        *,
        dataset: str | None = None,
        taxonomy_main: str | None = None,
        taxonomy_subcategory: str | None = None,
        taxonomy_sound_class: str | None = None,
        tag: str | None = None,
        license_status: str | None = None,
        min_duration: float | None = None,
        max_duration: float | None = None,
    ) -> list[HubRecording]:
        """Filter catalog recordings by metadata fields without downloading audio."""
        ds_norm = dataset.strip().lower() if dataset else None
        main_norm = taxonomy_main.strip().lower() if taxonomy_main else None
        sub_norm = taxonomy_subcategory.strip().lower() if taxonomy_subcategory else None
        cls_norm = taxonomy_sound_class.strip().lower() if taxonomy_sound_class else None
        tag_norm = tag.strip().lower() if tag else None
        lic_norm = license_status.strip().lower() if license_status else None

        matched: list[HubRecording] = []
        for r in self.recordings:
            if ds_norm and r.dataset.lower() != ds_norm:
                continue
            if main_norm and r.taxonomy_main != main_norm:
                continue
            if sub_norm and r.taxonomy_subcategory != sub_norm:
                continue
            if cls_norm and r.taxonomy_sound_class != cls_norm:
                continue
            if tag_norm and tag_norm not in r.tags:
                continue
            if lic_norm and r.license_status.lower() != lic_norm:
                continue
            if min_duration is not None and (
                r.duration_seconds is None or r.duration_seconds < min_duration
            ):
                continue
            if max_duration is not None and (
                r.duration_seconds is None or r.duration_seconds > max_duration
            ):
                continue
            matched.append(r)
        return matched

    def resolve_query(self, query: str) -> list[HubRecording]:
        """Resolve a recording ID, path, or dotted taxonomy query (e.g. ``'environmental.rain'``).

        Never invents labels or falls back to unrelated recordings.
        Raises :class:`~noise.exceptions.ResourceNotFoundError` when no recordings match.
        """
        raw = query.strip()
        if not raw:
            raise ResourceNotFoundError("Resource query cannot be empty.")

        by_id = self.get_by_id(raw)
        if by_id is not None:
            return [by_id]

        by_path = self.get_by_path(raw)
        if by_path is not None:
            return [by_path]

        norm = raw.lower().replace(" ", "_")
        parts = [p for p in norm.split(".") if p]
        if not parts:
            raise ResourceNotFoundError(f"Invalid resource query: {query!r}.")

        head = parts[0]
        matched: list[HubRecording] = []

        if head in ("environmental", "noise"):
            env_mains = ("noise",) if head == "noise" else ("environmental", "noise")
            pool = [r for r in self.recordings if r.taxonomy_main in env_mains]
            if len(parts) == 1:
                matched = pool
            elif len(parts) == 2:
                sub = parts[1]
                if sub == "noise":
                    matched = [r for r in pool if r.taxonomy_main == "noise"]
                elif sub == "other":
                    matched = [
                        r
                        for r in pool
                        if r.taxonomy_main == "noise" and r.taxonomy_sound_class == "other"
                    ]
                else:
                    matched = [
                        r
                        for r in pool
                        if r.taxonomy_subcategory == sub or r.taxonomy_sound_class == sub
                    ]
            elif len(parts) == 3:
                sub, cls_name = parts[1], parts[2]
                matched = [
                    r
                    for r in pool
                    if r.taxonomy_subcategory == sub and r.taxonomy_sound_class == cls_name
                ]
        elif head in ("music", "speech"):
            pool = [r for r in self.recordings if r.taxonomy_main == head]
            if len(parts) == 1:
                matched = pool
            elif len(parts) == 2:
                sub = parts[1]
                matched = [
                    r
                    for r in pool
                    if r.taxonomy_subcategory == sub or r.taxonomy_sound_class == sub
                ]
            elif len(parts) == 3:
                sub, cls_name = parts[1], parts[2]
                matched = [
                    r
                    for r in pool
                    if r.taxonomy_subcategory == sub and r.taxonomy_sound_class == cls_name
                ]
        else:
            # Allow direct ESC-50 class lookup when unambiguous if prefixed or matched explicitly
            raise ResourceNotFoundError(
                f"Unknown category or recording {query!r} in {self.repo_id!r}. "
                "Use prefixes like 'environmental.<class>', 'music.<genre>', or 'speech.<source>'."
            )

        if not matched:
            raise ResourceNotFoundError(
                f"No recordings matched query {query!r} in {self.repo_id}@{self.revision}."
            )
        return matched
