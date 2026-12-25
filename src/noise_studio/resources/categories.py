"""Category normalization, metadata-based filtering, and ResourceSelection container."""

from __future__ import annotations

import csv
from collections.abc import Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from noise_studio.core.random import sample_choice
from noise_studio.exceptions import ResourceNotFoundError
from noise_studio.resources.hub import HubRecording
from noise_studio.resources.registry import ResourceSpec
from noise_studio.resources.validation import scan_audio_files

# Canonical category aliases so users can request e.g. "traffic_noise" or "traffic"
CATEGORY_ALIASES: dict[str, str] = {
    "traffic_noise": "traffic",
    "vehicle": "vehicles",
    "vehicle_noise": "vehicles",
    "wind_noise": "wind",
    "rain_noise": "rain",
    "crowd_noise": "crowd",
    "indoor_noise": "indoor",
    "indoor_ambience": "indoor",
    "household_sounds": "household",
    "household_noise": "household",
    "domestic": "household",
    "environmental_noise": "environmental",
    "general_environmental": "environmental",
    "background_noise": "noise",
    "freesound": "free-sound",
    "soundbible": "sound-bible",
}


def normalize_category_name(category: str) -> str:
    """Normalize a user-supplied category string to canonical lowercase form."""
    key = category.strip().lower().replace(" ", "_")
    return CATEGORY_ALIASES.get(key, key)


@dataclass(frozen=True)
class ResourceSelection:
    """Resolved reference to a registered audio resource (and optional category/file filter).

    Designed for direct use in :class:`~noise_studio.augmentations.noise.AddNoise` and
    :class:`~noise_studio.augmentations.noise.BackgroundNoise`, while serializing as a
    lightweight reference (never embedding dataset audio into JSON).
    """

    resource: str
    category: str | None = None
    filename: str | None = None
    files: tuple[Path, ...] = ()
    license: str = ""
    source_url: str = ""
    repo_id: str | None = None
    revision: str | None = None
    recordings: tuple[HubRecording, ...] = ()

    def __len__(self) -> int:
        return len(self.files) if self.files else len(self.recordings)

    def __iter__(self) -> Iterator[Path]:
        return iter(self.files)

    def sample_file(self, rng: np.random.Generator | None = None) -> Path:
        """Select a single audio file path from this selection."""
        if not self.files:
            raise ResourceNotFoundError(
                f"ResourceSelection for {self.resource!r} (category={self.category!r}) contains no local files."
            )
        gen = rng if rng is not None else np.random.default_rng()
        return sample_choice(gen, self.files)

    def sample_recording(self, rng: np.random.Generator | None = None) -> HubRecording:
        """Select a single HubRecording metadata entry from this selection."""
        if not self.recordings:
            raise ResourceNotFoundError(
                f"ResourceSelection for {self.resource!r} (category={self.category!r}) contains no Hub recordings."
            )
        gen = rng if rng is not None else np.random.default_rng()
        return sample_choice(gen, self.recordings)

    def to_dict(self) -> dict[str, Any]:
        """Serialize as a lightweight reference without embedding audio files."""
        payload: dict[str, Any] = {
            "__noise_type__": "ResourceSelection",
            "resource": self.resource,
            "category": self.category,
            "filename": self.filename,
        }
        if self.repo_id is not None:
            payload["repo_id"] = self.repo_id
        if self.revision is not None:
            payload["revision"] = self.revision
        return payload


def _find_existing_path(root: Path, candidates: tuple[str, ...] | str) -> Path | None:
    rel_list = (candidates,) if isinstance(candidates, str) else tuple(candidates)
    for rel in rel_list:
        candidate = (root / rel) if rel else root
        if candidate.exists():
            return candidate
    return None


def load_csv_category_index(
    root: Path,
    spec: ResourceSpec,
) -> dict[str, list[Path]]:
    """Index audio files by category from a dataset's CSV metadata file (e.g., ESC-50)."""
    if not spec.metadata_csv:
        return {}
    csv_path = _find_existing_path(root, spec.metadata_csv)
    if csv_path is None or not csv_path.is_file():
        return {}

    audio_dir = _find_existing_path(root, spec.audio_subdirs) if spec.audio_subdirs else root
    if audio_dir is None:
        audio_dir = root

    index: dict[str, list[Path]] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for row in reader:
            raw_file = row.get(spec.csv_filename_col)
            raw_cat = row.get(spec.csv_category_col)
            if not raw_file or not raw_cat:
                continue
            fpath = audio_dir / raw_file.strip()
            if not fpath.is_file():
                # Also try resolving relative to root if audio_subdirs differs
                alt = root / raw_file.strip()
                if alt.is_file():
                    fpath = alt
                else:
                    continue
            cat_key = raw_cat.strip().lower().replace(" ", "_")
            index.setdefault(cat_key, []).append(fpath)

    for paths in index.values():
        paths.sort()
    return index


def discover_available_categories(root: Path | None, spec: ResourceSpec) -> list[str]:
    """Return sorted list of category names supported/discovered for ``spec``."""
    cats: set[str] = set()
    cats.update(k.lower() for k in spec.subcategories)
    cats.update(k.lower() for k in spec.category_groups)
    for members in spec.category_groups.values():
        cats.update(m.lower() for m in members)

    if root is not None and root.exists():
        csv_index = load_csv_category_index(root, spec)
        cats.update(csv_index.keys())
        # Discover immediate subdirectories containing audio files for custom/directory resources
        if root.is_dir() and not spec.metadata_csv:
            for child in root.iterdir():
                if child.is_dir() and scan_audio_files(child):
                    cats.add(child.name.lower().replace(" ", "_"))
        if spec.category:
            cats.add(spec.category.lower())

    return sorted(cats)


def resolve_category_files(
    root: Path,
    spec: ResourceSpec,
    category: str | None,
) -> list[Path]:
    """Strictly resolve audio files for ``category`` within ``root`` without silent fallback."""
    if category is None:
        if spec.category in spec.subcategories:
            sub_dir = _find_existing_path(root, spec.subcategories[spec.category])
            if sub_dir is not None:
                files = scan_audio_files(sub_dir)
                if files:
                    return files
        return scan_audio_files(root)

    raw_key = category.strip().lower().replace(" ", "_")
    norm_key = normalize_category_name(category)
    candidate_keys = [raw_key] if raw_key == norm_key else [raw_key, norm_key]

    # 1. Explicit subcategory folder mapping (e.g., MUSAN noise/speech/music/free-sound)
    for key in candidate_keys:
        if key in spec.subcategories:
            sub_path = _find_existing_path(root, spec.subcategories[key])
            if sub_path is not None:
                files = scan_audio_files(sub_path)
                if files:
                    return files

    # 2. CSV metadata index + semantic category groups (e.g., ESC-50)
    csv_index = load_csv_category_index(root, spec)
    if csv_index:
        matched_paths: list[Path] = []
        seen: set[Path] = set()
        for key in candidate_keys:
            if key in csv_index:
                for p in csv_index[key]:
                    if p not in seen:
                        seen.add(p)
                        matched_paths.append(p)
            elif key in spec.category_groups:
                for member in spec.category_groups[key]:
                    for p in csv_index.get(member, ()):
                        if p not in seen:
                            seen.add(p)
                            matched_paths.append(p)
        if matched_paths:
            matched_paths.sort()
            return matched_paths

    # 3. Direct subdirectory matching for custom directory-based environmental datasets
    if root.is_dir() and not spec.metadata_csv:
        for key in candidate_keys:
            for candidate_dir in (root / key, root / key.replace("_", "-")):
                if candidate_dir.is_dir():
                    files = scan_audio_files(candidate_dir)
                    if files:
                        return files

    # 4. If the resource itself is declared solely under this single category (e.g., local "noise" dir)
    if (
        (norm_key == spec.category.lower() or (norm_key == "environmental" and spec.category.lower() == "noise"))
        and not spec.metadata_csv
    ):
        files = scan_audio_files(root)
        if files:
            return files

    available = discover_available_categories(root, spec)
    raise ResourceNotFoundError(
        f"Category {category!r} has no matching audio recordings in resource {spec.name!r}. "
        f"Available categories: {available}."
    )
