"""Cache management for downloaded and custom-registered audio resources."""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

from noise_studio.resources.validation import scan_audio_files


def _dir_size_and_count(directory: Path) -> tuple[int, int]:
    if not directory.exists():
        return 0, 0
    total_bytes = 0
    total_files = 0
    for item in directory.rglob("*"):
        if item.is_file():
            total_bytes += item.stat().st_size
            total_files += 1
    return total_bytes, total_files


class CacheManager:
    """Manages local cache directories, resource indexes, and custom registrations."""

    def __init__(self, cache_dir: str | Path) -> None:
        self.cache_dir = Path(cache_dir).expanduser().resolve()
        self.downloads_dir = self.cache_dir / "downloads"
        self.resources_dir = self.cache_dir / "resources"
        self.registry_file = self.cache_dir / "custom_resources.json"

    def ensure_dirs(self) -> None:
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.downloads_dir.mkdir(parents=True, exist_ok=True)
        self.resources_dir.mkdir(parents=True, exist_ok=True)

    def get_resource_dir(self, name: str) -> Path:
        return self.resources_dir / name

    def load_custom_registry(self) -> dict[str, dict[str, Any]]:
        if not self.registry_file.is_file():
            return {}
        try:
            data = json.loads(self.registry_file.read_text(encoding="utf-8"))
            return data if isinstance(data, dict) else {}
        except (OSError, json.JSONDecodeError):
            return {}

    def save_custom_registry(self, records: dict[str, dict[str, Any]]) -> None:
        self.ensure_dirs()
        self.registry_file.write_text(json.dumps(records, indent=2), encoding="utf-8")

    def write_completion_marker(self, name: str, metadata: dict[str, Any]) -> None:
        res_dir = self.get_resource_dir(name)
        res_dir.mkdir(parents=True, exist_ok=True)
        marker = res_dir / ".noise_resource.json"
        marker.write_text(json.dumps(metadata, indent=2), encoding="utf-8")

    def is_resource_cached(self, name: str) -> bool:
        res_dir = self.get_resource_dir(name)
        if not res_dir.is_dir():
            return False
        if (res_dir / ".noise_resource.json").is_file():
            return True
        return len(scan_audio_files(res_dir)) > 0

    def cache_info(self) -> dict[str, Any]:
        """Return cache directory location, disk usage, and per-resource stats."""
        if not self.resources_dir.is_dir():
            return {
                "cache_dir": str(self.cache_dir),
                "total_bytes": 0,
                "total_files": 0,
                "resources": {},
            }

        per_resource: dict[str, dict[str, Any]] = {}
        total_bytes = 0
        total_files = 0
        for child in sorted(self.resources_dir.iterdir()):
            if child.is_dir():
                size_b, count = _dir_size_and_count(child)
                total_bytes += size_b
                total_files += count
                per_resource[child.name] = {
                    "path": str(child),
                    "bytes": size_b,
                    "files": count,
                }

        return {
            "cache_dir": str(self.cache_dir),
            "total_bytes": total_bytes,
            "total_files": total_files,
            "resources": per_resource,
        }

    def clear(self, name: str | None = None) -> int:
        """Delete cached files for ``name`` (or all cached resources). Returns bytes freed."""
        freed = 0
        if name is not None:
            res_dir = self.get_resource_dir(name)
            if res_dir.exists():
                size_b, _ = _dir_size_and_count(res_dir)
                shutil.rmtree(res_dir)
                freed += size_b
            return freed

        if self.resources_dir.is_dir():
            size_b, _ = _dir_size_and_count(self.resources_dir)
            shutil.rmtree(self.resources_dir)
            freed += size_b
        if self.downloads_dir.is_dir():
            size_b, _ = _dir_size_and_count(self.downloads_dir)
            shutil.rmtree(self.downloads_dir)
            freed += size_b
        return freed
