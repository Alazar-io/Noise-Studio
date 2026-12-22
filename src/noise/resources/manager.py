"""Centralized resource manager for NOISE."""

from __future__ import annotations

import builtins
from pathlib import Path
from typing import Any

import numpy as np

from noise.core.config import get_config
from noise.core.random import sample_choice
from noise.exceptions import ResourceDownloadError, ResourceNotFoundError
from noise.resources.cache import CacheManager
from noise.resources.downloader import download_file, download_hf_snapshot, extract_archive
from noise.resources.registry import BUILTIN_RESOURCES, ResourceSpec
from noise.resources.validation import scan_audio_files
from noise.utils.logging import get_logger

_logger = get_logger(__name__)


class ResourceManager:
    """Manage external and custom-registered audio datasets for NOISE."""

    def __init__(self, cache_dir: str | Path | None = None) -> None:
        resolved_cache = Path(cache_dir) if cache_dir is not None else get_config().cache_dir
        self._cache = CacheManager(resolved_cache)
        self._registry: dict[str, ResourceSpec] = dict(BUILTIN_RESOURCES)
        self._aliases: dict[str, str] = {}
        for spec in BUILTIN_RESOURCES.values():
            for alias in spec.aliases:
                self._aliases[alias] = spec.name
        self._local_paths: dict[str, Path] = {}
        self._file_index_cache: dict[tuple[str, str | None], list[Path]] = {}
        self._load_persisted_custom_resources()

    @property
    def cache_dir(self) -> Path:
        return self._cache.cache_dir

    def _load_persisted_custom_resources(self) -> None:
        for name, record in self._cache.load_custom_registry().items():
            path_str = record.get("path")
            if not path_str:
                continue
            spec = ResourceSpec(
                name=name,
                category=str(record.get("category", "noise")),
                description=str(record.get("description", "User-registered local resource")),
                source_url=str(record.get("source_url", "")),
                license=str(record.get("license", "custom")),
                license_url=str(record.get("license_url", "")),
                attribution=str(record.get("attribution", "")),
                download_type="local",
            )
            self._registry[name] = spec
            self._local_paths[name] = Path(path_str)

    def _resolve_name(self, name: str) -> str:
        if name in self._registry:
            return name
        if name in self._aliases:
            return self._aliases[name]
        raise ResourceNotFoundError(
            f"Unknown resource {name!r}. Available: {sorted(self._registry)}."
        )

    def list(self, *, downloaded_only: bool = False) -> list[dict[str, Any]]:
        """List registered resources with availability, category, and license metadata."""
        items: list[dict[str, Any]] = []
        for name in sorted(self._registry):
            spec = self._registry[name]
            available = self.is_available(name)
            if downloaded_only and not available:
                continue
            items.append(
                {
                    "name": spec.name,
                    "category": spec.category,
                    "license": spec.license,
                    "source_url": spec.source_url,
                    "download_type": spec.download_type,
                    "available": available,
                    "description": spec.description,
                }
            )
        return items

    def info(self, name: str) -> dict[str, Any]:
        """Return full metadata and local path details for a resource."""
        resolved = self._resolve_name(name)
        spec = self._registry[resolved]
        data = spec.to_dict()
        data["available"] = self.is_available(resolved)
        if resolved in self._local_paths:
            data["local_path"] = str(self._local_paths[resolved])
        elif self._cache.is_resource_cached(resolved):
            data["local_path"] = str(self._cache.get_resource_dir(resolved))
        else:
            data["local_path"] = None
        return data

    def register(
        self,
        name: str,
        path: str | Path,
        *,
        category: str = "noise",
        license: str = "custom",
        description: str = "",
        source_url: str = "",
        attribution: str = "",
        persist: bool = True,
    ) -> ResourceSpec:
        """Register a local audio directory or file as a named resource."""
        if not name or not name.strip():
            raise ValueError("Resource name cannot be empty.")
        local_path = Path(path).expanduser().resolve()
        if not local_path.exists():
            raise FileNotFoundError(f"Registered resource path does not exist: {local_path}")

        spec = ResourceSpec(
            name=name,
            category=category,
            description=description or f"Local audio resource at {local_path}",
            source_url=source_url,
            license=license,
            attribution=attribution,
            download_type="local",
        )
        self._registry[name] = spec
        self._local_paths[name] = local_path
        self._invalidate_index(name)

        if persist:
            records = self._cache.load_custom_registry()
            records[name] = {
                "path": str(local_path),
                "category": category,
                "license": license,
                "description": spec.description,
                "source_url": source_url,
                "attribution": attribution,
            }
            self._cache.save_custom_registry(records)
        return spec

    def unregister(self, name: str) -> None:
        """Unregister a custom resource (does not delete user's original files)."""
        if name in BUILTIN_RESOURCES:
            raise ValueError(f"Cannot unregister built-in resource {name!r}.")
        if name not in self._registry:
            raise ResourceNotFoundError(f"Resource {name!r} is not registered.")
        self._registry.pop(name, None)
        self._local_paths.pop(name, None)
        self._invalidate_index(name)
        records = self._cache.load_custom_registry()
        if name in records:
            records.pop(name)
            self._cache.save_custom_registry(records)

    def _invalidate_index(self, name: str) -> None:
        keys = [k for k in self._file_index_cache if k[0] == name]
        for k in keys:
            self._file_index_cache.pop(k, None)

    def is_available(self, name: str) -> bool:
        """Return True when the resource is registered locally or downloaded in cache."""
        if name not in self._registry and name not in self._aliases:
            return False
        resolved = self._resolve_name(name)
        if resolved in self._local_paths:
            return self._local_paths[resolved].exists()
        return self._cache.is_resource_cached(resolved)

    def get_root_dir(self, name: str) -> Path:
        """Return the local directory containing files for ``name``."""
        resolved = self._resolve_name(name)
        if resolved in self._local_paths:
            return self._local_paths[resolved]
        res_dir = self._cache.get_resource_dir(resolved)
        if not self._cache.is_resource_cached(resolved):
            raise ResourceNotFoundError(
                f"Resource {resolved!r} is not downloaded. Call noise.resources.download({resolved!r}) "
                f"or register a local directory with noise.resources.register({resolved!r}, path)."
            )
        return res_dir

    def download(
        self,
        name: str,
        *,
        force: bool = False,
        verify: bool = True,
        keep_archive: bool = False,
    ) -> Path:
        """Download and cache a registered resource dataset."""
        resolved = self._resolve_name(name)
        spec = self._registry[resolved]

        if resolved in self._local_paths and not force:
            return self._local_paths[resolved]

        target_dir = self._cache.get_resource_dir(resolved)
        if not force and self._cache.is_resource_cached(resolved):
            _logger.info("Resource %r already cached at %s.", resolved, target_dir)
            return target_dir

        if spec.download_type == "manual":
            raise ResourceDownloadError(
                f"Resource {resolved!r} requires manual download ({spec.source_url}). {spec.notes}"
            )

        self._cache.ensure_dirs()
        cfg = get_config()

        if spec.download_type == "huggingface":
            if not spec.hf_repo_id:
                raise ResourceDownloadError(f"Missing hf_repo_id for resource {resolved!r}.")
            download_hf_snapshot(spec.hf_repo_id, target_dir)
            self._cache.write_completion_marker(resolved, spec.to_dict())
            self._invalidate_index(resolved)
            return target_dir

        if not spec.urls:
            raise ResourceDownloadError(f"No download URLs configured for resource {resolved!r}.")

        if force and target_dir.exists():
            self._cache.clear(resolved)

        for url in spec.urls:
            filename = url.rstrip("/").split("/")[-1] or f"{resolved}.bin"
            dl_path = self._cache.downloads_dir / resolved / filename
            expected_hash = spec.sha256.get(filename) if verify else None
            download_file(
                url,
                dl_path,
                expected_sha256=expected_hash,
                timeout=cfg.download_timeout,
                chunk_size=cfg.download_chunk_size,
            )
            if spec.download_type == "archive":
                extract_archive(dl_path, target_dir)
                if not keep_archive and dl_path.is_file():
                    dl_path.unlink()
            else:
                target_dir.mkdir(parents=True, exist_ok=True)
                dl_path.replace(target_dir / filename)

        self._cache.write_completion_marker(resolved, spec.to_dict())
        self._invalidate_index(resolved)
        return target_dir

    def get_files(self, name: str, *, category: str | None = None) -> builtins.list[Path]:
        """Return sorted list of audio files for ``name``, optionally filtered by subcategory."""
        resolved = self._resolve_name(name)
        cache_key = (resolved, category)
        if cache_key in self._file_index_cache:
            return self._file_index_cache[cache_key]

        spec = self._registry[resolved]
        root = self.get_root_dir(resolved)
        search_root = root
        if category and category in spec.subcategories:
            candidate = root / spec.subcategories[category]
            if candidate.exists():
                search_root = candidate

        files = scan_audio_files(search_root)
        if not files and search_root != root:
            files = scan_audio_files(root)
        if not files:
            raise ResourceNotFoundError(
                f"No audio files found for resource {resolved!r} under {search_root}."
            )
        self._file_index_cache[cache_key] = files
        return files

    def sample_file(
        self,
        name: str,
        *,
        category: str | None = None,
        rng: np.random.Generator | None = None,
    ) -> Path:
        """Sample a random audio file path from ``name``."""
        files = self.get_files(name, category=category)
        gen = rng if rng is not None else np.random.default_rng()
        return sample_choice(gen, files)

    def cache_info(self) -> dict[str, Any]:
        """Return cache storage statistics."""
        return self._cache.cache_info()

    def clear_cache(self, name: str | None = None) -> int:
        """Remove cached resource files for ``name`` (or all cached resources)."""
        if name is not None:
            resolved = self._resolve_name(name)
            self._invalidate_index(resolved)
            return self._cache.clear(resolved)
        self._file_index_cache.clear()
        return self._cache.clear(None)


resources = ResourceManager()
