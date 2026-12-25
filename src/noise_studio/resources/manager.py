"""Centralized resource manager for NOISE (local, archive, and on-demand Hugging Face Hub)."""

from __future__ import annotations

import builtins
import shutil
from pathlib import Path
from typing import Any

import numpy as np

from noise_studio.core.audio import Audio
from noise_studio.core.config import get_config
from noise_studio.core.random import make_rng, sample_choice
from noise_studio.exceptions import ResourceDownloadError, ResourceNotFoundError
from noise_studio.resources.cache import CacheManager
from noise_studio.resources.categories import (
    ResourceSelection,
    discover_available_categories,
    resolve_category_files,
)
from noise_studio.resources.downloader import (
    download_file,
    download_hf_file,
    download_hf_snapshot,
    extract_archive,
)
from noise_studio.resources.hub import HubCatalog, HubRecording
from noise_studio.resources.registry import BUILTIN_RESOURCES, ResourceSpec
from noise_studio.utils.audio_io import load_audio
from noise_studio.utils.logging import get_logger

_logger = get_logger(__name__)

_DEFAULT_HUB_CATEGORY_PREVIEW: tuple[str, ...] = (
    "environmental",
    "environmental.animals",
    "environmental.exterior_urban",
    "environmental.human_non_speech",
    "environmental.interior_domestic",
    "environmental.natural_soundscapes_and_water",
    "environmental.other",
    "music",
    "noise",
    "speech",
    "speech.librivox",
    "speech.us_gov",
)


class ResourceManager:
    """Manage external, Hugging Face on-demand, and custom-registered audio datasets."""

    def __init__(self, cache_dir: str | Path | None = None) -> None:
        self._explicit_cache_dir = cache_dir is not None
        resolved_cache = Path(cache_dir) if cache_dir is not None else get_config().cache_dir
        self._cache = CacheManager(resolved_cache)
        self._registry: dict[str, ResourceSpec] = dict(BUILTIN_RESOURCES)
        self._aliases: dict[str, str] = {}
        for spec in BUILTIN_RESOURCES.values():
            for alias in spec.aliases:
                self._aliases[alias] = spec.name
        self._local_paths: dict[str, Path] = {}
        self._file_index_cache: dict[tuple[str, str | None, str | None], builtins.list[Path]] = {}
        self._hub_catalogs: dict[tuple[str, str], HubCatalog] = {}
        self._verified_hub_paths: set[Path] = set()
        self._load_persisted_custom_resources()

    @property
    def cache_dir(self) -> Path:
        return self._cache.cache_dir

    def _effective_hub_cache_dir(self) -> Path | None:
        if self._explicit_cache_dir:
            return self._cache.cache_dir / "hub"
        return get_config().hub_cache_dir

    def _load_persisted_custom_resources(self) -> None:
        for name, record in self._cache.load_custom_registry().items():
            path_str = record.get("path")
            if not path_str:
                continue
            raw_subcats = record.get("subcategories") or {}
            subcats: dict[str, str | tuple[str, ...]] = {
                str(k): tuple(v) if isinstance(v, list) else str(v) for k, v in raw_subcats.items()
            }
            raw_groups = record.get("category_groups") or {}
            groups: dict[str, tuple[str, ...]] = {
                str(k): tuple(str(x) for x in v) for k, v in raw_groups.items()
            }
            spec = ResourceSpec(
                name=name,
                category=str(record.get("category", "noise")),
                description=str(record.get("description", "User-registered local resource")),
                source_url=str(record.get("source_url", "")),
                license=str(record.get("license", "custom")),
                license_url=str(record.get("license_url", "")),
                attribution=str(record.get("attribution", "")),
                download_type="local",
                subcategories=subcats,
                metadata_csv=tuple(record.get("metadata_csv") or ()),
                audio_subdirs=tuple(record.get("audio_subdirs") or ()),
                csv_filename_col=str(record.get("csv_filename_col", "filename")),
                csv_category_col=str(record.get("csv_category_col", "category")),
                category_groups=groups,
            )
            self._registry[name] = spec
            self._local_paths[name] = Path(path_str)

    def has_resource(self, name: str) -> bool:
        """Return True when ``name`` (or alias) is registered in this manager."""
        return name in self._registry or name in self._aliases

    def _resolve_name(self, name: str) -> str:
        if name in self._registry:
            return name
        if name in self._aliases:
            return self._aliases[name]
        raise ResourceNotFoundError(
            f"Unknown resource {name!r}. Available: {sorted(self._registry)}."
        )

    def _maybe_root_dir(self, resolved: str) -> Path | None:
        if resolved in self._local_paths:
            path = self._local_paths[resolved]
            return path if path.exists() else None
        if self._cache.is_resource_cached(resolved):
            return self._cache.get_resource_dir(resolved)
        return None

    def available(self) -> builtins.list[str]:
        """Return available resource IDs and top-level/curated Hub category keys."""
        items: set[str] = set(self._registry.keys())
        items.update(_DEFAULT_HUB_CATEGORY_PREVIEW)
        for cat_obj in self._hub_catalogs.values():
            items.update(cat_obj.categories())
        return sorted(items)

    def list(self, *, downloaded_only: bool = False) -> builtins.list[dict[str, Any]]:
        """List registered resources with availability, category, and license metadata."""
        items: builtins.list[dict[str, Any]] = []
        for name in sorted(self._registry):
            spec = self._registry[name]
            available = self.is_available(name)
            if downloaded_only and not available:
                continue
            if spec.download_type == "huggingface_on_demand":
                cats = self.categories(name)
            else:
                root = self._maybe_root_dir(name)
                cats = discover_available_categories(root, spec)
            items.append(
                {
                    "name": spec.name,
                    "category": spec.category,
                    "categories": cats,
                    "license": spec.license,
                    "source_url": spec.source_url,
                    "download_type": spec.download_type,
                    "available": available,
                    "description": spec.description,
                }
            )
        return items

    def info(self, name: str) -> dict[str, Any]:
        """Return full metadata, discovered categories, and local path details for a resource."""
        if name in self._registry or name in self._aliases:
            resolved = self._resolve_name(name)
            spec = self._registry[resolved]
            data = spec.to_dict()
            data["available"] = self.is_available(resolved)
            if spec.download_type == "huggingface_on_demand":
                cfg = get_config()
                data["hf_repo_id"] = spec.hf_repo_id or cfg.hub_repo_id
                data["hf_revision"] = cfg.hub_revision
                data["local_path"] = str(self._effective_hub_cache_dir() or "huggingface_default")
                data["categories"] = self.categories(resolved)
            else:
                root = self._maybe_root_dir(resolved)
                data["local_path"] = str(root) if root is not None else None
                data["categories"] = discover_available_categories(root, spec)
            return data

        # Allow inspecting a single Hub recording ID or dotted Hub query via info(...)
        if "." not in name and not name.startswith(
            ("esc50", "musan", "environmental", "music", "speech")
        ):
            self._resolve_name(name)
        cat = self.catalog()
        matches = cat.resolve_query(name)
        return {
            "query": name,
            "repo_id": cat.repo_id,
            "revision": cat.revision,
            "count": len(matches),
            "sample_recordings": [m.to_dict() for m in matches[:10]],
        }

    def categories(self, name: str = "noise-resources") -> builtins.list[str]:
        """List available categories for a registered resource or the hosted Hub catalog."""
        resolved = self._resolve_name(name)
        spec = self._registry[resolved]
        if spec.download_type == "huggingface_on_demand":
            cfg = get_config()
            repo_id = spec.hf_repo_id or cfg.hub_repo_id
            key = (repo_id, cfg.hub_revision)
            if key in self._hub_catalogs:
                return self._hub_catalogs[key].categories()
            return builtins.list(_DEFAULT_HUB_CATEGORY_PREVIEW)
        root = self._maybe_root_dir(resolved)
        return discover_available_categories(root, spec)

    def catalog(
        self,
        *,
        repo_id: str | None = None,
        revision: str | None = None,
        refresh: bool = False,
    ) -> HubCatalog:
        """Load and cache the hosted Hugging Face resource catalog without downloading audio."""
        cfg = get_config()
        eff_repo = repo_id or cfg.hub_repo_id
        eff_rev = revision or cfg.hub_revision
        cache_key = (eff_repo, eff_rev)
        if not refresh and cache_key in self._hub_catalogs:
            return self._hub_catalogs[cache_key]

        hub_cache = self._effective_hub_cache_dir()
        last_err: Exception | None = None
        csv_path: Path | None = None
        for meta_file in ("metadata.csv", "metadata/manifest.csv"):
            try:
                csv_path = download_hf_file(
                    eff_repo,
                    meta_file,
                    revision=eff_rev,
                    cache_dir=hub_cache,
                    token=cfg.hub_token,
                    local_files_only=cfg.offline_mode,
                    force_download=refresh,
                )
                break
            except ResourceNotFoundError as exc:
                last_err = exc
                continue

        if csv_path is None:
            raise ResourceNotFoundError(
                f"Could not locate catalog metadata ('metadata.csv' or 'metadata/manifest.csv') "
                f"in {eff_repo}@{eff_rev}: {last_err}"
            )

        parsed = HubCatalog.from_csv_file(csv_path, repo_id=eff_repo, revision=eff_rev)
        self._hub_catalogs[cache_key] = parsed
        return parsed

    def browse(
        self,
        query: str | None = None,
        *,
        dataset: str | None = None,
        taxonomy_main: str | None = None,
        taxonomy_subcategory: str | None = None,
        taxonomy_sound_class: str | None = None,
        tag: str | None = None,
        license_status: str | None = None,
        min_duration: float | None = None,
        max_duration: float | None = None,
        repo_id: str | None = None,
        revision: str | None = None,
    ) -> builtins.list[HubRecording]:
        """Browse or filter Hub catalog metadata without triggering audio downloads."""
        cat = self.catalog(repo_id=repo_id, revision=revision)
        if query is not None:
            return cat.resolve_query(query)
        return cat.filter(
            dataset=dataset,
            taxonomy_main=taxonomy_main,
            taxonomy_subcategory=taxonomy_subcategory,
            taxonomy_sound_class=taxonomy_sound_class,
            tag=tag,
            license_status=license_status,
            min_duration=min_duration,
            max_duration=max_duration,
        )

    def resolve_hub_query(
        self,
        query: str,
        *,
        rng: np.random.Generator | None = None,
        repo_id: str | None = None,
        revision: str | None = None,
    ) -> HubRecording:
        """Deterministically pick one :class:`HubRecording` matching ``query``."""
        cat = self.catalog(repo_id=repo_id, revision=revision)
        matches = cat.resolve_query(query)
        gen = rng if rng is not None else np.random.default_rng()
        return sample_choice(gen, matches)

    def fetch_hub_recording(
        self,
        recording: HubRecording,
        *,
        repo_id: str | None = None,
        revision: str | None = None,
        force: bool = False,
        verify: bool = True,
    ) -> Path:
        """Fetch a single recording file from Hugging Face Hub on demand and verify checksum."""
        cfg = get_config()
        eff_repo = repo_id or cfg.hub_repo_id
        eff_rev = revision or cfg.hub_revision
        hub_cache = self._effective_hub_cache_dir()

        local_path = download_hf_file(
            eff_repo,
            recording.repo_path,
            revision=eff_rev,
            cache_dir=hub_cache,
            token=cfg.hub_token,
            local_files_only=cfg.offline_mode,
            force_download=force,
            expected_sha256=(recording.sha256 if (verify and recording.sha256) else None),
        )
        self._verified_hub_paths.add(local_path)
        return local_path

    def load(
        self,
        source: str | Path | ResourceSelection,
        *,
        rng: np.random.Generator | None = None,
        seed: int | None = None,
        sample_rate: int | None = None,
        mono: bool = False,
        repo_id: str | None = None,
        revision: str | None = None,
    ) -> Audio:
        """Load an audio resource on demand (local path, registered resource, or Hub query).

        Examples:
            ``noise_studio.load("environmental.rain")``
            ``noise_studio.load("music.classical")``
            ``noise_studio.load("speech.librivox")``
            ``noise_studio.load("path/to/local.wav")``
        """
        gen = rng if rng is not None else make_rng(seed)

        if isinstance(source, ResourceSelection):
            if source.files:
                chosen = source.sample_file(rng=gen)
                samples, sr = load_audio(chosen, target_sr=sample_rate, mono=mono)
                return Audio(
                    samples=samples,
                    sample_rate=sr,
                    metadata={
                        "source_path": str(chosen),
                        "resource": source.resource,
                        "category": source.category,
                        "license": source.license,
                        "source_url": source.source_url,
                    },
                )
            if source.recordings:
                rec = source.sample_recording(rng=gen)
                eff_repo = repo_id or source.repo_id or get_config().hub_repo_id
                eff_rev = revision or source.revision or get_config().hub_revision
                local_file = self.fetch_hub_recording(rec, repo_id=eff_repo, revision=eff_rev)
                return self._load_hub_audio(
                    rec,
                    local_file,
                    repo_id=eff_repo,
                    revision=eff_rev,
                    target_sr=sample_rate,
                    mono=mono,
                )
            raise ResourceNotFoundError(
                f"ResourceSelection for {source.resource!r} contains no recordings."
            )

        path_candidate = Path(source)
        if path_candidate.is_file():
            samples, sr = load_audio(path_candidate, target_sr=sample_rate, mono=mono)
            return Audio(
                samples=samples,
                sample_rate=sr,
                metadata={"source_path": str(path_candidate)},
            )

        if isinstance(source, str) and self.has_resource(source):
            resolved = self._resolve_name(source)
            spec = self._registry[resolved]
            if spec.download_type != "huggingface_on_demand":
                chosen = self.sample_file(resolved, rng=gen)
                samples, sr = load_audio(chosen, target_sr=sample_rate, mono=mono)
                return Audio(
                    samples=samples,
                    sample_rate=sr,
                    metadata={
                        "source_path": str(chosen),
                        "resource": resolved,
                        "license": spec.license,
                        "source_url": spec.source_url,
                    },
                )
            source = "environmental"

        query_str = str(source)
        cfg = get_config()
        eff_repo = repo_id or cfg.hub_repo_id
        eff_rev = revision or cfg.hub_revision
        looks_like_local_file = (not query_str.startswith("audio/")) and (
            Path(query_str).suffix.lower()
            in {".wav", ".flac", ".ogg", ".aiff", ".aif", ".au", ".mp3", ".opus", ".aac"}
            or "/" in query_str
            or "\\" in query_str
        )
        if looks_like_local_file:
            raise FileNotFoundError(f"Audio file not found: {source}")
        rec = self.resolve_hub_query(query_str, rng=gen, repo_id=eff_repo, revision=eff_rev)
        local_file = self.fetch_hub_recording(rec, repo_id=eff_repo, revision=eff_rev)
        return self._load_hub_audio(
            rec,
            local_file,
            repo_id=eff_repo,
            revision=eff_rev,
            target_sr=sample_rate,
            mono=mono,
            query=query_str,
        )

    @staticmethod
    def _load_hub_audio(
        rec: HubRecording,
        local_file: Path,
        *,
        repo_id: str,
        revision: str,
        target_sr: int | None,
        mono: bool,
        query: str | None = None,
    ) -> Audio:
        samples, sr = load_audio(local_file, target_sr=target_sr, mono=mono)
        meta: dict[str, Any] = {
            "source_path": str(local_file),
            "recording_id": rec.recording_id,
            "resource_id": rec.recording_id,
            "dataset": rec.dataset,
            "repo_id": repo_id,
            "revision": revision,
            "repo_path": rec.repo_path,
            "taxonomy_main": rec.taxonomy_main,
            "taxonomy_subcategory": rec.taxonomy_subcategory,
            "taxonomy_sound_class": rec.taxonomy_sound_class,
            "sha256": rec.sha256,
            "license_status": rec.license_status,
            "license_file": rec.license_file,
            "source_collection": rec.source_collection,
            "source_relative_path": rec.source_relative_path,
        }
        if query is not None:
            meta["query"] = query
        return Audio(samples=samples, sample_rate=sr, metadata=meta)

    def register_spec(self, spec: ResourceSpec) -> ResourceSpec:
        """Register a custom :class:`ResourceSpec` (e.g., for additional external datasets)."""
        if not spec.name or not spec.name.strip():
            raise ValueError("ResourceSpec.name cannot be empty.")
        self._registry[spec.name] = spec
        for alias in spec.aliases:
            self._aliases[alias] = spec.name
        self._invalidate_index(spec.name)
        return spec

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
        subcategories: dict[str, str | tuple[str, ...]] | None = None,
        metadata_csv: str | tuple[str, ...] | None = None,
        audio_subdirs: str | tuple[str, ...] | None = None,
        csv_filename_col: str = "filename",
        csv_category_col: str = "category",
        category_groups: dict[str, tuple[str, ...]] | None = None,
        persist: bool = True,
    ) -> ResourceSpec:
        """Register a local audio directory or file as a named resource."""
        if not name or not name.strip():
            raise ValueError("Resource name cannot be empty.")
        local_path = Path(path).expanduser().resolve()
        if not local_path.exists():
            raise FileNotFoundError(f"Registered resource path does not exist: {local_path}")

        norm_csv = (metadata_csv,) if isinstance(metadata_csv, str) else tuple(metadata_csv or ())
        norm_audio = (
            (audio_subdirs,) if isinstance(audio_subdirs, str) else tuple(audio_subdirs or ())
        )
        spec = ResourceSpec(
            name=name,
            category=category,
            description=description or f"Local audio resource at {local_path}",
            source_url=source_url,
            license=license,
            attribution=attribution,
            download_type="local",
            subcategories=dict(subcategories or {}),
            metadata_csv=norm_csv,
            audio_subdirs=norm_audio,
            csv_filename_col=csv_filename_col,
            csv_category_col=csv_category_col,
            category_groups=dict(category_groups or {}),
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
                "subcategories": {
                    k: list(v) if isinstance(v, (tuple, list)) else v
                    for k, v in spec.subcategories.items()
                },
                "metadata_csv": list(spec.metadata_csv),
                "audio_subdirs": list(spec.audio_subdirs),
                "csv_filename_col": spec.csv_filename_col,
                "csv_category_col": spec.csv_category_col,
                "category_groups": {k: list(v) for k, v in spec.category_groups.items()},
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
        """Return True when the resource is registered locally, downloaded, or Hub-cached."""
        if name not in self._registry and name not in self._aliases:
            return False
        resolved = self._resolve_name(name)
        if resolved in self._local_paths:
            return self._local_paths[resolved].exists()
        spec = self._registry[resolved]
        if spec.download_type == "huggingface_on_demand":
            cfg = get_config()
            repo_id = spec.hf_repo_id or cfg.hub_repo_id
            return (repo_id, cfg.hub_revision) in self._hub_catalogs
        return self._cache.is_resource_cached(resolved)

    def get_root_dir(self, name: str) -> Path:
        """Return the local directory containing files for ``name``."""
        resolved = self._resolve_name(name)
        if resolved in self._local_paths:
            return self._local_paths[resolved]
        res_dir = self._cache.get_resource_dir(resolved)
        if not self._cache.is_resource_cached(resolved):
            raise ResourceNotFoundError(
                f"Resource {resolved!r} is not downloaded. Call noise_studio.resources.download({resolved!r}) "
                f"or register a local directory with noise_studio.resources.register({resolved!r}, path)."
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
        """Download and cache a registered resource dataset (or Hub catalog metadata)."""
        resolved = self._resolve_name(name)
        spec = self._registry[resolved]

        if spec.download_type == "huggingface_on_demand":
            cfg = get_config()
            repo_id = spec.hf_repo_id or cfg.hub_repo_id
            self.catalog(repo_id=repo_id, revision=cfg.hub_revision, refresh=force)
            hub_dir = self._effective_hub_cache_dir()
            return hub_dir if hub_dir is not None else self._cache.cache_dir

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

    def install(
        self,
        target: str,
        *,
        revision: str | None = None,
        force: bool = False,
        verify: bool = True,
        limit: int | None = None,
    ) -> Path | builtins.list[Path]:
        """Install a named archive dataset OR individual Hub recordings matching ``target``.

        For hosted ``noise-resources``, pass a recording ID (e.g. ``'1-100032-A-0'``) or
        category query (e.g. ``'environmental.rain'``). Refuses to bulk-download all 4,016
        files when called with ``'noise-resources'`` alone.
        """
        if self.has_resource(target):
            resolved = self._resolve_name(target)
            spec = self._registry[resolved]
            if spec.download_type == "huggingface_on_demand":
                raise ResourceDownloadError(
                    "Refusing to bulk-download the entire 'AlazarW/noise-resources' repository. "
                    "Pass a specific recording ID or category query (e.g. install('environmental.rain')) "
                    "or let noise_studio.load(...) retrieve recordings on demand."
                )
            return self.download(resolved, force=force, verify=verify)

        cfg = get_config()
        eff_rev = revision or cfg.hub_revision
        cat = self.catalog(repo_id=cfg.hub_repo_id, revision=eff_rev)
        matches = cat.resolve_query(target)
        if limit is not None:
            matches = matches[: max(0, int(limit))]
        return [
            self.fetch_hub_recording(
                rec, repo_id=cfg.hub_repo_id, revision=eff_rev, force=force, verify=verify
            )
            for rec in matches
        ]

    def remove(self, target: str | None = None) -> int:
        """Remove a cached resource, custom registration, or Hub cache."""
        if target is None:
            freed = self.clear_cache(None)
            hub_dir = self._effective_hub_cache_dir()
            if hub_dir is not None and hub_dir.exists():
                freed += sum(p.stat().st_size for p in hub_dir.rglob("*") if p.is_file())
                shutil.rmtree(hub_dir)
            self._hub_catalogs.clear()
            self._verified_hub_paths.clear()
            return freed

        if target in self._registry and target not in BUILTIN_RESOURCES:
            self.unregister(target)
            return 0

        if self.has_resource(target):
            resolved = self._resolve_name(target)
            spec = self._registry[resolved]
            if spec.download_type == "huggingface_on_demand":
                self._hub_catalogs.clear()
                self._verified_hub_paths.clear()
                hub_dir = self._effective_hub_cache_dir()
                if hub_dir is not None and hub_dir.exists():
                    freed = sum(p.stat().st_size for p in hub_dir.rglob("*") if p.is_file())
                    shutil.rmtree(hub_dir)
                    return freed
                return 0
            return self.clear_cache(resolved)

        raise ResourceNotFoundError(f"Cannot remove unknown resource {target!r}.")

    def get_files(
        self,
        name: str,
        *,
        category: str | None = None,
        filename: str | None = None,
    ) -> builtins.list[Path]:
        """Return sorted list of local audio files for ``name``, strictly filtered."""
        resolved = self._resolve_name(name)
        spec = self._registry[resolved]
        if spec.download_type == "huggingface_on_demand":
            raise ResourceNotFoundError(
                f"Resource {resolved!r} uses on-demand Hugging Face retrieval; "
                "use noise_studio.resources.get(resolved, category=...) or noise_studio.load(...) instead of get_files()."
            )
        cache_key = (resolved, category, filename)
        if cache_key in self._file_index_cache:
            return self._file_index_cache[cache_key]

        root = self.get_root_dir(resolved)
        files = resolve_category_files(root, spec, category)

        if filename is not None:
            norm_target = filename.replace("\\", "/").lstrip("/")
            matched = [
                p for p in files if p.name == filename or p.as_posix().endswith("/" + norm_target)
            ]
            if not matched:
                raise ResourceNotFoundError(
                    f"No recording matching filename {filename!r} in resource {resolved!r} "
                    f"(category={category!r})."
                )
            files = matched

        if not files:
            raise ResourceNotFoundError(
                f"No audio files found for resource {resolved!r} (category={category!r}) under {root}."
            )
        self._file_index_cache[cache_key] = files
        return files

    def get(
        self,
        name: str,
        *,
        category: str | None = None,
        filename: str | None = None,
        repo_id: str | None = None,
        revision: str | None = None,
    ) -> ResourceSelection:
        """Resolve a registered dataset (local or Hub) into a :class:`ResourceSelection`."""
        if self.has_resource(name):
            resolved = self._resolve_name(name)
            spec = self._registry[resolved]
            if spec.download_type == "huggingface_on_demand":
                cfg = get_config()
                eff_repo = repo_id or spec.hf_repo_id or cfg.hub_repo_id
                eff_rev = revision or cfg.hub_revision
                cat = self.catalog(repo_id=eff_repo, revision=eff_rev)
                if filename is not None:
                    matches = cat.resolve_query(filename)
                elif category is not None:
                    matches = cat.resolve_query(category)
                else:
                    matches = builtins.list(cat.recordings)
                return ResourceSelection(
                    resource=resolved,
                    category=category,
                    filename=filename,
                    recordings=tuple(matches),
                    license=spec.license,
                    source_url=spec.source_url,
                    repo_id=eff_repo,
                    revision=eff_rev,
                )

            files = self.get_files(resolved, category=category, filename=filename)
            return ResourceSelection(
                resource=resolved,
                category=category,
                filename=filename,
                files=tuple(files),
                license=spec.license,
                source_url=spec.source_url,
            )

        # Also support direct Hub query e.g. resources.get("environmental.rain")
        cfg = get_config()
        eff_repo = repo_id or cfg.hub_repo_id
        eff_rev = revision or cfg.hub_revision
        cat = self.catalog(repo_id=eff_repo, revision=eff_rev)
        matches = cat.resolve_query(name)
        return ResourceSelection(
            resource="noise-resources",
            category=name,
            filename=filename,
            recordings=tuple(matches),
            license="Mixed (see metadata)",
            source_url=f"https://huggingface.co/datasets/{eff_repo}",
            repo_id=eff_repo,
            revision=eff_rev,
        )

    def sample_file(
        self,
        name: str,
        *,
        category: str | None = None,
        filename: str | None = None,
        rng: np.random.Generator | None = None,
    ) -> Path:
        """Sample a random local audio file path from ``name``."""
        files = self.get_files(name, category=category, filename=filename)
        gen = rng if rng is not None else np.random.default_rng()
        return sample_choice(gen, files)

    def status(self) -> dict[str, Any]:
        """Return comprehensive resource manager, Hub cache, and local cache status."""
        cfg = get_config()
        hub_cache = self._effective_hub_cache_dir()
        hub_stats: dict[str, Any] = {
            "cache_dir": str(hub_cache) if hub_cache else "huggingface_default"
        }
        if hub_cache is not None and hub_cache.exists():
            files = [p for p in hub_cache.rglob("*") if p.is_file()]
            hub_stats["total_files"] = len(files)
            hub_stats["total_bytes"] = sum(p.stat().st_size for p in files)
        else:
            try:
                from huggingface_hub import scan_cache_dir

                info = scan_cache_dir(hub_cache)
                matching = [r for r in info.repos if r.repo_id == cfg.hub_repo_id]
                hub_stats["total_bytes"] = sum(r.size_on_disk for r in matching)
                hub_stats["total_files"] = sum(r.nb_files for r in matching)
            except Exception:
                hub_stats["total_bytes"] = 0
                hub_stats["total_files"] = 0

        return {
            "hub_repo_id": cfg.hub_repo_id,
            "hub_revision": cfg.hub_revision,
            "offline_mode": cfg.offline_mode,
            "catalog_loaded": (cfg.hub_repo_id, cfg.hub_revision) in self._hub_catalogs,
            "hub_cache": hub_stats,
            "local_cache": self._cache.cache_info(),
            "custom_resources": sorted(self._local_paths.keys()),
        }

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
