"""Manifest generation for indexed audio resources."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from noise_studio.resources.validation import scan_audio_files
from noise_studio.utils.audio_io import get_audio_info


def build_resource_manifest(
    resource_dir: str | Path,
    *,
    resource_name: str,
    output_path: str | Path | None = None,
    include_audio_info: bool = True,
) -> list[dict[str, Any]]:
    """Scan a resource directory and build JSONL manifest entries."""
    root = Path(resource_dir)
    files = scan_audio_files(root)
    entries: list[dict[str, Any]] = []

    for fpath in files:
        rel = fpath.relative_to(root) if root.is_dir() else Path(fpath.name)
        entry: dict[str, Any] = {
            "resource": resource_name,
            "path": str(fpath),
            "relative_path": rel.as_posix(),
        }
        if include_audio_info:
            try:
                info = get_audio_info(fpath)
                entry["sample_rate"] = info["sample_rate"]
                entry["num_channels"] = info["num_channels"]
                entry["duration"] = round(float(info["duration"]), 6)
            except Exception as exc:
                entry["error"] = str(exc)
        entries.append(entry)

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        with out.open("w", encoding="utf-8") as fh:
            for item in entries:
                fh.write(json.dumps(item) + "\n")

    return entries
