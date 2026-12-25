"""Tests for the offline DatasetGenerator, manifests, and resume support."""

from __future__ import annotations

import json
from pathlib import Path

import noise_studio
from noise_studio.datasets import DatasetGenerator, DatasetManifest


def test_dataset_generator_from_directory_and_resume(
    temp_audio_dir: Path, tmp_path: Path
) -> None:
    pipeline = noise_studio.Compose(
        [
            noise_studio.AddNoise(snr=(8, 15), noise_type="pink"),
            noise_studio.Volume(min_gain=-3, max_gain=3),
        ],
        seed=77,
    )
    out_dir = tmp_path / "augmented_ds"
    gen = DatasetGenerator(pipeline, out_dir, seed=2026, num_copies=2, resume=True)
    summary = gen.generate(temp_audio_dir)

    assert summary.total_attempted == 6
    assert summary.completed == 6
    assert summary.failed == 0
    assert summary.skipped_resumed == 0

    entries = DatasetManifest(summary.manifest_path).read_all()
    assert len(entries) == 6
    assert all(e.status == "completed" for e in entries)
    assert all(e.transcript_valid for e in entries)
    assert {e.transcript for e in entries} == {"utterance 0", "utterance 1", "utterance 2"}
    assert all(Path(e.output_path).is_file() for e in entries if e.output_path)

    # Re-running with resume=True skips all 6 already completed items
    summary_resumed = gen.generate(temp_audio_dir)
    assert summary_resumed.total_attempted == 0
    assert summary_resumed.skipped_resumed == 6


def test_dataset_generator_partial_resume_matches_full_run(
    temp_audio_dir: Path, tmp_path: Path
) -> None:
    pipeline = noise_studio.Compose([noise_studio.AddNoise(snr=10.0, noise_type="white")])

    full_dir = tmp_path / "full"
    DatasetGenerator(pipeline, full_dir, seed=55, num_copies=1).generate(temp_audio_dir)
    full_entries = DatasetManifest(full_dir / "manifest.jsonl").read_all()

    # Simulate partial run: run once, truncate last entry & delete last output file, then resume
    part_dir = tmp_path / "partial"
    DatasetGenerator(pipeline, part_dir, seed=55, num_copies=1).generate(temp_audio_dir)
    manifest_file = part_dir / "manifest.jsonl"
    lines = manifest_file.read_text(encoding="utf-8").splitlines()
    last_entry = json.loads(lines[-1])
    Path(last_entry["output_path"]).unlink()
    manifest_file.write_text("\n".join(lines[:-1]) + "\n", encoding="utf-8")

    resumed_summary = DatasetGenerator(pipeline, part_dir, seed=55, num_copies=1, resume=True).generate(
        temp_audio_dir
    )
    assert resumed_summary.skipped_resumed == 2
    assert resumed_summary.completed == 1

    part_entries = DatasetManifest(manifest_file).read_all()
    assert len(part_entries) == 3
    assert [e.seed for e in part_entries] == [e.seed for e in full_entries]
    # Verify regenerated audio matches uninterrupted full run bit-for-bit
    a_full, _ = noise_studio.load_audio(full_entries[-1].output_path)
    a_part, _ = noise_studio.load_audio(part_entries[-1].output_path)
    assert (a_full == a_part).all()


def test_dataset_generator_error_isolation_and_manifest_input(
    temp_audio_dir: Path, tmp_path: Path
) -> None:
    manifest_in = tmp_path / "input.jsonl"
    clips = sorted(temp_audio_dir.glob("*.wav"))
    rows = [
        {"recording_id": "ok_1", "audio_path": str(clips[0]), "transcript": "first"},
        {"recording_id": "missing_1", "audio_path": str(tmp_path / "missing.wav"), "transcript": "bad"},
    ]
    manifest_in.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")

    out_dir = tmp_path / "out_manifest"
    summary = DatasetGenerator(noise_studio.Volume(min_gain=0, max_gain=0), out_dir, fail_fast=False).generate(
        manifest_in
    )
    assert summary.completed == 1
    assert summary.failed == 1
    entries = DatasetManifest(summary.manifest_path).read_all()
    assert entries[0].status == "completed"
    assert entries[1].status == "failed"
    assert entries[1].error is not None
