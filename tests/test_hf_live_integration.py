"""Live Hugging Face integration tests against AlazarW/noise-resources.

These tests stream only tiny individual recordings (5 files total) into a temporary cache
directory and never download the full repository. Exclude with ``pytest -m "not integration"``.
"""

from __future__ import annotations

import time
from collections import Counter
from pathlib import Path

import numpy as np
import pytest

import noise_studio
from noise_studio.core.audio import Audio
from noise_studio.core.config import NoiseConfig, get_config, set_config
from noise_studio.core.pipeline import Compose
from noise_studio.exceptions import ResourceDownloadError, ResourceNotFoundError


def _make_speech_target(duration_sec: float = 6.0, sr: int = 16000) -> Audio:
    t = np.arange(int(round(duration_sec * sr)), dtype=np.float32) / float(sr)
    sig = 0.5 * np.sin(2.0 * np.pi * 150.0 * t) + 0.3 * np.sin(2.0 * np.pi * 300.0 * t)
    env = 0.65 + 0.35 * np.sin(2.0 * np.pi * 2.5 * t)
    return Audio(
        samples=(0.3 * sig * env).astype(np.float32), sample_rate=sr, transcript="clean ref"
    )


@pytest.mark.integration
def test_live_hub_metadata_and_end_to_end_workflows(tmp_path: Path) -> None:
    prev_cfg = get_config()
    hub_cache = tmp_path / "hf_cache"
    rm_cache = tmp_path / "rm_cache"
    out_dir = tmp_path / "e2e_outputs"
    out_dir.mkdir(parents=True, exist_ok=True)

    set_config(NoiseConfig(cache_dir=rm_cache, hub_cache_dir=hub_cache, offline_mode=False))
    from noise_studio.resources.manager import resources

    resources._hub_catalogs.clear()
    try:
        # 1. Exact published metadata inventory (4,016 rows = 2,016 MUSAN + 2,000 ESC-50)
        cat = resources.catalog()
        assert len(cat) == 4016
        ds_counts = Counter(r.dataset for r in cat.recordings)
        assert ds_counts["MUSAN"] == 2016
        assert ds_counts["ESC-50"] == 2000
        assert cat.validate(strict=True)["valid"] is True

        # Nonexistent recording/genre does not resolve
        with pytest.raises(ResourceNotFoundError):
            cat.resolve_query("music.nonexistent_genre")
        with pytest.raises(ResourceNotFoundError):
            cat.resolve_query("environmental.crowd_invented")

        # 2. On-demand streaming + cache reuse timing
        t0 = time.perf_counter()
        rain = noise_studio.load("environmental.rain", seed=2026)
        cold_sec = time.perf_counter() - t0
        assert rain.num_samples > 0
        assert np.all(np.isfinite(rain.samples))

        t1 = time.perf_counter()
        rain_hit = noise_studio.load("environmental.rain", seed=2026)
        warm_sec = time.perf_counter() - t1
        assert np.allclose(rain.samples, rain_hit.samples)
        assert warm_sec < cold_sec or warm_sec < 0.2

        # Offline mode succeeds for cached rain, fails clearly for uncached siren
        set_config(NoiseConfig(cache_dir=rm_cache, hub_cache_dir=hub_cache, offline_mode=True))
        rain_off = noise_studio.load("environmental.rain", seed=2026)
        assert np.allclose(rain.samples, rain_off.samples)
        with pytest.raises((ResourceNotFoundError, ResourceDownloadError)):
            noise_studio.load("environmental.siren", seed=2026)

        set_config(NoiseConfig(cache_dir=rm_cache, hub_cache_dir=hub_cache, offline_mode=False))

        # 3. Workflow A: Single ESC-50 environmental source looped over 6s target + save + reload
        target = _make_speech_target(duration_sec=6.0, sr=16000)
        wf_a = noise_studio.add_noise(
            audio=target,
            noise="environmental.rain",
            snr_db=10.0,
            loop=True,
            loop_mode="crossfade",
            seed=2026,
        )
        saved_a = wf_a.save(out_dir / "wf_a_rain.wav")
        reloaded_a = Audio.load(saved_a)
        assert reloaded_a.num_samples == target.num_samples
        assert np.all(np.isfinite(reloaded_a.samples))
        assert wf_a.history[-1]["params"]["dataset"] == "ESC-50"

        # 4. Workflow B: MUSAN music gain-based mix
        wf_b = noise_studio.mix(
            audio=target,
            sources=[{"source": "music.classical", "gain_db": -18.0, "loop": True}],
            clipping="limit",
            seed=2026,
        )
        assert wf_b.num_samples == target.num_samples
        assert wf_b.peak() <= 0.99
        assert wf_b.history[-1]["params"]["sources"][0]["dataset"] == "MUSAN"

        # 5. Workflow C: Multi-source mixture (ESC-50 rain + ESC-50 wind + MUSAN noise.other)
        wf_c = noise_studio.mix(
            audio=target,
            sources=[
                {"source": "environmental.rain", "snr_db": 12.0, "loop": True},
                {"source": "environmental.wind", "snr_db": 16.0, "loop": True},
                {"source": "environmental.other", "gain_db": -20.0, "loop": True},
            ],
            clipping="limit",
            seed=2026,
        )
        assert wf_c.num_samples == target.num_samples
        assert len(wf_c.history[-1]["params"]["sources"]) == 3

        # 6. Workflow D: Synthetic reproducible SNR mix
        wf_d1 = noise_studio.add_noise(target, noise="pink", snr_db=8.0, clipping="none", seed=123)
        wf_d2 = noise_studio.add_noise(target, noise="pink", snr_db=8.0, clipping="none", seed=123)
        assert np.allclose(wf_d1.samples, wf_d2.samples)

        # 7. Workflow E: Real MUSAN background speech babble (2 speakers)
        babble = noise_studio.generate_babble(
            speakers=2,
            duration=6.0,
            sample_rate=16000,
            resource="speech",
            rms_level=0.06,
            seed=2026,
        )
        wf_e = noise_studio.mix(target, sources=[{"source": babble, "snr_db": 10.0}], seed=2026)
        assert wf_e.num_samples == target.num_samples
        assert len(babble.metadata["speakers"]) == 2

        # 8. Workflow F: Combined pipeline + channel degradation + transcript intact
        pipe = Compose(
            [
                noise_studio.MixSources(
                    [
                        {"source": "environmental.rain", "snr_db": 15.0},
                        {"source": "music.classical", "gain_db": -20.0},
                    ]
                ),
                noise_studio.TelephoneBand(),
            ],
            seed=2026,
        )
        wf_f = pipe(target)
        assert wf_f.num_samples == target.num_samples
        assert wf_f.transcript == "clean ref"
        assert wf_f.transcript_valid is True

        # Confirm only the targeted small files were cached (zero full-repo snapshot!)
        cached_wavs = list(hub_cache.rglob("*.wav")) + list(hub_cache.rglob("blobs/*"))
        assert len(cached_wavs) <= 25
    finally:
        resources._hub_catalogs.clear()
        set_config(prev_cfg)
