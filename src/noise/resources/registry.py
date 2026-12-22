"""Resource specification and built-in dataset registry for NOISE."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any


@dataclass(frozen=True)
class ResourceSpec:
    """Metadata and provenance record for an audio resource dataset."""

    name: str
    category: str
    description: str
    source_url: str
    license: str
    license_url: str = ""
    attribution: str = ""
    download_type: str = "archive"  # "archive", "http", "huggingface", "local", "manual"
    urls: tuple[str, ...] = ()
    sha256: dict[str, str] = field(default_factory=dict)
    hf_repo_id: str | None = None
    subcategories: dict[str, str] = field(default_factory=dict)
    aliases: tuple[str, ...] = ()
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "category": self.category,
            "description": self.description,
            "source_url": self.source_url,
            "license": self.license,
            "license_url": self.license_url,
            "attribution": self.attribution,
            "download_type": self.download_type,
            "urls": list(self.urls),
            "sha256": dict(self.sha256),
            "hf_repo_id": self.hf_repo_id,
            "subcategories": dict(self.subcategories),
            "aliases": list(self.aliases),
            "notes": self.notes,
        }


BUILTIN_RESOURCES: dict[str, ResourceSpec] = {
    "musan": ResourceSpec(
        name="musan",
        category="mixed",
        description="MUSAN corpus of speech, music, and environmental noise (OpenSLR 17).",
        source_url="https://www.openslr.org/17/",
        license="CC-BY-4.0",
        license_url="https://creativecommons.org/licenses/by/4.0/",
        attribution="Snyder, D., Chen, G., & Povey, D. (2015). MUSAN: A Music, Speech, and Noise Corpus.",
        download_type="archive",
        urls=("https://www.openslr.org/resources/17/musan.tar.gz",),
        subcategories={"noise": "noise", "speech": "speech", "music": "music"},
        notes="Large archive (~11 GB). Downloaded only when explicitly requested.",
    ),
    "rir": ResourceSpec(
        name="rir",
        category="rir",
        description="Room Impulse Response and Noise Database (OpenSLR 28).",
        source_url="https://www.openslr.org/28/",
        license="Apache-2.0",
        license_url="https://www.apache.org/licenses/LICENSE-2.0",
        attribution="Ko, T., Peddinti, V., Povey, D., Seltzer, M. L., & Khudanpur, S. (2017). A study on data augmentation of reverberant speech for robust speech recognition.",
        download_type="archive",
        urls=("https://www.openslr.org/resources/28/rirs_noises.zip",),
        subcategories={
            "rir": "RIRS_NOISES/simulated_rirs",
            "real_rir": "RIRS_NOISES/real_rirs_isotropic_noises",
            "noise": "RIRS_NOISES/pointsource_noises",
        },
        aliases=("rirs_noises", "openslr28"),
        notes="Contains simulated RIRs, real RIRs, and point-source noises.",
    ),
    "esc50": ResourceSpec(
        name="esc50",
        category="noise",
        description="ESC-50: Dataset for Environmental Sound Classification (50 classes, 2000 clips).",
        source_url="https://github.com/karolpiczak/ESC-50",
        license="CC-BY-NC-3.0",
        license_url="https://creativecommons.org/licenses/by-nc/3.0/",
        attribution="Piczak, K. J. (2015). ESC: Dataset for Environmental Sound Classification.",
        download_type="archive",
        urls=("https://github.com/karolpiczak/ESC-50/archive/refs/heads/master.zip",),
        subcategories={"noise": "ESC-50-master/audio"},
        notes="Non-commercial license (CC BY-NC 3.0). Verify license compatibility for commercial use.",
    ),
    "librispeech_dev_clean": ResourceSpec(
        name="librispeech_dev_clean",
        category="speech",
        description="LibriSpeech ASR corpus dev-clean subset (OpenSLR 12).",
        source_url="https://www.openslr.org/12/",
        license="CC-BY-4.0",
        license_url="https://creativecommons.org/licenses/by/4.0/",
        attribution="Panayotov, V., Chen, G., Povey, D., & Khudanpur, S. (2015). LibriSpeech: an ASR corpus based on public domain audio books.",
        download_type="archive",
        urls=("https://www.openslr.org/resources/12/dev-clean.tar.gz",),
        subcategories={"speech": "LibriSpeech/dev-clean"},
        aliases=("librispeech",),
    ),
    "chime3_noise": ResourceSpec(
        name="chime3_noise",
        category="noise",
        description="CHiME-3 real and simulated noisy environment recordings.",
        source_url="https://spandh.dcs.shef.ac.uk/chime_challenge/chime2015/data.html",
        license="CHiME-3 Non-Commercial / Challenge Terms",
        attribution="Barker, J., Marxer, R., Vincent, E., & Watanabe, S. (2015). The third CHiME Speech Separation and Recognition Challenge.",
        download_type="manual",
        notes="Requires manual download after accepting CHiME challenge terms; register local path via noise.resources.register().",
    ),
}
