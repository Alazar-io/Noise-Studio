"""Resource specification and built-in dataset registry for NOISE."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# Verified 50 class names from ESC-50 (meta/esc50.csv)
ESC50_CLASSES: tuple[str, ...] = (
    "dog",
    "rooster",
    "pig",
    "cow",
    "frog",
    "cat",
    "hen",
    "insects",
    "sheep",
    "crow",
    "rain",
    "sea_waves",
    "crackling_fire",
    "crickets",
    "chirping_birds",
    "water_drops",
    "wind",
    "pouring_water",
    "toilet_flush",
    "thunderstorm",
    "crying_baby",
    "sneezing",
    "clapping",
    "breathing",
    "coughing",
    "footsteps",
    "laughing",
    "brushing_teeth",
    "snoring",
    "drinking_sipping",
    "door_wood_knock",
    "mouse_click",
    "keyboard_typing",
    "door_wood_creaks",
    "can_opening",
    "washing_machine",
    "vacuum_cleaner",
    "clock_alarm",
    "clock_tick",
    "glass_breaking",
    "helicopter",
    "chainsaw",
    "siren",
    "car_horn",
    "engine",
    "train",
    "church_bells",
    "airplane",
    "fireworks",
    "hand_saw",
)

ESC50_CATEGORY_GROUPS: dict[str, tuple[str, ...]] = {
    "environmental": ESC50_CLASSES,
    "noise": ESC50_CLASSES,
    "animals": (
        "dog",
        "rooster",
        "pig",
        "cow",
        "frog",
        "cat",
        "hen",
        "insects",
        "sheep",
        "crow",
    ),
    "natural": (
        "rain",
        "sea_waves",
        "crackling_fire",
        "crickets",
        "chirping_birds",
        "water_drops",
        "wind",
        "pouring_water",
        "thunderstorm",
    ),
    "water": ("rain", "sea_waves", "water_drops", "pouring_water"),
    "weather": ("rain", "wind", "thunderstorm"),
    "traffic": ("car_horn", "engine", "siren", "train"),
    "vehicles": ("car_horn", "engine", "siren", "train", "airplane", "helicopter"),
    "indoor": (
        "door_wood_knock",
        "mouse_click",
        "keyboard_typing",
        "door_wood_creaks",
        "can_opening",
        "washing_machine",
        "vacuum_cleaner",
        "clock_alarm",
        "clock_tick",
        "glass_breaking",
        "toilet_flush",
    ),
    "household": (
        "door_wood_knock",
        "mouse_click",
        "keyboard_typing",
        "door_wood_creaks",
        "can_opening",
        "washing_machine",
        "vacuum_cleaner",
        "clock_alarm",
        "clock_tick",
        "glass_breaking",
        "toilet_flush",
    ),
    "human_activity": (
        "crying_baby",
        "sneezing",
        "clapping",
        "breathing",
        "coughing",
        "footsteps",
        "laughing",
        "brushing_teeth",
        "snoring",
        "drinking_sipping",
    ),
    "urban": (
        "helicopter",
        "chainsaw",
        "siren",
        "car_horn",
        "engine",
        "train",
        "church_bells",
        "airplane",
        "fireworks",
        "hand_saw",
    ),
}


@dataclass(frozen=True)
class ResourceSpec:
    """Metadata, provenance, and category layout record for an audio resource dataset."""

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
    subcategories: dict[str, str | tuple[str, ...]] = field(default_factory=dict)
    metadata_csv: tuple[str, ...] = ()
    audio_subdirs: tuple[str, ...] = ()
    csv_filename_col: str = "filename"
    csv_category_col: str = "category"
    category_groups: dict[str, tuple[str, ...]] = field(default_factory=dict)
    aliases: tuple[str, ...] = ()
    notes: str = ""

    def to_dict(self) -> dict[str, Any]:
        subcats = {
            k: list(v) if isinstance(v, (tuple, list)) else v
            for k, v in self.subcategories.items()
        }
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
            "subcategories": subcats,
            "metadata_csv": list(self.metadata_csv),
            "audio_subdirs": list(self.audio_subdirs),
            "csv_filename_col": self.csv_filename_col,
            "csv_category_col": self.csv_category_col,
            "category_groups": {k: list(v) for k, v in self.category_groups.items()},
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
        subcategories={
            "noise": ("musan/noise", "noise"),
            "environmental": ("musan/noise", "noise"),
            "free-sound": ("musan/noise/free-sound", "noise/free-sound"),
            "freesound": ("musan/noise/free-sound", "noise/free-sound"),
            "sound-bible": ("musan/noise/sound-bible", "noise/sound-bible"),
            "soundbible": ("musan/noise/sound-bible", "noise/sound-bible"),
            "speech": ("musan/speech", "speech"),
            "music": ("musan/music", "music"),
        },
        notes=(
            "Large archive (~11 GB). Downloaded only when explicitly requested. "
            "Includes per-directory LICENSE and ANNOTATIONS files; environmental noise "
            "is under noise/free-sound and noise/sound-bible."
        ),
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
            "rir": ("RIRS_NOISES/simulated_rirs", "simulated_rirs"),
            "real_rir": ("RIRS_NOISES/real_rirs_isotropic_noises", "real_rirs_isotropic_noises"),
            "noise": ("RIRS_NOISES/pointsource_noises", "pointsource_noises"),
            "environmental": ("RIRS_NOISES/pointsource_noises", "pointsource_noises"),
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
        subcategories={
            "noise": ("ESC-50-master/audio", "audio"),
            "environmental": ("ESC-50-master/audio", "audio"),
        },
        metadata_csv=("ESC-50-master/meta/esc50.csv", "meta/esc50.csv"),
        audio_subdirs=("ESC-50-master/audio", "audio"),
        csv_filename_col="filename",
        csv_category_col="category",
        category_groups=ESC50_CATEGORY_GROUPS,
        aliases=("esc-50",),
        notes=(
            "Non-commercial license (CC BY-NC 3.0). Verify license compatibility for commercial use. "
            "Supports all 50 native ESC-50 classes plus semantic groups such as rain, wind, water, "
            "traffic, vehicles, indoor, household, human_activity, urban, and animals."
        ),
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
        subcategories={"speech": ("LibriSpeech/dev-clean", "dev-clean")},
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
        notes="Requires manual download after accepting CHiME challenge terms; register local path via noise_studio.resources.register().",
    ),
    "noise-resources": ResourceSpec(
        name="noise-resources",
        category="mixed",
        description=(
            "Centralized NOISE Hugging Face repository (4,016 recordings from MUSAN and ESC-50) "
            "retrieved individually on demand."
        ),
        source_url="https://huggingface.co/datasets/AlazarW/noise-resources",
        license="Mixed (see per-recording license_status and licenses/ in repo)",
        attribution="Curated from MUSAN (OpenSLR 17, CC-BY-4.0) and ESC-50 (CC-BY-NC-3.0).",
        download_type="huggingface_on_demand",
        hf_repo_id="AlazarW/noise-resources",
        aliases=("AlazarW/noise-resources", "hub", "noise_resources"),
        notes=(
            "Individual recordings are downloaded lazily on demand via hf_hub_download() "
            "using metadata.csv / metadata/manifest.csv; never downloads all 4,016 files automatically."
        ),
    ),
}
