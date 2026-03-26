"""Default configuration values and parameter ranges."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Optional


@dataclass
class AudioParams:
    sample_rate: int = 22050
    hop_length: int = 512
    onset_delta: float = 0.06
    fmin: float = 2000.0
    fmax: float = 10000.0
    n_mels: int = 64
    onset_wait: int = 10
    min_sharpness: float = 5.0
    min_peak_db: float = -22.0
    min_onset_neighbors: int = 2
    onset_neighbor_window: float = 5.0


@dataclass
class RallyParams:
    max_shot_gap: float = 3.0
    min_shots: int = 3
    pre_padding: float = 3.0
    post_padding: float = 3.0
    min_rally_duration: float = 2.0  # minimum seconds for a valid rally
    density_window: float = 3.0     # window (±seconds) for onset density computation
    min_density: int = 2            # minimum onsets in density window to be "active"
    region_merge_gap: float = 2.0   # merge density regions within this gap (seconds)
    # Motion-primary detection
    use_motion_primary: bool = False          # False = audio-primary, True = motion-primary
    motion_threshold_factor: float = 0.8      # adaptive threshold: median + factor * MAD
    motion_min_region_duration: float = 2.0   # min motion region duration (seconds)
    motion_region_merge_gap: float = 4.0      # merge motion regions within this gap (seconds)
    motion_min_active_fraction: float = 0.25  # min fraction of time above threshold in region
    # Temporal validation (physical plausibility)
    min_avg_shot_gap: float = 0.8    # fastest exchange ~0.8s (net kills)
    max_avg_shot_gap: float = 4.0    # slowest rally pace ~4s (defensive clears)
    min_duration_per_shot: float = 0.5  # rally_duration / shot_count >= 0.5s


@dataclass
class VideoParams:
    crf: int = 23
    audio_bitrate: str = "128k"
    preset: str = "medium"
    resolution: Optional[str] = None  # None = keep original, "1280:720" = 720p


@dataclass
class TrackNetParams:
    enabled: bool = False
    models_dir: str = "models"
    batch_size: int = 8
    use_inpaintnet: bool = True
    eval_mode: str = "weight"         # 'weight' (accurate) or 'nonoverlap' (fast)
    onset_merge_distance: float = 0.3  # fuse audio+tracknet hits within this window (sec)


@dataclass
class PipelineParams:
    audio: AudioParams = field(default_factory=AudioParams)
    rally: RallyParams = field(default_factory=RallyParams)
    video: VideoParams = field(default_factory=VideoParams)
    tracknet: TrackNetParams = field(default_factory=TrackNetParams)


VIDEO_EXTENSIONS = (".mp4", ".mov", ".m4v", ".avi", ".mkv")
