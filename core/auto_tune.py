"""Auto-tune audio detection parameters from user feedback.

After the user labels rallies as 'complete' or 'incomplete', this module
analyzes the audio features of each group and adjusts AudioParams to
better capture complete rallies while filtering incomplete ones.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import List

import numpy as np

from config import AudioParams
from core.rally_segmenter import Rally


@dataclass
class RallyFeatures:
    """Audio features computed for a specific rally."""
    rally_index: int
    duration: float
    shot_count: int
    onset_rate: float         # shots per second
    max_internal_gap: float
    mean_peak_db: float       # average loudness of onsets in this rally
    mean_crest_factor: float  # average sharpness of onsets


def extract_rally_features(rally: Rally, rally_index: int,
                           y: np.ndarray, sr: int,
                           hop_length: int = 512) -> RallyFeatures:
    """Compute audio features for a specific rally from raw audio.

    Measures the loudness and sharpness of audio at each shot time
    within the rally to characterize what 'good' vs 'bad' rallies sound like.
    """
    duration = rally.end_time - rally.start_time
    onset_rate = rally.shot_count / max(duration, 0.1)

    peak_dbs = []
    crest_factors = []

    for t in rally.shot_times:
        sample_idx = int(t * sr)
        # 50ms peak window
        peak_half = int(0.025 * sr)
        peak_start = max(0, sample_idx - peak_half)
        peak_end = min(len(y), sample_idx + peak_half)
        window = y[peak_start:peak_end]

        if len(window) == 0:
            continue

        peak_amp = np.max(np.abs(window))
        if peak_amp > 0:
            peak_dbs.append(20 * np.log10(peak_amp + 1e-10))
        else:
            peak_dbs.append(-60.0)

        # 200ms RMS window for crest factor
        rms_half = int(0.1 * sr)
        rms_start = max(0, sample_idx - rms_half)
        rms_end = min(len(y), sample_idx + rms_half)
        rms_window = y[rms_start:rms_end]
        rms_val = np.sqrt(np.mean(rms_window ** 2))

        if rms_val > 0:
            crest_factors.append(peak_amp / rms_val)
        else:
            crest_factors.append(0.0)

    return RallyFeatures(
        rally_index=rally_index,
        duration=duration,
        shot_count=rally.shot_count,
        onset_rate=onset_rate,
        max_internal_gap=rally.max_internal_gap,
        mean_peak_db=float(np.mean(peak_dbs)) if peak_dbs else -30.0,
        mean_crest_factor=float(np.mean(crest_factors)) if crest_factors else 3.0,
    )


def auto_tune_params(
        complete_features: List[RallyFeatures],
        incomplete_features: List[RallyFeatures],
        current_params: AudioParams,
) -> AudioParams:
    """Adjust AudioParams based on user-labeled rally features.

    Uses the 10th percentile of complete rally features as thresholds,
    so 90% of good rallies would pass. If incomplete rallies have distinct
    characteristics, adjusts to separate them.

    Returns new AudioParams with adjusted values.
    """
    if not complete_features:
        return current_params

    # Collect feature arrays from complete rallies
    complete_peak_dbs = [f.mean_peak_db for f in complete_features]
    complete_crests = [f.mean_crest_factor for f in complete_features]
    complete_rates = [f.onset_rate for f in complete_features]
    complete_gaps = [f.max_internal_gap for f in complete_features]

    # --- Tune min_peak_db ---
    # Set to 10th percentile of complete rallies (be permissive)
    p10_db = float(np.percentile(complete_peak_dbs, 10))
    # Don't go lower than -35 dB (too noisy) or higher than -15 dB
    new_peak_db = max(-35.0, min(-15.0, p10_db - 2.0))

    # --- Tune min_sharpness (crest factor) ---
    p10_crest = float(np.percentile(complete_crests, 10))
    # Don't go below 2.0 (too permissive) or above 8.0
    new_sharpness = max(2.0, min(8.0, p10_crest - 0.5))

    # --- Tune onset_delta ---
    # If complete rallies have low onset rates, detection might be too strict
    median_rate = float(np.median(complete_rates))
    if median_rate < 0.8:
        # Very few shots per second detected → lower delta
        new_delta = max(0.03, current_params.onset_delta - 0.02)
    elif median_rate > 2.0:
        # Too many detections → raise delta
        new_delta = min(0.15, current_params.onset_delta + 0.01)
    else:
        new_delta = current_params.onset_delta

    # --- Tune onset_neighbor_window ---
    # Based on max internal gap of complete rallies
    p90_gap = float(np.percentile(complete_gaps, 90))
    # Window should be at least as wide as the largest gap in good rallies
    new_neighbor_window = max(4.0, min(8.0, p90_gap + 1.5))

    # --- Use incomplete rallies to refine ---
    if incomplete_features:
        incomplete_peak_dbs = [f.mean_peak_db for f in incomplete_features]
        incomplete_crests = [f.mean_crest_factor for f in incomplete_features]

        # If incomplete rallies are systematically quieter, use that to separate
        median_incomplete_db = float(np.median(incomplete_peak_dbs))
        median_complete_db = float(np.median(complete_peak_dbs))
        if median_incomplete_db < median_complete_db - 3.0:
            # Good separation by loudness — set threshold between them
            new_peak_db = max(new_peak_db, (median_incomplete_db + median_complete_db) / 2)

        # If incomplete rallies have lower crest factors
        median_incomplete_crest = float(np.median(incomplete_crests))
        median_complete_crest = float(np.median(complete_crests))
        if median_incomplete_crest < median_complete_crest - 1.0:
            new_sharpness = max(new_sharpness,
                                (median_incomplete_crest + median_complete_crest) / 2)

    return AudioParams(
        sample_rate=current_params.sample_rate,
        hop_length=current_params.hop_length,
        onset_delta=round(new_delta, 3),
        fmin=current_params.fmin,
        fmax=current_params.fmax,
        n_mels=current_params.n_mels,
        onset_wait=current_params.onset_wait,
        min_sharpness=round(new_sharpness, 1),
        min_peak_db=round(new_peak_db, 1),
        min_onset_neighbors=current_params.min_onset_neighbors,
        onset_neighbor_window=round(new_neighbor_window, 1),
    )
