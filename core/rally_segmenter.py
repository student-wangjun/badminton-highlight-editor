"""Rally segmentation: find rally regions, split at gaps, filter, compute video segments.

Two detection modes:
1. Audio-primary (default): Audio onset density finds rally regions, with noise
   reduction and temporal validation to reject adjacent court interference
2. Motion-primary (optional): Video motion energy finds rally periods, audio counts shots
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np

from config import RallyParams


@dataclass
class Rally:
    start_time: float
    end_time: float
    shot_count: int
    shot_times: list[float] = field(default_factory=list)
    boundary_confidence: float = 1.0  # overall confidence in boundaries
    max_internal_gap: float = 0.0     # largest inter-onset gap


@dataclass
class VideoSegment:
    start: float
    end: float
    rally_index: int
    shot_count: int
    start_confidence: float = 1.0
    end_confidence: float = 1.0


def find_active_regions(onset_times: np.ndarray, video_duration: float,
                        params: RallyParams) -> list[tuple[float, float]]:
    """Find time regions with sustained onset activity using density analysis.

    Computes an onset density curve and finds contiguous regions where
    density is high — these are candidate rally activity zones.
    """
    if len(onset_times) == 0:
        return []

    # Step 1: Build onset density curve on a fine time grid
    resolution = 0.1  # 100ms resolution
    time_grid = np.arange(0, video_duration + resolution, resolution)
    density = np.zeros(len(time_grid))

    for onset_t in onset_times:
        mask = np.abs(time_grid - onset_t) <= params.density_window
        density[mask] += 1

    # Step 2: Threshold — regions with enough onsets in the window are "active"
    active = density >= params.min_density

    # Step 3: Find contiguous active regions
    padded = np.concatenate([[False], active, [False]])
    diff = np.diff(padded.astype(int))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]

    regions = []
    for s, e in zip(starts, ends):
        t_start = time_grid[min(s, len(time_grid) - 1)]
        t_end = time_grid[min(e, len(time_grid) - 1)]
        regions.append((t_start, t_end))

    # Step 4: Merge nearby density regions (conservative — just to group close clusters)
    if len(regions) > 1:
        merged = [regions[0]]
        for start, end in regions[1:]:
            prev_start, prev_end = merged[-1]
            if start - prev_end <= params.region_merge_gap:
                merged[-1] = (prev_start, max(prev_end, end))
            else:
                merged.append((start, end))
        regions = merged

    # Step 5: Filter by minimum duration
    regions = [(s, e) for s, e in regions if e - s >= params.min_rally_duration]

    return regions


def regions_to_rallies(regions: list[tuple[float, float]],
                       onset_times: np.ndarray,
                       params: RallyParams) -> tuple[list[Rally], list[Rally]]:
    """Convert active regions to Rally objects, splitting at shot gaps.

    Within each density-verified region, splits the onset sequence at any
    gap > max_shot_gap (2s). This ensures that dead time within a region
    (shuttlecock on ground, players picking it up) is cut out.

    Each sub-sequence becomes a separate rally. Validates:
    - Must have >= min_shots onsets
    - Onset rate must be realistic (<=3.0 shots/second)
    """
    all_rallies = []
    kept_rallies = []

    for start, end in regions:
        # Find onsets within this region
        mask = (onset_times >= start) & (onset_times <= end)
        region_onsets = onset_times[mask]

        if len(region_onsets) == 0:
            continue

        # Split at gaps > max_shot_gap within the region
        # If shuttlecock is on ground for >2s, that's a rally boundary
        sub_groups = [[region_onsets[0]]]

        for i in range(1, len(region_onsets)):
            gap = region_onsets[i] - region_onsets[i - 1]
            if gap <= params.max_shot_gap:
                sub_groups[-1].append(region_onsets[i])
            else:
                sub_groups.append([region_onsets[i]])

        # Convert each sub-group to a rally
        for group in sub_groups:
            # Compute max internal gap
            max_gap = 0.0
            for gi in range(1, len(group)):
                gap = group[gi] - group[gi - 1]
                if gap > max_gap:
                    max_gap = gap

            rally = Rally(
                start_time=float(group[0]),
                end_time=float(group[-1]),
                shot_count=len(group),
                shot_times=[float(t) for t in group],
                max_internal_gap=max_gap,
            )
            all_rallies.append(rally)

            # Validation: minimum shots
            if rally.shot_count < params.min_shots:
                continue

            # Validation: onset rate must be realistic for badminton
            duration = rally.end_time - rally.start_time
            if duration > 0:
                onset_rate = rally.shot_count / duration
                if onset_rate > 3.0:
                    continue

            kept_rallies.append(rally)

    return all_rallies, kept_rallies


def compute_segments(rallies: list[Rally], video_duration: float,
                     pre_padding: float = 2.0,
                     post_padding: float = 2.0,
                     motion=None) -> list[VideoSegment]:
    """Convert rallies to video segments with boundaries refined by motion analysis.

    If motion data is provided, uses video motion energy to find where player
    activity actually starts (serve) and stops (shuttle lands) near each rally.
    Falls back to fixed padding if motion data is unavailable.
    """
    segments = []
    for i, rally in enumerate(rallies):
        start_conf = 1.0
        end_conf = 1.0

        if motion is not None:
            from core.motion_analyzer import refine_rally_boundary_with_confidence
            refinement = refine_rally_boundary_with_confidence(
                rally.start_time, rally.end_time,
                motion,
                search_window=3.0,
                pre_padding=0.5,
                post_padding=0.3,
            )
            start = max(0.0, refinement.start)
            end = min(video_duration, refinement.end)
            start_conf = refinement.start_confidence
            end_conf = refinement.end_confidence
        else:
            # Fallback: fixed padding (low confidence)
            start = max(0.0, rally.start_time - pre_padding)
            end = min(video_duration, rally.end_time + post_padding)
            start_conf = 0.5
            end_conf = 0.5

        # Reduce confidence for marginal rallies
        if rally.shot_count <= 4:  # near min_shots threshold
            start_conf = min(start_conf, 0.6)
            end_conf = min(end_conf, 0.6)

        # Reduce confidence for rallies with near-max internal gaps
        if rally.max_internal_gap > 0 and rally.max_internal_gap >= 2.0:
            end_conf = min(end_conf, 0.5)

        # Update rally boundary confidence
        rally.boundary_confidence = min(start_conf, end_conf)

        segments.append(VideoSegment(
            start=start,
            end=end,
            rally_index=i,
            shot_count=rally.shot_count,
            start_confidence=start_conf,
            end_confidence=end_conf,
        ))
    return segments


def filter_segments_by_motion(segments: list[VideoSegment],
                               motion, min_duration: float = 2.0
                               ) -> list[VideoSegment]:
    """Remove segments that don't show real rally activity in motion analysis.

    Filters out:
    - Segments shorter than min_duration (not real rallies)
    - Segments where average motion energy is below quiet threshold
      (false positive audio detections with no actual player movement)
    """
    if motion is None or len(motion.energy) == 0:
        return [s for s in segments if s.end - s.start >= min_duration]

    import numpy as np
    median_e = np.median(motion.energy)
    mad = np.median(np.abs(motion.energy - median_e))
    quiet_threshold = median_e + 0.5 * mad

    filtered = []
    for seg in segments:
        # Skip very short segments
        if seg.end - seg.start < min_duration:
            continue

        # Check if segment has real rally-level motion
        mask = (motion.times >= seg.start) & (motion.times <= seg.end)
        if np.any(mask):
            avg_energy = np.mean(motion.energy[mask])
            # At least some portion should be above quiet threshold
            active_fraction = np.mean(motion.energy[mask] > quiet_threshold)
            if avg_energy < quiet_threshold and active_fraction < 0.3:
                continue  # No significant motion — skip

        filtered.append(seg)

    return filtered


def split_segments_at_quiet_gaps(segments: list[VideoSegment],
                                 motion) -> list[VideoSegment]:
    """Split segments at sustained quiet periods detected by motion analysis.

    After merging, some segments may contain internal dead time (shuttle on
    ground, players walking) that wasn't caught by audio gap splitting.
    This function scans each segment's motion profile and splits at any
    sustained quiet period (>= 1.5s of low motion).
    """
    if motion is None:
        return segments

    from core.motion_analyzer import find_quiet_gaps_in_segment

    result = []
    for seg in segments:
        # Only try to split segments longer than 5s (short ones are fine)
        if seg.end - seg.start < 5.0:
            result.append(seg)
            continue

        gaps = find_quiet_gaps_in_segment(seg.start, seg.end, motion,
                                          min_quiet_duration=1.5)
        if not gaps:
            result.append(seg)
            continue

        # Split the segment at each quiet gap
        # Create sub-segments between gaps
        current_start = seg.start
        sub_segments = []
        for gap_start, gap_end in gaps:
            if gap_start > current_start + 1.0:  # min 1s sub-segment
                sub_segments.append(VideoSegment(
                    start=current_start,
                    end=gap_start,
                    rally_index=seg.rally_index,
                    shot_count=0,  # will be approximate
                ))
            current_start = gap_end

        # Final sub-segment after last gap
        if seg.end > current_start + 1.0:
            sub_segments.append(VideoSegment(
                start=current_start,
                end=seg.end,
                rally_index=seg.rally_index,
                shot_count=0,
            ))

        if sub_segments:
            result.extend(sub_segments)
        else:
            result.append(seg)

    return result


def merge_overlapping_segments(segments: list[VideoSegment]) -> list[VideoSegment]:
    """Merge overlapping or adjacent segments."""
    if not segments:
        return []

    merged = [segments[0]]
    for seg in segments[1:]:
        prev = merged[-1]
        if seg.start <= prev.end:
            merged[-1] = VideoSegment(
                start=prev.start,
                end=max(prev.end, seg.end),
                rally_index=prev.rally_index,
                shot_count=prev.shot_count + seg.shot_count,
            )
        else:
            merged.append(seg)

    return merged


def find_motion_rally_periods(motion, params: RallyParams
                              ) -> list[tuple[float, float]]:
    """Detect rally time windows from sustained elevated motion energy.

    Uses motion energy as the PRIMARY signal for rally detection. Finds
    periods where the court shows rally-level activity (player movement,
    lunges, racket swings) as opposed to inter-rally activity (walking,
    standing, picking up shuttle).

    Algorithm:
    1. Compute adaptive threshold: median + factor * MAD
    2. Binary active mask (energy > threshold)
    3. Find contiguous active regions
    4. Merge nearby regions (gap < motion_region_merge_gap)
    5. Filter by minimum duration and active fraction
    """
    if motion is None or len(motion.energy) == 0:
        return []

    energy = motion.energy
    times = motion.times

    # Step 1: Adaptive threshold
    median_e = np.median(energy)
    mad = np.median(np.abs(energy - median_e))
    threshold = median_e + params.motion_threshold_factor * mad

    # Step 2: Binary active mask
    active = energy > threshold

    # Step 3: Find contiguous active regions
    padded = np.concatenate([[False], active, [False]])
    diff = np.diff(padded.astype(int))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]

    regions: list[tuple[float, float]] = []
    for s, e in zip(starts, ends):
        t_start = times[min(s, len(times) - 1)]
        t_end = times[min(e - 1, len(times) - 1)]
        if t_end > t_start:
            regions.append((float(t_start), float(t_end)))

    # Step 4: Merge nearby regions
    if len(regions) > 1:
        merged: list[tuple[float, float]] = [regions[0]]
        for start, end in regions[1:]:
            prev_start, prev_end = merged[-1]
            if start - prev_end <= params.motion_region_merge_gap:
                merged[-1] = (prev_start, max(prev_end, end))
            else:
                merged.append((start, end))
        regions = merged

    # Step 5: Filter by minimum duration
    regions = [(s, e) for s, e in regions
               if e - s >= params.motion_min_region_duration]

    # Step 6: Filter by active fraction within each region
    final: list[tuple[float, float]] = []
    for s, e in regions:
        mask = (times >= s) & (times <= e)
        if np.any(mask):
            frac = float(np.mean(energy[mask] > threshold))
            if frac >= params.motion_min_active_fraction:
                final.append((s, e))
    regions = final

    return regions


def assign_shots_to_rallies(
        rally_periods: list[tuple[float, float]],
        onset_times: np.ndarray,
        params: RallyParams,
        tolerance: float = 2.0,
) -> tuple[list[Rally], list[Rally]]:
    """Assign audio onset times (shots) to motion-defined rally periods.

    For each motion period, collects audio onsets within [start - tolerance,
    end + tolerance]. Splits at gaps > max_shot_gap within each period.

    Key difference from audio-primary: rally boundaries come from motion
    (when players start/stop moving) rather than first/last audio onset.
    This makes detection court-specific, immune to adjacent court noise.
    """
    all_rallies: list[Rally] = []
    kept_rallies: list[Rally] = []

    for period_start, period_end in rally_periods:
        # Collect onsets within the motion period (with tolerance)
        mask = (onset_times >= period_start - tolerance) & \
               (onset_times <= period_end + tolerance)
        period_onsets = onset_times[mask]

        if len(period_onsets) == 0:
            # Motion detected but no audio onsets — still a potential rally
            # Require longer duration since we can't confirm with audio
            rally = Rally(
                start_time=period_start,
                end_time=period_end,
                shot_count=0,
                shot_times=[],
                boundary_confidence=0.5,
                max_internal_gap=0.0,
            )
            all_rallies.append(rally)
            if period_end - period_start >= max(params.min_rally_duration, 5.0):
                kept_rallies.append(rally)
            continue

        # Split at gaps > max_shot_gap within the period
        sorted_onsets = np.sort(period_onsets)
        sub_groups: list[list[float]] = [[float(sorted_onsets[0])]]

        for i in range(1, len(sorted_onsets)):
            gap = sorted_onsets[i] - sorted_onsets[i - 1]
            if gap <= params.max_shot_gap:
                sub_groups[-1].append(float(sorted_onsets[i]))
            else:
                sub_groups.append([float(sorted_onsets[i])])

        for group in sub_groups:
            max_gap = 0.0
            for gi in range(1, len(group)):
                gap = group[gi] - group[gi - 1]
                if gap > max_gap:
                    max_gap = gap

            # Use onset times for rally boundaries (not motion period)
            # compute_segments() will add padding and refine with motion
            rally_start = group[0]
            rally_end = group[-1]

            rally = Rally(
                start_time=rally_start,
                end_time=rally_end,
                shot_count=len(group),
                shot_times=group,
                boundary_confidence=0.9,
                max_internal_gap=max_gap,
            )
            all_rallies.append(rally)

            # Filter: minimum shots
            if rally.shot_count < params.min_shots:
                continue

            # Filter: onset rate must be realistic
            duration = rally.end_time - rally.start_time
            if duration > 0:
                onset_rate = rally.shot_count / duration
                if onset_rate > 3.0:
                    continue

            kept_rallies.append(rally)

    return all_rallies, kept_rallies


def validate_rally_timing(
        rallies: list[Rally],
        params: RallyParams,
) -> list[Rally]:
    """Filter rallies by physical plausibility constraints.

    Checks that the temporal pattern of shots is consistent with real
    badminton play. This catches cross-court audio contamination where
    hits from adjacent courts produce impossible shot patterns.

    Constraints:
    1. avg gap between shots: 0.8s - 4.0s
       < 0.8s = impossibly fast (cross-court interference)
       > 4.0s = too slow (separate events, not a rally)
    2. duration / shot_count >= 1.0s
       5 shots in 3s is physically impossible on a single court
    """
    validated: list[Rally] = []
    for rally in rallies:
        # Zero-shot or single-shot rallies pass (can't validate timing)
        if rally.shot_count <= 1 or len(rally.shot_times) <= 1:
            validated.append(rally)
            continue

        # Compute inter-shot gaps
        times = sorted(rally.shot_times)
        gaps = [times[i + 1] - times[i] for i in range(len(times) - 1)]
        avg_gap = sum(gaps) / len(gaps)

        # Check 1: Average gap in plausible range
        if avg_gap > params.max_avg_shot_gap:
            continue

        # Check 2: Duration per shot ratio
        duration = rally.end_time - rally.start_time
        if duration > 0 and rally.shot_count > 0:
            duration_per_shot = duration / rally.shot_count
            if duration_per_shot < params.min_duration_per_shot:
                continue

        validated.append(rally)

    return validated


def filter_onsets_by_motion(onset_times: np.ndarray, motion,
                            window: float = 0.5,
                            threshold_factor: float = 0.3) -> np.ndarray:
    """Keep only audio onsets that coincide with visible motion on screen.

    For each audio onset, checks if there's a motion energy spike within
    ±window seconds. If the court shows no significant player movement
    at that moment, the sound is likely from an adjacent court.

    This is the key cross-modal filter: sound + visible motion = real shot.
    Sound without motion = other court noise.

    Args:
        onset_times: Detected audio onset times.
        motion: MotionResult with times and energy arrays.
        window: Time window (seconds) to look for motion around each onset.
        threshold_factor: Fraction of (median + MAD) above median to require.
            Lower = more permissive, higher = stricter.

    Returns:
        Filtered onset times where motion was detected.
    """
    if motion is None or len(motion.energy) == 0 or len(onset_times) == 0:
        return onset_times

    energy = motion.energy
    times = motion.times

    # Adaptive threshold: require motion above median + factor * MAD
    median_e = np.median(energy)
    mad = np.median(np.abs(energy - median_e))
    threshold = median_e + threshold_factor * mad

    kept = []
    for t in onset_times:
        # Find motion samples within the window around this onset
        mask = (times >= t - window) & (times <= t + window)
        if np.any(mask):
            peak_energy = np.max(energy[mask])
            if peak_energy > threshold:
                kept.append(t)
        # If no motion data for this time, keep the onset (edge of video)
        else:
            kept.append(t)

    return np.array(kept) if kept else np.array([])


def segment_rallies(onset_times: np.ndarray, video_duration: float,
                    params: RallyParams | None = None,
                    motion=None,
                    tracknet=None,
                    onset_merge_distance: float = 0.3,
                    # Legacy parameters (used if params is None)
                    max_shot_gap: float = 3.0, min_shots: int = 3,
                    pre_padding: float = 2.0, post_padding: float = 2.0
                    ) -> tuple[list[Rally], list[Rally], list[VideoSegment]]:
    """Full segmentation pipeline with motion-primary or audio-primary detection.

    Motion-primary (default): Uses video motion energy to find rally periods,
    then audio onsets for shot counting within those periods. Immune to
    adjacent court noise since motion is camera-specific.

    Audio-primary (fallback): Uses audio onset density to find rally regions.
    Used when motion data is unavailable.

    Args:
        onset_times: Detected racket hit times
        video_duration: Total video length in seconds
        params: Rally parameters
        motion: Optional MotionResult for boundary refinement
        tracknet: Optional TrackNetResult for onset fusion + boundary refinement
        onset_merge_distance: Window (sec) for fusing audio+tracknet hits

    Returns:
        all_rallies: all detected rallies before filtering
        kept_rallies: rallies that passed filters
        segments: merged video segments ready for extraction
    """
    if params is None:
        params = RallyParams(
            max_shot_gap=max_shot_gap,
            min_shots=min_shots,
            pre_padding=pre_padding,
            post_padding=post_padding,
        )

    # Fuse audio onsets with TrackNet hit events if available
    if tracknet is not None:
        fused_onsets = _fuse_onset_signals(onset_times, tracknet, onset_merge_distance)
    else:
        fused_onsets = onset_times

    # Cross-modal filter: keep only onsets with visible motion on screen.
    # Sounds without corresponding player movement are from other courts.
    if motion is not None and len(motion.energy) > 0:
        fused_onsets = filter_onsets_by_motion(fused_onsets, motion)

    # === MOTION-PRIMARY PATH ===
    if params.use_motion_primary and motion is not None and len(motion.energy) > 0:
        # Step 1: Find rally periods from motion energy (PRIMARY signal)
        rally_periods = find_motion_rally_periods(motion, params)

        # Step 2: Assign audio onsets to motion periods (SECONDARY signal)
        all_rallies, kept_rallies = assign_shots_to_rallies(
            rally_periods, fused_onsets, params
        )

        # Step 3: Temporal plausibility validation
        kept_rallies = validate_rally_timing(kept_rallies, params)

        # Step 4: Audio-backup — find rallies that audio detected but motion missed.
        # These are validated strictly to filter cross-court noise.
        audio_regions = find_active_regions(fused_onsets, video_duration, params)
        audio_all, audio_kept = regions_to_rallies(
            audio_regions, fused_onsets, params=params
        )
        audio_kept = validate_rally_timing(audio_kept, params)

        # Add audio rallies that don't overlap with any motion rally
        for ar in audio_kept:
            overlaps = any(
                ar.start_time < mr.end_time + 2.0 and ar.end_time > mr.start_time - 2.0
                for mr in kept_rallies
            )
            if not overlaps:
                ar.boundary_confidence = 0.7  # lower confidence (audio-only)
                kept_rallies.append(ar)
                all_rallies.append(ar)

        # Sort by start time
        kept_rallies.sort(key=lambda r: r.start_time)
        all_rallies.sort(key=lambda r: r.start_time)

    # === AUDIO-PRIMARY PATH (default) ===
    else:
        # Audio density → regions → gap splitting → temporal validation
        regions = find_active_regions(fused_onsets, video_duration, params)
        all_rallies, kept_rallies = regions_to_rallies(
            regions, fused_onsets, params=params
        )
        # Apply temporal plausibility validation to reject cross-court noise
        kept_rallies = validate_rally_timing(kept_rallies, params)

    # Step 4: Compute video segments with motion-refined boundaries
    segments = compute_segments(
        kept_rallies, video_duration,
        pre_padding=params.pre_padding,
        post_padding=params.post_padding,
        motion=motion,
    )

    # Step 5: Merge any overlapping segments
    segments = merge_overlapping_segments(segments)

    # Step 6: Split merged segments at internal quiet gaps (motion-based)
    segments = split_segments_at_quiet_gaps(segments, motion)

    # Step 7: Refine segment boundaries with TrackNet hit/landing events
    if tracknet is not None:
        segments = _refine_boundaries_with_tracknet(segments, tracknet, kept_rallies)

    return all_rallies, kept_rallies, segments


def _fuse_onset_signals(audio_onsets: np.ndarray, tracknet,
                         merge_distance: float = 0.3) -> np.ndarray:
    """Merge audio onsets with TrackNet hit events.

    If an audio onset and a TrackNet hit are within merge_distance seconds,
    replace the audio onset with the TrackNet time (frame-accurate).
    Unmatched audio onsets are kept as-is.

    If audio produced no onsets but TrackNet found hits, use TrackNet hits
    directly as the onset signal (fallback for when audio analysis fails).
    """
    tracknet_hits = tracknet.hit_times
    if len(tracknet_hits) == 0:
        return audio_onsets

    audio = np.sort(np.asarray(audio_onsets))

    # Fallback: if audio produced no onsets, use TrackNet hits
    if len(audio) == 0:
        return np.sort(tracknet_hits)

    hits = np.sort(tracknet_hits)

    fused = []

    # Match audio onsets to nearby TrackNet hits
    for ai, a_t in enumerate(audio):
        best_hi = None
        best_dist = merge_distance + 1
        for hi, h_t in enumerate(hits):
            dist = abs(a_t - h_t)
            if dist <= merge_distance and dist < best_dist:
                best_hi = hi
                best_dist = dist
        if best_hi is not None:
            # Matched — use TrackNet time (frame-accurate)
            fused.append(float(hits[best_hi]))
        else:
            # Unmatched audio onset — keep as-is
            fused.append(float(a_t))

    return np.sort(np.array(fused))


def _refine_boundaries_with_tracknet(segments: list[VideoSegment],
                                      tracknet,
                                      rallies: list[Rally],
                                      pre_buffer: float = 0.5,
                                      post_buffer: float = 0.5,
                                      ) -> list[VideoSegment]:
    """Refine segment boundaries using TrackNet hit/landing events.

    For each segment:
    - START: Find first 'hit' event near segment start (serve). Back up pre_buffer.
    - END: Find first 'landing' event after last hit in segment. Add post_buffer.
    - Recount shots using TrackNet hits within refined boundary.
    """
    hit_times = tracknet.hit_times
    landing_times = tracknet.landing_times

    if len(hit_times) == 0:
        return segments

    refined = []
    for seg in segments:
        new_start = seg.start
        new_end = seg.end

        # Find hits within this segment (with small tolerance)
        seg_hits = hit_times[(hit_times >= seg.start - 1.0) & (hit_times <= seg.end + 1.0)]
        if len(seg_hits) > 0:
            # START: first hit near segment start = serve
            first_hit = seg_hits[0]
            candidate_start = first_hit - pre_buffer
            # Don't move start more than 2s earlier than current
            if candidate_start < seg.start - 2.0:
                candidate_start = seg.start
            new_start = max(0.0, min(seg.start, candidate_start))

            # END: find first landing after the last hit
            last_hit = seg_hits[-1]
            post_landings = landing_times[landing_times > last_hit]
            if len(post_landings) > 0:
                first_landing = post_landings[0]
                # Only use landing if it's within 5s of last hit (reasonable rally end)
                if first_landing - last_hit <= 5.0:
                    candidate_end = first_landing + post_buffer
                    new_end = max(seg.end, candidate_end) if candidate_end > seg.end - 1.0 else seg.end

            # Recount shots from TrackNet hits within refined boundary
            refined_hits = hit_times[(hit_times >= new_start) & (hit_times <= new_end)]
            shot_count = max(len(refined_hits), seg.shot_count)
        else:
            shot_count = seg.shot_count

        refined.append(VideoSegment(
            start=new_start,
            end=new_end,
            rally_index=seg.rally_index,
            shot_count=shot_count,
        ))

    return refined


def identify_uncertain_boundaries(
        segments: list[VideoSegment],
        rallies: list[Rally],
        confidence_threshold: float = 0.7,
        window_padding: float = 3.0,
) -> list[tuple[float, float]]:
    """Find time windows around uncertain rally boundaries that need TrackNet.

    Returns list of (start_sec, end_sec) windows for TrackNet analysis.
    Each window is ~5-10s centered on the uncertain boundary.
    Merges overlapping windows.
    """
    windows = []

    for seg in segments:
        # Check start boundary
        if seg.start_confidence < confidence_threshold:
            w_start = max(0.0, seg.start - window_padding)
            w_end = seg.start + window_padding
            windows.append((w_start, w_end))

        # Check end boundary
        if seg.end_confidence < confidence_threshold:
            w_start = max(0.0, seg.end - window_padding)
            w_end = seg.end + window_padding
            windows.append((w_start, w_end))

    if not windows:
        return []

    # Sort and merge overlapping windows
    windows.sort(key=lambda w: w[0])
    merged = [windows[0]]
    for w_start, w_end in windows[1:]:
        prev_start, prev_end = merged[-1]
        if w_start <= prev_end:
            merged[-1] = (prev_start, max(prev_end, w_end))
        else:
            merged.append((w_start, w_end))

    return merged


def refine_segments_with_tracknet_windows(
        segments: list[VideoSegment],
        windows: list[tuple[float, float]],
        tracknet_results: list,
        pre_buffer: float = 0.5,
        post_buffer: float = 0.5,
) -> list[VideoSegment]:
    """Refine specific segment boundaries using per-window TrackNet results.

    For each uncertain boundary that overlaps with a TrackNet window:
    - START: Snap to first 'hit' event (serve) minus small buffer
    - END: Snap to first 'landing' after last hit, plus small buffer
    - Recount shots from TrackNet hits within refined boundary
    """
    # Build a combined lookup: for each window, collect hit/landing times
    window_hits = []
    window_landings = []
    for tr in tracknet_results:
        window_hits.append(tr.hit_times)
        window_landings.append(tr.landing_times)

    refined = []
    for seg in segments:
        new_start = seg.start
        new_end = seg.end
        new_start_conf = seg.start_confidence
        new_end_conf = seg.end_confidence
        shot_count = seg.shot_count

        # Try to refine start if it's uncertain
        if seg.start_confidence < 0.7:
            for wi, (w_start, w_end) in enumerate(windows):
                if w_start <= seg.start <= w_end and len(window_hits[wi]) > 0:
                    # Find first hit near segment start
                    hits = window_hits[wi]
                    near_hits = hits[(hits >= seg.start - 2.0) & (hits <= seg.start + 2.0)]
                    if len(near_hits) > 0:
                        first_hit = near_hits[0]
                        candidate = first_hit - pre_buffer
                        if candidate < seg.start - 2.0:
                            candidate = seg.start
                        new_start = max(0.0, min(seg.start, candidate))
                        new_start_conf = 0.9  # TrackNet-verified
                    break

        # Try to refine end if it's uncertain
        if seg.end_confidence < 0.7:
            for wi, (w_start, w_end) in enumerate(windows):
                if w_start <= seg.end <= w_end:
                    hits = window_hits[wi]
                    landings = window_landings[wi]

                    # Find last hit near segment end
                    near_hits = hits[(hits >= seg.end - 3.0) & (hits <= seg.end + 2.0)]
                    if len(near_hits) > 0:
                        last_hit = near_hits[-1]
                        # Find first landing after last hit
                        post_landings = landings[landings > last_hit]
                        if len(post_landings) > 0:
                            first_landing = post_landings[0]
                            if first_landing - last_hit <= 5.0:
                                new_end = first_landing + post_buffer
                                new_end_conf = 0.95  # TrackNet landing verified
                                break
                        # No landing found, use last hit + buffer
                        new_end = max(seg.end, last_hit + post_buffer + 0.5)
                        new_end_conf = 0.8
                    break

        # Recount shots if we have TrackNet data for this segment
        for wi, (w_start, w_end) in enumerate(windows):
            if w_start <= new_start and w_end >= new_end and len(window_hits[wi]) > 0:
                hits_in_seg = window_hits[wi][
                    (window_hits[wi] >= new_start) & (window_hits[wi] <= new_end)]
                shot_count = max(len(hits_in_seg), seg.shot_count)
                break

        refined.append(VideoSegment(
            start=new_start,
            end=new_end,
            rally_index=seg.rally_index,
            shot_count=shot_count,
            start_confidence=new_start_conf,
            end_confidence=new_end_conf,
        ))

    return refined
