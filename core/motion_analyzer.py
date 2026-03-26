"""Video motion analysis: compute motion energy curve for rally boundary detection.

During rallies, players move rapidly (lunges, jumps, racket swings) → high motion energy.
During dead time, players walk slowly or stand still → low motion energy.

This provides a visual signal that complements audio onset detection:
- Audio tells us WHEN individual racket hits happen
- Motion tells us WHEN overall rally activity starts and stops
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Callable

import cv2
import numpy as np


@dataclass
class MotionResult:
    """Result of motion analysis."""
    times: np.ndarray       # time points (seconds)
    energy: np.ndarray      # motion energy at each time point
    fps: float              # original video FPS
    duration: float         # video duration in seconds


@dataclass
class BoundaryRefinement:
    """Result of boundary refinement with confidence scores."""
    start: float
    end: float
    start_confidence: float   # 0.0-1.0: how clearly the start was found
    end_confidence: float     # 0.0-1.0: how clearly the end was found


def analyze_motion(video_path: str,
                   subsample: int = 3,
                   resize_width: int = 320,
                   smooth_window_sec: float = 1.0,
                   progress_callback: Optional[Callable] = None) -> MotionResult:
    """Compute motion energy curve from video using frame differencing.

    Args:
        video_path: Path to the video file
        subsample: Process every Nth frame (3 = every 3rd frame)
        resize_width: Resize frames to this width for speed (height auto-scaled)
        smooth_window_sec: Smoothing window in seconds for the energy curve
        progress_callback: Optional callback(fraction, message)
    """
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    duration = total_frames / fps

    if progress_callback:
        progress_callback(0.06, "Analyzing video motion...")

    # Compute resize dimensions
    orig_width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    orig_height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    if orig_width > 0:
        scale = resize_width / orig_width
        resize_height = int(orig_height * scale)
    else:
        resize_height = 180

    times = []
    energies = []
    prev_gray = None
    frame_idx = 0

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        if frame_idx % subsample == 0:
            # Resize for speed
            small = cv2.resize(frame, (resize_width, resize_height))
            gray = cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

            if prev_gray is not None:
                # Frame difference → motion energy
                diff = cv2.absdiff(gray, prev_gray)
                energy = float(np.mean(diff))
                t = frame_idx / fps
                times.append(t)
                energies.append(energy)

            prev_gray = gray

        frame_idx += 1

        # Progress updates every 1000 frames
        if progress_callback and frame_idx % 1000 == 0:
            pct = 0.06 + (frame_idx / total_frames) * 0.08
            progress_callback(min(pct, 0.14), f"Motion analysis: {frame_idx}/{total_frames} frames...")

    cap.release()

    if len(times) == 0:
        return MotionResult(
            times=np.array([]),
            energy=np.array([]),
            fps=fps,
            duration=duration,
        )

    times = np.array(times)
    energies = np.array(energies)

    # Smooth with rolling mean
    effective_fps = fps / subsample
    window_size = max(1, int(smooth_window_sec * effective_fps))
    if window_size > 1 and len(energies) > window_size:
        kernel = np.ones(window_size) / window_size
        energies = np.convolve(energies, kernel, mode='same')

    if progress_callback:
        progress_callback(0.14, f"Motion analysis complete ({len(times)} points)")

    return MotionResult(
        times=times,
        energy=energies,
        fps=fps,
        duration=duration,
    )


def compute_motion_regions(motion: MotionResult,
                           threshold_factor: float = 1.2) -> list[tuple[float, float]]:
    """Find time regions where motion energy is high (rally activity).

    Uses adaptive thresholding: median + factor * MAD.
    Returns list of (start_time, end_time) tuples.
    """
    if len(motion.energy) == 0:
        return []

    # Adaptive threshold
    median_e = np.median(motion.energy)
    mad = np.median(np.abs(motion.energy - median_e))
    threshold = median_e + threshold_factor * mad

    # Binary mask
    active = motion.energy > threshold

    # Find contiguous regions
    padded = np.concatenate([[False], active, [False]])
    diff = np.diff(padded.astype(int))
    starts = np.where(diff == 1)[0]
    ends = np.where(diff == -1)[0]

    regions = []
    for s, e in zip(starts, ends):
        if s < len(motion.times) and e <= len(motion.times):
            t_start = motion.times[min(s, len(motion.times) - 1)]
            t_end = motion.times[min(e - 1, len(motion.times) - 1)]
            regions.append((t_start, t_end))

    return regions


def _compute_motion_gradient(energy: np.ndarray, times: np.ndarray,
                              window: int = 3) -> np.ndarray:
    """Compute smoothed gradient of motion energy (rate of change)."""
    if len(energy) < window + 1:
        return np.zeros(len(energy))
    grad = np.gradient(energy, times)
    if window > 1 and len(grad) > window:
        kernel = np.ones(window) / window
        grad = np.convolve(grad, kernel, mode='same')
    return grad


def _sustained_below(motion: MotionResult, start_idx: int, end_idx: int,
                     threshold: float, min_duration: float) -> Optional[int]:
    """Find the first index where motion stays below threshold for min_duration.

    Scans forward from start_idx to end_idx. Returns the index where the
    sustained quiet period BEGINS, or None if no such period exists.
    """
    if start_idx >= end_idx or start_idx >= len(motion.times):
        return None

    quiet_start = None
    for i in range(start_idx, min(end_idx, len(motion.times))):
        if motion.energy[i] < threshold:
            if quiet_start is None:
                quiet_start = i
            # Check if we've been quiet long enough
            elapsed = motion.times[i] - motion.times[quiet_start]
            if elapsed >= min_duration:
                return quiet_start
        else:
            quiet_start = None  # Reset — motion rose again

    return None


def refine_rally_boundary(rally_start: float, rally_end: float,
                          motion: MotionResult,
                          threshold_factor: float = 1.2,
                          search_window: float = 3.0,
                          pre_padding: float = 0.5,
                          post_padding: float = 0.3) -> tuple[float, float]:
    """Refine rally start/end using motion energy transitions.

    START detection: Find where motion transitions from quiet to active
    near the first audio onset. Cap at 2s before first onset max.

    END detection: Find where motion STAYS quiet for >= 1.5s after the
    last audio onset. This sustained-quiet approach avoids false triggers
    from momentary motion dips during rallies. The start of the sustained
    quiet period = shuttle has definitively landed.

    Args:
        rally_start: First audio onset time in the rally
        rally_end: Last audio onset time in the rally
        motion: MotionResult with times and energy arrays
        threshold_factor: For adaptive threshold computation
        search_window: How far before/after audio boundary to search (seconds)
        pre_padding: Buffer before detected serve motion (seconds)
        post_padding: Buffer after detected shuttle drop (seconds)
    """
    if len(motion.times) == 0:
        return (rally_start - pre_padding, rally_end + post_padding)

    # Compute thresholds
    median_e = np.median(motion.energy)
    mad = np.median(np.abs(motion.energy - median_e))
    active_threshold = median_e + threshold_factor * mad
    quiet_threshold = median_e + 0.5 * mad  # slightly above median = walking/standing

    # --- Refine START ---
    # Search backward from rally_start (max 3s) for quiet→active transition.
    # Cap result at no more than 2s before the first audio onset.
    search_start_time = rally_start - search_window
    mask = (motion.times >= search_start_time) & (motion.times <= rally_start + 0.5)
    search_indices = np.where(mask)[0]

    refined_start = rally_start - pre_padding  # fallback
    if len(search_indices) > 0:
        # Search backward from rally_start: find where motion was last quiet
        # then find where it started rising (serve motion begins)
        reversed_indices = search_indices[::-1]

        # Find the last quiet point before the rally
        last_quiet_idx = None
        for idx in reversed_indices:
            if motion.energy[idx] < quiet_threshold:
                last_quiet_idx = idx
                break

        if last_quiet_idx is not None:
            # The serve starts right after this quiet point
            # Use the next point after quiet as the boundary
            next_idx = last_quiet_idx + 1
            if next_idx < len(motion.times):
                refined_start = motion.times[next_idx] - pre_padding
            else:
                refined_start = motion.times[last_quiet_idx]
        # else: motion was active throughout → use fallback

    # Hard cap: never more than 2s before the first audio onset
    refined_start = max(refined_start, rally_start - 2.0)

    # --- Refine END: sustained quiet detection ---
    # After the last audio onset, find the first point where motion drops
    # below quiet_threshold AND STAYS below for >= 1.5 seconds continuously.
    # This avoids false triggers from momentary dips during rallies.
    search_end_time = rally_end + search_window
    mask = (motion.times >= rally_end) & (motion.times <= search_end_time)
    search_indices = np.where(mask)[0]

    refined_end = rally_end + post_padding  # fallback (tight)
    if len(search_indices) > 0:
        start_idx = search_indices[0]
        end_idx = search_indices[-1] + 1

        # Find first sustained quiet period (1.5s below quiet_threshold)
        quiet_idx = _sustained_below(motion, start_idx, end_idx,
                                     quiet_threshold, min_duration=1.5)
        if quiet_idx is not None:
            # Cut at the start of the sustained quiet period
            refined_end = motion.times[quiet_idx] + post_padding
        else:
            # No sustained quiet found — try with a shorter requirement (0.8s)
            quiet_idx = _sustained_below(motion, start_idx, end_idx,
                                         quiet_threshold, min_duration=0.8)
            if quiet_idx is not None:
                refined_end = motion.times[quiet_idx] + post_padding
            # else: motion stayed high → rally might still be ongoing, use fallback

    # Hard cap: never more than 3s after the last audio onset
    refined_end = min(refined_end, rally_end + 3.0)

    return (refined_start, refined_end)


def refine_rally_boundary_with_confidence(
        rally_start: float, rally_end: float,
        motion: MotionResult,
        threshold_factor: float = 1.2,
        search_window: float = 3.0,
        pre_padding: float = 0.5,
        post_padding: float = 0.3) -> BoundaryRefinement:
    """Refine rally boundaries with confidence scores.

    Same logic as refine_rally_boundary() but tracks how clearly
    each transition was found:
    - start_confidence: 1.0 if clear quiet→active found, 0.5 if fallback
    - end_confidence: 1.0 if sustained quiet ≥1.5s, 0.7 if ≥0.8s, 0.4 if fallback
    """
    if len(motion.times) == 0:
        return BoundaryRefinement(
            start=rally_start - pre_padding,
            end=rally_end + post_padding,
            start_confidence=0.3,
            end_confidence=0.3,
        )

    # Compute thresholds
    median_e = np.median(motion.energy)
    mad = np.median(np.abs(motion.energy - median_e))
    quiet_threshold = median_e + 0.5 * mad

    # --- Refine START ---
    start_confidence = 0.5  # fallback
    search_start_time = rally_start - search_window
    mask = (motion.times >= search_start_time) & (motion.times <= rally_start + 0.5)
    search_indices = np.where(mask)[0]

    refined_start = rally_start - pre_padding  # fallback
    if len(search_indices) > 0:
        reversed_indices = search_indices[::-1]
        last_quiet_idx = None
        for idx in reversed_indices:
            if motion.energy[idx] < quiet_threshold:
                last_quiet_idx = idx
                break

        if last_quiet_idx is not None:
            next_idx = last_quiet_idx + 1
            if next_idx < len(motion.times):
                refined_start = motion.times[next_idx] - pre_padding
            else:
                refined_start = motion.times[last_quiet_idx]
            start_confidence = 1.0  # clear quiet→active transition found

    refined_start = max(refined_start, rally_start - 2.0)

    # --- Refine END ---
    end_confidence = 0.4  # fallback
    search_end_time = rally_end + search_window
    mask = (motion.times >= rally_end) & (motion.times <= search_end_time)
    search_indices = np.where(mask)[0]

    refined_end = rally_end + post_padding  # fallback
    if len(search_indices) > 0:
        start_idx = search_indices[0]
        end_idx = search_indices[-1] + 1

        quiet_idx = _sustained_below(motion, start_idx, end_idx,
                                     quiet_threshold, min_duration=1.5)
        if quiet_idx is not None:
            refined_end = motion.times[quiet_idx] + post_padding
            end_confidence = 1.0  # clear sustained quiet found
        else:
            quiet_idx = _sustained_below(motion, start_idx, end_idx,
                                         quiet_threshold, min_duration=0.8)
            if quiet_idx is not None:
                refined_end = motion.times[quiet_idx] + post_padding
                end_confidence = 0.7  # shorter quiet period found

    refined_end = min(refined_end, rally_end + 3.0)

    return BoundaryRefinement(
        start=refined_start,
        end=refined_end,
        start_confidence=start_confidence,
        end_confidence=end_confidence,
    )


def find_quiet_gaps_in_segment(seg_start: float, seg_end: float,
                                motion: MotionResult,
                                threshold_factor: float = 1.2,
                                min_quiet_duration: float = 1.5
                                ) -> list[tuple[float, float]]:
    """Find sustained quiet periods within a video segment.

    Scans the motion energy within [seg_start, seg_end] and finds all
    periods where motion stays below the quiet threshold for at least
    min_quiet_duration seconds. These represent dead time (shuttle on
    ground, players walking/picking up) within a segment.

    Returns list of (quiet_start, quiet_end) time tuples.
    """
    if len(motion.times) == 0:
        return []

    median_e = np.median(motion.energy)
    mad = np.median(np.abs(motion.energy - median_e))
    quiet_threshold = median_e + 0.5 * mad

    mask = (motion.times >= seg_start) & (motion.times <= seg_end)
    indices = np.where(mask)[0]
    if len(indices) == 0:
        return []

    # Find all contiguous quiet periods
    gaps = []
    quiet_start_idx = None
    for i in indices:
        if motion.energy[i] < quiet_threshold:
            if quiet_start_idx is None:
                quiet_start_idx = i
        else:
            if quiet_start_idx is not None:
                duration = motion.times[i] - motion.times[quiet_start_idx]
                if duration >= min_quiet_duration:
                    gaps.append((motion.times[quiet_start_idx],
                                 motion.times[i]))
                quiet_start_idx = None

    # Handle quiet period that extends to segment end
    if quiet_start_idx is not None:
        last_idx = indices[-1]
        duration = motion.times[last_idx] - motion.times[quiet_start_idx]
        if duration >= min_quiet_duration:
            gaps.append((motion.times[quiet_start_idx],
                         motion.times[last_idx]))

    return gaps
