"""TrackNet analyzer: high-level wrapper around vendored TrackNet components.

Provides TrackNetResult with per-frame ball positions and detected events
(hits, landings). Designed to be called from the pipeline as an optional step.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Callable, List, Optional

import numpy as np


@dataclass
class BallEvent:
    """A detected event in the ball trajectory."""
    frame: int
    time: float          # seconds
    x: float
    y: float
    event_type: str      # 'hit', 'landing', 'out_of_frame'
    confidence: float = 0.0
    rule: str = ''


@dataclass
class TrackNetResult:
    """Result of TrackNet analysis on a video."""
    frames: np.ndarray        # frame indices
    times: np.ndarray         # time in seconds per frame
    x_positions: np.ndarray   # ball x per frame (0 if not visible)
    y_positions: np.ndarray   # ball y per frame
    visibility: np.ndarray    # 0/1 per frame
    events: List[BallEvent] = field(default_factory=list)
    fps: float = 30.0

    @property
    def hit_times(self) -> np.ndarray:
        """Times of detected 'hit' events."""
        return np.array([e.time for e in self.events if e.event_type == 'hit'])

    @property
    def landing_times(self) -> np.ndarray:
        """Times of detected 'landing' events."""
        return np.array([e.time for e in self.events if e.event_type == 'landing'])


def _check_torch_available() -> bool:
    """Check if PyTorch is installed."""
    try:
        import torch  # noqa: F401
        return True
    except ImportError:
        return False


def _find_model_weights(models_dir: str) -> tuple[Optional[str], Optional[str]]:
    """Find TrackNet and InpaintNet weight files in models_dir.

    Returns:
        (tracknet_path, inpaintnet_path) — either may be None
    """
    tracknet_path = None
    inpaintnet_path = None

    if not os.path.isdir(models_dir):
        return None, None

    for fname in os.listdir(models_dir):
        lower = fname.lower()
        full = os.path.join(models_dir, fname)
        if not os.path.isfile(full):
            continue
        if 'tracknet' in lower and lower.endswith('.pt'):
            tracknet_path = full
        elif 'inpaint' in lower and lower.endswith('.pt'):
            inpaintnet_path = full

    return tracknet_path, inpaintnet_path


def analyze_tracknet(video_path: str,
                     models_dir: str = 'models',
                     tracknet_file: Optional[str] = None,
                     inpaintnet_file: Optional[str] = None,
                     use_inpaintnet: bool = True,
                     batch_size: int = 8,
                     eval_mode: str = 'weight',
                     max_sample_num: int = 1800,
                     progress_callback: Optional[Callable] = None,
                     ) -> TrackNetResult:
    """Run TrackNet shuttlecock tracking + event detection on a video.

    Args:
        video_path: Path to input video file.
        models_dir: Directory containing model weight files.
        tracknet_file: Explicit path to TrackNet weights (overrides auto-detect).
        inpaintnet_file: Explicit path to InpaintNet weights (overrides auto-detect).
        use_inpaintnet: Whether to use InpaintNet for trajectory refinement.
        batch_size: Batch size for inference.
        eval_mode: 'weight' (temporal ensemble, more accurate) or 'nonoverlap' (faster).
        max_sample_num: Max frames sampled for median image generation.
        progress_callback: Optional callable(fraction, message).

    Returns:
        TrackNetResult with per-frame positions and detected events.

    Raises:
        ImportError: If PyTorch is not installed.
        FileNotFoundError: If model weights not found.
    """
    if not _check_torch_available():
        raise ImportError(
            "PyTorch is required for TrackNet analysis. "
            "Install with: pip install torch"
        )

    from core.tracknet_vendor.inference import run_tracknet_inference
    from core.tracknet_vendor.event_detector import EventDetector

    # Find model weights
    if tracknet_file is None:
        tracknet_file, auto_inpaint = _find_model_weights(models_dir)
        if inpaintnet_file is None:
            inpaintnet_file = auto_inpaint

    if tracknet_file is None:
        raise FileNotFoundError(
            f"TrackNet model weights not found in '{models_dir}/'. "
            "Download TrackNet_best.pt from the TrackNetV3 repository."
        )

    if not use_inpaintnet:
        inpaintnet_file = None

    def _inference_progress(current, total, message):
        if progress_callback:
            frac = current / max(total, 1)
            progress_callback(frac * 0.8, f"TrackNet: {message}")

    # Run inference
    pred_dict, metadata = run_tracknet_inference(
        video_path=video_path,
        tracknet_path=tracknet_file,
        inpaintnet_path=inpaintnet_file,
        batch_size=batch_size,
        eval_mode=eval_mode,
        max_sample_num=max_sample_num,
        progress_callback=_inference_progress,
    )

    fps = metadata['fps']
    frames_arr = np.array(pred_dict['Frame'])
    x_arr = np.array(pred_dict['X'], dtype=np.float64)
    y_arr = np.array(pred_dict['Y'], dtype=np.float64)
    vis_arr = np.array(pred_dict['Visibility'], dtype=np.float64)
    times_arr = frames_arr.astype(np.float64) / fps

    if progress_callback:
        progress_callback(0.85, "Detecting events...")

    # Run event detection
    detector = EventDetector(fps=fps)
    raw_events = detector.detect(
        x_arr, y_arr, vis_arr,
        fps=fps,
        img_width=metadata['width'],
        img_height=metadata['height'],
    )

    events = [
        BallEvent(
            frame=e.frame,
            time=e.time,
            x=e.x,
            y=e.y,
            event_type=e.event_type,
            confidence=e.confidence,
            rule=e.rule,
        )
        for e in raw_events
    ]

    if progress_callback:
        progress_callback(1.0, "TrackNet analysis complete")

    return TrackNetResult(
        frames=frames_arr,
        times=times_arr,
        x_positions=x_arr,
        y_positions=y_arr,
        visibility=vis_arr,
        events=events,
        fps=fps,
    )


def analyze_tracknet_windows(
        video_path: str,
        windows: List[tuple],
        models_dir: str = 'models',
        tracknet_file: Optional[str] = None,
        inpaintnet_file: Optional[str] = None,
        use_inpaintnet: bool = True,
        batch_size: int = 8,
        eval_mode: str = 'weight',
        max_sample_num: int = 500,
        progress_callback: Optional[Callable] = None,
) -> List[TrackNetResult]:
    """Run TrackNet on multiple small time windows.

    Loads model once, processes each window separately.
    Returns one TrackNetResult per window.

    Args:
        video_path: Path to input video file.
        windows: List of (start_sec, end_sec) time windows.
        models_dir: Directory containing model weight files.
        progress_callback: Optional callable(fraction, message).

    Returns:
        List of TrackNetResult, one per window.
    """
    if not _check_torch_available():
        raise ImportError(
            "PyTorch is required for TrackNet analysis. "
            "Install with: pip install torch"
        )

    from core.tracknet_vendor.inference import run_tracknet_inference
    from core.tracknet_vendor.event_detector import EventDetector

    # Find model weights
    if tracknet_file is None:
        tracknet_file, auto_inpaint = _find_model_weights(models_dir)
        if inpaintnet_file is None:
            inpaintnet_file = auto_inpaint

    if tracknet_file is None:
        raise FileNotFoundError(
            f"TrackNet model weights not found in '{models_dir}/'. "
            "Download TrackNet_best.pt from the TrackNetV3 repository."
        )

    if not use_inpaintnet:
        inpaintnet_file = None

    # Get video FPS for frame conversion
    import cv2
    cap = cv2.VideoCapture(video_path)
    fps = int(cap.get(cv2.CAP_PROP_FPS)) or 30
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    cap.release()

    results = []
    total_windows = len(windows)

    for wi, (start_sec, end_sec) in enumerate(windows):
        if progress_callback:
            frac = wi / max(total_windows, 1)
            progress_callback(frac, f"TrackNet window {wi + 1}/{total_windows}: "
                              f"{start_sec:.1f}s-{end_sec:.1f}s")

        # Convert time window to frame range
        start_frame = max(0, int(start_sec * fps))
        end_frame = int(end_sec * fps)

        def _window_progress(current, total, message):
            if progress_callback:
                base = wi / max(total_windows, 1)
                window_frac = current / max(total, 1) / total_windows
                progress_callback(base + window_frac * 0.8, message)

        # Run inference on this window
        pred_dict, metadata = run_tracknet_inference(
            video_path=video_path,
            tracknet_path=tracknet_file,
            inpaintnet_path=inpaintnet_file,
            batch_size=batch_size,
            eval_mode=eval_mode,
            max_sample_num=max_sample_num,
            frame_range=(start_frame, end_frame),
            progress_callback=_window_progress,
        )

        window_fps = metadata['fps']
        frames_arr = np.array(pred_dict['Frame'])
        x_arr = np.array(pred_dict['X'], dtype=np.float64)
        y_arr = np.array(pred_dict['Y'], dtype=np.float64)
        vis_arr = np.array(pred_dict['Visibility'], dtype=np.float64)
        times_arr = frames_arr.astype(np.float64) / window_fps

        # Run event detection on this window
        detector = EventDetector(fps=window_fps)
        raw_events = detector.detect(
            x_arr, y_arr, vis_arr,
            fps=window_fps,
            img_width=metadata['width'],
            img_height=metadata['height'],
        )

        events = [
            BallEvent(
                frame=e.frame,
                time=e.time,
                x=e.x,
                y=e.y,
                event_type=e.event_type,
                confidence=e.confidence,
                rule=e.rule,
            )
            for e in raw_events
        ]

        results.append(TrackNetResult(
            frames=frames_arr,
            times=times_arr,
            x_positions=x_arr,
            y_positions=y_arr,
            visibility=vis_arr,
            events=events,
            fps=window_fps,
        ))

    if progress_callback:
        progress_callback(1.0, f"TrackNet: {total_windows} windows complete")

    return results
