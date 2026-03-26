"""
Rule-based event detector for shuttlecock trajectories.
Adapted from github.com/ZSHYC/TrackNet-V3-based-Badminton

Detects two types of events from ball trajectory:
- Hit: racket strike (sharp direction change + sustained speed after)
- Landing: shuttle hits ground (speed drops + y stabilizes)
"""

import numpy as np
from dataclasses import dataclass, field
from typing import List, Optional, Dict


@dataclass
class BallEvent:
    """A detected event in the ball trajectory."""
    frame: int
    time: float            # seconds
    x: float
    y: float
    event_type: str        # 'hit', 'landing', 'out_of_frame'
    confidence: float = 0.0
    rule: str = ''
    features: Dict = field(default_factory=dict)


class EventDetector:
    """Detects hit and landing events from TrackNet ball coordinates.

    Uses kinematics-based rules:
    - Hit detection: velocity reversal in x or y direction with maintained speed
    - Landing detection: speed drop with sustained low speed after
    """

    def __init__(self,
                 fps: int = 30,
                 # Hit detection
                 min_speed_at_hit: float = 5.0,
                 vy_reversal_threshold: float = 3.0,
                 acc_threshold: float = 8.0,
                 # Landing detection
                 speed_drop_ratio: float = 0.3,
                 min_speed_before_landing: float = 10.0,
                 max_speed_after_landing: float = 5.0,
                 low_speed_threshold: float = 3.0,
                 low_speed_hold_window: int = 3,
                 low_speed_ratio: float = 0.7,
                 # General
                 min_visible_before: int = 3,
                 merge_window_sec: float = 0.5,
                 smooth_window: int = 5,
                 edge_margin: int = 20):
        self.fps = fps
        self.min_speed_at_hit = min_speed_at_hit
        self.vy_reversal_threshold = vy_reversal_threshold
        self.acc_threshold = acc_threshold
        self.speed_drop_ratio = speed_drop_ratio
        self.min_speed_before_landing = min_speed_before_landing
        self.max_speed_after_landing = max_speed_after_landing
        self.low_speed_threshold = low_speed_threshold
        self.low_speed_hold_window = low_speed_hold_window
        self.low_speed_ratio = low_speed_ratio
        self.min_visible_before = min_visible_before
        self.merge_window_sec = merge_window_sec
        self.smooth_window = smooth_window
        self.edge_margin = edge_margin

    def detect(self, x: np.ndarray, y: np.ndarray, visibility: np.ndarray,
               fps: Optional[int] = None, img_width: int = 512,
               img_height: int = 288) -> List[BallEvent]:
        """Detect hit and landing events from ball trajectory.

        Args:
            x: ball x coordinates per frame
            y: ball y coordinates per frame
            visibility: 1=visible, 0=not visible per frame
            fps: video FPS (overrides constructor value)
            img_width: frame width (for edge detection)
            img_height: frame height (for edge detection)

        Returns:
            List of BallEvent sorted by frame number
        """
        if fps is None:
            fps = self.fps

        x = np.asarray(x, dtype=np.float64)
        y = np.asarray(y, dtype=np.float64)
        visibility = np.asarray(visibility, dtype=np.float64)
        n = len(x)

        if n < self.min_visible_before + 2:
            return []

        # Scale thresholds based on resolution (defaults tuned for 1920×1080)
        res_scale = max(img_width, img_height) / 1080.0
        vy_th = self.vy_reversal_threshold * res_scale
        min_speed = self.min_speed_at_hit * res_scale
        acc_th = self.acc_threshold * res_scale
        speed_before_landing = self.min_speed_before_landing * res_scale
        speed_after_landing = self.max_speed_after_landing * res_scale
        low_speed_th = self.low_speed_threshold * res_scale

        # Smooth coordinates to reduce noise-induced velocity reversals
        if self.smooth_window > 1:
            kernel = np.ones(self.smooth_window) / self.smooth_window
            x_s = np.convolve(x, kernel, mode='same')
            y_s = np.convolve(y, kernel, mode='same')
            # Only smooth visible positions
            x_s[visibility == 0] = x[visibility == 0]
            y_s[visibility == 0] = y[visibility == 0]
        else:
            x_s, y_s = x, y

        # Compute kinematics from smoothed coordinates
        v_x = np.gradient(x_s)
        v_y = np.gradient(y_s)
        a_x = np.gradient(v_x)
        a_y = np.gradient(v_y)
        speed = np.sqrt(v_x**2 + v_y**2)
        acceleration = np.sqrt(a_x**2 + a_y**2)

        # Clean NaN/Inf
        for arr in [speed, acceleration, v_x, v_y]:
            np.nan_to_num(arr, copy=False, nan=0.0, posinf=0.0, neginf=0.0)

        candidates = []

        for t in range(self.min_visible_before, n - 1):
            if visibility[t] == 0:
                continue
            visible_count = np.sum(visibility[max(0, t - self.min_visible_before):t + 1])
            if visible_count < self.min_visible_before:
                continue

            event = None

            # --- Hit rules (priority order) ---

            # 1. Y velocity reversal
            if event is None and t > 0 and t + 1 < n:
                if visibility[t - 1] == 1 and visibility[t + 1] == 1:
                    vy_b, vy_a = v_y[t - 1], v_y[t + 1]
                    is_rev = ((vy_b > vy_th and vy_a < -vy_th) or
                              (vy_b < -vy_th and vy_a > vy_th))
                    if is_rev and speed[t + 1] >= min_speed:
                        event = BallEvent(
                            frame=t, time=t / fps, x=float(x[t]), y=float(y[t]),
                            event_type='hit', confidence=0.85, rule='vy_reversal',
                            features={'vy_before': float(vy_b), 'vy_after': float(vy_a)})

            # 2. X velocity reversal
            if event is None and t > 0 and t + 1 < n:
                if visibility[t - 1] == 1 and visibility[t + 1] == 1:
                    vx_b, vx_a = v_x[t - 1], v_x[t + 1]
                    is_rev = ((vx_b > vy_th and vx_a < -vy_th) or
                              (vx_b < -vy_th and vx_a > vy_th))
                    if is_rev and speed[t + 1] >= min_speed:
                        event = BallEvent(
                            frame=t, time=t / fps, x=float(x[t]), y=float(y[t]),
                            event_type='hit', confidence=0.80, rule='vx_reversal',
                            features={'vx_before': float(vx_b), 'vx_after': float(vx_a)})

            # 3. Acceleration peak
            if event is None and t > 1 and t + 1 < n:
                if visibility[t - 1] == 1 and visibility[t] == 1 and visibility[t + 1] == 1:
                    if (acceleration[t] > acceleration[t - 1] and
                            acceleration[t] > acceleration[t + 1] and
                            acceleration[t] > acc_th):
                        event = BallEvent(
                            frame=t, time=t / fps, x=float(x[t]), y=float(y[t]),
                            event_type='hit', confidence=0.75, rule='acceleration_peak',
                            features={'acc': float(acceleration[t])})

            # --- Landing rules ---

            # 4. Speed step (high -> low): requires ball was moving fast before
            if event is None and t > 0:
                if visibility[t] == 1 and visibility[t - 1] == 1:
                    if speed[t] <= low_speed_th and speed[t - 1] >= speed_before_landing:
                        # Check sustained low speed after this point
                        post_frames = max(4, int(0.1 * fps))  # ~0.1s window
                        post_end = min(n, t + post_frames + 1)
                        post_speeds = speed[t:post_end]
                        post_vis = visibility[t:post_end]
                        if len(post_speeds) > 0:
                            low_mask = (post_speeds <= low_speed_th) & (post_vis == 1)
                            lr = float(np.sum(low_mask)) / max(1, int(np.sum(post_vis)))
                            if lr >= self.low_speed_ratio:
                                event = BallEvent(
                                    frame=t, time=t / fps, x=float(x[t]), y=float(y[t]),
                                    event_type='landing', confidence=0.90, rule='speed_step',
                                    features={'speed_before': float(speed[t - 1]),
                                              'speed_at': float(speed[t])})

            # 5. Speed drop
            if event is None and t > 0 and t + 1 < n:
                if speed[t - 1] >= speed_before_landing:
                    ratio = speed[t] / (speed[t - 1] + 1e-6)
                    speed_after = speed[t + 1] if visibility[t + 1] == 1 else 0
                    if ratio < self.speed_drop_ratio and speed_after <= speed_after_landing:
                        event = BallEvent(
                            frame=t, time=t / fps, x=float(x[t]), y=float(y[t]),
                            event_type='landing', confidence=0.80, rule='speed_drop',
                            features={'speed_ratio': float(ratio)})

            # 6. Visibility drop (ball disappears)
            if event is None and t + 1 < n:
                if visibility[t] == 1 and visibility[t + 1] == 0:
                    recent_speed = np.mean(speed[max(0, t - 3):t + 1])
                    if recent_speed >= speed_before_landing:
                        is_edge = (x[t] < self.edge_margin or x[t] > img_width - self.edge_margin or
                                   y[t] < self.edge_margin or y[t] > img_height - self.edge_margin)
                        if is_edge or v_y[t] < -1.0 or y[t] < img_height * 0.15:
                            event = BallEvent(
                                frame=t, time=t / fps, x=float(x[t]), y=float(y[t]),
                                event_type='out_of_frame', confidence=0.45,
                                rule='visibility_drop')
                        else:
                            event = BallEvent(
                                frame=t, time=t / fps, x=float(x[t]), y=float(y[t]),
                                event_type='landing', confidence=0.55,
                                rule='visibility_drop')

            if event is not None:
                candidates.append(event)

        # Check trajectory end
        self._check_trajectory_end(x, y, visibility, speed, fps, candidates, low_speed_th)

        # Merge nearby candidates (FPS-aware window)
        candidates = self._merge_nearby(candidates, fps=fps)
        candidates.sort(key=lambda e: e.frame)
        return candidates

    def _check_trajectory_end(self, x, y, visibility, speed, fps, candidates, low_speed_th=None):
        """Check for landing at end of visible trajectory."""
        if low_speed_th is None:
            low_speed_th = self.low_speed_threshold
        visible_idx = np.where(visibility == 1)[0]
        if len(visible_idx) == 0:
            return
        last_vis = int(visible_idx[-1])
        if last_vis <= self.min_visible_before:
            return

        # Don't duplicate if we already have a candidate nearby
        for c in candidates:
            if abs(c.frame - last_vis) <= 3 and c.confidence > 0.65:
                return

        # Look for start of low-speed tail
        idx = last_vis
        while idx >= 0:
            if visibility[idx] != 1:
                idx -= 1
                continue
            if speed[idx] <= low_speed_th:
                idx -= 1
                continue
            break
        tail_start = idx + 1

        if tail_start <= last_vis:
            low_len = sum(1 for i in range(tail_start, last_vis + 1)
                          if visibility[i] == 1 and speed[i] <= low_speed_th)
            if low_len >= self.low_speed_hold_window:
                candidates.append(BallEvent(
                    frame=tail_start, time=tail_start / fps,
                    x=float(x[tail_start]), y=float(y[tail_start]),
                    event_type='landing', confidence=0.88, rule='trajectory_end'))
                return

        # Fallback: last visible frame
        candidates.append(BallEvent(
            frame=last_vis, time=last_vis / fps,
            x=float(x[last_vis]), y=float(y[last_vis]),
            event_type='landing', confidence=0.65, rule='trajectory_end'))

    def _merge_nearby(self, candidates: List[BallEvent], fps: int = None) -> List[BallEvent]:
        """Merge candidates within merge_window_sec, keeping highest priority."""
        if len(candidates) <= 1:
            return candidates

        if fps is None:
            fps = self.fps
        merge_frames = max(3, int(self.merge_window_sec * fps))

        rule_priority = {
            'vy_reversal': 7, 'vx_reversal': 6, 'acceleration_peak': 5,
            'speed_step': 5, 'speed_drop': 4, 'visibility_drop': 3,
            'trajectory_end': 3
        }

        candidates.sort(key=lambda e: e.frame)
        merged = []
        i = 0
        while i < len(candidates):
            group = [candidates[i]]
            j = i + 1
            while j < len(candidates) and candidates[j].frame - candidates[i].frame <= merge_frames:
                group.append(candidates[j])
                j += 1
            best = max(group, key=lambda e: (rule_priority.get(e.rule, 0), e.confidence))
            merged.append(best)
            i = j
        return merged
