"""Audio analysis module: extract audio, detect racket hit onsets, filter false positives.

Uses a multi-signal approach for high accuracy:
1. RMS energy gating — only detect onsets during loud (rally) periods
2. Onset detection — peak-picking on band-filtered onset envelope
3. Multi-feature filtering — crest factor, loudness, spectral flatness
4. Density filtering — remove isolated onsets
"""

from __future__ import annotations

import os
import subprocess
import tempfile
from dataclasses import dataclass
from pathlib import Path
from typing import Optional, Callable

import librosa
import numpy as np
import soundfile as sf

from config import AudioParams


@dataclass
class DetectionResult:
    onset_times: np.ndarray
    onset_envelope: np.ndarray
    rms_energy: np.ndarray
    sample_rate: int
    hop_length: int
    audio_duration: float
    foot_activity_times: Optional[np.ndarray] = None
    foot_activity_energy: Optional[np.ndarray] = None
    clean_audio_path: Optional[str] = None  # path to noise-reduced WAV file


def _get_ffmpeg():
    """Get ffmpeg binary path."""
    import shutil
    if shutil.which("ffmpeg"):
        return "ffmpeg"
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        return "ffmpeg"


def extract_audio(video_path: str, output_wav: Optional[str] = None,
                  sample_rate: int = 22050) -> str:
    """Extract mono audio from video using ffmpeg. Returns path to WAV file."""
    if output_wav is None:
        fd, output_wav = tempfile.mkstemp(suffix=".wav")
        os.close(fd)

    cmd = [
        _get_ffmpeg(), "-y", "-i", video_path,
        "-vn", "-ac", "1", "-ar", str(sample_rate),
        "-f", "wav", output_wav,
    ]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=120)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg audio extraction failed: {result.stderr[:500]}")
    return output_wav


def reduce_noise(y: np.ndarray, sr: int, hop_length: int = 512,
                  noise_percentile: float = 15.0,
                  oversubtraction: float = 1.0,
                  spectral_floor: float = 0.08) -> np.ndarray:
    """Reduce background noise using spectral subtraction.

    Estimates noise profile from quiet portions of audio (between rallies),
    then subtracts it from the full signal. This reduces constant sounds
    from adjacent courts while preserving louder main-court sounds.

    Args:
        y: Audio time series.
        sr: Sample rate.
        hop_length: STFT hop length.
        noise_percentile: Percentile of RMS below which frames are "quiet".
        oversubtraction: Factor to multiply noise profile (higher = more aggressive).
        spectral_floor: Minimum fraction of original magnitude to keep (prevents artifacts).

    Returns:
        Noise-reduced audio signal.
    """
    # 1. Compute STFT
    S = librosa.stft(y, hop_length=hop_length)
    magnitude = np.abs(S)
    phase = np.angle(S)

    # 2. RMS per frame to find quiet frames
    frame_rms = np.mean(magnitude, axis=0)
    threshold = np.percentile(frame_rms, noise_percentile)
    quiet_mask = frame_rms <= threshold

    if np.sum(quiet_mask) < 5:
        # Not enough quiet frames — return original
        return y

    # 3. Noise profile = average magnitude spectrum of quiet frames
    noise_profile = np.mean(magnitude[:, quiet_mask], axis=1, keepdims=True)

    # 4. Spectral subtraction with floor to prevent "musical noise"
    clean_magnitude = np.maximum(
        magnitude - oversubtraction * noise_profile,
        spectral_floor * magnitude,
    )

    # 5. Reconstruct audio
    clean_S = clean_magnitude * np.exp(1j * phase)
    y_clean = librosa.istft(clean_S, hop_length=hop_length, length=len(y))

    return y_clean


def detect_foot_activity(y: np.ndarray, sr: int,
                         hop_length: int = 512,
                         fmin: float = 200.0,
                         fmax: float = 1500.0) -> tuple:
    """Detect foot movement activity in the low-frequency band.

    Shoe squeaks, lunges, and foot movements on court surfaces produce
    sounds in the 200-1500Hz range. These are louder from the main court
    (closer to mic) than from adjacent courts.

    Args:
        y: Audio time series.
        sr: Sample rate.
        hop_length: STFT hop length.
        fmin: Low frequency cutoff (Hz).
        fmax: High frequency cutoff (Hz).

    Returns:
        (times, energy) arrays for foot activity.
    """
    # Compute onset envelope in the foot-frequency band
    foot_env = librosa.onset.onset_strength(
        y=y, sr=sr,
        hop_length=hop_length,
        aggregate=np.median,
        fmin=fmin,
        fmax=fmax,
        n_mels=32,
    )
    # Smooth with a 0.5s window to get activity envelope
    smooth_frames = max(1, int(0.5 * sr / hop_length))
    kernel = np.ones(smooth_frames) / smooth_frames
    foot_energy = np.convolve(foot_env, kernel, mode='same')

    # Convert frame indices to times
    times = librosa.frames_to_time(
        np.arange(len(foot_energy)), sr=sr, hop_length=hop_length
    )

    return times, foot_energy


def compute_rms_energy(y: np.ndarray, sr: int, hop_length: int = 512) -> np.ndarray:
    """Compute RMS energy per frame."""
    return librosa.feature.rms(y=y, frame_length=2048, hop_length=hop_length)[0]


def compute_energy_gate(rms: np.ndarray, sr: int, hop_length: int,
                        gate_smooth_seconds: float = 0.75) -> np.ndarray:
    """Create a binary energy gate that marks high-energy (rally) regions.

    During rallies, RMS energy is significantly higher than during dead time
    (walking, picking up shuttles). This gate zeros out quiet regions so
    onsets can only be detected during loud periods.

    Uses adaptive thresholding: median + 1.5 * MAD of RMS energy.
    Then smooths with a rolling maximum to bridge brief quiet gaps within
    rallies (e.g., shuttle flight time between shots).
    """
    # Adaptive threshold: separates rally energy from dead-time energy
    median_rms = np.median(rms)
    mad = np.median(np.abs(rms - median_rms))
    threshold = median_rms + 1.5 * mad

    # Binary mask: above threshold = potentially active
    mask = (rms > threshold).astype(float)

    # Rolling maximum over ~1.5s window to bridge brief quiet gaps within rallies
    # (shuttle flight time between consecutive shots is typically 0.3-1.5s)
    window_frames = max(1, int(gate_smooth_seconds * sr / hop_length))
    kernel = np.ones(window_frames)
    smoothed = np.convolve(mask, kernel, mode='same')
    gate = (smoothed > 0).astype(float)

    return gate


def compute_onset_envelope(y: np.ndarray, sr: int, params: AudioParams) -> np.ndarray:
    """Compute onset strength envelope with frequency band filtering.

    fmin=2000 filters out footsteps, crowd rumble, and shoe squeaks.
    fmax=10000 filters out hiss and electronic noise.
    Racket-shuttlecock hits have strong energy in the 2-10kHz band.
    """
    onset_env = librosa.onset.onset_strength(
        y=y, sr=sr,
        hop_length=params.hop_length,
        aggregate=np.median,
        fmin=params.fmin,
        fmax=params.fmax,
        n_mels=params.n_mels,
    )
    return onset_env


def detect_onsets(onset_env: np.ndarray, sr: int, params: AudioParams) -> np.ndarray:
    """Pick peaks from the onset envelope.

    delta controls sensitivity (lower = more sensitive).
    wait prevents double-triggering from reverb/echo.
    """
    onset_frames = librosa.onset.onset_detect(
        onset_envelope=onset_env,
        sr=sr,
        hop_length=params.hop_length,
        backtrack=True,
        delta=params.onset_delta,
        wait=params.onset_wait,
    )
    onset_times = librosa.frames_to_time(
        onset_frames, sr=sr, hop_length=params.hop_length
    )
    return onset_times


def filter_onsets(onset_times: np.ndarray, y: np.ndarray, sr: int,
                  params: AudioParams) -> np.ndarray:
    """Apply multi-feature false-positive filtering.

    Filters applied:
    1. Minimum loudness (dBFS) — reject quiet sounds
    2. Crest factor (sharpness) — ratio of peak to RMS, rejects sustained sounds
    3. Spectral flatness — racket hits are broadband (high flatness),
       speech/tonal sounds are narrow (low flatness)
    """
    if len(onset_times) == 0:
        return onset_times

    # Pre-compute STFT for spectral flatness
    S = np.abs(librosa.stft(y, hop_length=params.hop_length))

    filtered = []
    for t in onset_times:
        sample_idx = int(t * sr)
        frame_idx = int(t * sr / params.hop_length)

        # Window around onset for peak measurement (50ms)
        peak_half = int(0.025 * sr)
        peak_start = max(0, sample_idx - peak_half)
        peak_end = min(len(y), sample_idx + peak_half)
        peak_window = y[peak_start:peak_end]

        if len(peak_window) == 0:
            continue

        peak_amplitude = np.max(np.abs(peak_window))

        # Filter 1: Minimum loudness check (dBFS)
        if peak_amplitude > 0:
            peak_db = 20 * np.log10(peak_amplitude + 1e-10)
        else:
            continue
        if peak_db < params.min_peak_db:
            continue

        # Filter 2: Crest factor (sharpness) — peak / RMS in 200ms window
        rms_half = int(0.1 * sr)
        rms_start = max(0, sample_idx - rms_half)
        rms_end = min(len(y), sample_idx + rms_half)
        rms_window = y[rms_start:rms_end]
        rms_val = np.sqrt(np.mean(rms_window ** 2))

        if rms_val > 0:
            crest_factor = peak_amplitude / rms_val
        else:
            continue

        if crest_factor < params.min_sharpness:
            continue

        # Filter 3: Spectral flatness — racket hits are broadband (high flatness)
        # Geometric mean / arithmetic mean of power spectrum
        if frame_idx < S.shape[1]:
            spectrum = S[:, frame_idx] ** 2 + 1e-10
            geo_mean = np.exp(np.mean(np.log(spectrum)))
            arith_mean = np.mean(spectrum)
            flatness = geo_mean / arith_mean if arith_mean > 0 else 0

            # Racket hits typically have flatness > 0.01 (broadband)
            # Speech/tonal sounds have flatness < 0.005
            if flatness < 0.005:
                continue

        filtered.append(t)

    return np.array(filtered) if filtered else np.array([])


def deduplicate_onsets(onset_times: np.ndarray, min_gap: float = 0.5) -> np.ndarray:
    """Remove onsets that are too close together.

    In badminton, two consecutive shots cannot happen faster than ~0.5s apart.
    When a loud event (smash, clap) triggers multiple onset detections,
    keep only the first one in each cluster.
    """
    if len(onset_times) <= 1:
        return onset_times

    sorted_times = np.sort(onset_times)
    kept = [sorted_times[0]]
    for t in sorted_times[1:]:
        if t - kept[-1] >= min_gap:
            kept.append(t)
    return np.array(kept)


def density_filter(onset_times: np.ndarray, params: AudioParams) -> np.ndarray:
    """Remove isolated onsets that are likely noise, not part of a rally.

    An onset is kept only if it has at least min_onset_neighbors other onsets
    within onset_neighbor_window seconds. This eliminates "bridge" onsets
    (shoe squeaks, claps, shuttle pickups) that would otherwise chain
    separate rallies together.
    """
    if len(onset_times) <= params.min_onset_neighbors:
        return onset_times

    filtered = []
    for t in onset_times:
        # Count onsets within the time window (excluding self)
        neighbors = np.sum(np.abs(onset_times - t) <= params.onset_neighbor_window) - 1
        if neighbors >= params.min_onset_neighbors:
            filtered.append(t)

    return np.array(filtered) if filtered else np.array([])


def analyze_audio(video_path: str, params: Optional[AudioParams] = None,
                  progress_callback=None) -> DetectionResult:
    """Full audio analysis pipeline with multi-signal approach.

    Pipeline:
    1. Extract audio from video
    2. Apply spectral subtraction noise reduction (removes adjacent court noise)
    3. Compute RMS energy → create energy gate (high-energy = rally regions)
    4. Compute onset envelope → apply energy gate → detect onsets only in loud regions
    5. Filter onsets by loudness, crest factor, spectral flatness
    6. Density filter to remove isolated noise onsets
    7. Detect foot activity in low-frequency band (court proximity signal)
    """
    if params is None:
        params = AudioParams()

    if progress_callback:
        progress_callback(0.05, "Extracting audio from video...")

    wav_path = extract_audio(video_path, sample_rate=params.sample_rate)

    try:
        if progress_callback:
            progress_callback(0.15, "Loading audio...")

        y, sr = librosa.load(wav_path, sr=params.sample_rate)
        audio_duration = len(y) / sr

        if progress_callback:
            progress_callback(0.16, "Applying noise reduction...")

        # Step 1: Noise reduction — spectral subtraction to remove adjacent court sounds
        y_clean = reduce_noise(y, sr, hop_length=params.hop_length)

        # Save noise-reduced audio for output video
        clean_audio_path = wav_path.replace(".wav", "_clean.wav")
        sf.write(clean_audio_path, y_clean, sr)

        if progress_callback:
            progress_callback(0.18, "Computing RMS energy...")

        # Step 2: Compute RMS energy and energy gate on cleaned audio
        rms = compute_rms_energy(y_clean, sr, params.hop_length)
        energy_gate = compute_energy_gate(rms, sr, params.hop_length)

        if progress_callback:
            progress_callback(0.20, "Computing onset envelope...")

        # Step 3: Compute onset envelope and apply energy gate
        onset_env = compute_onset_envelope(y_clean, sr, params)

        # Apply energy gate: zero out onset envelope during quiet (dead-time) regions
        min_len = min(len(onset_env), len(energy_gate))
        gated_env = onset_env[:min_len] * energy_gate[:min_len]

        if progress_callback:
            progress_callback(0.25, "Detecting shot onsets (energy-gated)...")

        # Step 4: Detect onsets from energy-gated envelope
        onset_times = detect_onsets(gated_env, sr, params)

        if progress_callback:
            progress_callback(0.30, f"Filtering {len(onset_times)} candidate onsets...")

        # Step 5: Multi-feature filtering (loudness, crest factor, spectral flatness)
        # Use cleaned audio for filtering
        onset_times = filter_onsets(onset_times, y_clean, sr, params)

        if progress_callback:
            progress_callback(0.33, f"Density filtering {len(onset_times)} onsets...")

        # Step 6: Density filter to remove isolated noise
        onset_times = density_filter(onset_times, params)

        # Step 7: Deduplicate — enforce minimum 0.5s gap between shots
        onset_times = deduplicate_onsets(onset_times, min_gap=0.5)

        if progress_callback:
            progress_callback(0.34, "Detecting foot activity...")

        # Step 8: Foot activity detection (court proximity signal in 200-1500Hz band)
        foot_times, foot_energy = detect_foot_activity(y_clean, sr, params.hop_length)

        if progress_callback:
            progress_callback(0.35, f"Detected {len(onset_times)} racket hits")

        return DetectionResult(
            onset_times=onset_times,
            onset_envelope=gated_env,
            rms_energy=rms,
            sample_rate=sr,
            hop_length=params.hop_length,
            audio_duration=audio_duration,
            foot_activity_times=foot_times,
            foot_activity_energy=foot_energy,
            clean_audio_path=clean_audio_path,
        )
    finally:
        Path(wav_path).unlink(missing_ok=True)
