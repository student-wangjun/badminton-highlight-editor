"""Video processing: segment extraction and concatenation using ffmpeg."""

from __future__ import annotations

import os
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Callable, List, Optional, Tuple

from core.rally_segmenter import VideoSegment
from config import VideoParams


def _get_ffmpeg_path() -> str:
    """Get the ffmpeg binary path, checking system PATH and imageio-ffmpeg."""
    # Try system PATH first
    if shutil.which("ffmpeg"):
        return "ffmpeg"
    # Fall back to imageio-ffmpeg bundled binary
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except (ImportError, RuntimeError):
        return "ffmpeg"


def _get_ffprobe_path() -> str:
    """Get the ffprobe binary path."""
    if shutil.which("ffprobe"):
        return "ffprobe"
    # imageio-ffmpeg bundles ffmpeg but not ffprobe; derive path
    try:
        import imageio_ffmpeg
        ffmpeg_path = imageio_ffmpeg.get_ffmpeg_exe()
        # ffprobe is usually alongside ffmpeg in the same dir
        ffprobe = ffmpeg_path.replace("ffmpeg", "ffprobe")
        if os.path.isfile(ffprobe):
            return ffprobe
        # Some builds have ffprobe as part of the same binary
        return ffmpeg_path
    except (ImportError, RuntimeError):
        return "ffprobe"


def check_ffmpeg() -> tuple[bool, str]:
    """Check if ffmpeg is available on the system PATH or via imageio-ffmpeg."""
    ffmpeg = _get_ffmpeg_path()
    try:
        result = subprocess.run(
            [ffmpeg, "-version"], capture_output=True, text=True, timeout=5
        )
        version_line = result.stdout.split("\n")[0]
        return True, version_line
    except FileNotFoundError:
        return False, "ffmpeg not found. Install with: brew install ffmpeg"
    except subprocess.TimeoutExpired:
        return False, "ffmpeg timed out during version check"


def get_video_duration(video_path: str) -> float:
    """Get video duration in seconds using ffprobe."""
    ffprobe = _get_ffprobe_path()
    # If we only have ffmpeg (no ffprobe), use ffmpeg to get duration
    if "ffprobe" not in os.path.basename(ffprobe):
        cmd = [
            ffprobe, "-i", video_path,
            "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
        ]
        # Try with ffmpeg -i fallback
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
            if result.returncode == 0:
                return float(result.stdout.strip())
        except Exception:
            pass
        # Fallback: use ffmpeg -i and parse stderr
        cmd2 = [ffprobe, "-i", video_path]
        result = subprocess.run(cmd2, capture_output=True, text=True, timeout=30)
        # Parse "Duration: HH:MM:SS.ss" from stderr
        import re
        m = re.search(r"Duration:\s*(\d+):(\d+):(\d+(?:\.\d+)?)", result.stderr)
        if m:
            h, mi, s = float(m.group(1)), float(m.group(2)), float(m.group(3))
            return h * 3600 + mi * 60 + s
        raise RuntimeError(f"Could not determine video duration: {result.stderr[:300]}")
    else:
        cmd = [
            ffprobe, "-v", "error",
            "-show_entries", "format=duration",
            "-of", "default=noprint_wrappers=1:nokey=1",
            video_path,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=30)
        if result.returncode != 0:
            raise RuntimeError(f"ffprobe failed: {result.stderr[:300]}")
        return float(result.stdout.strip())


def get_file_size_mb(path: str) -> float:
    """Get file size in megabytes."""
    return os.path.getsize(path) / (1024 * 1024)


def extract_segment(input_path: str, output_path: str,
                    start: float, end: float,
                    params: VideoParams | None = None,
                    clean_audio_path: str | None = None) -> None:
    """Extract a single segment from the video with re-encoding for frame accuracy.

    If clean_audio_path is provided, replaces the original audio track with
    the noise-reduced audio from that WAV file.
    """
    if params is None:
        params = VideoParams()

    duration = end - start

    # Determine codecs based on output file extension
    ext = os.path.splitext(output_path)[1].lower()
    if ext == ".webm":
        vcodec, acodec = "libvpx-vp9", "libopus"
    else:
        vcodec, acodec = "libx264", "aac"

    if clean_audio_path and os.path.isfile(clean_audio_path):
        # Use noise-reduced audio: take video from input, audio from clean WAV
        cmd = [
            _get_ffmpeg_path(), "-y",
            "-ss", f"{start:.3f}",
            "-i", input_path,
            "-ss", f"{start:.3f}",
            "-i", clean_audio_path,
            "-t", f"{duration:.3f}",
            "-map", "0:v:0",    # video from input
            "-map", "1:a:0",    # audio from clean WAV
            "-c:v", vcodec,
        ]
    else:
        cmd = [
            _get_ffmpeg_path(), "-y",
            "-ss", f"{start:.3f}",
            "-i", input_path,
            "-t", f"{duration:.3f}",
            "-c:v", vcodec,
        ]

    # libvpx-vp9 uses -b:v 0 for CRF mode, not -preset
    if vcodec == "libvpx-vp9":
        cmd.extend(["-crf", str(params.crf), "-b:v", "0"])
    else:
        cmd.extend(["-preset", params.preset, "-crf", str(params.crf)])

    cmd.extend(["-c:a", acodec, "-b:a", params.audio_bitrate])

    if params.resolution:
        cmd.extend(["-vf", f"scale={params.resolution}"])

    cmd.append(output_path)

    result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
    if result.returncode != 0:
        raise RuntimeError(f"ffmpeg segment extraction failed: {result.stderr[:500]}")


def concatenate_segments(segment_paths: list[str], output_path: str) -> None:
    """Concatenate multiple segment files into one output using ffmpeg concat demuxer."""
    if not segment_paths:
        raise ValueError("No segments to concatenate")

    # Write concat file list
    fd, list_path = tempfile.mkstemp(suffix=".txt")
    try:
        with os.fdopen(fd, "w") as f:
            for path in segment_paths:
                # Escape single quotes in paths
                escaped = path.replace("'", "'\\''")
                f.write(f"file '{escaped}'\n")

        cmd = [
            _get_ffmpeg_path(), "-y",
            "-f", "concat", "-safe", "0",
            "-i", list_path,
            "-c", "copy",
            output_path,
        ]
        result = subprocess.run(cmd, capture_output=True, text=True, timeout=300)
        if result.returncode != 0:
            raise RuntimeError(f"ffmpeg concatenation failed: {result.stderr[:500]}")
    finally:
        Path(list_path).unlink(missing_ok=True)


def process_video(input_path: str, segments: list[VideoSegment],
                  output_path: str, params: VideoParams | None = None,
                  progress_callback: Callable[[float, str], None] | None = None,
                  clean_audio_path: str | None = None,
                  ) -> None:
    """Extract all segments and concatenate into one highlight video."""
    if params is None:
        params = VideoParams()

    if not segments:
        raise ValueError("No video segments to process")

    temp_dir = tempfile.mkdtemp(prefix="badminton_highlights_")
    segment_paths = []

    try:
        total = len(segments)
        for i, seg in enumerate(segments):
            seg_path = os.path.join(temp_dir, f"segment_{i:04d}.mp4")
            segment_paths.append(seg_path)

            if progress_callback:
                pct = 0.40 + (i / total) * 0.50
                progress_callback(pct, f"Extracting segment {i + 1} of {total}...")

            extract_segment(input_path, seg_path, seg.start, seg.end, params,
                            clean_audio_path=clean_audio_path)

        if progress_callback:
            progress_callback(0.92, "Concatenating segments...")

        concatenate_segments(segment_paths, output_path)

        if progress_callback:
            progress_callback(0.98, "Cleaning up temporary files...")

    finally:
        shutil.rmtree(temp_dir, ignore_errors=True)
