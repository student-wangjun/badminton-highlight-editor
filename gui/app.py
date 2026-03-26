"""Badminton Highlight Editor - Web GUI using Flask."""

from __future__ import annotations

import os
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import traceback
from pathlib import Path
from urllib.parse import urlparse, unquote

from flask import Flask, render_template, request, jsonify, send_file

# Add project root to path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from config import PipelineParams, AudioParams, RallyParams, VideoParams, TrackNetParams
from core.pipeline import HighlightPipeline, PipelineResult
from core.video_processor import check_ffmpeg, extract_segment, get_video_duration
from core.rally_segmenter import VideoSegment

app = Flask(__name__)

# Global state for progress tracking
_state = {
    "fraction": 0.0,
    "message": "Ready",
    "done": True,
    "error": None,
    "result": None,
    "output_path": None,
    # Rally review state
    "rallies": None,       # list of rally dicts for the frontend
    "segments": None,       # list of VideoSegment objects
    "rally_details": None,  # list of Rally objects
    "input_path": None,     # path to input video
    "clip_dir": None,       # temp dir with extracted rally clips
    "params": None,         # current PipelineParams
    "audio_data": None,     # (y, sr) tuple for auto-tune feature extraction
    "clean_audio_path": None,  # path to noise-reduced WAV for output video
}
_lock = threading.Lock()

UPLOAD_DIR = os.path.join(os.path.dirname(__file__), "..", "uploads")
DOWNLOAD_DIR = os.path.join(os.path.dirname(__file__), "..", "downloads")
OUTPUT_DIR = os.path.join(os.path.dirname(__file__), "..", "output-video")
os.makedirs(UPLOAD_DIR, exist_ok=True)
os.makedirs(DOWNLOAD_DIR, exist_ok=True)
os.makedirs(OUTPUT_DIR, exist_ok=True)


def format_duration(seconds: float) -> str:
    m, s = divmod(int(seconds), 60)
    return f"{m}:{s:02d}"


@app.route("/badminton_edit")
def index():
    return render_template("index.html")


@app.route("/badminton_edit/upload", methods=["POST"])
def upload():
    if "file" not in request.files:
        return jsonify({"error": "No file uploaded"}), 400
    f = request.files["file"]
    if f.filename == "":
        return jsonify({"error": "No file selected"}), 400
    save_path = os.path.join(UPLOAD_DIR, f.filename)
    f.save(save_path)
    return jsonify({"path": save_path})


# --- Analyze-only route (Step 1: detect rallies, extract clips) ---

@app.route("/badminton_edit/analyze", methods=["POST"])
def analyze():
    with _lock:
        if not _state["done"]:
            return jsonify({"error": "Already processing a video. Please wait."})

    data = request.json
    input_path = data.get("input_path", "").strip()
    video_url = data.get("video_url", "").strip()

    params = _build_params(data)

    with _lock:
        _state["fraction"] = 0.0
        _state["message"] = "Starting analysis..."
        _state["done"] = False
        _state["error"] = None
        _state["result"] = None
        _state["rallies"] = None
        _state["segments"] = None
        _state["rally_details"] = None
        _state["input_path"] = None
        _state["params"] = params
        _state["audio_data"] = None
        # Clean up old clip dir
        if _state.get("clip_dir") and os.path.isdir(_state["clip_dir"]):
            shutil.rmtree(_state["clip_dir"], ignore_errors=True)
        _state["clip_dir"] = None

    if video_url:
        thread = threading.Thread(
            target=_download_and_analyze,
            args=(video_url, params, data),
            daemon=True,
        )
    else:
        if not input_path or not os.path.isfile(input_path):
            with _lock:
                _state["done"] = True
            return jsonify({"error": f"Input file not found: {input_path}"})
        thread = threading.Thread(
            target=_run_analysis,
            args=(input_path, params),
            daemon=True,
        )

    thread.start()
    return jsonify({"status": "started"})


@app.route("/badminton_edit/clip/<int:rally_id>")
def serve_clip(rally_id):
    """Serve an extracted rally clip for in-browser playback."""
    with _lock:
        clip_dir = _state.get("clip_dir")
    if not clip_dir:
        return jsonify({"error": "No clips available"}), 404

    clip_path = os.path.join(clip_dir, f"rally_{rally_id:04d}.mp4")
    if not os.path.isfile(clip_path):
        return jsonify({"error": f"Clip {rally_id} not found"}), 404

    return send_file(clip_path, mimetype="video/mp4")


@app.route("/badminton_edit/source-video")
def serve_source_video():
    """Serve the original input video for in-browser playback."""
    with _lock:
        input_path = _state.get("input_path")
    if not input_path or not os.path.isfile(input_path):
        return jsonify({"error": "No source video available"}), 404

    return send_file(input_path, mimetype="video/mp4")


@app.route("/badminton_edit/feedback", methods=["POST"])
def feedback():
    """Receive user labels and auto-tune audio params."""
    data = request.json
    labels = data.get("labels", {})  # {rally_id: "complete"|"incomplete"}

    with _lock:
        rally_details = _state.get("rally_details")
        params = _state.get("params")
        input_path = _state.get("input_path")

    if not rally_details or not params:
        return jsonify({"error": "No analysis results to tune from"}), 400

    try:
        import librosa
        from core.auto_tune import extract_rally_features, auto_tune_params

        # Load audio for feature extraction
        from core.audio_analyzer import extract_audio
        wav_path = extract_audio(input_path, sample_rate=params.audio.sample_rate)
        y, sr = librosa.load(wav_path, sr=params.audio.sample_rate)
        Path(wav_path).unlink(missing_ok=True)

        complete_features = []
        incomplete_features = []

        for rally_id_str, label in labels.items():
            rally_id = int(rally_id_str)
            if rally_id >= len(rally_details):
                continue
            rally = rally_details[rally_id]
            features = extract_rally_features(
                rally, rally_id, y, sr, params.audio.hop_length)

            if label == "complete":
                complete_features.append(features)
            elif label == "incomplete":
                incomplete_features.append(features)

        # Auto-tune
        new_audio_params = auto_tune_params(
            complete_features, incomplete_features, params.audio)

        # Build response with param changes
        changes = {}
        for field in ['onset_delta', 'min_sharpness', 'min_peak_db',
                       'onset_neighbor_window']:
            old_val = getattr(params.audio, field)
            new_val = getattr(new_audio_params, field)
            if old_val != new_val:
                changes[field] = {"old": old_val, "new": new_val}

        # Store tuned params
        with _lock:
            _state["params"] = PipelineParams(
                audio=new_audio_params,
                rally=params.rally,
                video=params.video,
                tracknet=params.tracknet,
            )

        return jsonify({
            "status": "ok",
            "complete_count": len(complete_features),
            "incomplete_count": len(incomplete_features),
            "param_changes": changes,
            "tuned_params": {
                "onset_delta": new_audio_params.onset_delta,
                "min_sharpness": new_audio_params.min_sharpness,
                "min_peak_db": new_audio_params.min_peak_db,
                "onset_neighbor_window": new_audio_params.onset_neighbor_window,
            },
        })

    except Exception as e:
        return jsonify({"error": str(e)}), 500


@app.route("/badminton_edit/reanalyze", methods=["POST"])
def reanalyze():
    """Re-run analysis with tuned params."""
    with _lock:
        if not _state["done"]:
            return jsonify({"error": "Already processing."})

        input_path = _state.get("input_path")
        params = _state.get("params")

    if not input_path or not params:
        return jsonify({"error": "No previous analysis to re-run from"}), 400

    with _lock:
        _state["fraction"] = 0.0
        _state["message"] = "Re-analyzing with tuned parameters..."
        _state["done"] = False
        _state["error"] = None
        _state["rallies"] = None
        _state["segments"] = None
        _state["rally_details"] = None
        if _state.get("clip_dir") and os.path.isdir(_state["clip_dir"]):
            shutil.rmtree(_state["clip_dir"], ignore_errors=True)
        _state["clip_dir"] = None

    thread = threading.Thread(
        target=_run_analysis,
        args=(input_path, params),
        daemon=True,
    )
    thread.start()
    return jsonify({"status": "started"})


@app.route("/badminton_edit/generate", methods=["POST"])
def generate():
    """Generate output video from user-selected rallies."""
    with _lock:
        if not _state["done"]:
            return jsonify({"error": "Already processing."})

    data = request.json
    selected_ids = data.get("selected_ids", [])
    video_format = data.get("video_format", "mp4")

    with _lock:
        segments = _state.get("segments")
        input_path = _state.get("input_path")
        params = _state.get("params")
        clean_audio_path = _state.get("clean_audio_path")
        rally_details = _state.get("rally_details")

    if not rally_details or not input_path:
        return jsonify({"error": "No analysis results available"}), 400

    # Build segments from selected rally IDs with proper padding
    pre_pad = params.rally.pre_padding if params else 5.0
    post_pad = params.rally.post_padding if params else 5.0
    video_duration = get_video_duration(input_path)

    selected_segments = []
    for sid in selected_ids:
        if isinstance(sid, int) and sid < len(rally_details):
            rally = rally_details[sid]
            selected_segments.append(VideoSegment(
                start=max(0, rally.start_time - pre_pad),
                end=min(video_duration, rally.end_time + post_pad),
                rally_index=sid,
                shot_count=rally.shot_count,
            ))

    if not selected_segments:
        return jsonify({"error": "No rallies selected"}), 400

    p = Path(input_path)
    output_path = os.path.join(OUTPUT_DIR, f"{p.stem}_highlights.{video_format}")

    with _lock:
        _state["fraction"] = 0.0
        _state["message"] = "Generating highlight video..."
        _state["done"] = False
        _state["error"] = None
        _state["output_path"] = output_path

    thread = threading.Thread(
        target=_run_generate,
        args=(input_path, output_path, selected_segments, params, clean_audio_path),
        daemon=True,
    )
    thread.start()
    return jsonify({"status": "started", "output_path": output_path})


# --- Legacy routes (kept for backward compatibility) ---

@app.route("/badminton_edit/process", methods=["POST"])
def process():
    with _lock:
        if not _state["done"]:
            return jsonify({"error": "Already processing a video. Please wait."})

    data = request.json
    input_path = data.get("input_path", "").strip()
    video_url = data.get("video_url", "").strip()

    if video_url:
        with _lock:
            _state["fraction"] = 0.0
            _state["message"] = "Downloading video from URL..."
            _state["done"] = False
            _state["error"] = None
            _state["result"] = None
            _state["output_path"] = None

        params = _build_params(data)

        thread = threading.Thread(
            target=_download_and_process,
            args=(video_url, params, data),
            daemon=True,
        )
        thread.start()
        return jsonify({"status": "started"})

    if not input_path or not os.path.isfile(input_path):
        return jsonify({"error": f"Input file not found: {input_path}"})

    params = _build_params(data)
    video_format = data.get("video_format", "mp4")

    p = Path(input_path)
    output_path = os.path.join(OUTPUT_DIR, f"{p.stem}_highlights.{video_format}")

    with _lock:
        _state["fraction"] = 0.0
        _state["message"] = "Starting..."
        _state["done"] = False
        _state["error"] = None
        _state["result"] = None
        _state["output_path"] = output_path

    thread = threading.Thread(
        target=_run_pipeline,
        args=(input_path, output_path, params),
        daemon=True,
    )
    thread.start()

    return jsonify({"status": "started", "output_path": output_path})


@app.route("/badminton_edit/progress")
def progress():
    with _lock:
        return jsonify({
            "fraction": _state["fraction"],
            "message": _state["message"],
            "done": _state["done"],
            "error": _state["error"],
            "result": _state["result"],
            "rallies": _state.get("rallies"),
        })


@app.route("/badminton_edit/open-output", methods=["POST"])
def open_output():
    with _lock:
        path = _state.get("output_path")
    if path and os.path.isfile(path):
        subprocess.run(["open", path])
        return jsonify({"status": "ok"})
    return jsonify({"error": "No output file"})


@app.route("/badminton_edit/open-finder", methods=["POST"])
def open_finder():
    with _lock:
        path = _state.get("output_path")
    if path and os.path.isfile(path):
        subprocess.run(["open", "-R", path])
        return jsonify({"status": "ok"})
    return jsonify({"error": "No output file"})


# --- Helper functions ---

QUALITY_MAP = {
    "original": None,
    "1080p": "1920:1080",
    "720p": "1280:720",
    "480p": "854:480",
    "360p": "640:360",
}


def _build_params(data: dict) -> PipelineParams:
    quality = data.get("video_quality", "1080p")
    resolution = QUALITY_MAP.get(quality)

    return PipelineParams(
        audio=AudioParams(),  # Use defaults from config.py
        rally=RallyParams(
            min_shots=data.get("min_shots", 3),
            max_shot_gap=3.0,
            pre_padding=data.get("pre_pad", 3.0),
            post_padding=data.get("post_pad", 3.0),
        ),
        video=VideoParams(
            crf=23,
            resolution=resolution,
        ),
        tracknet=TrackNetParams(
            enabled=data.get("tracknet_enabled", False),
        ),
    )


def _progress_callback(fraction: float, message: str):
    with _lock:
        _state["fraction"] = fraction
        _state["message"] = message


def _run_analysis(input_path: str, params: PipelineParams):
    """Run analyze-only pipeline, then extract rally clips."""
    try:
        pipeline = HighlightPipeline(params)
        result = pipeline.analyze_only(input_path, progress_callback=_progress_callback)

        _progress_callback(0.92, "Extracting rally preview clips...")

        # Sort rallies by shot count (descending), take top 20
        rallies_with_idx = list(enumerate(result.rally_details))
        rallies_with_idx.sort(key=lambda x: x[1].shot_count, reverse=True)
        top_rallies = rallies_with_idx[:20]

        # Extract clips for top rallies
        clip_dir = tempfile.mkdtemp(prefix="rally_clips_")
        rally_dicts = []
        clip_params = VideoParams(crf=28, resolution="854:480")  # low quality for preview

        pre_pad = params.rally.pre_padding
        post_pad = params.rally.post_padding
        video_duration = result.original_duration
        clean_audio = result.clean_audio_path

        for rank, (orig_idx, rally) in enumerate(top_rallies):
            clip_path = os.path.join(clip_dir, f"rally_{orig_idx:04d}.mp4")

            # Compute clip boundaries from rally times + user padding
            start = max(0, rally.start_time - pre_pad)
            end = min(video_duration, rally.end_time + post_pad)

            try:
                extract_segment(input_path, clip_path, start, end, clip_params,
                                clean_audio_path=clean_audio)
            except Exception as e:
                print(f"Failed to extract clip {orig_idx}: {e}", file=sys.stderr)
                continue

            dur = end - start
            rally_dicts.append({
                "id": orig_idx,
                "rank": rank + 1,
                "start": round(start, 1),
                "end": round(end, 1),
                "duration": round(dur, 1),
                "shot_count": rally.shot_count,
                "confidence": round(rally.boundary_confidence, 2),
                "max_gap": round(rally.max_internal_gap, 2),
                "has_clip": True,
            })

            pct = 0.92 + (rank + 1) / len(top_rallies) * 0.07
            _progress_callback(pct, f"Extracting clip {rank + 1}/{len(top_rallies)}...")

        with _lock:
            _state["done"] = True
            _state["fraction"] = 1.0
            _state["message"] = "Analysis complete! Review rallies below."
            _state["rallies"] = rally_dicts
            _state["segments"] = result.segment_details
            _state["rally_details"] = result.rally_details
            _state["input_path"] = input_path
            _state["clip_dir"] = clip_dir
            _state["clean_audio_path"] = clean_audio
            _state["result"] = {
                "total_rallies_found": result.total_rallies_found,
                "rallies_kept": result.rallies_kept,
                "rallies_discarded": result.rallies_discarded,
                "original_duration": result.original_duration,
                "highlight_duration": result.highlight_duration,
                "original_size_mb": result.original_size_mb,
            }

    except Exception as e:
        tb = traceback.format_exc()
        print(f"Analysis error:\n{tb}", file=sys.stderr)
        with _lock:
            _state["done"] = True
            _state["error"] = str(e)
            _state["message"] = "Error occurred"


def _run_generate(input_path: str, output_path: str,
                  selected_segments, params: PipelineParams,
                  clean_audio_path: str | None = None):
    """Generate output from selected segments."""
    try:
        pipeline = HighlightPipeline(params)
        result = pipeline.generate_selected(
            input_path, output_path, selected_segments,
            progress_callback=_progress_callback,
            clean_audio_path=clean_audio_path)

        with _lock:
            _state["done"] = True
            _state["fraction"] = 1.0
            _state["message"] = "Complete!"
            _state["result"] = {
                "output_path": result.output_path,
                "total_rallies_found": result.total_rallies_found,
                "rallies_kept": result.rallies_kept,
                "rallies_discarded": 0,
                "original_duration": result.original_duration,
                "highlight_duration": result.highlight_duration,
                "original_size_mb": result.original_size_mb,
                "output_size_mb": result.output_size_mb,
            }
    except Exception as e:
        tb = traceback.format_exc()
        print(f"Generate error:\n{tb}", file=sys.stderr)
        with _lock:
            _state["done"] = True
            _state["error"] = str(e)
            _state["message"] = "Error occurred"


def _download_video(url: str) -> str:
    """Download a video from URL using yt-dlp or ffmpeg."""
    _progress_callback(0.01, "Analyzing URL...")

    venv_bin = os.path.join(os.path.dirname(__file__), "..", ".venv", "bin")
    yt_dlp_path = os.path.join(venv_bin, "yt-dlp")
    if not os.path.isfile(yt_dlp_path):
        yt_dlp_path = shutil.which("yt-dlp")

    if yt_dlp_path:
        try:
            _progress_callback(0.02, "Downloading with yt-dlp...")
            output_template = os.path.join(DOWNLOAD_DIR, "%(title).80s.%(ext)s")
            cmd = [
                yt_dlp_path,
                "--no-playlist",
                "-f", "bestvideo[height<=1080]+bestaudio/best[height<=1080]/best",
                "--merge-output-format", "mp4",
                "-o", output_template,
                "--print", "after_move:filepath",
                url,
            ]
            result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
            if result.returncode == 0:
                filepath = result.stdout.strip().split("\n")[-1]
                if os.path.isfile(filepath):
                    return filepath
            err_lines = [
                line for line in result.stderr.strip().split("\n")
                if line.strip() and "WARNING" not in line.upper()
                and "NotOpenSSLWarning" not in line
                and "Deprecated Feature" not in line
                and "warnings.warn" not in line
                and "urllib3" not in line
            ]
            err_msg = "\n".join(err_lines) if err_lines else result.stderr.strip()
            if err_msg:
                raise RuntimeError(f"yt-dlp error: {err_msg[:500]}")
        except subprocess.TimeoutExpired:
            raise RuntimeError("Download timed out after 10 minutes.")

    _progress_callback(0.02, "Downloading video directly...")
    parsed = urlparse(url)
    filename = unquote(Path(parsed.path).name) or "downloaded_video"
    if not any(filename.endswith(ext) for ext in (".mp4", ".mov", ".mkv", ".avi", ".m4v")):
        filename += ".mp4"
    filename = re.sub(r'[^\w\-.]', '_', filename)
    save_path = os.path.join(DOWNLOAD_DIR, filename)

    cmd = ["ffmpeg", "-y", "-i", url, "-c", "copy", save_path]
    result = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
    if result.returncode != 0:
        raise RuntimeError(f"Failed to download video: {result.stderr[:300]}")

    return save_path


def _download_and_analyze(url: str, params: PipelineParams, data: dict):
    """Download video from URL, then run analysis."""
    try:
        video_path = _download_video(url)
        _progress_callback(0.05, f"Downloaded: {os.path.basename(video_path)}")
        _run_analysis(video_path, params)
    except Exception as e:
        tb = traceback.format_exc()
        print(f"Download+Analysis error:\n{tb}", file=sys.stderr)
        with _lock:
            _state["done"] = True
            _state["error"] = str(e)
            _state["message"] = "Error occurred"


def _download_and_process(url: str, params: PipelineParams, data: dict):
    """Download video from URL, then run the full highlight pipeline."""
    try:
        video_path = _download_video(url)
        _progress_callback(0.05, f"Downloaded: {os.path.basename(video_path)}")

        p = Path(video_path)
        video_format = data.get("video_format", "mp4")
        output_path = os.path.join(OUTPUT_DIR, f"{p.stem}_highlights.{video_format}")

        with _lock:
            _state["output_path"] = output_path

        pipeline = HighlightPipeline(params)
        result = pipeline.run(video_path, output_path, progress_callback=_progress_callback)
        with _lock:
            _state["done"] = True
            _state["fraction"] = 1.0
            _state["message"] = "Complete!"
            _state["result"] = {
                "output_path": result.output_path,
                "total_rallies_found": result.total_rallies_found,
                "rallies_kept": result.rallies_kept,
                "rallies_discarded": result.rallies_discarded,
                "original_duration": result.original_duration,
                "highlight_duration": result.highlight_duration,
                "original_size_mb": result.original_size_mb,
                "output_size_mb": result.output_size_mb,
            }
    except Exception as e:
        tb = traceback.format_exc()
        print(f"Download+Pipeline error:\n{tb}", file=sys.stderr)
        with _lock:
            _state["done"] = True
            _state["error"] = str(e)
            _state["message"] = "Error occurred"


def _run_pipeline(input_path: str, output_path: str, params: PipelineParams):
    try:
        pipeline = HighlightPipeline(params)
        result = pipeline.run(input_path, output_path, progress_callback=_progress_callback)
        with _lock:
            _state["done"] = True
            _state["fraction"] = 1.0
            _state["message"] = "Complete!"
            _state["result"] = {
                "output_path": result.output_path,
                "total_rallies_found": result.total_rallies_found,
                "rallies_kept": result.rallies_kept,
                "rallies_discarded": result.rallies_discarded,
                "original_duration": result.original_duration,
                "highlight_duration": result.highlight_duration,
                "original_size_mb": result.original_size_mb,
                "output_size_mb": result.output_size_mb,
            }
    except Exception as e:
        tb = traceback.format_exc()
        print(f"Pipeline error:\n{tb}", file=sys.stderr)
        with _lock:
            _state["done"] = True
            _state["error"] = str(e)
            _state["message"] = "Error occurred"


def run_app(port: int = 5000):
    available, msg = check_ffmpeg()
    if not available:
        print(f"WARNING: {msg}", file=sys.stderr)

    print(f"\n  Badminton Highlight Editor")
    print(f"  Open in browser: http://localhost:{port}\n")
    app.run(host="0.0.0.0", port=port, debug=False)
