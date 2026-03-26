"""Pipeline orchestrator: ties audio analysis, rally segmentation, and video processing together."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from typing import Callable, List, Optional

from config import PipelineParams
from core.audio_analyzer import analyze_audio
from core.motion_analyzer import analyze_motion
from core.rally_segmenter import (Rally, VideoSegment, segment_rallies,
                                  identify_uncertain_boundaries,
                                  refine_segments_with_tracknet_windows)
from core.video_processor import check_ffmpeg, get_video_duration, get_file_size_mb, process_video


@dataclass
class PipelineResult:
    output_path: str
    total_rallies_found: int
    rallies_kept: int
    rallies_discarded: int
    original_duration: float
    highlight_duration: float
    original_size_mb: float
    output_size_mb: float
    rally_details: list[Rally] = field(default_factory=list)
    segment_details: list[VideoSegment] = field(default_factory=list)
    tracknet_used: bool = False
    clean_audio_path: Optional[str] = None  # path to noise-reduced WAV


class HighlightPipeline:
    def __init__(self, params: PipelineParams | None = None):
        self.params = params or PipelineParams()

    def run(self, input_path: str, output_path: str,
            progress_callback: Callable[[float, str], None] | None = None
            ) -> PipelineResult:
        """Run the full highlight extraction pipeline."""

        def _progress(frac: float, msg: str):
            if progress_callback:
                progress_callback(frac, msg)

        # Step 1: Validate
        _progress(0.02, "Validating inputs...")
        available, msg = check_ffmpeg()
        if not available:
            raise RuntimeError(msg)

        if not os.path.isfile(input_path):
            raise FileNotFoundError(f"Input video not found: {input_path}")

        original_size = get_file_size_mb(input_path)
        _progress(0.04, "Getting video duration...")
        video_duration = get_video_duration(input_path)

        # Step 2-3: Audio analysis
        _progress(0.05, "Analyzing audio...")
        detection = analyze_audio(
            input_path,
            params=self.params.audio,
            progress_callback=progress_callback,
        )

        # Step 3b: Video motion analysis
        _progress(0.06, "Analyzing video motion...")
        motion = analyze_motion(
            input_path,
            subsample=3,
            resize_width=320,
            smooth_window_sec=1.0,
            progress_callback=progress_callback,
        )

        # Step 4: Rally segmentation (Phase 1: audio + motion only)
        _progress(0.15, "Finding rally regions...")
        all_rallies, kept_rallies, segments = segment_rallies(
            detection.onset_times,
            video_duration=video_duration,
            params=self.params.rally,
            motion=motion,
            tracknet=None,  # Phase 1: no TrackNet
        )

        # Step 4b: Selective TrackNet refinement (Phase 2: only uncertain boundaries)
        tracknet_used = False
        if self.params.tracknet.enabled and segments:
            uncertain_windows = identify_uncertain_boundaries(
                segments, kept_rallies)
            if uncertain_windows:
                tracknet_used = self._run_tracknet_selective(
                    input_path, segments, uncertain_windows, _progress)
                if tracknet_used:
                    # Re-fetch segments after refinement
                    segments = self._refined_segments

        total_found = len(all_rallies)
        kept = len(kept_rallies)
        discarded = total_found - kept

        _progress(0.38, f"Found {total_found} rallies, keeping {kept} (discarded {discarded})")

        if not segments:
            raise ValueError(
                f"No rallies with {self.params.rally.min_shots}+ shots found. "
                f"Total rallies detected: {total_found}. "
                "Try lowering the minimum shots or detection sensitivity."
            )

        # Step 5: Video processing (with noise-reduced audio)
        _progress(0.40, "Processing video segments...")
        process_video(
            input_path, segments, output_path,
            params=self.params.video,
            progress_callback=progress_callback,
            clean_audio_path=detection.clean_audio_path,
        )

        # Step 6: Report results
        output_size = get_file_size_mb(output_path)
        highlight_duration = sum(s.end - s.start for s in segments)

        _progress(1.0, "Done!")

        return PipelineResult(
            output_path=output_path,
            total_rallies_found=total_found,
            rallies_kept=kept,
            rallies_discarded=discarded,
            original_duration=video_duration,
            highlight_duration=highlight_duration,
            original_size_mb=original_size,
            output_size_mb=output_size,
            rally_details=kept_rallies,
            segment_details=segments,
            tracknet_used=tracknet_used,
            clean_audio_path=detection.clean_audio_path,
        )

    def _run_tracknet_selective(self, input_path: str, segments, windows, _progress):
        """Run TrackNet selectively on uncertain boundary windows only."""
        try:
            from core.tracknet_analyzer import analyze_tracknet_windows

            n_windows = len(windows)
            total_secs = sum(w[1] - w[0] for w in windows)
            _progress(0.20, f"TrackNet: {n_windows} uncertain windows "
                      f"({total_secs:.0f}s total)...")

            def tracknet_progress(frac, msg):
                pipeline_frac = 0.20 + frac * 0.14
                _progress(pipeline_frac, msg)

            results = analyze_tracknet_windows(
                video_path=input_path,
                windows=windows,
                models_dir=self.params.tracknet.models_dir,
                use_inpaintnet=self.params.tracknet.use_inpaintnet,
                batch_size=self.params.tracknet.batch_size,
                eval_mode=self.params.tracknet.eval_mode,
                progress_callback=tracknet_progress,
            )

            # Refine segments with TrackNet results
            self._refined_segments = refine_segments_with_tracknet_windows(
                segments, windows, results)

            total_hits = sum(len(r.hit_times) for r in results)
            total_landings = sum(len(r.landing_times) for r in results)
            _progress(0.35, f"TrackNet: {total_hits} hits, "
                      f"{total_landings} landings in {n_windows} windows")
            return True

        except ImportError as e:
            _progress(0.20, f"TrackNet skipped: {e}")
            return False
        except FileNotFoundError as e:
            _progress(0.20, f"TrackNet skipped: {e}")
            return False
        except Exception as e:
            _progress(0.20, f"TrackNet error: {e}")
            return False

    def analyze_only(self, input_path: str,
                     progress_callback: Callable[[float, str], None] | None = None
                     ) -> PipelineResult:
        """Run analysis pipeline without video extraction.

        Returns PipelineResult with rally_details and segment_details
        but no output video generated.
        """
        def _progress(frac: float, msg: str):
            if progress_callback:
                progress_callback(frac, msg)

        _progress(0.02, "Validating inputs...")
        available, msg = check_ffmpeg()
        if not available:
            raise RuntimeError(msg)

        if not os.path.isfile(input_path):
            raise FileNotFoundError(f"Input video not found: {input_path}")

        original_size = get_file_size_mb(input_path)
        _progress(0.04, "Getting video duration...")
        video_duration = get_video_duration(input_path)

        _progress(0.05, "Analyzing audio...")
        detection = analyze_audio(
            input_path,
            params=self.params.audio,
            progress_callback=progress_callback,
        )

        _progress(0.06, "Analyzing video motion...")
        motion = analyze_motion(
            input_path,
            subsample=3,
            resize_width=320,
            smooth_window_sec=1.0,
            progress_callback=progress_callback,
        )

        _progress(0.15, "Finding rally regions...")
        all_rallies, kept_rallies, segments = segment_rallies(
            detection.onset_times,
            video_duration=video_duration,
            params=self.params.rally,
            motion=motion,
            tracknet=None,
        )

        total_found = len(all_rallies)
        kept = len(kept_rallies)
        discarded = total_found - kept

        _progress(0.90, f"Found {total_found} rallies, keeping {kept} (discarded {discarded})")

        highlight_duration = sum(s.end - s.start for s in segments)

        _progress(1.0, "Analysis complete!")

        return PipelineResult(
            output_path="",
            total_rallies_found=total_found,
            rallies_kept=kept,
            rallies_discarded=discarded,
            original_duration=video_duration,
            highlight_duration=highlight_duration,
            original_size_mb=original_size,
            output_size_mb=0.0,
            rally_details=kept_rallies,
            segment_details=segments,
            tracknet_used=False,
            clean_audio_path=detection.clean_audio_path,
        )

    def generate_selected(self, input_path: str, output_path: str,
                          selected_segments: list[VideoSegment],
                          progress_callback: Callable[[float, str], None] | None = None,
                          clean_audio_path: str | None = None,
                          ) -> PipelineResult:
        """Generate output video from user-selected segments only."""
        def _progress(frac: float, msg: str):
            if progress_callback:
                progress_callback(frac, msg)

        original_size = get_file_size_mb(input_path)
        video_duration = get_video_duration(input_path)

        _progress(0.10, f"Processing {len(selected_segments)} selected rallies...")
        process_video(
            input_path, selected_segments, output_path,
            params=self.params.video,
            progress_callback=progress_callback,
            clean_audio_path=clean_audio_path,
        )

        output_size = get_file_size_mb(output_path)
        highlight_duration = sum(s.end - s.start for s in selected_segments)

        _progress(1.0, "Done!")

        return PipelineResult(
            output_path=output_path,
            total_rallies_found=len(selected_segments),
            rallies_kept=len(selected_segments),
            rallies_discarded=0,
            original_duration=video_duration,
            highlight_duration=highlight_duration,
            original_size_mb=original_size,
            output_size_mb=output_size,
            rally_details=[],
            segment_details=selected_segments,
            tracknet_used=False,
        )
