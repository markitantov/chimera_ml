"""Plan Ambivalence windows on the video timeline."""

from dataclasses import dataclass
from math import ceil, isfinite
from typing import Any

import torch
from chimera_ml.core.registry import INFERENCE_STEPS
from chimera_ml.inference import InferenceContext

SEGMENTS = "ambivalence_recognition_segments"


@dataclass(frozen=True)
class Segment:
    """One bounded interval shared by the four modality branches."""

    sample_id: str
    start_sec: float
    end_sec: float
    start_frame: int
    end_frame: int

    def audio(self, waveform: torch.Tensor, sample_rate: int) -> torch.Tensor:
        """Return the samples that fall inside this interval."""
        return waveform[round(self.start_sec * sample_rate) : round(self.end_sec * sample_rate)]


@dataclass
class BuildSegmentsStep:
    """Build overlapping windows from video metadata, including silent videos."""

    seg_max_length: float = 4
    seg_shift: float = 2
    seg_min_length: float = 1

    def __post_init__(self) -> None:
        if not isfinite(self.seg_max_length) or not 0 < self.seg_min_length <= self.seg_max_length:
            raise ValueError("Expected 0 < seg_min_length <= finite seg_max_length.")

        if not 0 < self.seg_shift <= self.seg_max_length:
            raise ValueError("Expected 0 < seg_shift <= seg_max_length.")

    def run(self, ctx: InferenceContext) -> InferenceContext:
        import cv2

        capture = cv2.VideoCapture(str(ctx.input_path))
        try:
            if not capture.isOpened():
                raise ValueError(f"Could not open video: {ctx.input_path}")

            fps = capture.get(cv2.CAP_PROP_FPS)
            if not isfinite(fps) or fps <= 0:
                raise ValueError("Ambivalence segmentation requires a positive video frame rate.")

            reported_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
            frame_count = int(reported_count) if isfinite(reported_count) else 0
            if frame_count <= 0:
                frame_count = 0
                while capture.grab():
                    frame_count += 1
        finally:
            capture.release()

        if frame_count <= 0:
            raise ValueError("Ambivalence segmentation requires at least one video frame.")

        duration = frame_count / fps
        segments = []
        index = 0
        while True:
            start = index * self.seg_shift
            end = min(start + self.seg_max_length, duration)
            if index and end - start + 1e-9 < self.seg_min_length:
                break

            first_frame = ceil(start * fps - 1e-9)
            end_frame = min(ceil(end * fps - 1e-9), frame_count)
            if first_frame < end_frame:
                segments.append(Segment(f"video-{len(segments)}", start, end, first_frame, end_frame))

            if end == duration:
                break

            index += 1

        ctx.set_artifact(SEGMENTS, tuple(segments))
        ctx.set_artifact("ambivalence_recognition_duration", duration)
        return ctx


@INFERENCE_STEPS.register("ambivalence_recognition_build_segments_step")
def build_segments_step(**params: Any) -> BuildSegmentsStep:
    """Create the video-timeline segmentation step."""
    return BuildSegmentsStep(**params)
