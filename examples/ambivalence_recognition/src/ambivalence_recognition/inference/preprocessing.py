"""Extract the shared full audio track before scheduling modality branches."""

from dataclasses import dataclass
from typing import Any

from chimera_ml.core.registry import INFERENCE_STEPS
from chimera_ml.inference import InferenceContext


@dataclass
class ExtractAudioStep:
    """Use the reference FFmpeg decoder without VAD or resampling changes."""

    def run(self, ctx: InferenceContext) -> InferenceContext:
        from ambivalence_recognition.inference.utils import StageTimings, read_audio

        timings = StageTimings(ctx.device)
        ctx.set_artifact("ambivalence_recognition_started_at", timings.started_at)
        with timings.measure("Extract audio"):
            ctx.set_artifact("ambivalence_recognition_audio_samples", read_audio(ctx.input_path))

        ctx.set_artifact("ambivalence_recognition_audio_extraction_timings", timings.steps)
        return ctx


@INFERENCE_STEPS.register("ambivalence_recognition_extract_audio_step")
def extract_audio_step(**params: Any) -> ExtractAudioStep:
    """Create the full-track audio extraction step."""
    return ExtractAudioStep(**params)
