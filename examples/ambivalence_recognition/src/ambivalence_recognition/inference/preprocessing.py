"""Extract the shared full audio track before scheduling modality branches."""

from dataclasses import dataclass, field
from typing import Any

import torch
from chimera_ml.core.registry import INFERENCE_STEPS
from chimera_ml.inference import InferenceContext

from ambivalence_recognition.inference.segments import SEGMENTS
from ambivalence_recognition.inference.utils import MODEL_INITIALIZATION_LOCK, StageTimings, read_audio


@dataclass
class ExtractAudioStep:
    """Use the reference FFmpeg decoder without VAD or resampling changes."""

    def run(self, ctx: InferenceContext) -> InferenceContext:
        timings = StageTimings(ctx.device)
        ctx.set_artifact("ambivalence_recognition_started_at", timings.started_at)
        with timings.measure("Extract audio"):
            samples = read_audio(ctx.input_path)
            ctx.set_artifact("audio_waveform", torch.from_numpy(samples))
            ctx.set_artifact("audio_sample_rate", 16000)
            ctx.set_artifact("audio_num_samples", int(samples.size))

        ctx.set_artifact("ambivalence_recognition_audio_extraction_timings", timings.steps)
        return ctx


@INFERENCE_STEPS.register("ambivalence_recognition_extract_audio_step")
def extract_audio_step(**params: Any) -> ExtractAudioStep:
    """Create the full-track audio extraction step."""
    return ExtractAudioStep(**params)


@dataclass
class TranscribeAudioStep:
    model_name: str = "openai/whisper-large-v3-turbo"
    revision: str = "41f01f3fe87f28c78e2fbf8b568835947dd65ed9"
    chunk_length_s: int = 30
    _pipeline: Any = field(default=None, init=False, repr=False)

    def __post_init__(self) -> None:
        known_revisions = {
            "openai/whisper-large-v3": "06f233fe06e710322aca913c1bc4249a0d71fce1",
            "openai/whisper-large-v3-turbo": "41f01f3fe87f28c78e2fbf8b568835947dd65ed9",
        }
        expected_revision = known_revisions.get(self.model_name)
        if expected_revision is not None and self.revision != expected_revision:
            raise ValueError(
                f"Revision {self.revision!r} does not match Whisper model {self.model_name!r}; "
                f"expected {expected_revision!r}."
            )

    def run(self, ctx: InferenceContext) -> InferenceContext:
        waveform = ctx.get_artifact("audio_waveform")
        timings = StageTimings(ctx.device)
        try:
            with timings.measure("Whisper"):
                segments = ctx.artifacts[SEGMENTS]
                sample_rate = int(ctx.get_artifact("audio_sample_rate", 16000))
                transcription = self.transcribe_waveform(waveform, sample_rate, ctx.device)
                segment_text = {}
                for segment in segments:
                    text = transcription
                    if waveform is not None:
                        audio = segment.audio(waveform, sample_rate)
                        if audio.numel() != waveform.numel():
                            text = self.transcribe_waveform(audio, sample_rate, ctx.device)

                    segment_text[segment.sample_id] = text

                ctx.set_artifact("ambivalence_recognition_segment_text", segment_text)

        except BaseException:
            self.release_resources()
            raise

        ctx.set_artifact("transcription", transcription.strip())
        ctx.set_artifact("ambivalence_recognition_transcription_timings", timings.steps)
        return ctx

    def transcribe_waveform(self, waveform: torch.Tensor | None, sample_rate: int, device: str) -> str:
        if waveform is None or waveform.numel() == 0 or not torch.any(waveform):
            return ""

        return self._transcribe(waveform, sample_rate, device).strip()

    def _load_pipeline(self, device: str | torch.device) -> Any:
        if self._pipeline is not None:
            return self._pipeline

        from transformers import WhisperFeatureExtractor, pipeline

        class MaskedWhisperFeatures(WhisperFeatureExtractor):
            def __call__(self, *args, **kwargs):
                kwargs["return_attention_mask"] = True
                return super().__call__(*args, **kwargs)

        runtime_device = torch.device(device)
        model_kwargs: dict[str, Any] = {"use_safetensors": True}
        # Whisper SDPA on MPS can produce NaN logits.
        if runtime_device.type == "mps":
            model_kwargs["attn_implementation"] = "eager"

        with MODEL_INITIALIZATION_LOCK:
            self._pipeline = pipeline(
                "automatic-speech-recognition",
                model=self.model_name,
                revision=self.revision,
                device=runtime_device,
                feature_extractor=MaskedWhisperFeatures.from_pretrained(self.model_name, revision=self.revision),
                chunk_length_s=self.chunk_length_s,
                model_kwargs=model_kwargs,
            )

        self._pipeline.model.config.forced_decoder_ids = None
        self._pipeline.generation_config.forced_decoder_ids = None
        return self._pipeline

    def _transcribe(self, waveform: torch.Tensor, sample_rate: int, device: str) -> str:
        result = self._load_pipeline(device)(
            {"raw": waveform.detach().cpu().numpy(), "sampling_rate": sample_rate},
            generate_kwargs={"task": "transcribe"},
        )
        return str(result.get("text", "") if isinstance(result, dict) else result)

    def release_resources(self) -> None:
        self._pipeline = None


@INFERENCE_STEPS.register("ambivalence_recognition_transcribe_audio_step")
def transcribe_audio_step(**params: Any) -> TranscribeAudioStep:
    return TranscribeAudioStep(**params)
