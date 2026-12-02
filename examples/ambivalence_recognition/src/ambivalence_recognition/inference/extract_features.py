"""Call the original modality extractors from independent Chimera DAG steps."""

from dataclasses import dataclass, field
from typing import Any

import torch
from chimera_ml.core.registry import INFERENCE_STEPS
from chimera_ml.inference import InferenceContext


@dataclass
class ExtractFaceFeaturesStep:
    """Stream reference face extraction and share the sixteen scene frames."""

    frame_limit: int | None = None
    seed: int = 42

    def __post_init__(self) -> None:
        if self.frame_limit is not None and (type(self.frame_limit) is not int or self.frame_limit < 1):
            raise ValueError("frame_limit must be None (all frames) or a positive integer.")

    @torch.inference_mode()
    def run(self, ctx: InferenceContext) -> InferenceContext:
        from ambivalence_recognition.inference.feature_worker import run_in_subprocess

        if ctx.config.get("pipeline", {}).get("parallel", False):
            return run_in_subprocess(self, ctx)

        from ambivalence_recognition.inference.utils import (
            StageTimings,
            VideoInfo,
            resolve_checkpoint_path,
            video_frames,
        )
        from ambivalence_recognition.models.face_model import (
            extract_face_sequence,
            extract_temporal_features,
            load_face_models,
        )

        timings = StageTimings(ctx.device)
        with timings.measure("Face"):
            detector, extractor, checkpoint = load_face_models(
                resolve_checkpoint_path(ctx, "face_detector"),
                resolve_checkpoint_path(ctx, "face_extractor"),
                resolve_checkpoint_path(ctx, "face"),
                ctx.device,
            )
            info, scene_frames = VideoInfo(), []
            frames = video_frames(ctx.input_path, self.frame_limit, self.seed, scene_frames, 16, info)
            try:
                sequence = extract_face_sequence(frames, detector, extractor, ctx.device, checkpoint["config"])
            finally:
                frames.close()

            del detector, extractor
            signal = None if sequence is None else extract_temporal_features(sequence, checkpoint, ctx.device)
            ctx.set_artifact("ambivalence_recognition_face", None if signal is None else tuple(x.cpu() for x in signal))
            ctx.set_artifact("ambivalence_recognition_scene_frames", scene_frames)
            ctx.set_artifact("ambivalence_recognition_duration", info.duration)

        ctx.set_artifact("ambivalence_recognition_face_timings", timings.steps)
        return ctx


@dataclass
class ExtractSceneFeaturesStep:
    """Call the unchanged VideoMAEv2 and scene Mamba implementation."""

    @torch.inference_mode()
    def run(self, ctx: InferenceContext) -> InferenceContext:
        from ambivalence_recognition.inference.feature_worker import run_in_subprocess

        if ctx.config.get("pipeline", {}).get("parallel", False):
            return run_in_subprocess(self, ctx)

        from ambivalence_recognition.inference.utils import StageTimings, resolve_checkpoint_path
        from ambivalence_recognition.models.scene_model import extract_scene_features

        timings = StageTimings(ctx.device)
        with timings.measure("Scene"):
            signal = extract_scene_features(
                ctx.get_artifact("ambivalence_recognition_scene_frames"),
                resolve_checkpoint_path(ctx, "scene"),
                ctx.device,
            )
            ctx.set_artifact("ambivalence_recognition_scene", tuple(x.cpu() for x in signal))
            ctx.set_artifact("ambivalence_recognition_scene_frames", [])

        ctx.set_artifact("ambivalence_recognition_scene_timings", timings.steps)
        return ctx


@dataclass
class ExtractAudioFeaturesStep:
    """Extract acoustic features with one lazily initialized extractor."""

    _audio_extractor: Any = field(default=None, init=False, repr=False)

    def _init_extractors(self, ctx: InferenceContext) -> None:
        if self._audio_extractor is None:
            from ambivalence_recognition.inference.utils import resolve_checkpoint_path
            from ambivalence_recognition.models.audio_model import AudioFeatureExtractor

            self._audio_extractor = AudioFeatureExtractor(resolve_checkpoint_path(ctx, "audio"), ctx.device)

    @torch.inference_mode()
    def run(self, ctx: InferenceContext) -> InferenceContext:
        from ambivalence_recognition.inference.feature_worker import run_in_subprocess

        if ctx.config.get("pipeline", {}).get("parallel", False):
            return run_in_subprocess(self, ctx)

        from ambivalence_recognition.inference.utils import StageTimings

        timings = StageTimings(ctx.device)
        with timings.measure("Audio features"):
            samples = ctx.get_artifact("audio_waveform")
            if samples is None:
                samples = torch.as_tensor(ctx.get_artifact("ambivalence_recognition_audio_samples", []))
            signal = None
            if samples.numel():
                self._init_extractors(ctx)
                signal = self._audio_extractor(samples.detach().cpu().numpy())

            ctx.set_artifact(
                "ambivalence_recognition_audio", None if signal is None else tuple(x.cpu() for x in signal)
            )

        ctx.set_artifact("ambivalence_recognition_audio_timings", timings.steps)
        return ctx


@dataclass
class ExtractTextFeaturesStep:
    """Extract text features from the transcription produced by Whisper."""

    _text_extractor: Any = field(default=None, init=False, repr=False)

    def _init_extractors(self, ctx: InferenceContext) -> None:
        if self._text_extractor is None:
            from ambivalence_recognition.inference.utils import resolve_checkpoint_path
            from ambivalence_recognition.models.text_model import TextFeatureExtractor

            self._text_extractor = TextFeatureExtractor(
                resolve_checkpoint_path(ctx, "text"),
                resolve_checkpoint_path(ctx, "text_config"),
                resolve_checkpoint_path(ctx, "text_tokenizer"),
                resolve_checkpoint_path(ctx, "text_tokenizer_config"),
                ctx.device,
            )

    @torch.inference_mode()
    def run(self, ctx: InferenceContext) -> InferenceContext:
        from ambivalence_recognition.inference.feature_worker import run_in_subprocess

        if ctx.config.get("pipeline", {}).get("parallel", False):
            return run_in_subprocess(self, ctx)

        from ambivalence_recognition.inference.utils import StageTimings

        timings = StageTimings(ctx.device)
        transcript = ctx.get_artifact("transcription", "")

        with timings.measure("Text features"):
            signal = None
            if transcript:
                self._init_extractors(ctx)
                signal = self._text_extractor(transcript)

            ctx.set_artifact("ambivalence_recognition_text", None if signal is None else tuple(x.cpu() for x in signal))
            ctx.set_artifact("ambivalence_recognition_transcript", transcript or None)

        ctx.set_artifact("ambivalence_recognition_text_timings", timings.steps)
        return ctx


@INFERENCE_STEPS.register("ambivalence_recognition_extract_face_features_step")
def extract_face_features_step(**params: Any) -> ExtractFaceFeaturesStep:
    """Create the face feature step."""
    return ExtractFaceFeaturesStep(**params)


@INFERENCE_STEPS.register("ambivalence_recognition_extract_scene_features_step")
def extract_scene_features_step(**params: Any) -> ExtractSceneFeaturesStep:
    """Create the scene feature step."""
    return ExtractSceneFeaturesStep(**params)


@INFERENCE_STEPS.register("ambivalence_recognition_extract_audio_features_step")
def extract_audio_features_step(**params: Any) -> ExtractAudioFeaturesStep:
    """Create the audio feature step."""
    return ExtractAudioFeaturesStep(**params)


@INFERENCE_STEPS.register("ambivalence_recognition_extract_text_features_step")
def extract_text_features_step(**params: Any) -> ExtractTextFeaturesStep:
    """Create the text feature step."""
    return ExtractTextFeaturesStep(**params)
