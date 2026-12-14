"""Call the original modality extractors from independent Chimera DAG steps."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import numpy as np
import torch
from chimera_ml.core.batch import Batch
from chimera_ml.core.registry import INFERENCE_STEPS
from chimera_ml.inference import InferenceContext

from ambivalence_recognition.inference.segments import SEGMENTS
from ambivalence_recognition.inference.utils import (
    MODEL_INITIALIZATION_LOCK,
    StageTimings,
    resolve_checkpoint_path,
    video_frames,
)
from ambivalence_recognition.inference.visual_segments import VisualSegmentStream, VisualWindow


@dataclass
class ExtractFaceFeaturesStep:
    """Stream reference face extraction and share the sixteen scene frames."""

    frame_limit: int | None = None
    seed: int = 42
    _face_extractor: Any = field(default=None, init=False, repr=False)
    _scene_step: ExtractSceneFeaturesStep = field(
        default_factory=lambda: ExtractSceneFeaturesStep(), init=False, repr=False
    )

    def __post_init__(self) -> None:
        if self.frame_limit is not None and (type(self.frame_limit) is not int or self.frame_limit < 1):
            raise ValueError("frame_limit must be None (all frames) or a positive integer.")

    @torch.inference_mode()
    def _init_extractors(self, ctx: InferenceContext) -> None:
        if self._face_extractor is None:
            from ambivalence_recognition.models.face_model import FaceFeatureExtractor

            with MODEL_INITIALIZATION_LOCK:
                self._face_extractor = FaceFeatureExtractor(
                    resolve_checkpoint_path(ctx, "face_detector"),
                    resolve_checkpoint_path(ctx, "face_extractor"),
                    resolve_checkpoint_path(ctx, "face"),
                    ctx.device,
                )

    @torch.inference_mode()
    def run(self, ctx: InferenceContext) -> InferenceContext:
        timings = StageTimings(ctx.device)
        metadata: dict[str, float | None] = {}
        scene_frames = []
        frames = None
        segments = ctx.get_artifact(SEGMENTS)
        try:
            self._init_extractors(ctx)
            if segments is not None:
                self._scene_step._init_extractors(ctx)

            if not segments or len(segments) == 1:
                with timings.measure("Face"):
                    frames = video_frames(ctx.input_path, self.frame_limit, self.seed, scene_frames, 16, metadata)
                    face = self._face_extractor(frames)

                if segments is None:
                    ctx.set_artifact("ambivalence_recognition_face", face)
                    ctx.set_artifact("ambivalence_recognition_scene_frames", scene_frames)
                    ctx.set_artifact("ambivalence_recognition_duration", metadata.get("duration"))
                else:
                    with timings.measure("Scene"):
                        scene = self._scene_step._scene_extractor(scene_frames)

                    sample_id = segments[0].sample_id
                    ctx.set_artifact("ambivalence_recognition_face", {sample_id: face})
                    ctx.set_artifact("ambivalence_recognition_scene", {sample_id: scene})
            else:
                face_signals, scene_signals = {}, {}
                extractor = self._face_extractor
                batch_size = extractor.config["features"]["batch_size"]
                limit = int(extractor.config["train"]["frames_per_video"])

                def finish_window(window: VisualWindow) -> None:
                    sample_id = window.segment.sample_id
                    scene_signals[sample_id] = self._scene_step._scene_extractor(window.scenes)
                    if not window.faces:
                        face_signals[sample_id] = None
                        return

                    embeddings = torch.cat(
                        [
                            extractor.extractor.extract_features(
                                torch.stack(window.faces[offset : offset + batch_size]).to(ctx.device)
                            )
                            .relu()
                            .cpu()
                            for offset in range(0, len(window.faces), batch_size)
                        ]
                    )
                    if len(embeddings) > limit:
                        indices = np.linspace(0, len(embeddings) - 1, limit, dtype=np.int64)
                        embeddings = embeddings[indices]

                    output = extractor.model(
                        Batch(inputs={"face_features": embeddings.unsqueeze(0).to(ctx.device)}, targets=None)
                    )
                    face_signals[sample_id] = (output.aux["temporal_features"].cpu(), output.preds.cpu())

                with timings.measure("Face and Scene"):
                    stream = VisualSegmentStream(ctx.input_path, segments, self.frame_limit, self.seed, finish_window)
                    frames = iter(stream)
                    try:
                        for crop in extractor.face_crops(frames):
                            prepared = extractor.preprocess_face(crop)
                            for window in stream.face_targets:
                                window.faces.append(prepared)
                    finally:
                        predictor = extractor.detector.predictor
                        if predictor is not None:
                            predictor.batch = predictor.results = predictor.dataset = predictor.plotted_img = None

                ctx.set_artifact("ambivalence_recognition_face", face_signals)
                ctx.set_artifact("ambivalence_recognition_scene", scene_signals)
        except BaseException:
            self.release_resources()
            raise
        finally:
            if frames is not None:
                frames.close()

        ctx.set_artifact("ambivalence_recognition_face_timings", timings.steps)
        return ctx

    def release_resources(self) -> None:
        self._face_extractor = None
        self._scene_step.release_resources()


@dataclass
class ExtractSceneFeaturesStep:
    """Call the unchanged VideoMAEv2 and scene Mamba implementation."""

    _scene_extractor: Any = field(default=None, init=False, repr=False)

    def _init_extractors(self, ctx: InferenceContext) -> None:
        if self._scene_extractor is None:
            from ambivalence_recognition.models.scene_model import SceneFeatureExtractor

            with MODEL_INITIALIZATION_LOCK:
                self._scene_extractor = SceneFeatureExtractor(resolve_checkpoint_path(ctx, "scene"), ctx.device)

    @torch.inference_mode()
    def run(self, ctx: InferenceContext) -> InferenceContext:
        timings = StageTimings(ctx.device)
        try:
            with timings.measure("Scene"):
                self._init_extractors(ctx)
                signal = self._scene_extractor(ctx.get_artifact("ambivalence_recognition_scene_frames"))
                ctx.set_artifact("ambivalence_recognition_scene", tuple(x.cpu() for x in signal))
                ctx.set_artifact("ambivalence_recognition_scene_frames", [])
        except BaseException:
            self.release_resources()
            raise

        ctx.set_artifact("ambivalence_recognition_scene_timings", timings.steps)
        return ctx

    def release_resources(self) -> None:
        self._scene_extractor = None


@dataclass
class ExtractAudioFeaturesStep:
    """Extract acoustic features with one lazily initialized extractor."""

    _audio_extractor: Any = field(default=None, init=False, repr=False)

    def _init_extractors(self, ctx: InferenceContext) -> None:
        if self._audio_extractor is None:
            from ambivalence_recognition.models.audio_model import AudioFeatureExtractor

            with MODEL_INITIALIZATION_LOCK:
                self._audio_extractor = AudioFeatureExtractor(resolve_checkpoint_path(ctx, "audio"), ctx.device)

    @torch.inference_mode()
    def run(self, ctx: InferenceContext) -> InferenceContext:
        timings = StageTimings(ctx.device)
        try:
            with timings.measure("Audio features"):
                samples = ctx.get_artifact("audio_waveform")
                segments = ctx.get_artifact(SEGMENTS)
                sample_rate = int(ctx.get_artifact("audio_sample_rate", 16000))
                signals = {}
                for segment in segments or (None,):
                    waveform = samples
                    if samples is not None and segments and len(segments) > 1:
                        waveform = segment.audio(samples, sample_rate)

                    signal = None
                    if waveform is not None and waveform.numel():
                        self._init_extractors(ctx)
                        signal = self._audio_extractor(waveform)

                    signals[segment.sample_id if segment else "video-0"] = signal

                ctx.set_artifact("ambivalence_recognition_audio", signals if segments else signals["video-0"])

        except BaseException:
            self.release_resources()
            raise

        ctx.set_artifact("ambivalence_recognition_audio_timings", timings.steps)
        return ctx

    def release_resources(self) -> None:
        self._audio_extractor = None


@dataclass
class ExtractTextFeaturesStep:
    """Extract text features from the transcription produced by Whisper."""

    _text_extractor: Any = field(default=None, init=False, repr=False)

    def _init_extractors(self, ctx: InferenceContext) -> None:
        if self._text_extractor is None:
            from ambivalence_recognition.models.text_model import TextFeatureExtractor

            with MODEL_INITIALIZATION_LOCK:
                self._text_extractor = TextFeatureExtractor(
                    resolve_checkpoint_path(ctx, "text"),
                    resolve_checkpoint_path(ctx, "text_config"),
                    resolve_checkpoint_path(ctx, "text_tokenizer"),
                    resolve_checkpoint_path(ctx, "text_tokenizer_config"),
                    ctx.device,
                )

    @torch.inference_mode()
    def run(self, ctx: InferenceContext) -> InferenceContext:
        timings = StageTimings(ctx.device)
        transcript = ctx.get_artifact("transcription", "")
        try:
            with timings.measure("Text features"):
                segment_text = ctx.get_artifact("ambivalence_recognition_segment_text")
                signals = {}
                for sample_id, text in (segment_text if segment_text is not None else {"video-0": transcript}).items():
                    signal = None
                    if text:
                        self._init_extractors(ctx)
                        signal = self._text_extractor(text)

                    signals[sample_id] = signal

                ctx.set_artifact(
                    "ambivalence_recognition_text", signals if segment_text is not None else signals["video-0"]
                )

        except BaseException:
            self.release_resources()
            raise

        ctx.set_artifact("ambivalence_recognition_text_timings", timings.steps)
        return ctx

    def release_resources(self) -> None:
        self._text_extractor = None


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
