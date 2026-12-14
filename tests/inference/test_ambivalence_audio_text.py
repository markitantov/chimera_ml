"""Contracts for the isolated Ambivalence audio and text components."""

import importlib
from pathlib import Path

import pytest
import torch

from chimera_ml.core.batch import Batch
from chimera_ml.core.types import ModelOutput
from chimera_ml.models.base import BaseModel

EXAMPLE = Path(__file__).resolve().parents[2] / "examples/ambivalence_recognition"


@pytest.fixture
def ambivalence_modules(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLE / "src"))
    return (
        importlib.import_module("ambivalence_recognition.models.audio_model"),
        importlib.import_module("ambivalence_recognition.models.text_model"),
        importlib.import_module("ambivalence_recognition.inference.preprocessing"),
        importlib.import_module("ambivalence_recognition.inference.extract_features"),
    )


def test_audio_model_uses_batch_contract_and_preserves_feature_shapes(ambivalence_modules):
    pytest.importorskip("mamba_ssm")
    audio_model = ambivalence_modules[0].AudioModel()
    assert isinstance(audio_model, BaseModel)
    output = audio_model(Batch(inputs={"audio_features": torch.randn(1, 8, 1024)}, targets=None))
    assert isinstance(output, ModelOutput)
    assert output.preds.shape == (1, 2)
    assert output.aux["temporal_features"].shape == (1, 8, 256)


def test_audio_model_rejects_missing_features(ambivalence_modules):
    pytest.importorskip("mamba_ssm")
    with pytest.raises(ValueError, match="audio_features"):
        ambivalence_modules[0].AudioModel()(Batch(inputs={}, targets=None))


def test_text_model_is_base_model_and_steps_are_registered(ambivalence_modules):
    _, text_model, preprocessing, extract_features = ambivalence_modules
    assert issubclass(text_model.TextModel, BaseModel)
    assert hasattr(preprocessing, "TranscribeAudioStep")
    assert hasattr(extract_features, "ExtractAudioFeaturesStep")
    assert hasattr(extract_features, "ExtractTextFeaturesStep")


def test_whisper_defaults_to_turbo_and_preserves_large_v3_override(ambivalence_modules):
    preprocessing = ambivalence_modules[2]

    turbo = preprocessing.TranscribeAudioStep()
    legacy = preprocessing.TranscribeAudioStep(
        model_name="openai/whisper-large-v3",
        revision="06f233fe06e710322aca913c1bc4249a0d71fce1",
    )

    assert turbo.model_name == "openai/whisper-large-v3-turbo"
    assert turbo.revision == "41f01f3fe87f28c78e2fbf8b568835947dd65ed9"
    assert legacy.model_name == "openai/whisper-large-v3"


def test_whisper_rejects_mismatched_known_revision(ambivalence_modules):
    preprocessing = ambivalence_modules[2]

    with pytest.raises(ValueError, match="does not match Whisper model"):
        preprocessing.TranscribeAudioStep(
            model_name="openai/whisper-large-v3",
            revision="41f01f3fe87f28c78e2fbf8b568835947dd65ed9",
        )


def test_transcribe_step_handles_empty_audio_without_loading_whisper(ambivalence_modules, tmp_path):
    preprocessing = ambivalence_modules[2]
    from ambivalence_recognition.inference.segments import SEGMENTS, Segment

    from chimera_ml.inference import InferenceContext

    step = preprocessing.TranscribeAudioStep()
    context = InferenceContext(tmp_path / "video.mp4", tmp_path, "cpu", {})
    context.set_artifact("audio_waveform", torch.empty(0))
    context.set_artifact("audio_sample_rate", 16000)
    context.set_artifact(SEGMENTS, (Segment("video-0", 0, 1, 0, 10),))
    step.run(context)
    assert context.get_artifact("transcription") == ""
    assert context.get_artifact("ambivalence_recognition_segment_text") == {
        "video-0": context.get_artifact("transcription")
    }
    assert step._pipeline is None


def test_transcribe_step_publishes_video_and_segment_transcription(ambivalence_modules, tmp_path):
    preprocessing = ambivalence_modules[2]
    from ambivalence_recognition.inference.segments import SEGMENTS, Segment

    from chimera_ml.inference import InferenceContext

    step = preprocessing.TranscribeAudioStep()
    step._transcribe = lambda waveform, sample_rate, device: " hello "
    context = InferenceContext(tmp_path / "video.mp4", tmp_path, "cpu", {})
    context.set_artifact("audio_waveform", torch.ones(8))
    context.set_artifact("audio_sample_rate", 16000)
    context.set_artifact(SEGMENTS, (Segment("video-0", 0, 1, 0, 10),))
    step.run(context)
    assert context.get_artifact("transcription") == "hello"
    assert context.get_artifact("ambivalence_recognition_segment_text") == {
        "video-0": context.get_artifact("transcription")
    }
