"""Lightweight contracts for the native Ambivalence inference DAG."""

from pathlib import Path

import pytest
import torch

from chimera_ml.inference import InferenceConfig, InferenceContext, build_inference_pipeline

EXAMPLE = Path(__file__).resolve().parents[2] / "examples/ambivalence_recognition"


def test_inference_yaml_declares_native_dag_dependencies():
    config = InferenceConfig.from_yaml(str(EXAMPLE / "configs/inference.yaml"))
    steps = {item["name"]: tuple(item.get("after", ())) for item in config.steps}

    assert config.parallel is True
    assert steps["ambivalence_recognition_extract_audio_step"] == ()
    assert steps["resolve_checkpoints_step"] == ()
    assert steps["ambivalence_recognition_build_segments_step"] == ()
    assert steps["ambivalence_recognition_transcribe_audio_step"] == (
        "ambivalence_recognition_extract_audio_step",
        "ambivalence_recognition_build_segments_step",
    )
    assert steps["ambivalence_recognition_extract_face_features_step"] == (
        "resolve_checkpoints_step",
        "ambivalence_recognition_build_segments_step",
    )
    assert "ambivalence_recognition_extract_scene_features_step" not in steps
    assert steps["ambivalence_recognition_extract_audio_features_step"] == (
        "ambivalence_recognition_extract_audio_step",
        "resolve_checkpoints_step",
        "ambivalence_recognition_build_segments_step",
    )
    assert steps["ambivalence_recognition_extract_text_features_step"] == (
        "ambivalence_recognition_transcribe_audio_step",
        "resolve_checkpoints_step",
    )


def test_native_parallel_pipeline_builds_with_explicit_resource_order(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLE / "src"))
    from ambivalence_recognition.plugin import register

    register()
    config = InferenceConfig.from_yaml(str(EXAMPLE / "configs/inference.yaml"))
    config.raw["pipeline"]["parallel"] = True
    pipeline = build_inference_pipeline(config)
    nodes = {node.node_id: node for node in pipeline.nodes}

    assert pipeline.parallel_mode is True
    assert nodes["resolve_checkpoints_step"].after == ()
    assert nodes["ambivalence_recognition_extract_audio_features_step"].after == (
        "ambivalence_recognition_extract_audio_step",
        "resolve_checkpoints_step",
        "ambivalence_recognition_build_segments_step",
    )
    assert nodes["ambivalence_recognition_extract_text_features_step"].after == (
        "ambivalence_recognition_transcribe_audio_step",
        "resolve_checkpoints_step",
    )


def test_audio_feature_extractor_is_released_on_error(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLE / "src"))
    from ambivalence_recognition.inference.extract_features import ExtractAudioFeaturesStep
    from ambivalence_recognition.inference.segments import SEGMENTS, Segment

    step = ExtractAudioFeaturesStep()
    step._init_extractors = lambda ctx: setattr(
        step, "_audio_extractor", lambda _: (_ for _ in ()).throw(RuntimeError())
    )
    context = InferenceContext(
        input_path=Path("video.mp4"),
        work_dir=Path("."),
        device="cpu",
        config={},
        artifacts={SEGMENTS: (Segment("video-0", 0, 1, 0, 10),), "audio_waveform": torch.ones(4)},
    )

    with pytest.raises(RuntimeError):
        step.run(context)

    assert step._audio_extractor is None


def test_whisper_pipeline_is_released_on_error(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLE / "src"))
    from ambivalence_recognition.inference.preprocessing import TranscribeAudioStep
    from ambivalence_recognition.inference.segments import SEGMENTS, Segment

    step = TranscribeAudioStep()
    step._pipeline = object()
    monkeypatch.setattr(step, "_transcribe", lambda *args: (_ for _ in ()).throw(RuntimeError()))
    context = InferenceContext(
        input_path=Path("video.mp4"),
        work_dir=Path("."),
        device="cpu",
        config={},
        artifacts={SEGMENTS: (Segment("video-0", 0, 1, 0, 10),), "audio_waveform": torch.ones(4)},
    )

    with pytest.raises(RuntimeError):
        step.run(context)

    assert step._pipeline is None
