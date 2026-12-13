"""Integration contracts for the Ambivalence Recognition inference DAG."""

import importlib
from pathlib import Path

import pytest
import torch

from chimera_ml.inference import InferenceConfig, InferenceContext, build_inference_pipeline

EXAMPLE = Path(__file__).resolve().parents[2] / "examples/ambivalence_recognition"
TOMAR_REVISION = "587a5795b8381eaa496ea06aaeb5c51bb8844690"


@pytest.fixture
def modules(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLE / "src"))
    plugin = importlib.import_module("ambivalence_recognition.plugin")
    plugin.register()
    return importlib.import_module("ambivalence_recognition.inference.extract_features")


@pytest.fixture
def context(tmp_path):
    return InferenceContext(input_path=tmp_path / "video.mp4", work_dir=tmp_path, device="cpu", config={})


def test_canonical_yaml_builds_sequential_and_parallel_graph(modules):
    config = InferenceConfig.from_yaml(str(EXAMPLE / "configs/inference.yaml"))
    for parallel in (False, True):
        config.raw["pipeline"]["parallel"] = parallel
        pipeline = build_inference_pipeline(config)
        assert pipeline.parallel_mode is parallel
        fusion = next(node for node in pipeline.nodes if node.node_id == "xai_step")
        assert fusion.step.modalities == ["face", "scene", "audio", "text"]
        if parallel:
            assert set(fusion.after) == {
                f"ambivalence_recognition_extract_{name}_features_step" for name in ("face", "scene", "audio", "text")
            }
            assert next(
                node for node in pipeline.nodes if node.node_id == "ambivalence_recognition_extract_scene_features_step"
            ).after == ("ambivalence_recognition_extract_face_features_step",)


def test_canonical_yaml_uses_builtin_checkpoint_resolver(modules):
    config = InferenceConfig.from_yaml(str(EXAMPLE / "configs/inference.yaml"))
    from chimera_ml.inference.steps.checkpoint_steps import ResolveCheckpointsStep

    pipeline = build_inference_pipeline(config)
    resolver = next(node.step for node in pipeline.nodes if isinstance(node.step, ResolveCheckpointsStep))
    assert len(resolver.checkpoints) == 10
    assert all(
        value.startswith(f"https://huggingface.co/markitantov/TOMAR/resolve/{TOMAR_REVISION}/")
        for value in resolver.checkpoints.values()
    )


def test_missing_audio_skips_audio_and_text_extractors(modules, context, monkeypatch):
    context.set_artifact("audio_waveform", torch.empty(0))
    context.set_artifact("transcription", "")
    audio_step = modules.ExtractAudioFeaturesStep()
    text_step = modules.ExtractTextFeaturesStep()
    monkeypatch.setattr(audio_step, "_init_extractors", lambda _: pytest.fail("missing audio must skip extractor"))
    monkeypatch.setattr(text_step, "_init_extractors", lambda _: pytest.fail("missing text must skip extractor"))

    audio_step.run(context)
    text_step.run(context)
    assert context.get_artifact("ambivalence_recognition_audio") is None
    assert context.get_artifact("ambivalence_recognition_text") is None


def test_rejects_invalid_face_sampling(modules):
    with pytest.raises(ValueError, match="positive integer"):
        modules.ExtractFaceFeaturesStep(frame_limit=0)


def test_configuration_uses_names_and_opts_into_device_neutral_reuse(modules):
    config = InferenceConfig.from_yaml(str(EXAMPLE / "configs/inference.yaml"))
    assert config.parallel
    assert config.reuse_pipeline
    assert config.runtime_device() == "auto"
    assert all("id" not in step for step in config.steps)
    names = {step["name"] for step in config.steps}
    assert all(set(step.get("after", [])) <= names for step in config.steps)


def test_parallel_feature_step_handles_missing_audio_without_worker_files(modules, context):
    context.config = {"pipeline": {"parallel": True}}
    context.set_artifact("audio_waveform", torch.empty(0))
    result = modules.ExtractAudioFeaturesStep().run(context)

    assert result is context
    assert result.get_artifact("ambivalence_recognition_audio") is None
    assert "ambivalence_recognition_audio_timings" in result.written_artifact_keys
    assert not list(context.work_dir.glob("ambivalence_recognition_*/input.pkl"))
