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
def context(tmp_path, modules):
    from ambivalence_recognition.inference.segments import SEGMENTS, Segment

    return InferenceContext(
        input_path=tmp_path / "video.mp4",
        work_dir=tmp_path,
        device="cpu",
        config={},
        artifacts={SEGMENTS: (Segment("video-0", 0, 3, 0, 30),)},
    )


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
                f"ambivalence_recognition_extract_{name}_features_step" for name in ("face", "audio", "text")
            }
            visual = next(
                node for node in pipeline.nodes if node.node_id == "ambivalence_recognition_extract_face_features_step"
            )
            assert "ambivalence_recognition_build_segments_step" in visual.after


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
    context.set_artifact("ambivalence_recognition_segment_text", {"video-0": ""})
    audio_step = modules.ExtractAudioFeaturesStep()
    text_step = modules.ExtractTextFeaturesStep()
    monkeypatch.setattr(audio_step, "_init_extractors", lambda _: pytest.fail("missing audio must skip extractor"))
    monkeypatch.setattr(text_step, "_init_extractors", lambda _: pytest.fail("missing text must skip extractor"))

    audio_step.run(context)
    text_step.run(context)
    assert context.get_artifact("ambivalence_recognition_audio") == {"video-0": None}
    assert context.get_artifact("ambivalence_recognition_text") == {"video-0": None}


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
    assert result.get_artifact("ambivalence_recognition_audio") == {"video-0": None}
    assert "ambivalence_recognition_audio_timings" in result.written_artifact_keys
    assert not list(context.work_dir.glob("ambivalence_recognition_*/input.pkl"))


def test_audio_and_transcript_use_same_segment_bounds(modules, context, monkeypatch):
    from ambivalence_recognition.inference.preprocessing import TranscribeAudioStep
    from ambivalence_recognition.inference.segments import SEGMENTS, Segment

    segments = (Segment("video-0", 0, 4, 0, 40), Segment("video-1", 2, 6, 20, 60))
    context.artifacts.update({SEGMENTS: segments, "audio_waveform": torch.arange(12), "audio_sample_rate": 2})
    transcriber = TranscribeAudioStep()
    speech_inputs = []

    def transcribe(waveform, sample_rate, device):
        ends = waveform[[0, -1]].tolist()
        speech_inputs.append(ends)
        return f"{ends[0]}-{ends[1]}"

    monkeypatch.setattr(transcriber, "_transcribe", transcribe)
    transcriber.run(context)

    assert speech_inputs == [[0, 11], [0, 7], [4, 11]]
    assert context.get_artifact("transcription") == "0-11"
    assert context.get_artifact("ambivalence_recognition_segment_text") == {"video-0": "0-7", "video-1": "4-11"}

    audio = modules.ExtractAudioFeaturesStep()
    audio._audio_extractor = lambda wave: (wave, torch.zeros(1, 2))
    audio.run(context)
    signals = context.get_artifact("ambivalence_recognition_audio")
    assert {key: value[0][[0, -1]].tolist() for key, value in signals.items()} == {
        "video-0": [0, 7],
        "video-1": [4, 11],
    }


@pytest.mark.parametrize(("samples", "expected_calls"), [(6, [6]), (8, [8, 6])])
def test_single_segment_uses_bounded_audio_and_reuses_matching_transcript(
    modules, context, monkeypatch, samples, expected_calls
):
    from ambivalence_recognition.inference.preprocessing import TranscribeAudioStep

    waveform = torch.arange(samples)
    context.artifacts.update(audio_waveform=waveform, audio_sample_rate=2)
    calls = []

    def transcribe(audio, sample_rate, device):
        calls.append(audio.numel())
        return str(audio.tolist())

    speech = TranscribeAudioStep()
    monkeypatch.setattr(speech, "_transcribe", transcribe)
    speech.run(context)
    audio = modules.ExtractAudioFeaturesStep()
    audio._audio_extractor = lambda wave: (wave, torch.zeros(1, 2))
    audio.run(context)
    text = modules.ExtractTextFeaturesStep()
    text._text_extractor = lambda transcript: (transcript, torch.zeros(1, 2))
    text.run(context)

    assert calls == expected_calls
    assert context.artifacts["transcription"] == str(waveform.tolist())
    torch.testing.assert_close(context.artifacts["ambivalence_recognition_audio"]["video-0"][0], waveform[:6])
    assert context.artifacts["ambivalence_recognition_text"]["video-0"][0] == str(waveform[:6].tolist())
