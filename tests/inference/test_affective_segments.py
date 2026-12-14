"""Segment boundaries, transcripts, aggregation and XAI for Affective inference."""

import importlib
from pathlib import Path
from unittest.mock import Mock

import pytest
import torch

from chimera_ml.core.types import ModelOutput
from chimera_ml.inference import InferenceConfig, InferenceContext
from chimera_ml.inference.builders import build_inference_step
from chimera_ml.inference.steps.xai_steps import XAIStep


@pytest.fixture
def affective(tmp_path, monkeypatch):
    pytest.importorskip("soundfile", reason="required by the Affective States Recognition example")
    project = Path(__file__).resolve().parents[2] / "examples/affective_states_recognition"
    monkeypatch.syspath_prepend(str(project / "src"))
    preprocessing = importlib.import_module("affective_states_recognition.inference.preprocessing")
    ctx = InferenceContext(tmp_path / "input.mp4", tmp_path, "cpu", {})
    return project, preprocessing, ctx


@pytest.mark.parametrize(
    ("samples", "expected"),
    [(0, []), (1, [(0, 1)]), (15, [(0, 6), (4, 10), (8, 14)]), (16, [(0, 6), (4, 10), (8, 14), (12, 16)])],
)
def test_packaged_segments_overlap_and_intersect_vad(affective, samples, expected):
    project, _, ctx = affective
    config = InferenceConfig.from_yaml(str(project / "configs/inference.yaml"))
    spec = next(spec for spec in config.steps if spec["name"] == "affective_states_recognition_build_segments_step")
    step = build_inference_step(spec)
    ctx.artifacts.update(audio_sample_rate=2, audio_num_samples=samples, vad_segments=[{"start": 6, "end": 11}])

    step.run(ctx)

    segments = ctx.get_artifact("segments")
    assert [(item["start"], item["end"]) for item in segments] == expected
    assert [item["index"] for item in segments] == list(range(len(expected)))
    if samples >= 15:
        assert [item["speech_duration_sec"] for item in segments[:3]] == [0.0, 2.0, 1.5]
        assert segments[0]["speech_segments"] == []
        assert segments[1]["speech_segments"] == [{"start": 6, "end": 10}]


@pytest.mark.parametrize("params", [{"seg_max_length": 4}, {"seg_shift": 0}, {"seg_min_length": 4}])
def test_segment_config_rejects_invalid_lengths(affective, params):
    _, module, _ = affective
    with pytest.raises(ValueError, match="seg_"):
        module.BuildSegmentsStep(**params)


@pytest.mark.parametrize(("samples", "calls"), [(6, [6]), (10, [6, 6, 10])])
def test_video_transcript_uses_original_audio_once(affective, monkeypatch, samples, calls):
    _, module, ctx = affective
    ctx.artifacts.update(audio_sample_rate=2, audio_num_samples=samples, audio_waveform=torch.arange(samples))
    module.BuildSegmentsStep().run(ctx)
    transcribe = Mock(side_effect=lambda wave, rate, device: f"{wave[0]}-{wave[-1]}")
    step = module.TranscribeSegmentsStep(respect_vad=False)
    monkeypatch.setattr(step, "_transcribe", transcribe)

    step.run(ctx)

    assert [len(entry.args[0]) for entry in transcribe.call_args_list] == calls
    assert [entry.args[1:] for entry in transcribe.call_args_list] == [(2, "cpu")] * len(calls)
    assert ctx.get_artifact("transcription") == f"0-{samples - 1}"
    assert [item["text"] for item in ctx.get_artifact("segments")] == (["0-5"] if samples == 6 else ["0-5", "4-9"])
    assert all(not item["has_speech"] for item in ctx.get_artifact("segments"))


def test_fusion_averages_segment_probabilities_and_links_xai(affective, monkeypatch):
    _, _, ctx = affective
    module = importlib.import_module("affective_states_recognition.inference.fusion")

    class FusionModel(torch.nn.Module):
        def forward(self, batch):
            return ModelOutput(preds=batch.inputs["a_features"])

    fusion = module.FusionStep(batch_size=1, emotion_class_names=["first", "second"], sentiment_class_names=["a", "b"])
    monkeypatch.setattr(fusion, "_load_model", lambda ctx, features: FusionModel().eval())
    ctx.artifacts.update(
        transcription="continuous transcript",
        features=[
            {
                "index": index,
                "start_sec": float(index * 2),
                "end_sec": float(index * 2) + duration,
                "duration_sec": duration,
                "speech_duration_sec": duration,
                "weight": duration,
                "text": "overlap",
                "has_text": True,
                "has_speech": True,
                "has_faces": True,
                "num_windows": 1,
                "a_features": torch.tensor(probabilities).log(),
                "v_features": torch.ones(1),
                "t_features": torch.ones(1),
            }
            for index, (duration, probabilities) in enumerate(
                [(3.0, [0.7, 0.3, 0.1, 0.9]), (2.0, [0.25, 0.75, 0.8, 0.2])]
            )
        ],
    )

    XAIStep(step=fusion, modalities=["a_features"], ablation_policy="mask").run(ctx)

    predictions = ctx.predictions
    assert predictions["text"] == "continuous transcript"
    assert predictions["emotion"] == {
        "label": "second",
        "class_index": 1,
        "probabilities": {"first": 0.475, "second": 0.525},
    }
    assert predictions["sentiment"]["probabilities"] == {"a": 0.45, "b": 0.55}
    assert [(s["sample_id"], s["start_sec"], s["end_sec"]) for s in predictions["segments"]] == [
        ("0", 0.0, 3.0),
        ("1", 2.0, 4.0),
    ]
    assert [sample["sample_id"] for sample in ctx.get_artifact("xai")["samples"]] == ["0", "1"]
