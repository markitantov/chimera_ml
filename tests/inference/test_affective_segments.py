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


def test_video_fusion_averages_features_and_keeps_segment_xai(affective, monkeypatch):
    _, _, ctx = affective
    module = importlib.import_module("affective_states_recognition.inference.fusion")

    video_batches = []

    class FusionModel(torch.nn.Module):
        def forward(self, batch):
            if batch.meta is None:
                video_batches.append(batch)

            inputs = batch.inputs
            return ModelOutput(preds=inputs["a_features"] + inputs["v_features"] + inputs["t_features"])

    fusion = module.FusionStep(batch_size=1, emotion_class_names=["first", "second"], sentiment_class_names=["a", "b"])
    load_model = Mock(return_value=FusionModel().eval())
    monkeypatch.setattr(fusion, "_load_model", load_model)
    ctx.artifacts.update(
        transcription="continuous transcript",
        video_text_features=torch.tensor([2.0, 0.0, 0.0, 0.0]),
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
                "a_features": torch.tensor(audio),
                "v_features": torch.tensor(video),
                "t_features": torch.zeros(4),
            }
            for index, (duration, audio, video) in enumerate(
                [
                    (3.0, [2.0, 0.0, 0.0, 1.0], [0.0, 1.0, 0.0, 0.0]),
                    (2.0, [0.0, 0.0, 2.0, 0.0], [0.0, 3.0, 0.0, 0.0]),
                ]
            )
        ],
    )

    XAIStep(step=fusion, modalities=["a_features"], ablation_policy="mask").run(ctx)

    predictions = ctx.predictions
    assert predictions["text"] == "continuous transcript"
    assert predictions["emotion"] == {
        "label": "first",
        "class_index": 0,
        "probabilities": {"first": 0.731059, "second": 0.268941},
    }
    assert predictions["sentiment"]["probabilities"] == {"a": 0.622459, "b": 0.377541}
    probability_mean = sum(segment["emotion"]["probabilities"]["first"] for segment in predictions["segments"]) / 2
    assert probability_mean < 0.5
    load_model.assert_called_once()
    (video_batch,) = video_batches
    torch.testing.assert_close(video_batch.inputs["a_features"], torch.tensor([[1.0, 0.0, 1.0, 0.5]]))
    torch.testing.assert_close(video_batch.inputs["v_features"], torch.tensor([[0.0, 2.0, 0.0, 0.0]]))
    torch.testing.assert_close(video_batch.inputs["t_features"], torch.tensor([[2.0, 0.0, 0.0, 0.0]]))
    assert [(s["sample_id"], s["start_sec"], s["end_sec"]) for s in predictions["segments"]] == [
        ("0", 0.0, 3.0),
        ("1", 2.0, 4.0),
    ]
    assert [sample["sample_id"] for sample in ctx.get_artifact("xai")["samples"]] == ["0", "1"]
