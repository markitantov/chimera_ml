"""Synthetic checkpoint tests for the Ambivalence XAI and fusion contract."""

import importlib

import pytest
import torch
from torch import nn

from chimera_ml.core.batch import Batch
from chimera_ml.core.registry import MODELS
from chimera_ml.core.types import ModelOutput
from chimera_ml.inference import InferenceContext
from chimera_ml.inference.steps.xai_steps import XAIStep, explain_batch, intervene_batch, json_value, score_mask
from chimera_ml.models.base import BaseModel

MODALITIES = ("audio", "text", "face", "scene")


@pytest.fixture
def fusion_module(monkeypatch):
    monkeypatch.syspath_prepend("examples/ambivalence_recognition/src")
    return importlib.import_module("ambivalence_recognition.models.fusion_model")


@pytest.fixture
def checkpoint():
    torch.manual_seed(42)
    width, hidden, embedding = 4, 8, 12
    state = {}
    for name in MODALITIES:
        shapes = {
            f"proj.{name}.proj.0.weight": (width, embedding + 2),
            f"proj.{name}.proj.0.bias": (width,),
            f"proj.{name}.proj.1.weight": (width,),
            f"proj.{name}.proj.1.bias": (width,),
        }
        if name != "text":
            shapes.update(
                {
                    f"delta.{name}.0.weight": (width,),
                    f"delta.{name}.0.bias": (width,),
                    f"delta.{name}.1.weight": (width, width),
                    f"delta.{name}.1.bias": (width,),
                    f"gate.{name}.0.weight": (hidden, width * 2),
                    f"gate.{name}.0.bias": (hidden,),
                    f"gate.{name}.3.weight": (1, hidden),
                    f"gate.{name}.3.bias": (1,),
                }
            )
        state.update({key: torch.randn(shape) / 4 for key, shape in shapes.items()})
    state.update(
        {
            key: torch.randn(shape) / 4
            for key, shape in {
                "fuse_norm.weight": (width,),
                "fuse_norm.bias": (width,),
                "classifier.0.weight": (hidden, width),
                "classifier.0.bias": (hidden,),
                "classifier.3.weight": (2, hidden),
                "classifier.3.bias": (2,),
            }.items()
        }
    )
    return {
        "config": {
            "model": {"d_model": width, "hidden_dim": hidden, "input_type": "emb+logits"},
            "modalities": {"active": list(MODALITIES)},
        },
        "emb_dims": dict.fromkeys(MODALITIES, embedding),
        "model": state,
    }


@pytest.fixture
def batch():
    torch.manual_seed(17)
    return Batch(
        inputs={name: torch.randn(2, 14) for name in MODALITIES},
        targets=None,
        masks={"audio_mask": torch.tensor([True, False])},
        meta={"sample_ids": ["first", "second"]},
    )


def test_fusion_model_is_base_model_and_preserves_state_keys(fusion_module, checkpoint, batch):
    model = fusion_module.FusionModel(checkpoint).eval()
    output = model(batch)
    assert isinstance(model, BaseModel)
    assert isinstance(output, ModelOutput)
    assert output.preds.shape == (2, 2)
    assert set(model.state_dict()) == set(checkpoint["model"])


def test_fusion_model_registry_uses_example_namespace(fusion_module):
    assert MODELS.get("ambivalence_recognition_fusion_model") is fusion_module.fusion_model


@pytest.mark.parametrize("modality", MODALITIES)
def test_masked_modality_has_no_effect_and_text_ablation_is_supported(fusion_module, checkpoint, batch, modality):
    model = fusion_module.FusionModel(checkpoint).eval()
    masked = intervene_batch(batch, modality, "mask")
    removed = intervene_batch(batch, modality, "remove")
    torch.testing.assert_close(model(masked).preds, model(removed).preds, atol=0, rtol=0)
    result = explain_batch(model, batch, modalities=(modality,), ablation_policy="mask")
    assert result["samples"][0]["modalities"][modality]["status"] == "evaluated"


def test_all_missing_modalities_are_finite_and_xai_reports_already_missing(fusion_module, checkpoint, batch):
    model = fusion_module.FusionModel(checkpoint).eval()
    batch.masks = {f"{name}_mask": torch.zeros(2, dtype=torch.bool) for name in MODALITIES}
    assert torch.isfinite(model(batch).preds).all()
    result = explain_batch(model, batch)
    assert all(
        item["status"] == "already_missing" for sample in result["samples"] for item in sample["modalities"].values()
    )


def test_xai_marks_rows_without_remaining_signal_unsupported(fusion_module, checkpoint, batch):
    model = fusion_module.FusionModel(checkpoint).eval()
    batch.masks = {
        "audio_mask": torch.tensor([True, True]),
        "text_mask": torch.tensor([True, False]),
        "face_mask": torch.tensor([True, False]),
        "scene_mask": torch.tensor([True, False]),
    }
    result = explain_batch(model, batch, modalities=("audio",), ablation_policy="remove")

    assert result["samples"][0]["modalities"]["audio"]["status"] == "evaluated"
    unsupported = result["samples"][1]["modalities"]["audio"]
    assert unsupported["status"] == "unsupported"
    assert unsupported["delta"] is None
    assert unsupported["reason"]


def test_intervene_batch_validates_policy_and_handles_missing_masks():
    batch = Batch(inputs={"audio": torch.ones(2, 3)}, targets=None, masks=None, meta=None)

    unchanged = intervene_batch(batch, "missing", "remove")
    assert list(unchanged.inputs) == ["audio"]
    assert torch.equal(unchanged.inputs["audio"], batch.inputs["audio"])
    removed = intervene_batch(batch, "audio", "remove")
    assert "audio" not in removed.inputs
    masked = intervene_batch(batch, "audio", "mask")
    assert torch.equal(masked.masks["audio_mask"], torch.zeros(2, dtype=torch.bool))

    with pytest.raises(ValueError, match="ablation_policy"):
        intervene_batch(batch, "audio", "invalid")


def test_intervene_batch_updates_nested_legacy_masks_and_rejects_scalar_inputs():
    batch = Batch(
        inputs={"audio": torch.ones(2, 3)},
        targets=None,
        masks={"mask": {"audio": torch.ones(2, dtype=torch.bool)}},
    )

    changed = intervene_batch(batch, "audio", "mask")
    assert not changed.masks["mask"]["audio"].any()

    with pytest.raises(ValueError, match="at least 2 dimensions"):
        intervene_batch(Batch(inputs={"audio": torch.ones(3)}, targets=None), "audio", "mask")


def test_json_value_and_score_mask_cover_validity_and_nonfinite_paths():
    assert json_value(torch.tensor([1.0, 2.0])) == [1.0, 2.0]
    assert json_value({1: (2, 3)}) == {"1": [2, 3]}
    with pytest.raises(ValueError, match="non-finite"):
        json_value(torch.tensor([float("inf")]))

    batch = Batch(inputs={}, targets=None, masks={"output": torch.tensor([True, False])})
    output = ModelOutput(preds=torch.ones(2, 3))
    assert score_mask(batch, nn.Identity(), output, output.preds, "output").shape == (2, 3)
    with pytest.raises(ValueError, match="must match"):
        score_mask(batch, nn.Identity(), output, output.preds, lambda _model, _output: torch.ones(4))


def test_explain_batch_rejects_training_models_and_bad_baselines():
    class Model(nn.Module):
        def forward(self, current_batch):
            return ModelOutput(preds=current_batch.inputs["audio"].sum(dim=-1))

    model = Model()
    batch = Batch(inputs={"audio": torch.ones(2, 3)}, targets=None)
    with pytest.raises(ValueError, match="evaluation mode"):
        explain_batch(model, batch)

    model.eval()
    with pytest.raises(ValueError, match="at least one"):
        explain_batch(model, Batch(inputs={}, targets=None))
    with pytest.raises(ValueError, match="batch-aligned"):
        explain_batch(model, batch, baseline_output=ModelOutput(preds=torch.tensor(1.0)))


def test_single_segment_fusion_exposes_one_timeline_task(fusion_module, checkpoint, monkeypatch, tmp_path):
    from ambivalence_recognition.inference.fusion import FusionStep
    from ambivalence_recognition.plugin import get_studio_config

    from chimera_ml.inference import InferenceConfig, InferenceContext, build_inference_step
    from chimera_ml.studio.workspace import prepare_workspace

    declaration = get_studio_config()
    config = InferenceConfig.from_yaml(str(declaration.inference_config))
    xai_step = build_inference_step(next(step for step in config.raw["steps"] if step["name"] == "xai_step"))
    monkeypatch.setattr(FusionStep, "_load_model", lambda self, ctx: fusion_module.FusionModel(checkpoint).eval())
    context = InferenceContext(input_path=tmp_path / "video.mp4", work_dir=tmp_path, device="cpu", config={})
    from ambivalence_recognition.inference.segments import SEGMENTS, Segment

    context.artifacts.update(
        {
            SEGMENTS: (Segment("video-0", 0, 3, 0, 75),),
            "ambivalence_recognition_duration": 3,
            "transcription": "",
            "ambivalence_recognition_segment_text": {"video-0": ""},
        }
    )
    for position, modality in enumerate(MODALITIES):
        context.set_artifact(
            f"ambivalence_recognition_{modality}",
            {"video-0": (torch.full((1, 3, 3), 0.1 * (position + 1)), torch.tensor([[0.2, -0.3]]))},
        )

    result = xai_step.run(context)
    workspace = prepare_workspace(
        {"predictions": result.predictions, "artifacts": result.artifacts, "xai": result.artifacts["xai"]},
        {},
        tasks=declaration.tasks,
        modalities=MODALITIES,
    )
    (task,) = workspace["predictions"]
    (record,) = task["raw"]
    assert task["task"] == "ambivalence"
    assert task["classes"] == {"ambivalence.Absence": "absence", "ambivalence.Presence": "presence"}
    assert (record["sample_id"], record["start"], record["end"]) == ("video-0", 0.0, 3.0)
    assert "prediction_scope" not in result.predictions
    probabilities = result.predictions["ambivalence"]["probabilities"]
    assert sum(probabilities.values()) == pytest.approx(1.0)
    assert record["values"] == {f"ambivalence.{name}": score for name, score in probabilities.items()}
    assert set(result.predictions["output_metadata"]) == set(record["values"])
    assert {output["class_id"] for output in workspace["xai"]} == {"absence", "presence"}
    for output in workspace["xai"]:
        assert (output["task"], output["prediction"], output["unit"]) == ("ambivalence", 0, "logits")
        assert set(output["modalities"]) == set(MODALITIES)
        for modality in output["modalities"].values():
            (sample,) = modality["raw"]
            assert (sample["sample_id"], sample["start"], sample["end"]) == ("video-0", 0.0, 3.0)


def test_segment_fusion_averages_probabilities_and_links_xai(fusion_module, monkeypatch, tmp_path):
    from ambivalence_recognition.inference.fusion import FusionStep
    from ambivalence_recognition.inference.segments import SEGMENTS, Segment

    from chimera_ml.studio.xai import extract_xai_sample_ranges

    class TestFusion(nn.Module):
        emb_dims = dict.fromkeys(MODALITIES, 12)

        def forward(self, batch):
            scores = batch.inputs["scene"][:, -2:] * batch.masks["scene_mask"].unsqueeze(-1)
            return ModelOutput(preds=scores)

    segments = (Segment("video-0", 0, 4, 0, 40), Segment("video-1", 2, 6, 20, 60), Segment("video-2", 4, 7, 40, 70))
    ctx = InferenceContext(tmp_path / "video.mp4", tmp_path, "cpu", {})
    scores = torch.tensor([[10.0, 0.0], [0.0, 2.0], [0.0, 2.0]])
    ctx.artifacts.update(
        {
            SEGMENTS: segments,
            "ambivalence_recognition_duration": 7,
            "transcription": "whole transcript",
            "ambivalence_recognition_segment_text": {segment.sample_id: "" for segment in segments},
            **{
                f"ambivalence_recognition_{modality}": dict.fromkeys(segment.sample_id for segment in segments)
                for modality in ("audio", "face", "text")
            },
            "ambivalence_recognition_scene": {
                segment.sample_id: (torch.zeros(1, 3, 3), row.unsqueeze(0))
                for segment, row in zip(segments, scores, strict=True)
            },
        }
    )
    step = FusionStep()
    monkeypatch.setattr(step, "_load_model", lambda _: TestFusion().eval())
    wrapped = XAIStep(step=step, modalities=MODALITIES, ablation_policy="mask")
    wrapped.run(ctx)

    prediction = ctx.predictions
    expected = scores.softmax(dim=-1).mean(dim=0)
    assert prediction["ambivalence"]["probabilities"] == dict(
        zip(("Absence", "Presence"), expected.tolist(), strict=True)
    )
    assert prediction["ambivalence"]["label"] == "Presence"
    assert scores.mean(dim=0).argmax().item() == 0
    assert prediction["transcript"] == "whole transcript"
    assert [segment["sample_id"] for segment in prediction["segments"]] == ["video-0", "video-1", "video-2"]
    assert prediction["segments"][0]["modalities"] == {"audio": False, "text": False, "face": False, "scene": True}
    xai = ctx.get_artifact("xai")
    assert [sample["sample_id"] for sample in xai["samples"]] == ["video-0", "video-1", "video-2"]
    assert xai["samples"][0]["modalities"]["audio"]["status"] == "already_missing"
    assert extract_xai_sample_ranges(xai, ctx.artifacts, prediction) == {
        "video-0": [(0, 4)],
        "video-1": [(2, 6)],
        "video-2": [(4, 7)],
    }
