"""Synthetic checkpoint tests for the Ambivalence XAI and fusion contract."""

import importlib

import pytest
import torch

from chimera_ml.core.batch import Batch
from chimera_ml.core.registry import MODELS
from chimera_ml.core.types import ModelOutput
from chimera_ml.inference.steps.xai_steps import explain_batch, intervene_batch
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
