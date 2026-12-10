"""Contracts for the checkpoint-compatible Ambivalence fusion model."""

import importlib
from pathlib import Path

import pytest
import torch

from chimera_ml.core.batch import Batch
from chimera_ml.core.registry import MODELS
from chimera_ml.inference.steps.xai_steps import explain_batch, intervene_batch

EXAMPLE = Path(__file__).resolve().parents[2] / "examples/ambivalence_recognition"
MODALITIES = ("audio", "text", "face", "scene")


@pytest.fixture
def fusion_module(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLE / "src"))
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
def model(fusion_module, checkpoint):
    return fusion_module.FusionModel(checkpoint).eval()


@pytest.fixture
def batch():
    torch.manual_seed(17)
    return Batch(
        inputs={name: torch.randn(2, 14) for name in MODALITIES},
        targets=None,
        meta={"sample_ids": ["first", "second"]},
    )


def test_factory_loads_checkpoint_strictly(fusion_module, checkpoint, tmp_path, batch):
    path = tmp_path / "fusion.pt"
    torch.save(checkpoint, path)
    factory = fusion_module.fusion_model
    assert MODELS.get("ambivalence_recognition_fusion_model") is factory
    loaded = factory(path).eval()
    assert loaded(batch).preds.shape == (2, 2)
    assert set(loaded.state_dict()) == set(checkpoint["model"])


@pytest.mark.parametrize("modality", MODALITIES)
def test_mask_removes_statistics_and_internal_logits(model, batch, modality):
    masked = intervene_batch(batch, modality, "mask")
    masked.inputs[modality].fill_(float("nan"))
    removed = intervene_batch(batch, modality, "remove")
    torch.testing.assert_close(model(masked).preds, model(removed).preds, atol=0, rtol=0)


def test_xai_reports_signed_delta_for_all_modalities(model, batch):
    result = explain_batch(model, batch, ablation_policy="mask")
    baseline = model(batch).preds
    for modality in batch.inputs:
        expected = baseline - model(intervene_batch(batch, modality, "remove")).preds
        for index, sample in enumerate(result["samples"]):
            assert sample["modalities"][modality]["status"] == "evaluated"
            torch.testing.assert_close(torch.tensor(sample["modalities"][modality]["delta"]), expected[index])


def test_fully_missing_modalities_are_finite_and_already_missing(model, batch):
    batch.masks = {f"{name}_mask": torch.zeros(2, dtype=torch.bool) for name in batch.inputs}
    assert torch.isfinite(model(batch).preds).all()
    result = explain_batch(model, batch)
    assert all(
        item["status"] == "already_missing" for sample in result["samples"] for item in sample["modalities"].values()
    )


def test_rejects_incompatible_packed_features(model, batch):
    batch.inputs["scene"] = torch.zeros(2, 13)
    with pytest.raises(ValueError, match=r"scene.*packed"):
        model(batch)


def test_single_frame_statistics(fusion_module):
    result = fusion_module.summarize_temporal(torch.tensor([[[1.0, 2.0]]]))
    torch.testing.assert_close(result, torch.tensor([[1.0, 2.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]]))
