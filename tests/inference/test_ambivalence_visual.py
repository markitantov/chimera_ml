"""Contracts for the isolated Ambivalence visual components."""

import importlib
from pathlib import Path

import pytest
import torch

from chimera_ml.core.batch import Batch
from chimera_ml.core.types import ModelOutput
from chimera_ml.models.base import BaseModel

EXAMPLE = Path(__file__).resolve().parents[2] / "examples/ambivalence_recognition"


@pytest.fixture
def visual_modules(monkeypatch):
    monkeypatch.syspath_prepend(str(EXAMPLE / "src"))
    return (
        importlib.import_module("ambivalence_recognition.models.face_model"),
        importlib.import_module("ambivalence_recognition.models.scene_model"),
    )


def test_face_model_uses_batch_contract_and_strict_checkpoint(visual_modules):
    face_model, _ = visual_modules
    checkpoint = torch.load(EXAMPLE.parents[1] / "_vendor/weights/face/best_face_model.pt", weights_only=True)
    model = face_model.FaceModel(checkpoint)
    assert isinstance(model, BaseModel)
    output = model(Batch(inputs={"face_features": torch.randn(1, 8, 512)}, targets=None))
    assert isinstance(output, ModelOutput)
    assert output.preds.shape == (1, 2)
    assert output.aux["temporal_features"].shape == (1, 8, 128)


def test_scene_model_uses_batch_contract_and_strict_checkpoint(visual_modules):
    _, scene_model = visual_modules
    checkpoint = torch.load(EXAMPLE.parents[1] / "_vendor/weights/scene/mamba_trial_0758.pt", weights_only=True)
    model = scene_model.SceneModel(checkpoint)
    assert isinstance(model, BaseModel)
    output = model(Batch(inputs={"scene_features": torch.randn(1, 8, 768)}, targets=None))
    assert isinstance(output, ModelOutput)
    assert output.preds.shape == (1, 2)
    assert output.aux["temporal_features"].shape == (1, 8, 128)


def test_visual_steps_keep_sampling_controls_and_extractor_fields(visual_modules):
    extract_features = importlib.import_module("ambivalence_recognition.inference.extract_features")
    face_step = extract_features.ExtractFaceFeaturesStep(frame_limit=4, seed=7)
    scene_step = extract_features.ExtractSceneFeaturesStep()
    assert (face_step.frame_limit, face_step.seed) == (4, 7)
    assert face_step._face_extractor is None
    assert scene_step._scene_extractor is None
