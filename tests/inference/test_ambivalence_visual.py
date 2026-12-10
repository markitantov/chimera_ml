"""Contracts for the isolated Ambivalence visual components."""

import importlib
from pathlib import Path

import pytest
import torch
from torch import nn

from chimera_ml.core.batch import Batch
from chimera_ml.core.types import ModelOutput
from chimera_ml.models.base import BaseModel

EXAMPLE = Path(__file__).resolve().parents[2] / "examples/ambivalence_recognition"


@pytest.fixture
def visual_modules(monkeypatch):
    pytest.importorskip("cv2", reason="visual preprocessing dependency is optional")
    monkeypatch.syspath_prepend(str(EXAMPLE / "src"))
    return (
        importlib.import_module("ambivalence_recognition.models.face_model"),
        importlib.import_module("ambivalence_recognition.models.scene_model"),
    )


def synthetic_face_checkpoint(face_model):
    hidden, input_dim, output_dim = 8, 4, 2
    container = nn.Module()
    container.temporal = nn.Module()
    container.temporal.proj = nn.Sequential(nn.Linear(input_dim, hidden), nn.LayerNorm(hidden))
    container.temporal.layers = nn.ModuleList([face_model.FaceEncoderLayer(hidden, 2, torch.zeros(8, hidden))])
    container.head = nn.Sequential(
        nn.Linear(hidden, hidden), nn.LayerNorm(hidden), nn.GELU(), nn.Identity(), nn.Linear(hidden, output_dim)
    )
    container.feature_flow = face_model.FlowMatchingMLP(hidden, hidden)
    container.head_flow = face_model.FlowMatchingMLP(output_dim, hidden)
    return {
        "config": {
            "model": {
                "input_dim": input_dim,
                "hidden_dim": hidden,
                "out_dim": output_dim,
                "num_heads": 2,
                "tr_layers": 1,
                "flow_matching_steps": 1,
            }
        },
        "model": container.state_dict(),
    }


def synthetic_scene_checkpoint(scene_model):
    from mamba_ssm.modules.mamba_simple import Mamba

    width = 8
    container = nn.Module()
    container.temporal = nn.Module()
    container.temporal.proj = nn.Sequential(nn.Linear(4, width), nn.LayerNorm(width))
    container.temporal.blocks = nn.ModuleList([Mamba(d_model=width, d_state=2, d_conv=2, expand=1)])
    container.temporal.norms = nn.ModuleList([nn.LayerNorm(width)])
    container.head = nn.Sequential(
        nn.Linear(width, width), nn.LayerNorm(width), nn.GELU(), nn.Identity(), nn.Linear(width, 2)
    )
    return {
        "model_cfg": {
            "model": {
                "input_dim": 4,
                "hidden_dim": width,
                "out_dim": 2,
                "mamba_d_state": 2,
                "mamba_d_conv": 2,
                "mamba_expand": 1,
                "mamba_layers": 1,
            }
        },
        "model_state": container.state_dict(),
    }


def test_face_model_uses_batch_contract_and_strict_checkpoint(visual_modules):
    face_model, _ = visual_modules
    checkpoint = synthetic_face_checkpoint(face_model)
    model = face_model.FaceModel(checkpoint)
    assert isinstance(model, BaseModel)
    output = model(Batch(inputs={"face_features": torch.randn(1, 8, 4)}, targets=None))
    assert isinstance(output, ModelOutput)
    assert output.preds.shape == (1, 2)
    assert output.aux["temporal_features"].shape == (1, 8, 8)


def test_scene_model_uses_batch_contract_and_strict_checkpoint(visual_modules):
    pytest.importorskip("mamba_ssm", reason="scene reference backend is optional")
    _, scene_model = visual_modules
    checkpoint = synthetic_scene_checkpoint(scene_model)
    model = scene_model.SceneModel(checkpoint)
    assert isinstance(model, BaseModel)
    output = model(Batch(inputs={"scene_features": torch.randn(1, 8, 4)}, targets=None))
    assert isinstance(output, ModelOutput)
    assert output.preds.shape == (1, 2)
    assert output.aux["temporal_features"].shape == (1, 8, 8)


def test_visual_steps_keep_sampling_controls_and_extractor_fields(visual_modules):
    extract_features = importlib.import_module("ambivalence_recognition.inference.extract_features")
    face_step = extract_features.ExtractFaceFeaturesStep(frame_limit=4, seed=7)
    scene_step = extract_features.ExtractSceneFeaturesStep()
    assert (face_step.frame_limit, face_step.seed) == (4, 7)
    assert face_step._face_extractor is None
    assert scene_step._scene_extractor is None
