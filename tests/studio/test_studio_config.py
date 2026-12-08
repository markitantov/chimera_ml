"""Validation of model-independent Studio declarations."""

import subprocess
import sys
from pathlib import Path

import pytest

from chimera_ml.studio import ModalitySpec, StudioConfig, TaskSpec, TaskType
from chimera_ml.studio.workspace import prepare_workspace


@pytest.mark.parametrize(
    "arguments",
    [
        ("", TaskType.REGRESSION, []),
        ("weather", "classification", []),
        ("weather", TaskType.CLASSIFICATION, ["clear", "clear"]),
        ("temperature", TaskType.REGRESSION, ["clear"]),
        ("weather", TaskType.CLASSIFICATION, ["a.b"]),
    ],
)
def test_invalid_task_declarations(arguments):
    with pytest.raises(ValueError):
        TaskSpec(*arguments)


def test_typed_configuration_preserves_task_order_and_scoped_classes():
    first = TaskSpec("weather", TaskType.CLASSIFICATION, ["clear", "rain", "snow"])
    second = TaskSpec("forecast", TaskType.CLASSIFICATION, ["clear", "unknown"])
    third = TaskSpec("temperature", TaskType.REGRESSION, unit="celsius")
    spec = StudioConfig(Path("inference.yaml"), [first, second, third], [ModalitySpec("thermal")])
    assert [task.id for task in spec.tasks] == ["weather", "forecast", "temperature"]
    with pytest.raises(ValueError, match="Duplicate task"):
        StudioConfig(spec.inference_config, [first, first], [])

    with pytest.raises(ValueError, match="Duplicate modality"):
        StudioConfig(spec.inference_config, [], spec.modalities * 2)


@pytest.mark.parametrize(
    "task,metadata,values,message",
    [
        (
            TaskSpec("reading", TaskType.REGRESSION, unit="celsius"),
            {"reading": {"unit": "kelvin"}},
            {"reading": 5},
            "unit conflicts",
        ),
        (
            TaskSpec("reading", TaskType.CLASSIFICATION, ["warm"]),
            {},
            {"reading": {"probabilities": {"cold": 1.0}}},
            "classes conflict",
        ),
    ],
)
def test_structural_conflicts_are_reported(task, metadata, values, message):
    with pytest.raises(ValueError, match=message):
        prepare_workspace(
            {"predictions": {"output_metadata": metadata, "windows": [{"start": 0, "end": 1, **values}]}},
            {},
            tasks=[task],
        )


def test_studio_types_do_not_import_ui_packages():
    subprocess.run(
        [
            sys.executable,
            "-c",
            "import sys; from chimera_ml.studio import StudioConfig, TaskSpec, TaskType, ModalitySpec;"
            "assert not {'gradio', 'plotly'}.intersection(sys.modules)",
        ],
        check=True,
    )


def test_workspace_only_serializes_used_task_scoped_translations():
    from chimera_ml.studio.predictions import render_prediction_overview
    from chimera_ml.studio.workspace import render_workspace

    prediction = {"label": "clear", "probabilities": {"clear": 1.0}}
    result = {
        "predictions": {
            "weather": prediction,
            "forecast": prediction,
            "windows": [{"sample_id": "0", "start": 0, "end": 1, "weather": prediction}],
        },
        "xai": {
            "output_metadata": {"0": {"task": "weather", "class_id": "clear"}},
            "samples": [{"sample_id": "0", "baseline": [2], "modalities": {"barometer": {"delta": [1]}}}],
        },
    }
    workspace = prepare_workspace(result, {})
    assert workspace["xai"][0]["prediction"] == 0
    translations = {
        "ru": {
            "tasks.weather.classes.clear": "Clear weather",
            "tasks.forecast.classes.clear": "Clear forecast",
            "modalities.barometer": "Pressure reading",
            "tasks.unused": "Unused task",
        }
    }
    markup = render_workspace(workspace, {}, translations, overview=render_prediction_overview(result["predictions"]))
    assert all(text in markup for text in ("Clear weather", "Clear forecast", "Pressure reading"))
    assert "Unused task" not in markup


@pytest.mark.parametrize(
    "predictions,xai,modalities,diagnostic",
    [
        (
            {"reading": {"probabilities": {"bad": 1.0}}},
            {},
            (),
            "Inference classes conflict",
        ),
        (
            {},
            {"output_metadata": {"0": {"task": "reading", "class_id": "bad"}}},
            (),
            "XAI class",
        ),
        (
            {"reading": {"value": 7}},
            {},
            (),
            "Inference result type",
        ),
        (
            {},
            {"samples": [{"sample_id": "a", "modalities": {"other": {}}}]},
            ("audio",),
            "Undeclared XAI modalities",
        ),
    ],
)
def test_structural_validation_applies_without_timeline(predictions, xai, modalities, diagnostic):
    with pytest.raises(ValueError, match=diagnostic):
        prepare_workspace(
            {"predictions": predictions, "xai": xai},
            {},
            tasks=[TaskSpec("reading", TaskType.CLASSIFICATION, ["clear", "rain"])],
            modalities=modalities,
        )


def test_regression_declared_unit_falls_back_without_creating_observations():
    from chimera_ml.studio.predictions import render_prediction_overview

    task = TaskSpec("weather", TaskType.REGRESSION, unit="celsius")
    result = {
        "predictions": {
            "output_metadata": {"reading": {"task": "weather"}},
            "reading": {"value": 7},
            "windows": [{"sample_id": "a", "start": 0, "end": 1, "reading": 7}],
        }
    }
    data = prepare_workspace(result, {}, tasks=[task], modalities=("audio",))
    assert data["predictions"][0]["unit"] == "celsius"
    assert data["predictions"][0]["raw"][0]["values"] == {"reading": 7}
    assert data["xai"] == []
    markup = render_prediction_overview(result["predictions"], units={"weather": "celsius"})
    assert 'data-label-id="weather"' in markup
    assert 'data-label-id="celsius"' in markup


def test_conflicting_prediction_and_xai_class_ids_without_temporal_observations():
    predictions = {
        "reading": {"probabilities": {"clear": 0.8, "rain": 0.2}},
        "output_metadata": {
            "reading.clear": {"task": "weather", "class_id": "clear"},
            "reading.rain": {"task": "weather", "class_id": "rain"},
        },
    }
    xai = {"output_metadata": {"reading.clear": {"task": "weather", "class_id": "rain"}}}
    with pytest.raises(ValueError, match="Conflicting prediction and XAI class identities"):
        prepare_workspace({"predictions": predictions, "xai": xai}, {})
