"""Presentation integration against genuine saved model results."""

import json
from copy import deepcopy
from pathlib import Path

import pytest

from chimera_ml.studio.workspace import prepare_workspace


def test_real_oragen_overlap_values_and_id_linking_without_mutation():
    result = json.loads((Path(__file__).parent / "fixtures/real/oragen_prediction.json").read_text())
    original = deepcopy(result)
    workspace = prepare_workspace(result, {"duration": 4.12, "peaks": []})
    age = next(group for group in workspace["predictions"] if "age_pred" in group["labels"])
    assert [(record["start"], record["end"]) for record in age["aggregated"]] == [(0, 2), (2, 4), (4, 4.16)]
    assert [record["values"]["age_pred"] for record in age["aggregated"]] == pytest.approx(
        [21.975971, 22.146267, 22.316563]
    )
    assert [record["sample_id"] for record in age["raw"]] == ["0", "1"]
    gender = next(group for group in workspace["predictions"] if group["probability"])
    assert gender["aggregated"][1]["values"] == pytest.approx(
        {"gender_probs.female": 0.0146425, "gender_probs.male": 0.9853575}
    )
    xai = next(group for group in workspace["xai"] if group["output"] == "1")
    audio = xai["modalities"]["audio"]["aggregated"][1]
    assert audio["values"]["1"] == pytest.approx(1.3598571419715881)
    assert audio["baseline"]["1"] == pytest.approx(2.5182693004608154)
    assert audio["baseline"]["1"] - audio["ablated"]["1"] == pytest.approx(audio["values"]["1"])
    assert result == original


def test_prediction_vectors_without_sample_ids_remain_valid_but_unlinked():
    result = {"predictions": {"segments": [{"start": 0, "end": 1, "mood": {"probabilities": {"a": 0.7, "b": 0.3}}}]}}
    group = prepare_workspace(result, {})["predictions"][0]
    assert group["aggregated"][0]["values"] == {"mood.a": 0.7, "mood.b": 0.3}
    assert "sample_id" not in group["raw"][0]


def test_missing_distribution_component_excludes_the_whole_vector():
    result = {
        "predictions": {
            "windows": [
                {"sample_id": "a", "start": 0, "end": 1, "mood": {"probabilities": {"a": 0.7, "b": 0.3}}},
                {"sample_id": "b", "start": 0, "end": 1, "mood": {"probabilities": {"a": 0.2, "b": None}}},
            ]
        }
    }
    group = prepare_workspace(result, {})["predictions"][0]
    assert group["aggregated"][0]["values"] == {"mood.a": 0.7, "mood.b": 0.3}
    assert group["aggregated"][0]["valid_count"] == 1


def test_xai_status_policy_and_units_remain_separate():
    result = {
        "predictions": {
            "windows": [{"sample_id": "a", "start": 0, "end": 2}, {"sample_id": "b", "start": 0, "end": 2}]
        },
        "xai": {
            "samples": [
                {
                    "sample_id": "a",
                    "baseline": [10],
                    "ablation_policy": "mask",
                    "modalities": {
                        "audio": {"status": "unsupported", "reason": "No support", "delta": None},
                        "video": {"status": "evaluated", "delta": [4]},
                    },
                },
                {
                    "sample_id": "b",
                    "baseline": [20],
                    "ablation_policy": "remove",
                    "modalities": {
                        "audio": {"status": "already_missing", "delta": None},
                        "video": {"status": "evaluated", "delta": [-2]},
                    },
                },
            ]
        },
    }
    workspace = prepare_workspace(result, {})
    assert len(workspace["xai"]) == 2
    for group in workspace["xai"]:
        assert group["modalities"]["audio"]["aggregated"][0]["values"]["0"] is None
        assert group["modalities"]["video"]["aggregated"][0]["valid_count"] == 1


def test_xai_prediction_linking_uses_one_authoritative_interval_without_mutation():
    result = {
        "predictions": {"windows": [{"sample_id": "75", "start": 150.0, "end": 153.553562, "score": 0.8}]},
        "artifacts": {
            "windows": [{"sample_id": "75", "start_sec": 150.0, "end_sec": 153.5535625}],
            "audio_features": [{"sample_id": "75", "start_sec": 150.0, "end_sec": 153.5535625}],
        },
        "xai": {
            "samples": [
                {
                    "sample_id": "75",
                    "baseline": {"score": 1.0},
                    "modalities": {"audio": {"status": "evaluated", "delta": {"score": -0.2}}},
                }
            ]
        },
    }
    original = deepcopy(result)

    workspace = prepare_workspace(result, {})

    audio = workspace["xai"][0]["modalities"]["audio"]["raw"]
    assert audio == [
        {
            "start": 150.0,
            "end": 153.553562,
            "sample_id": "75",
            "values": {"score": -0.2},
            "baseline": {"score": 1.0},
            "ablated": {"score": 1.2},
            "status": "evaluated",
            "reason": None,
        }
    ]
    assert result == original


def test_overlapping_prediction_windows_keep_distinct_xai_samples_and_signed_deltas():
    result = {
        "predictions": {
            "windows": [
                {"sample_id": "first", "start": 0.0, "end": 2.0, "score": 0.8},
                {"sample_id": "second", "start": 1.0, "end": 3.0, "score": 0.4},
            ]
        },
        "xai": {
            "samples": [
                {
                    "sample_id": "first",
                    "baseline": {"score": 1.0},
                    "modalities": {"audio": {"status": "evaluated", "delta": {"score": -0.2}}},
                },
                {
                    "sample_id": "second",
                    "baseline": {"score": 0.5},
                    "modalities": {"audio": {"status": "evaluated", "delta": {"score": 0.3}}},
                },
            ],
        },
    }

    workspace = prepare_workspace(result, {})
    audio = workspace["xai"][0]["modalities"]["audio"]

    assert [(record["start"], record["end"], record["values"]["score"]) for record in audio["raw"]] == [
        (0.0, 2.0, -0.2),
        (1.0, 3.0, 0.3),
    ]
    overlap = next(record for record in audio["aggregated"] if record["start"] == 1.0 and record["end"] == 2.0)
    assert overlap["values"]["score"] == pytest.approx(0.05)
    assert overlap["active_count"] == overlap["valid_count"] == 2


def test_identical_prediction_and_xai_records_are_not_double_counted():
    result = {
        "predictions": {"windows": [{"sample_id": "same", "start": 1.0, "end": 2.0, "score": 0.8}]},
        "artifacts": {
            "windows": [{"sample_id": "same", "start_sec": 1.0, "end_sec": 2.0}],
            "window_predictions": [{"sample_id": "same", "start": 1.0, "end": 2.0}],
        },
        "xai": {
            "samples": [
                {
                    "sample_id": "same",
                    "start": 1.0,
                    "end": 2.0,
                    "baseline": {"score": 1.0},
                    "modalities": {"audio": {"status": "evaluated", "delta": {"score": -0.2}}},
                }
            ]
        },
    }

    workspace = prepare_workspace(result, {})
    audio = workspace["xai"][0]["modalities"]["audio"]

    assert len(audio["raw"]) == 1
    assert audio["aggregated"][0]["values"] == {"score": -0.2}


def test_artifact_only_conflicting_xai_intervals_still_fail():
    result = {
        "artifacts": {
            "segments": [
                {"sample_id": "same", "start_sec": 1.0, "end_sec": 2.0},
                {"sample_id": "same", "start_sec": 1.0, "end_sec": 3.0},
            ]
        },
        "xai": {"samples": [{"sample_id": "same", "modalities": {"audio": {"status": "evaluated", "delta": 0.5}}}]},
    }

    with pytest.raises(ValueError, match="Conflicting temporal records"):
        prepare_workspace(result, {})


def test_conflicting_raw_prediction_ids_fail_instead_of_silent_merge():
    result = {
        "predictions": {
            "windows": [
                {"sample_id": "a", "start": 0, "end": 2, "age": 20},
                {"sample_id": "a", "start": 0, "end": 2, "age": 24},
            ]
        }
    }
    with pytest.raises(ValueError, match="Conflicting prediction"):
        prepare_workspace(result, {})


def test_real_metadata_matches_example_output_order_and_preserves_numeric_results():
    import yaml

    root = Path(__file__).parents[2]
    for example, fixture in [("affective_states_recognition", "affective_states"), ("oragen", "oragen")]:
        config = yaml.safe_load((root / "examples" / example / "configs/inference.yaml").read_text())
        params = next(step["params"] for step in config["steps"] if step["name"] == "xai_step")
        result = json.loads((Path(__file__).parent / f"fixtures/real/{fixture}_prediction.json").read_text())
        assert result["xai"]["output_metadata"] == params["output_metadata"]
        metadata = params["output_metadata"]
        if example == "oragen":
            assert [metadata[str(i)]["task"] for i in range(3)] == ["gender", "gender", "age"]
            assert [metadata[str(i)]["label"] for i in range(2)] == ["Female", "Male"]
            assert metadata["2"]["unit"] == "pre-sigmoid age score"
            assert result["predictions"]["age"]["unit"] == "years"
        else:
            names = params["step"]["params"]
            assert [metadata[str(i)]["label"].lower() for i in range(10)] == names["emotion_class_names"] + names[
                "sentiment_class_names"
            ]
            assert all(item["unit"] == "logits" for item in metadata.values())


def test_incompatible_prediction_units_and_semantics_have_separate_groups():
    workspace = prepare_workspace(
        {
            "timeline": {
                "fusion": {
                    "value": [
                        {"start": 0, "end": 2, "value": 10, "unit": "years"},
                        {"start": 0, "end": 2, "value": 120, "unit": "months"},
                        {"start": 0, "end": 2, "value": 0.5, "semantics": "probability"},
                        {"start": 0, "end": 2, "value": 2, "semantics": "logit"},
                    ]
                }
            }
        },
        {},
    )
    assert len(workspace["predictions"]) == 4
    assert [group["aggregated"][0]["values"]["value"] for group in workspace["predictions"]] == [10, 120, 0.5, 2]


def test_nonfinite_raw_values_become_missing_without_mutating_artifact():
    from chimera_ml.studio.workspace import render_workspace

    result = {"predictions": {"windows": [{"start": 0, "end": 1, "value": float("inf")}]}}
    markup = render_workspace(prepare_workspace(result, {}), {})
    assert "Infinity" not in markup
    assert result["predictions"]["windows"][0]["value"] == float("inf")


def test_regression_outputs_in_same_task_have_independent_validity():
    result = {
        "predictions": {
            "output_metadata": {name: {"task": "Affect", "unit": "normalized"} for name in ("valence", "arousal")},
            "windows": [
                {"sample_id": "a", "start": 0, "end": 1, "valence": 0.8, "arousal": None},
                {"sample_id": "b", "start": 0, "end": 1, "valence": 0.2, "arousal": 0.4},
            ],
        }
    }
    groups = prepare_workspace(result, {})["predictions"]
    assert len(groups) == 2
    values = {key: value for group in groups for key, value in group["aggregated"][0]["values"].items()}
    assert values == {"valence": 0.5, "arousal": 0.4}


def test_shared_task_requires_unique_output_when_regression_groups_are_independent():
    result = {
        "predictions": {
            "output_metadata": {name: {"task": "station", "unit": "marks"} for name in ("reading", "reference")},
            "windows": [{"sample_id": "a", "start": 0, "end": 1, "reading": 0.5, "reference": 0.5}],
        },
        "xai": {
            "output_metadata": {
                "reading": {"task": "station"},
                "different": {"task": "station"},
                "no_match": {"task": "Station"},
            },
            "samples": [
                {
                    "sample_id": "a",
                    "baseline": {"reading": 0.5, "different": 0.5, "no_match": 0.5},
                    "modalities": {"custom": {"delta": {"reading": 0.2, "different": 0.2, "no_match": 0.2}}},
                }
            ],
        },
    }
    data = prepare_workspace(result, {})
    assert len(data["predictions"]) == 2
    by_output = {item["output"]: item.get("prediction") for item in data["xai"]}
    assert by_output == {"reading": 0, "different": None, "no_match": None}


def test_conflicting_partial_records_of_same_id_are_not_combined_into_a_vector():
    result = {
        "predictions": {
            "windows": [
                {"sample_id": "same", "start": 0, "end": 2, "mood": {"probabilities": {"a": 0.8}}},
                {"sample_id": "same", "start": 0, "end": 2, "mood": {"probabilities": {"b": 0.2}}},
            ]
        }
    }
    with pytest.raises(ValueError, match="Conflicting prediction records"):
        prepare_workspace(result, {})


def test_full_video_fixture_links_predictions_and_xai():
    result = json.loads((Path(__file__).parent / "fixtures/real/ambivalence_prediction.json").read_text())
    workspace = prepare_workspace(result, {})
    (group,) = workspace["predictions"]
    assert group["task"] == "ambivalence"
    assert set(group["labels"]) == {"ambivalence.Absence", "ambivalence.Presence"}
    assert all(item["prediction"] == 0 for item in workspace["xai"])


def test_workspace_rejects_mismatched_unit_in_overview_declaration():
    from chimera_ml.studio import TaskSpec, TaskType

    tasks = [TaskSpec("temperature", TaskType.REGRESSION, unit="°C")]
    result = {"predictions": {"temperature": {"value": 20.0, "unit": "kelvin"}}}
    with pytest.raises(ValueError, match="Inference unit conflicts with declaration for 'temperature'"):
        prepare_workspace(result, {}, tasks=tasks)


def test_overview_rejects_conflicting_prediction_metadata_unit():
    from chimera_ml.studio.predictions import render_prediction_overview

    predictions = {
        "temperature": {"value": 20.0, "unit": "kelvin"},
        "output_metadata": {"temperature": {"unit": "°C"}},
    }
    with pytest.raises(ValueError, match="Conflicting units for prediction output 'temperature'"):
        render_prediction_overview(predictions)


def test_workspace_deduplicates_identical_xai_samples():
    sample = {
        "sample_id": "one",
        "baseline": [1.0],
        "modalities": {"audio": {"status": "evaluated", "delta": [0.25]}},
    }
    result = {"xai_sample_ranges": {"one": [(0, 1)]}, "xai": {"samples": [sample, deepcopy(sample)]}}
    audio = prepare_workspace(result, {})["xai"][0]["modalities"]["audio"]
    assert len(audio["raw"]) == 1
    assert audio["raw"][0]["sample_id"] == "one"
    assert audio["aggregated"][0]["valid_count"] == 1
    assert audio["aggregated"][0]["values"] == {"0": 0.25}


def test_global_results_keep_semantic_tasks_without_creating_intervals():
    from chimera_ml.studio import TaskSpec, TaskType

    tasks = [
        TaskSpec("weather", TaskType.CLASSIFICATION, classes=["rain", "sun", "snow"]),
        TaskSpec("sensor", TaskType.REGRESSION, unit="marks"),
    ]
    predictions = {
        "weather": {"probabilities": {"rain": 0.1, "sun": 0.7, "snow": 0.2}},
        "sensor": 2.5,
    }
    workspace = prepare_workspace({"predictions": predictions, "timeline_duration": 12}, {}, tasks=tasks)
    assert [group["task"] for group in workspace["predictions"]] == ["weather", "sensor"]
    assert workspace["predictions"][1]["unit"] == "marks"
    assert all(group["raw"] == group["aggregated"] == [] for group in workspace["predictions"])
    assert workspace["final_boundary"] == 0
    assert workspace["duration"] == 12
