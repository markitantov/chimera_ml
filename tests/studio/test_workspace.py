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
            assert [metadata[str(i)]["task"] for i in range(3)] == ["Gender", "Gender", "Age"]
            assert [metadata[str(i)]["label"] for i in range(2)] == ["Female", "Male"]
            assert metadata["2"]["unit"] == "pre-sigmoid age score"
            assert result["predictions"]["age"]["unit"] == "years"
        else:
            names = params["step"]["params"]
            assert [metadata[str(i)]["label"].lower() for i in range(10)] == names["emotion_class_names"] + names[
                "sentiment_class_names"
            ]
            assert all(item["unit"] == "logits" for item in metadata.values())
