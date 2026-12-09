import json
from pathlib import Path

from chimera_ml.studio.predictions import extract_timeline, render_prediction_overview
from chimera_ml.studio.workspace import prepare_workspace


def test_timeline_keeps_real_intervals_and_gaps() -> None:
    artifacts = {
        "fusion_predictions": [
            {"start_sec": 0.0, "end_sec": 1.0, "score": 0.2},
            {"start_sec": 2.0, "end_sec": 3.5, "score": 0.8},
        ]
    }
    predictions = {"segments": [{"start_sec": 0.5, "end_sec": 1.25, "result": {"probabilities": {"x": 0.7}}}]}

    timeline = extract_timeline(artifacts, {})
    assert len(timeline["fusion"]["score"]) == 2
    assert timeline["fusion"]["score"][1]["start"] == 2.0
    timeline = extract_timeline(artifacts, predictions)
    assert "score" not in timeline["fusion"]
    assert timeline["fusion"]["result.x"][0]["value"] == 0.7


def test_timeline_without_temporal_predictions_is_explicit() -> None:
    assert extract_timeline({}, {"label": "happy"}) == {}
    assert prepare_workspace({"predictions": {"label": "happy"}}, {})["predictions"] == []


def test_timeline_excludes_service_numeric_fields() -> None:
    timeline = extract_timeline(
        {},
        {
            "segments": [
                {
                    "start_sec": 0.0,
                    "end_sec": 1.0,
                    "duration_sec": 1.0,
                    "num_frames": 20,
                    "has_faces": True,
                    "emotion": {"probabilities": {"happy": 0.7}},
                }
            ]
        },
    )
    assert "emotion.happy" in timeline["fusion"]
    assert all("duration" not in key and "num_" not in key for key in timeline["fusion"])


def test_prediction_overview_renders_classification_and_regression_cards() -> None:
    markup = render_prediction_overview(
        {
            "emotion": {"label": "happy", "probabilities": {"happy": 0.8, "sad": 0.2}},
            "age": {"value": 32.5},
            "text": "hello",
        }
    )
    assert "Happy" in markup
    assert 'title="80.00%"' in markup
    assert "32.5" in markup
    assert "hello" in markup


def test_timeline_excludes_index_metadata_fields() -> None:
    timeline = extract_timeline(
        {"fusion_predictions": [{"start_sec": 0, "end_sec": 1, "gender_probs": {"male": 0.7}, "gender_pred_index": 1}]},
        {},
    )
    assert "gender_probs.male" in timeline["fusion"]
    assert all("gender_pred_index" not in output for output in timeline["fusion"])


def test_saved_real_prediction_fixtures_preserve_temporal_metadata() -> None:
    fixture_root = Path(__file__).parent / "fixtures" / "real"
    affective = json.loads((fixture_root / "affective_states_prediction.json").read_text(encoding="utf-8"))
    oragen = json.loads((fixture_root / "oragen_prediction.json").read_text(encoding="utf-8"))

    assert affective["xai"]["ablation_policy"] == "mask"
    assert affective["xai"]["samples"][0]["sample_id"] == "0"
    assert affective["xai_sample_ranges"]["0"] == [[0.0, 6.014]]
    assert affective["predictions"]["segments"]
    assert all({"index", "start_sec", "end_sec"} <= set(segment) for segment in affective["predictions"]["segments"])
    assert oragen["xai"]["modalities"] == ["audio", "image"]
    assert len(oragen["xai"]["samples"]) == 2
    assert oragen["xai_sample_ranges"]["1"] == [[2.0, 4.16]]
    assert oragen["predictions"]["windows"]
    assert all({"index", "start_sec", "end_sec"} <= set(window) for window in oragen["predictions"]["windows"])


def test_overview_hides_service_fields_and_preserves_units_and_text() -> None:
    markup = render_prediction_overview(
        {
            "body_temperature": {"value": 36.5, "unit": "°C"},
            "num_windows": 2,
            "duration_sec": 12,
            "debug": {"selected_face_track": {"mode": "internal"}},
            "text": "<script>alert('unsafe')</script>",
        }
    )
    assert "Body temperature" in markup
    assert "°C" in markup
    assert "internal" not in markup
    assert "Num windows" not in markup
    assert "Duration" not in markup
    assert "<script>" not in markup
    assert "&lt;script&gt;" in markup


def test_summary_values_use_final_class_and_finite_numbers() -> None:
    markup = render_prediction_overview(
        {
            "ambivalence": {"label": "Presence", "probabilities": {"Absence": 0.6, "Presence": 0.4}},
            "emotion": {"probabilities": {"neutral": 0.75, "angry": 0.25}},
            "empty": {"probabilities": {}},
            "metric": float("inf"),
            "transcript": "private text",
        }
    )
    assert markup.count("data-studio-summary-value") == 2
    assert (
        '>Presence</span> <span class="studio-result-confidence" data-display-number="0.4" data-probability>40.00%'
        in markup
    )
    assert (
        '>Neutral</span> <span class="studio-result-confidence" data-display-number="0.75" data-probability>75.00%'
        in markup
    )
    assert "private text" in markup


def test_timeline_uses_explicit_artifact_points_and_skips_malformed_records():
    artifacts = {
        "temporal_predictions": {
            "fusion": [
                None,
                {"start": "invalid", "end": 2, "score": 99},
                {"timestamp": 2.5, "sample_id": "point", "score": 0.5},
            ]
        }
    }
    result = extract_timeline(artifacts, None)
    (point,) = result["fusion"]["score"]
    assert (point["start"], point["end"], point["sample_id"], point["value"]) == (2.5, 2.5, "point", 0.5)
