import json
from pathlib import Path

from chimera_ml.studio.predictions import build_prediction_overview, extract_timeline, render_prediction_overview
from chimera_ml.studio.timeline import build_timeline_html


def test_prediction_overview_is_task_agnostic() -> None:
    overview = build_prediction_overview(
        {
            "emotion": {"label": "happy", "class_index": 1, "probabilities": {"sad": 0.1, "happy": 0.9}},
            "age": {"value": 32.5},
            "text": "hello",
            "segments": [{"start_sec": 0.0}],
        }
    )

    assert overview["emotion"]["label"] == "happy"
    assert overview["emotion"]["probabilities"]["happy"] == 0.9
    assert overview["age"]["value"] == 32.5
    assert "segments" not in overview


def test_timeline_keeps_real_intervals_and_gaps() -> None:
    artifacts = {
        "modality_predictions": {
            "audio": [
                {"start_sec": 0.0, "end_sec": 1.0, "score": 0.2},
                {"start_sec": 2.0, "end_sec": 3.5, "score": 0.8},
            ],
            "video": [{"start_sec": 0.0, "end_sec": 1.5, "score": 0.4}],
        }
    }
    predictions = {"segments": [{"start_sec": 0.5, "end_sec": 1.25, "result": {"probabilities": {"x": 0.7}}}]}

    timeline = extract_timeline(artifacts, predictions)
    assert len(timeline["audio"]["score"]) == 2
    assert timeline["audio"]["score"][1]["start"] == 2.0
    assert timeline["fusion"]["result.x"][0]["value"] == 0.7
    markup = build_timeline_html(timeline)
    assert 'data-start="0.0"' in markup
    assert "audio" in markup
    assert "video" in markup
    assert "score" in markup


def test_timeline_without_temporal_predictions_is_explicit() -> None:
    assert extract_timeline({}, {"label": "happy"}) == {}
    assert "No temporal predictions" in build_timeline_html({})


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
    assert "happy" in markup
    assert "0.8000" in markup
    assert "32.5" in markup
    assert "hello" in markup


def test_timeline_excludes_index_metadata_fields() -> None:
    timeline = extract_timeline(
        {
            "modality_predictions": {
                "gender": [{"start_sec": 0, "end_sec": 1, "gender_probs": {"male": 0.7}, "gender_pred_index": 1}]
            }
        },
        {},
    )
    assert "gender_probs.male" in timeline["gender"]
    assert all("gender_pred_index" not in output for output in timeline["gender"])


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
