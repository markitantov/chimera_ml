from pathlib import Path
from uuid import uuid4

import torch
from torch import nn

from chimera_ml.core.batch import Batch
from chimera_ml.core.registry import INFERENCE_STEPS
from chimera_ml.core.types import ModelOutput
from chimera_ml.studio.inference import run_inference
from chimera_ml.studio.timeline import build_xai_timeline_html
from chimera_ml.studio.xai import (
    extract_xai_sample_ranges,
    extract_xai_timeline,
    render_current_segment,
    render_xai_overview,
)


def test_xai_overview_preserves_statuses_nulls_and_signed_deltas() -> None:
    xai = {
        "ablation_policy": "remove",
        "samples": [
            {
                "sample_id": "s-1",
                "baseline": [0.6, 2.0],
                "modalities": {
                    "audio": {"status": "evaluated", "delta": [-0.2, None]},
                    "video": {"status": "already_missing", "delta": None},
                    "text": {"status": "unsupported", "reason": "cannot remove", "delta": None},
                },
            }
        ],
    }
    markup = render_xai_overview(xai)
    assert "Ablation policy" in markup
    assert "-0.2" in markup
    assert "null" in markup
    assert "already_missing" in markup
    assert "unsupported" in markup
    assert "cannot remove" in markup
    assert "causal" not in markup.lower()


def test_xai_timeline_requires_explicit_sample_id_mapping() -> None:
    xai = {
        "samples": [
            {"sample_id": "second", "modalities": {"audio": {"status": "evaluated", "delta": 0.4}}},
            {"sample_id": "unmapped", "modalities": {"audio": {"status": "evaluated", "delta": 0.9}}},
        ]
    }
    artifacts = {"segments": [{"sample_id": "second", "start_sec": 2.0, "end_sec": 3.0}]}
    timeline = extract_xai_timeline(xai, artifacts, {})
    assert timeline["audio"]["value"][0]["start"] == 2.0
    assert len(timeline["audio"]["value"]) == 1
    markup = build_xai_timeline_html(timeline, 0.0, 5.0)
    assert 'data-start="0.0"' in markup
    assert "data-studio-xai-zero" in markup
    assert "data-studio-xai-cursor" in markup
    assert "Time (s)" in markup


def test_xai_without_temporal_link_has_overview_only() -> None:
    xai = {"samples": [{"sample_id": "s", "baseline": 1.0, "modalities": {}}]}
    assert extract_xai_timeline(xai, {}, {}) == {}
    assert "No temporally linked" in build_xai_timeline_html({})


def test_run_inference_collects_existing_xai_step_artifact(tmp_path: Path) -> None:
    step_name = f"studio_xai_callback_{uuid4().hex}"

    class XAIModel(nn.Module):
        def forward(self, batch: Batch) -> ModelOutput:
            return ModelOutput(preds=sum(batch.inputs.values()))

    model = XAIModel().eval()
    batch = Batch(
        inputs={
            "audio": torch.tensor([[2.0]]),
            "video": torch.tensor([[3.0]]),
        },
        targets=torch.zeros(1, 1),
        meta={"sample_ids": ["sample-1"]},
    )

    class CallbackStep:
        on_prediction = None

        def run(self, context):
            output = model(batch)
            if self.on_prediction is not None:
                self.on_prediction(model, batch, output)
            context.set_artifact("predictions", {"score": output.preds.tolist()})
            return context

    @INFERENCE_STEPS.register(step_name)
    def build_callback_step():
        return CallbackStep()

    config_path = tmp_path / "inference.yaml"
    config_text = (
        "pipeline:\n  name: xai-test\nsteps:\n  - name: xai_step\n"
        "    params:\n      step:\n        name: " + step_name + "\n"
    )
    config_path.write_text(config_text, encoding="utf-8")
    input_path = tmp_path / "input.mp4"
    input_path.write_bytes(b"video")

    result = run_inference(input_path, config_path, device="cpu", work_dir_root=tmp_path)

    assert result["xai"]["samples"][0]["sample_id"] == "sample-1"
    assert result["xai"]["samples"][0]["modalities"]["audio"]["status"] == "evaluated"
    assert result["xai"]["samples"][0]["modalities"]["audio"]["delta"] == [2.0]


def test_xai_overview_handles_all_zero_deltas() -> None:
    markup = render_xai_overview(
        {
            "samples": [
                {
                    "sample_id": "zero",
                    "baseline": 0.5,
                    "modalities": {
                        "audio": {"status": "evaluated", "delta": 0.0},
                        "video": {"status": "evaluated", "delta": [0.0, 0.0]},
                    },
                }
            ]
        }
    )
    assert "width:0.00%" in markup
    assert "nan" not in markup.lower()


def test_current_segment_markup_keeps_explicit_xai_sample_ids() -> None:
    markup = render_current_segment(
        {
            "samples": [
                {
                    "sample_id": "segment-2",
                    "baseline": {"score": 0.4},
                    "modalities": {"audio": {"status": "evaluated", "delta": {"score": -0.2}}},
                }
            ]
        },
        {"fusion": {"score": [{"start": 2.0, "end": 3.0, "value": 0.6}]}},
        {"audio": {"score": [{"start": 2.0, "end": 3.0, "value": -0.2, "sample_id": "segment-2"}]}},
    )
    assert "segment-2" in markup
    assert "data-studio-current-panel" in markup
    assert "Temporal XAI" not in markup


def test_current_segment_uses_ranges_for_unsupported_xai_samples() -> None:
    markup = render_current_segment(
        {
            "samples": [
                {
                    "sample_id": "segment-unsupported",
                    "baseline": {"score": 0.4},
                    "modalities": {"video": {"status": "unsupported", "reason": "4D input", "delta": None}},
                }
            ]
        },
        {},
        {},
        {"segment-unsupported": [(1.0, 2.0)]},
    )
    assert "segment-unsupported" in markup
    assert "unsupported" in markup
    assert "null" in markup


def test_xai_temporal_ranges_are_deduplicated_across_sources() -> None:
    xai = {
        "samples": [
            {
                "sample_id": "same",
                "start_sec": 1.0,
                "end_sec": 2.0,
                "modalities": {"audio": {"status": "evaluated", "delta": 0.2}},
            }
        ]
    }
    source = {"segments": [{"sample_id": "same", "start_sec": 1.0, "end_sec": 2.0}]}

    timeline = extract_xai_timeline(xai, source, source)

    assert len(timeline["audio"]["value"]) == 1


def test_prediction_ranges_are_authoritative_over_rounded_artifact_ranges() -> None:
    xai = {"samples": [{"sample_id": "75", "modalities": {"audio": {"status": "evaluated", "delta": -0.2}}}]}
    artifacts = {
        "windows": [{"sample_id": "75", "start_sec": 150.0, "end_sec": 153.5535625}],
        "audio_features": [{"sample_id": "75", "start_sec": 150.0, "end_sec": 153.5535625}],
    }
    predictions = {"windows": [{"sample_id": "75", "start": 150.0, "end": 153.553562}]}

    timeline = extract_xai_timeline(xai, artifacts, predictions)

    assert timeline["audio"]["value"] == [{"start": 150.0, "end": 153.553562, "value": -0.2, "sample_id": "75"}]


def test_prediction_ranges_win_over_every_temporal_artifact_source_and_fallback_id() -> None:
    artifacts = {
        "windows": [{"sample_id": "75", "start_sec": 150.0, "end_sec": 153.5535625}],
        "audio_features": [{"sample_id": "75", "start_sec": 150.0, "end_sec": 153.5535625}],
        "image_features": [{"sample_id": "75", "start_sec": 150.0, "end_sec": 153.5535625}],
        "window_predictions": [{"sample_id": "75", "start_sec": 150.0, "end_sec": 153.553562}],
        "predictions": {"windows": [{"sample_id": "75", "start_sec": 150.0, "end_sec": 153.553562}]},
        "unrelated": [{"id": "75", "start_sec": 149.0, "end_sec": 149.5}],
    }
    predictions = {"windows": [{"sample_id": "75", "start": 150.0, "end": 153.553562}]}

    assert extract_xai_sample_ranges({"samples": []}, artifacts, predictions) == {"75": [(150.0, 153.553562)]}


def test_prediction_segments_are_authoritative_over_explicit_xai_ranges() -> None:
    xai = {
        "samples": [
            {
                "sample_id": "segment-1",
                "start_sec": 1.0,
                "end_sec": 2.0,
                "modalities": {"audio": {"status": "evaluated", "delta": -0.3}},
            }
        ]
    }
    predictions = {"segments": [{"sample_id": "segment-1", "start": 3.0, "end": 4.0}]}

    assert extract_xai_sample_ranges(xai, {}, predictions) == {"segment-1": [(3.0, 4.0)]}
    timeline = extract_xai_timeline(xai, {}, predictions)
    assert timeline["audio"]["value"] == [{"start": 3.0, "end": 4.0, "value": -0.3, "sample_id": "segment-1"}]


def test_temporal_records_deduplicate_nested_identical_sources_without_fallback_ids() -> None:
    artifacts = {
        "windows": [{"sample_id": "same", "start_sec": 1, "end_sec": 2}],
        "audio_features": [{"sample_id": "same", "start_sec": 1.0, "end_sec": 2.0}],
        "nested": {"image_features": [{"sample_id": "same", "start": 1.0, "end": 2.0}]},
        "unrelated": [{"id": "same", "start": 9.0, "end": 10.0}],
    }

    assert extract_xai_sample_ranges({"samples": []}, artifacts, {}) == {"same": [(1.0, 2.0)]}


def test_explicit_xai_and_artifact_only_ranges_are_preserved() -> None:
    explicit_xai = {
        "samples": [
            {
                "sample_id": "explicit",
                "start_sec": 1.0,
                "end_sec": 2.0,
                "modalities": {"audio": {"status": "evaluated", "delta": 0.1}},
            }
        ]
    }
    artifact_only = {"segments": [{"sample_id": "artifact", "start_sec": 2.0, "end_sec": 3.0}]}

    timeline = extract_xai_timeline(explicit_xai, artifact_only, {})

    assert timeline["audio"]["value"][0]["start"] == 1.0
    assert (
        extract_xai_timeline(
            {"samples": [{"sample_id": "artifact", "modalities": {"audio": {"status": "evaluated", "delta": 0.2}}}]},
            artifact_only,
            {},
        )["audio"]["value"][0]["end"]
        == 3.0
    )
