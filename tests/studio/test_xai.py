from pathlib import Path
from uuid import uuid4

import torch
from torch import nn

from chimera_ml.core.batch import Batch
from chimera_ml.core.registry import INFERENCE_STEPS
from chimera_ml.core.types import ModelOutput
from chimera_ml.studio.inference import run_inference
from chimera_ml.studio.workspace import prepare_workspace
from chimera_ml.studio.xai import extract_xai_sample_ranges, iter_xai_values, render_xai_overview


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
            context.set_artifact(
                "predictions", {"windows": [{"sample_id": "sample-1", "start": 0.0, "end": 1.0, "score": 5.0}]}
            )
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

    record = result["workspace"]["xai"][0]["modalities"]["audio"]["raw"][0]
    assert record["sample_id"] == "sample-1"
    assert record["status"] == "evaluated"
    assert record["values"] == {"0": 2.0}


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

    assert extract_xai_sample_ranges({"samples": [{"sample_id": "75"}]}, artifacts, predictions) == {
        "75": [(150.0, 153.553562)]
    }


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


def test_temporal_records_deduplicate_nested_identical_sources_without_fallback_ids() -> None:
    artifacts = {
        "windows": [{"sample_id": "same", "start_sec": 1, "end_sec": 2}],
        "audio_features": [{"sample_id": "same", "start_sec": 1.0, "end_sec": 2.0}],
        "nested": {"image_features": [{"sample_id": "same", "start": 1.0, "end": 2.0}]},
        "unrelated": [{"id": "same", "start": 9.0, "end": 10.0}],
    }

    assert extract_xai_sample_ranges({"samples": [{"sample_id": "same"}]}, artifacts, {}) == {"same": [(1.0, 2.0)]}


def test_workspace_preserves_signed_deltas_statuses_and_explicit_ranges():
    xai = {
        "ablation_policy": "remove",
        "samples": [
            {
                "sample_id": "s",
                "start": 1.0,
                "end": 2.0,
                "baseline": {"score": 0.6, "other": 2.0},
                "modalities": {
                    "audio": {"status": "evaluated", "delta": {"score": -0.2, "other": 0.0}},
                    "video": {"status": "already_missing", "delta": None},
                    "text": {"status": "unsupported", "reason": "cannot remove", "delta": None},
                },
            }
        ],
    }
    result = prepare_workspace({"xai": xai}, {})
    score = next(group for group in result["xai"] if group["output"] == "score")
    audio = score["modalities"]["audio"]["raw"][0]
    assert (audio["start"], audio["end"], audio["sample_id"]) == (1.0, 2.0, "s")
    assert audio["values"] == {"score": -0.2}
    assert audio["baseline"] == {"score": 0.6}
    assert audio["ablated"] == {"score": 0.8}
    assert score["modalities"]["video"]["raw"][0]["status"] == "already_missing"
    text = score["modalities"]["text"]["raw"][0]
    assert text["reason"] == "cannot remove"
    assert text["values"] == {"score": None}
    other = next(group for group in result["xai"] if group["output"] == "other")
    assert other["modalities"]["audio"]["raw"][0]["values"] == {"other": 0.0}


def test_workspace_artifact_only_ranges_do_not_fabricate_unmapped_intervals():
    xai = {
        "samples": [
            {
                "sample_id": identity,
                "baseline": {"score": 1},
                "modalities": {
                    "audio": {"status": "evaluated", "delta": {"score": -0.2}},
                },
            }
            for identity in ("linked", "unmapped")
        ]
    }
    artifacts = {"segments": [{"sample_id": "linked", "start_sec": 2, "end_sec": 3}]}
    result = prepare_workspace({"xai": xai, "artifacts": artifacts}, {})
    records = result["xai"][0]["modalities"]["audio"]["raw"]
    assert len(records) == 1
    assert (records[0]["sample_id"], records[0]["start"], records[0]["end"]) == ("linked", 2, 3)


def test_unlinked_xai_preserves_nested_values_zero_deltas_and_missing_statuses():
    values = {"score": (0.0, -0.5, None), "ignored": True, "description": "not numeric"}
    assert dict(iter_xai_values(values)) == {"score[0]": 0.0, "score[1]": -0.5, "score[2]": None}
    markup = render_xai_overview(
        {
            "ablation_policy": "mask",
            "samples": [
                {
                    "sample_id": "<untimed>",
                    "baseline": [1.12345, 0.0, float("nan")],
                    "modalities": {
                        "audio": {"status": "evaluated", "delta": [0.0, 0.0, float("inf")]},
                        "text": {"status": "already_missing", "delta": None},
                    },
                }
            ],
        }
    )
    assert "width:0.00%" in markup
    assert 'data-display-number="1.12345">1.12' in markup
    assert "inf%" not in markup
    assert "already_missing" in markup
    assert "Unavailable" in markup
    assert "&lt;untimed&gt;" in markup
    assert "nan" not in markup.lower()
    assert "No XAI" in render_xai_overview(None)


def test_temporal_mapping_ignores_unknown_sources_and_keeps_real_conflicts():
    sample = {"sample_id": "explicit", "time_sec": 1.0}
    xai = {"samples": [None, {}, sample, dict(sample), {"sample_id": "artifact"}]}
    artifacts = {
        "timeline": {
            "fusion": [
                {"sample_id": "artifact", "start": 2.0, "end": 3.0},
                {"sample_id": "artifact", "start": 2.0, "end": 3.0},
                {"sample_id": "artifact", "start": 3.0, "end": 4.0},
                {"id": "artifact", "start": 10.0, "end": 20.0},
                {"sample_id": "irrelevant", "start": 10.0, "end": 20.0},
            ]
        },
        "unknown": [{"sample_id": "artifact", "start": 90.0, "end": 100.0}],
    }
    assert extract_xai_sample_ranges(xai, artifacts, None) == {
        "explicit": [(1.0, 1.0)],
        "artifact": [(2.0, 3.0), (3.0, 4.0)],
    }
    assert extract_xai_sample_ranges(None, artifacts, {}) == {}
    assert extract_xai_sample_ranges({"samples": [{"sample_id": "missing"}]}, None, {}) == {}
