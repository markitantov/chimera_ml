from pathlib import Path
from threading import Event
from types import SimpleNamespace
from uuid import uuid4

import pytest
import torch
import yaml

import chimera_ml.studio.inference as studio_inference
from chimera_ml.core.registry import INFERENCE_STEPS
from chimera_ml.inference import InferenceCancelledError
from chimera_ml.studio.inference import discover_inference_configs, run_inference


def test_discover_inference_configs_returns_sorted_files(tmp_path: Path) -> None:
    (tmp_path / "b" / "configs").mkdir(parents=True)
    (tmp_path / "a" / "configs").mkdir(parents=True)
    (tmp_path / "b" / "configs" / "inference.yaml").write_text("pipeline: {}\n", encoding="utf-8")
    (tmp_path / "a" / "configs" / "inference.yaml").write_text("pipeline: {}\n", encoding="utf-8")
    assert discover_inference_configs(tmp_path) == [
        str(tmp_path / "a" / "configs" / "inference.yaml"),
        str(tmp_path / "b" / "configs" / "inference.yaml"),
    ]


@pytest.mark.parametrize("device", ["cpu", "mps"])
def test_run_inference_uses_isolated_work_directories(tmp_path: Path, monkeypatch, device) -> None:
    monkeypatch.setattr(torch.backends.mps, "is_available", lambda: True)
    step_name = f"studio_test_step_{uuid4().hex}"
    work_dirs = []

    class ProduceResultStep:
        def run(self, ctx):
            assert ctx.device == device
            ctx.set_artifact("predictions", {"score": 42})
            ctx.set_artifact("work_dir_seen", str(ctx.work_dir))
            work_dirs.append(ctx.work_dir)
            return ctx

    @INFERENCE_STEPS.register(step_name)
    def build_step():
        return ProduceResultStep()

    config_path = tmp_path / "inference.yaml"
    config_path.write_text(f"pipeline:\n  name: test\nsteps:\n  - name: {step_name}\n", encoding="utf-8")
    input_path = tmp_path / "input.mp4"
    input_path.write_bytes(b"video")
    work_root = tmp_path / "runs"
    work_root.mkdir()
    first = run_inference(input_path, config_path, device=device, work_dir_root=work_root)
    second = run_inference(input_path, config_path, device=device, work_dir_root=work_root)
    assert first == second
    assert "42" in first["overview"]
    assert set(first) == {"overview", "workspace"}
    assert work_dirs[0] != work_dirs[1]
    assert all(path.parent == work_root and not path.exists() for path in work_dirs)
    assert input_path.read_bytes() == b"video"


@pytest.mark.parametrize("cancelled", [False, True])
def test_run_inference_cleans_work_dir_on_failure_or_cancellation(tmp_path: Path, cancelled: bool) -> None:
    step_name = f"studio_failing_step_{uuid4().hex}"
    cancel_event = Event()

    class FailingStep:
        def run(self, ctx):
            (ctx.work_dir / "intermediate.bin").write_bytes(b"temporary")
            if cancelled:
                ctx.set_artifact("predictions", {"partial": 42})
                cancel_event.set()
                return ctx

            raise RuntimeError("inference failed")

    @INFERENCE_STEPS.register(step_name)
    def build_step():
        return FailingStep()

    config_path = tmp_path / "inference.yaml"
    config_path.write_text(f"pipeline:\n  name: test\nsteps:\n  - name: {step_name}\n", encoding="utf-8")
    input_path = tmp_path / "input.mp4"
    input_path.write_bytes(b"video")
    work_root = tmp_path / "runs"
    work_root.mkdir()

    error, message = (InferenceCancelledError, "was cancelled") if cancelled else (RuntimeError, "inference failed")
    with pytest.raises(error, match=message):
        run_inference(input_path, config_path, device="cpu", work_dir_root=work_root, cancel_event=cancel_event)

    assert list(work_root.iterdir()) == []


def test_studio_selects_only_consumed_data_without_serializing_intermediates(tmp_path, monkeypatch):
    import json

    class UnusedRecords(list):
        def __iter__(self):
            raise AssertionError("Unused artifact traversed")

    def reject_tensor_conversion(self):
        raise AssertionError("Intermediate tensor converted to a list")

    monkeypatch.setattr(torch.Tensor, "tolist", reject_tensor_conversion)
    # Expanded storage represents a large intermediate without a large fixture.
    tensor = torch.zeros(1).expand(100_000_000)
    predictions = {
        "age": {"value": 32.5, "unit": "years"},
        "windows": [{"sample_id": "75", "start": 150.0, "end": 153.553562, "score": 0.6}],
        "metadata": {"unused": tensor},
    }
    xai = {
        "samples": [
            {
                "sample_id": "75",
                "baseline": {"score": 0.6},
                "modalities": {
                    "audio": {"status": "evaluated", "delta": {"score": -0.2}},
                    "image": {"status": "unsupported", "reason": "missing", "delta": None},
                },
            }
        ],
        "unused_attention": tensor,
    }
    artifacts = {
        "predictions": predictions,
        "xai": xai,
        "audio_waveform": tensor,
        "features": tensor,
        "future_artifact": UnusedRecords([tensor]),
        "windows": [{"sample_id": "75", "start": 150.0, "end": 153.5535625}],
    }

    def pipeline_run(context):
        context.artifacts.update(artifacts)
        return context

    monkeypatch.setattr(studio_inference, "build_inference_pipeline", lambda config: SimpleNamespace(run=pipeline_run))
    video = tmp_path / "input.mp4"
    video.write_bytes(b"video")
    config = tmp_path / "inference.yaml"
    config.write_text("pipeline: {name: test}\nsteps: []\n")
    result = run_inference(video, config, device="cpu", work_dir_root=tmp_path)
    second = run_inference(video, config, device="cpu", work_dir_root=tmp_path)
    assert result == second
    assert set(result) == {"overview", "workspace"}
    encoded = json.dumps(result)
    assert all(key not in encoded for key in ("audio_waveform", "features", "future_artifact", "unused_attention"))
    assert "32.5" in result["overview"]
    record = result["workspace"]["predictions"][0]["raw"][0]
    assert record["values"] == {"score": 0.6}
    audio = result["workspace"]["xai"][0]["modalities"]["audio"]["raw"][0]
    assert (audio["start"], audio["end"]) == (record["start"], record["end"])
    assert audio["values"] == {"score": -0.2}
    assert audio["baseline"] == {"score": 0.6}
    assert audio["ablated"] == {"score": 0.8}
    image = result["workspace"]["xai"][0]["modalities"]["image"]["raw"][0]
    assert image["status"] == "unsupported"
    assert image["reason"] == "missing"
    assert artifacts["features"] is tensor
    assert artifacts["predictions"] is predictions
    assert artifacts["xai"] is xai
    assert artifacts["windows"][0]["end"] == 153.5535625
    assert video.exists()

    xai["samples"].append(
        {
            "sample_id": "untimed",
            "baseline": {"score": 1.0},
            "modalities": {
                "audio": {"status": "evaluated", "delta": {"score": -0.123456789012345}},
                "image": {"status": "unsupported", "reason": "not supported", "delta": None},
            },
        }
    )
    unlinked = run_inference(video, config, device="cpu", work_dir_root=tmp_path)
    assert "untimed" in unlinked["overview"]
    assert "not supported" in unlinked["overview"]
    assert "-0.123456789012345" in unlinked["overview"]
    assert "untimed" not in json.dumps(unlinked["workspace"])


def test_run_inference_cleans_work_dir_when_config_load_fails(tmp_path: Path) -> None:
    config_path = tmp_path / "invalid.yaml"
    config_path.write_text("pipeline: [", encoding="utf-8")
    input_path = tmp_path / "input.mp4"
    input_path.write_bytes(b"video")
    work_root = tmp_path / "runs"
    work_root.mkdir()

    with pytest.raises(yaml.YAMLError):
        run_inference(input_path, config_path, device="cpu", work_dir_root=work_root)

    assert list(work_root.iterdir()) == []


def test_run_inference_cleans_work_dir_when_result_serialization_fails(tmp_path: Path, monkeypatch) -> None:
    step_name = f"studio_serialization_step_{uuid4().hex}"

    class ProduceResultStep:
        def run(self, ctx):
            ctx.set_artifact("predictions", {"ok": True})
            return ctx

    @INFERENCE_STEPS.register(step_name)
    def build_step():
        return ProduceResultStep()

    config_path = tmp_path / "inference.yaml"
    config_path.write_text(f"pipeline:\n  name: test\nsteps:\n  - name: {step_name}\n", encoding="utf-8")
    input_path = tmp_path / "input.mp4"
    input_path.write_bytes(b"video")
    work_root = tmp_path / "runs"
    work_root.mkdir()
    monkeypatch.setattr(
        studio_inference, "prepare_workspace", lambda *args, **kwargs: (_ for _ in ()).throw(RuntimeError("serialize"))
    )

    with pytest.raises(RuntimeError, match="serialize"):
        run_inference(input_path, config_path, device="cpu", work_dir_root=work_root)

    assert list(work_root.iterdir()) == []
