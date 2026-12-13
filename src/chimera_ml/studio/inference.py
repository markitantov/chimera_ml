"""Inference execution and result serialization for Studio."""

import gc
import sys
import tempfile
from collections.abc import Callable
from pathlib import Path
from threading import Event
from typing import Any

import torch

from chimera_ml.inference import (
    InferenceCancelledError,
    InferenceConfig,
    InferenceContext,
    InferencePipeline,
    InferenceProgress,
    build_inference_pipeline,
    resolve_inference_device,
)

from .config import TaskSpec
from .predictions import extract_timeline, render_prediction_overview
from .workspace import prepare_workspace
from .xai import extract_xai_sample_ranges, render_xai_overview


class StudioPipeline:
    """Own at most one pipeline. Access is serialized by the Studio inference slot."""

    def __init__(self) -> None:
        self.pipeline: InferencePipeline | None = None
        self.key: tuple[Path, str, str] | None = None

    def close(self) -> None:
        """Drop and release the cached pipeline."""
        pipeline, self.pipeline, self.key = self.pipeline, None, None
        if pipeline is not None:
            try:
                pipeline.close()
            finally:
                # Some third-party model objects own cycles containing device tensors.
                gc.collect()


def discover_inference_configs(search_root: str | Path = "examples") -> list[str]:
    """Return inference YAML files below an examples directory."""
    root = Path(search_root)
    return sorted(str(path) for path in root.rglob("inference.yaml") if path.is_file()) if root.exists() else []


def run_inference(
    input_path: str | Path,
    config_path: str | Path,
    *,
    device: str = "auto",
    work_dir_root: str | Path | None = None,
    tasks: list[TaskSpec] | tuple[TaskSpec, ...] = (),
    modalities: tuple[str, ...] = (),
    progress_callback: Callable[[InferenceProgress], None] | None = None,
    cancel_event: Event | None = None,
    pipeline_cache: StudioPipeline | None = None,
) -> dict[str, Any]:
    """Run one existing inference pipeline in a fresh working directory."""
    input_file = Path(input_path)
    config_file = Path(config_path)
    if not input_file.is_file():
        raise FileNotFoundError(f"Input media file does not exist: {input_file}")

    if not config_file.is_file():
        raise FileNotFoundError(f"Inference config does not exist: {config_file}")

    config = InferenceConfig.from_yaml(str(config_file))
    runtime_device = resolve_inference_device(device or config.runtime_device())
    retained = pipeline_cache is not None and config.reuse_pipeline
    pipeline = None
    key = None
    if pipeline_cache is not None:
        if retained and runtime_device == "cuda" and torch.cuda.is_available():
            runtime_device = f"cuda:{torch.cuda.current_device()}"

        key = (config_file.resolve(), config.to_yaml_text(), runtime_device) if retained else None
        if key is None or pipeline_cache.key != key:
            pipeline_cache.close()

        pipeline = pipeline_cache.pipeline

    with tempfile.TemporaryDirectory(
        prefix="chimera-studio-", dir=str(work_dir_root) if work_dir_root else None
    ) as temporary_work_dir:
        work_dir = Path(temporary_work_dir)
        context = InferenceContext(
            input_path=input_file,
            work_dir=work_dir,
            device=runtime_device,
            config=config.raw,
        )
        if pipeline is None:
            pipeline = build_inference_pipeline(config.copy() if retained else config)
            if pipeline_cache is not None and retained:
                pipeline_cache.pipeline = pipeline
                pipeline_cache.key = key

        run_options = {}
        if progress_callback is not None:
            run_options["progress_callback"] = progress_callback

        if cancel_event is not None:
            run_options["cancel_event"] = cancel_event

        if retained:
            run_options["retain_resources"] = True

        try:
            result = pipeline.run(context, **run_options)
            if cancel_event is not None and cancel_event.is_set():
                raise InferenceCancelledError("Inference was cancelled.")
        except BaseException:
            if pipeline_cache is not None and retained:
                try:
                    pipeline_cache.close()
                except Exception as exc:
                    print(f"[inference] Failed to release Studio inference resources: {exc!r}", file=sys.stderr)

            raise

        try:
            import cv2

            capture = cv2.VideoCapture(str(input_file))
            frame_count = capture.get(cv2.CAP_PROP_FRAME_COUNT)
            frame_rate = capture.get(cv2.CAP_PROP_FPS)
            capture.release()
            duration_sec = frame_count / frame_rate if frame_count > 0 and frame_rate > 0 else None
        except (ImportError, OSError):
            duration_sec = None

        predictions = result.predictions
        xai = result.artifacts.get("xai")
        ranges = extract_xai_sample_ranges(xai, result.artifacts, predictions)
        overview = render_prediction_overview(predictions, units={task.id: task.unit for task in tasks if task.unit})
        unlinked_samples = [
            sample
            for sample in (xai.get("samples", []) if isinstance(xai, dict) else [])
            if str(sample.get("sample_id")) not in ranges
        ]
        if unlinked_samples:
            overview += render_xai_overview(
                {
                    "ablation_policy": xai.get("ablation_policy"),
                    "output_metadata": xai.get("output_metadata", {}),
                    "samples": unlinked_samples,
                }
            )

        timeline = {}
        if not isinstance(predictions, dict) or not (predictions.get("windows") or predictions.get("segments")):
            timeline = extract_timeline(
                {
                    key: result.artifacts[key]
                    for key in ("fusion_predictions", "timeline", "temporal_predictions")
                    if key in result.artifacts
                },
                {},
            )

        return {
            "overview": overview,
            "workspace": prepare_workspace(
                {
                    "predictions": predictions,
                    "xai": xai,
                    "timeline": timeline,
                    "xai_sample_ranges": ranges,
                    "timeline_duration": duration_sec,
                },
                {},
                tasks=tasks,
                modalities=modalities,
            ),
        }
