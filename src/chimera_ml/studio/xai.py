"""Rendering and extraction of existing XAI artifacts."""

from collections.abc import Iterable
from math import isfinite
from typing import Any

from .timeline import render_template


def render_xai_overview(xai: Any) -> str:
    """Render XAI without temporal links, which cannot appear in the timeline."""
    if not isinstance(xai, dict) or not xai.get("samples"):
        return (
            '<div class="studio-empty-xai" data-i18n="result.no_xai_artifacts_available_for_this_inference">'
            "No XAI artifacts available for this inference.</div>"
        )

    rendered_samples = []
    for sample in xai["samples"]:
        modalities = sample.get("modalities", {})
        numeric_deltas = [
            value
            for result in modalities.values()
            for _, value in iter_xai_values(result.get("delta"))
            if value is not None and isfinite(value)
        ]
        scale = max((abs(value) for value in numeric_deltas), default=1.0)
        if scale == 0.0:
            scale = 1.0

        rendered_modalities = []
        for modality, result in modalities.items():
            values = []
            for label, value in iter_xai_values(result.get("delta")):
                if value is not None and not isfinite(value):
                    value = None

                width = min(abs(value) / scale * 45.0, 45.0) if value is not None else 0.0
                metadata = xai.get("output_metadata", {}).get(label, {})
                task, class_id = metadata.get("task"), metadata.get("class_id")
                values.append(
                    {
                        "label": metadata.get("label", label),
                        "class_key": f"{task}.classes.{class_id}" if task and class_id else None,
                        "value": value,
                        "width": width,
                        "left": "50%" if value is not None and value >= 0 else f"calc(50% - {width:.2f}%)",
                    }
                )

            rendered_modalities.append(
                {
                    "name": str(modality),
                    "status": str(result.get("status", "unknown")),
                    "reason": result.get("reason"),
                    "entries": values,
                }
            )

        rendered_samples.append(
            {
                "sample_id": str(sample.get("sample_id", "unknown")),
                "baseline": [
                    (label, value if value is not None and isfinite(value) else None)
                    for label, value in iter_xai_values(sample.get("baseline"))
                ],
                "modalities": rendered_modalities,
            }
        )

    return render_template(
        "xai_overview.html", {"policy": str(xai.get("ablation_policy", "unknown")), "samples": rendered_samples}
    )


def iter_xai_values(value: Any, prefix: str = "") -> Iterable[tuple[str, float | None]]:
    """Yield labeled scalar values without changing nulls into numeric values."""
    if value is None:
        yield prefix or "value", None
    elif isinstance(value, dict):
        for key, item in value.items():
            label = f"{prefix}.{key}" if prefix else str(key)
            yield from iter_xai_values(item, label)
    elif isinstance(value, (list, tuple)):
        for index, item in enumerate(value):
            label = f"{prefix}[{index}]" if prefix else str(index)
            yield from iter_xai_values(item, label)
    elif isinstance(value, (int, float)) and not isinstance(value, bool):
        yield prefix or "value", float(value)


def collect_temporal_records(value: Any, result: dict[str, list[tuple[float, float]]], sample_ids: set[str]) -> None:
    """Collect all explicit sample-id time ranges without collapsing conflicts."""
    if isinstance(value, dict):
        sample_id = value.get("sample_id")
        start = value.get("start_sec", value.get("start", value.get("time_sec", value.get("timestamp"))))
        end = value.get("end_sec", value.get("end", start))
        if str(sample_id) in sample_ids and isinstance(start, (int, float)) and isinstance(end, (int, float)):
            time_range = (float(start), float(end))
            sample_ranges = result.setdefault(str(sample_id), [])
            if time_range not in sample_ranges:
                sample_ranges.append(time_range)

        if sample_id is None and not any(key in value for key in ("start_sec", "start", "time_sec", "timestamp")):
            for item in value.values():
                collect_temporal_records(item, result, sample_ids)
    elif isinstance(value, list):
        for item in value:
            collect_temporal_records(item, result, sample_ids)


def extract_xai_sample_ranges(xai: Any, artifacts: Any, predictions: Any) -> dict[str, list[tuple[float, float]]]:
    """Return explicit sample-id ranges independently of XAI delta values."""
    sample_ids = {
        str(sample["sample_id"])
        for sample in (xai.get("samples", []) if isinstance(xai, dict) else [])
        if isinstance(sample, dict) and sample.get("sample_id") is not None
    }
    if not sample_ids:
        return {}

    prediction_ranges: dict[str, list[tuple[float, float]]] = {}
    if isinstance(predictions, dict):
        for key in ("windows", "segments"):
            collect_temporal_records(predictions.get(key), prediction_ranges, sample_ids)

    xai_ranges: dict[str, list[tuple[float, float]]] = {}
    if isinstance(xai, dict):
        for sample in xai.get("samples", []):
            if not isinstance(sample, dict):
                continue

            sample_id = sample.get("sample_id")
            if str(sample_id) in prediction_ranges:
                continue

            start = sample.get("start_sec", sample.get("start", sample.get("time_sec")))
            end = sample.get("end_sec", sample.get("end", start))
            if sample_id is not None and isinstance(start, (int, float)) and isinstance(end, (int, float)):
                time_range = (float(start), float(end))
                sample_ranges = xai_ranges.setdefault(str(sample_id), [])
                if time_range not in sample_ranges:
                    sample_ranges.append(time_range)

    artifact_ranges: dict[str, list[tuple[float, float]]] = {}
    missing_ids = sample_ids - prediction_ranges.keys() - xai_ranges.keys()
    if missing_ids and isinstance(artifacts, dict):
        for key in ("windows", "segments", "fusion_predictions", "temporal_predictions", "timeline"):
            collect_temporal_records(artifacts.get(key), artifact_ranges, missing_ids)

    ranges: dict[str, list[tuple[float, float]]] = {}
    for sample_id in artifact_ranges.keys() | prediction_ranges.keys() | xai_ranges.keys():
        if sample_id in prediction_ranges:
            ranges[sample_id] = prediction_ranges[sample_id]
        elif sample_id in xai_ranges:
            ranges[sample_id] = xai_ranges[sample_id]
        else:
            ranges[sample_id] = artifact_ranges[sample_id]

    return ranges
