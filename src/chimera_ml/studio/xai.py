"""Rendering and extraction of existing XAI artifacts."""

from collections.abc import Iterable
from typing import Any

from .timeline import render_template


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


def render_xai_overview(xai: Any) -> str:
    """Render existing XAI samples as a non-causal signed-delta overview."""
    if not isinstance(xai, dict) or not xai.get("samples"):
        return '<div class="studio-empty-xai">No XAI artifacts available for this inference.</div>'
    rendered_samples = []
    for sample in xai["samples"]:
        modalities = sample.get("modalities", {})
        numeric_deltas = [
            value
            for result in modalities.values()
            for _, value in iter_xai_values(result.get("delta"))
            if value is not None
        ]
        scale = max((abs(value) for value in numeric_deltas), default=1.0)
        if scale == 0.0:
            scale = 1.0
        rendered_modalities = []
        for modality, result in modalities.items():
            values = []
            for label, value in iter_xai_values(result.get("delta")):
                width = min(abs(value) / scale * 45.0, 45.0) if value is not None else 0.0
                values.append(
                    {
                        "label": label,
                        "value": value,
                        "width": width,
                        "side": "positive" if value is not None and value >= 0 else "negative",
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
                "baseline": list(iter_xai_values(sample.get("baseline"))),
                "modalities": rendered_modalities,
            }
        )
    return render_template(
        "xai_overview.html", {"policy": str(xai.get("ablation_policy", "unknown")), "samples": rendered_samples}
    )


def collect_temporal_records(value: Any, result: dict[str, list[tuple[float, float]]]) -> None:
    """Collect all explicit sample-id time ranges without collapsing conflicts."""
    if isinstance(value, dict):
        sample_id = value.get("sample_id", value.get("id"))
        start = value.get("start_sec", value.get("start", value.get("time_sec", value.get("timestamp"))))
        end = value.get("end_sec", value.get("end", start))
        if sample_id is not None and isinstance(start, (int, float)) and isinstance(end, (int, float)):
            time_range = (float(start), float(end))
            sample_ranges = result.setdefault(str(sample_id), [])
            if time_range not in sample_ranges:
                sample_ranges.append(time_range)
        for item in value.values():
            collect_temporal_records(item, result)
    elif isinstance(value, list):
        for item in value:
            collect_temporal_records(item, result)


def extract_xai_sample_ranges(xai: Any, artifacts: Any, predictions: Any) -> dict[str, list[tuple[float, float]]]:
    """Return explicit sample-id ranges independently of XAI delta values."""
    artifact_ranges: dict[str, list[tuple[float, float]]] = {}
    if isinstance(artifacts, dict):
        for key, value in artifacts.items():
            if key != "xai":
                collect_temporal_records(value, artifact_ranges)

    prediction_ranges: dict[str, list[tuple[float, float]]] = {}
    if isinstance(predictions, dict):
        for key in ("windows", "segments"):
            collect_temporal_records(predictions.get(key), prediction_ranges)

    xai_ranges: dict[str, list[tuple[float, float]]] = {}
    if isinstance(xai, dict):
        for sample in xai.get("samples", []):
            if not isinstance(sample, dict):
                continue
            sample_id = sample.get("sample_id")
            start = sample.get("start_sec", sample.get("start", sample.get("time_sec")))
            end = sample.get("end_sec", sample.get("end", start))
            if sample_id is not None and isinstance(start, (int, float)) and isinstance(end, (int, float)):
                time_range = (float(start), float(end))
                sample_ranges = xai_ranges.setdefault(str(sample_id), [])
                if time_range not in sample_ranges:
                    sample_ranges.append(time_range)

    ranges: dict[str, list[tuple[float, float]]] = {}
    for sample_id in artifact_ranges.keys() | prediction_ranges.keys() | xai_ranges.keys():
        if sample_id in prediction_ranges:
            ranges[sample_id] = prediction_ranges[sample_id]
        elif sample_id in xai_ranges:
            ranges[sample_id] = xai_ranges[sample_id]
        else:
            ranges[sample_id] = artifact_ranges[sample_id]

    return ranges


def extract_xai_timeline(xai: Any, artifacts: Any, predictions: Any) -> dict[str, dict[str, list[dict[str, Any]]]]:
    """Extract temporal XAI only when samples have explicit ID-based time ranges."""
    if not isinstance(xai, dict) or not isinstance(xai.get("samples"), list):
        return {}
    temporal = extract_xai_sample_ranges(xai, artifacts, predictions)
    result: dict[str, dict[str, list[dict[str, Any]]]] = {}
    for sample in xai["samples"]:
        if not isinstance(sample, dict):
            continue
        sample_id = str(sample.get("sample_id", ""))
        for start, end in temporal.get(sample_id, []):
            for modality, explanation in sample.get("modalities", {}).items():
                if not isinstance(explanation, dict) or explanation.get("status") != "evaluated":
                    continue
                for output, value in iter_xai_values(explanation.get("delta")):
                    result.setdefault(str(modality), {}).setdefault(output, []).append(
                        {"start": start, "end": end, "value": value, "sample_id": sample_id}
                    )
    return result


def render_current_segment(xai: Any, timeline: Any, xai_timeline: Any, sample_ranges: Any = None) -> str:
    """Render a browser-updated current segment panel from explicit intervals."""
    segments = []
    if isinstance(timeline, dict):
        for source, outputs in timeline.items():
            for output, points in outputs.items():
                for point in points:
                    segments.append(
                        {
                            "source": str(source),
                            "output": str(output),
                            "start": point["start"],
                            "end": point["end"],
                            "value": point.get("value"),
                        }
                    )
    samples: dict[str, list[dict[str, Any]]] = {}
    if isinstance(xai, dict) and isinstance(xai.get("samples"), list):
        for sample in xai["samples"]:
            if not isinstance(sample, dict):
                continue
            sample_id = str(sample.get("sample_id", ""))
            samples.setdefault(sample_id, []).append(
                {
                    "sample_id": sample_id,
                    "baseline": list(iter_xai_values(sample.get("baseline"))),
                    "modalities": [
                        {
                            "name": str(modality),
                            "status": explanation.get("status", "unknown"),
                            "reason": explanation.get("reason"),
                            "delta": list(iter_xai_values(explanation.get("delta"))),
                        }
                        for modality, explanation in sample.get("modalities", {}).items()
                        if isinstance(explanation, dict)
                    ],
                }
            )
    ranges: dict[str, list[tuple[float, float]]] = sample_ranges if isinstance(sample_ranges, dict) else {}
    if not ranges and isinstance(xai_timeline, dict):
        for outputs in xai_timeline.values():
            for points in outputs.values():
                for point in points:
                    sample_ranges = ranges.setdefault(str(point.get("sample_id", "")), [])
                    time_range = (point["start"], point["end"])
                    if time_range not in sample_ranges:
                        sample_ranges.append(time_range)
    xai_samples = []
    for sample_id, sample_list in samples.items():
        for sample in sample_list:
            for start, end in ranges.get(sample_id, []):
                xai_samples.append({**sample, "start": start, "end": end})
    import json

    return render_template(
        "current_segment.html",
        {
            "segments_json": json.dumps(segments, separators=(",", ":")),
            "xai_json": json.dumps(xai_samples, separators=(",", ":")),
            "has_xai": bool(xai_samples),
        },
    )
