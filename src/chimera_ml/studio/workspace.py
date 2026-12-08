"""Prepare immutable raw and aggregated timeline views for the shared workspace."""

import json
import re
from html import unescape
from typing import Any

from .aggregation import aggregate_intervals, finite_number
from .predictions import extract_timeline
from .timeline import humanize_output, render_template
from .xai import extract_xai_sample_ranges, iter_xai_values


def prepare_workspace(
    result: dict[str, Any], waveform: dict[str, Any], *, xai_task_aliases: dict[str, str] | None = None
) -> dict[str, Any]:
    """Prepare semantic groups in Python; JavaScript only selects and renders views."""
    predictions = result.get("predictions") or {}
    prediction_metadata = predictions.get("output_metadata", {}) if isinstance(predictions, dict) else {}
    identities: dict[str, dict] = {}
    for record in (
        [*predictions.get("windows", []), *predictions.get("segments", [])] if isinstance(predictions, dict) else []
    ):
        if record.get("sample_id") is not None:
            identity = str(record["sample_id"])
            if identity in identities and identities[identity] != record:
                raise ValueError(f"Conflicting prediction records for sample_id {identity!r}.")

            identities[identity] = record

    timeline = extract_timeline({}, predictions)
    if not timeline.get("fusion"):
        timeline = extract_timeline(result.get("artifacts", {}), {})
        if not timeline.get("fusion"):
            timeline = {"fusion": result.get("timeline", {}).get("fusion", {})}

    # A full-video interval can publish the same classification under its scope.
    # Recover the final task name only when both the sample and class vector match uniquely.
    scoped_task = None
    scope = predictions.get("prediction_scope") if isinstance(predictions, dict) else None
    sample_id = predictions.get("sample_id") if isinstance(predictions, dict) else None
    if isinstance(scope, str) and sample_id is not None:
        scoped_series = {
            output.removeprefix(f"{scope}."): points
            for output, points in timeline.get("fusion", {}).items()
            if output.startswith(f"{scope}.")
        }
        if scoped_series and all(
            len(points) == 1 and points[0].get("sample_id") == str(sample_id) and points[0].get("probability")
            for points in scoped_series.values()
        ):
            scoped_outputs = {name: points[0]["value"] for name, points in scoped_series.items()}
            matches = [
                name
                for name, value in predictions.items()
                if isinstance(value, dict) and value.get("probabilities") == scoped_outputs
            ]
            if len(matches) == 1:
                scoped_task = matches[0]

    tasks: dict[str, Any] = {}
    for output, points in timeline.get("fusion", {}).items():
        meta = prediction_metadata.get(output, {})
        for point in points:
            semantics = meta.get("semantics", point.get("semantics"))
            probability = semantics == "probability" if semantics else bool(point.get("probability"))
            task = meta.get("task") or (output.rsplit(".", 1)[0] if probability and "." in output else output)
            unit = point.get("unit") or meta.get("unit") or ("probability" if probability else "unit unspecified")
            semantics = semantics or ("probability" if probability else "regression")
            key = json.dumps([task, unit, semantics, None if probability else output])
            display_task = scoped_task if scoped_task and not meta.get("task") and task == scope else task
            group = tasks.setdefault(
                key,
                {
                    "task": display_task,
                    "label": humanize_output(display_task.removesuffix("_probs").removesuffix("_pred")),
                    "unit": unit,
                    "semantics": semantics,
                    "probability": probability,
                    "labels": {},
                    "series": {},
                },
            )
            group["labels"][output] = meta.get("label") or humanize_output(output.split(".")[-1])
            group["series"].setdefault(output, []).append(point)

    groups = []
    for task in tasks.values():
        records: dict[tuple, dict] = {}
        for output, points in task.pop("series").items():
            for index, point in enumerate(points):
                # Anonymous series cannot be joined by array position. They remain
                # independent unless an explicit sample_id links their components.
                identity = point.get("sample_id")
                key = (
                    (str(identity), point["start"], point["end"])
                    if identity is not None
                    else (point.get("record_id", (output, index)), point["start"], point["end"])
                )
                record = records.setdefault(
                    key,
                    {
                        "start": point["start"],
                        "end": point["end"],
                        "values": dict.fromkeys(task["labels"]),
                        "present": [],
                        "unit": task["unit"],
                        "semantics": task["semantics"],
                    },
                )
                if identity is not None:
                    record["sample_id"] = str(identity)

                value = point.get("value") if finite_number(point.get("value")) else None
                if output in record["present"] and record["values"][output] != value:
                    raise ValueError(f"Conflicting prediction values for sample_id {identity!r} and output {output!r}.")

                record["values"][output] = value
                record["present"].append(output)

        for record in records.values():
            record.pop("present")

        task["raw"] = list(records.values())
        groups.append(task)

    xai = result.get("xai") or {}
    ranges = result.get("xai_sample_ranges")
    if ranges is None:
        ranges = extract_xai_sample_ranges(xai, result.get("artifacts", {}), predictions)

    metadata = xai.get("output_metadata", {})
    xai_groups: dict[str, Any] = {}
    for sample in xai.get("samples", []):
        if str(sample.get("sample_id")) not in ranges:
            continue

        baseline = dict(iter_xai_values(sample["baseline"])) if sample.get("baseline") is not None else {}
        identity = sample.get("sample_id")
        for modality, explanation in sample.get("modalities", {}).items():
            deltas = dict(iter_xai_values(explanation["delta"])) if explanation.get("delta") is not None else {}
            for output in sorted(baseline.keys() | deltas.keys()):
                meta = metadata.get(output, {})
                unit = explanation.get("unit", sample.get("unit", meta.get("unit", "model units · unspecified")))
                policy = explanation.get(
                    "ablation_policy", sample.get("ablation_policy", xai.get("ablation_policy", "unknown"))
                )
                semantics = explanation.get(
                    "score_semantics",
                    sample.get("score_semantics", meta.get("semantics", xai.get("score_semantics", "unspecified"))),
                )
                key = json.dumps([output, unit, policy, semantics])
                group = xai_groups.setdefault(
                    key,
                    {
                        "output": output,
                        "task": meta.get("task"),
                        "label": meta.get("label", humanize_output(output)),
                        "unit": unit,
                        "policy": policy,
                        "semantics": semantics,
                        "modalities": {},
                    },
                )
                records = group["modalities"].setdefault(modality, {"raw": []})["raw"]
                for start, end in ranges.get(str(identity), []):
                    value = deltas.get(output) if finite_number(deltas.get(output)) else None
                    base = baseline.get(output) if finite_number(baseline.get(output)) else None
                    records.append(
                        {
                            "start": start,
                            "end": end,
                            "sample_id": str(identity),
                            "values": {output: value},
                            "baseline": {output: base},
                            "ablated": {output: base - value if finite_number(base) and finite_number(value) else None},
                            "status": explanation.get("status", "unknown"),
                            "reason": explanation.get("reason"),
                            "unit": unit,
                            "policy": policy,
                            "semantics": semantics,
                        }
                    )

    boundaries = sorted(
        {record[edge] for group in groups for record in group["raw"] for edge in ("start", "end")}
        | {
            record[edge]
            for group in xai_groups.values()
            for modality in group["modalities"].values()
            for record in modality["raw"]
            for edge in ("start", "end")
        }
    )
    for group in [
        *groups,
        *(modality for xai_group in xai_groups.values() for modality in xai_group["modalities"].values()),
    ]:
        group["aggregated"] = aggregate_intervals(group["raw"], boundaries=boundaries)
        # Aggregation has already validated conflicts; retain one raw record per ID.
        seen_ids: set[str] = set()
        raw_records = []
        for record in group["raw"]:
            identity = record.get("sample_id")
            if identity is not None:
                if str(identity) in seen_ids:
                    continue

                seen_ids.add(str(identity))

            raw_records.append(record)

        group["raw"] = raw_records

        # These fields have served semantic validation; the browser reads the
        # group labels and units instead of repeating them on every observation.
        for record in raw_records:
            for key in ("unit", "policy", "semantics"):
                record.pop(key, None)

    # Match source task identifiers, keeping independent outputs and score groups
    # intact. A shared task alone cannot resolve multiple prediction groups.
    for explanation in xai_groups.values():
        task = explanation["task"]
        if not task:
            continue

        task = (xai_task_aliases or {}).get(task, task)
        candidates = [index for index, group in enumerate(groups) if group["task"] == task]
        if len(candidates) > 1:
            candidates = [index for index in candidates if explanation["output"] in groups[index]["labels"]]

        if len(candidates) == 1:
            explanation["prediction"] = candidates[0]

    for group in [*groups, *xai_groups.values()]:
        group.pop("semantics", None)

    return {
        "predictions": groups,
        "xai": list(xai_groups.values()),
        "duration": max([waveform.get("duration", 0), result.get("timeline_duration") or 0, *boundaries]),
        "final_boundary": max(boundaries, default=0),
        "texts": [
            {
                "start": segment.get("start_sec", segment.get("start")),
                "end": segment.get("end_sec", segment.get("end")),
                "text": segment["text"],
            }
            for segment in predictions.get("segments", [])
            if segment.get("text")
        ]
        if isinstance(predictions, dict)
        else [],
    }


def render_workspace(
    workspace: dict[str, Any],
    waveform: dict[str, Any],
    translations: dict[str, Any] | None = None,
    *,
    overview: str = "",
) -> str:
    """Render the shared timeline and its controls with escaped serialized data."""
    data = {
        **(workspace or prepare_workspace({}, {})),
        "waveform": {key: waveform[key] for key in ("peaks", "status", "fps") if key in waveform},
        "duration": max(workspace.get("duration", 0), waveform.get("duration", 0)),
    }
    if translations:
        used: dict[str, set[str]] = {
            "tasks": set(),
            "axes": set(),
            "outputs": set(),
            "classes": set(),
            "units": set(),
            "modalities": set(),
        }
        for prediction in data["predictions"]:
            used["tasks"].add(prediction["task"])
            used["axes"].add(prediction["task"])
            used["units"].add(prediction["unit"])
            if prediction["probability"]:
                used["classes"].update(output.rsplit(".", 1)[-1] for output in prediction["labels"])
            else:
                used["outputs"].update(prediction["labels"])

        for explanation in data["xai"]:
            used["tasks"].add(explanation["task"])
            used["outputs"].add(explanation["output"])
            used["classes"].add(explanation["label"])
            used["units"].add(explanation["unit"])
            used["modalities"].update(explanation["modalities"])

        for category, identifier in re.findall(r'data-label-kind="([a-z]+)" data-label-id="([^"]*)"', overview):
            if category in used:
                used[category].add(unescape(identifier))

        localized = {}
        for language, categories in translations.items():
            labels = {}
            for category, values in categories.items():
                selected = {key: value for key, value in values.items() if key in used[category]}
                if selected:
                    labels[category] = selected

            if labels:
                localized[language] = labels

        if localized:
            data["translations"] = localized

    return render_template("workspace.html", {"workspace_json": json.dumps(data, separators=(",", ":"))})
