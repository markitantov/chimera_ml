"""Prepare immutable raw and aggregated timeline views for the shared workspace."""

import json
import re
from html import unescape
from typing import Any

from .aggregation import aggregate_intervals, finite_number
from .config import TaskSpec, TaskType
from .predictions import extract_timeline, prediction_cards, prediction_identity
from .timeline import humanize_output, render_template
from .xai import extract_xai_sample_ranges, iter_xai_values


def prepare_workspace(
    result: dict[str, Any],
    waveform: dict[str, Any],
    *,
    tasks: list[TaskSpec] | tuple[TaskSpec, ...] = (),
    modalities: tuple[str, ...] = (),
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

    specs = {task.id: task for task in tasks}
    cards = prediction_cards(predictions)
    for card in cards:
        spec = specs.get(card["key"])
        if spec is None or card["kind"] not in ("regression", "classification"):
            continue

        if spec.type != card["kind"]:
            raise ValueError(f"Inference result type conflicts with declaration for {spec.id!r}.")

        if spec.classes and not set(card.get("class_ids", {}).values()) <= set(spec.classes):
            raise ValueError(f"Inference classes conflict with declaration for {spec.id!r}.")

        if spec.unit and card.get("unit") and card["unit"] != spec.unit:
            raise ValueError(f"Inference unit conflicts with declaration for {spec.id!r}.")

    prediction_groups: dict[str, Any] = {}
    for output, points in timeline.get("fusion", {}).items():
        meta = prediction_metadata.get(output, {})
        for point in points:
            semantics = meta.get("semantics", point.get("semantics"))
            probability = semantics == "probability" if semantics else bool(point.get("probability"))
            task, class_id = prediction_identity(output, meta, probability)
            spec = specs.get(task)
            if spec and spec.type == TaskType.CLASSIFICATION and semantics == "regression":
                raise ValueError(f"Inference regression semantics conflict with classification task {task!r}.")

            declared_unit = spec.unit if spec else None
            if point.get("unit") and meta.get("unit") and point["unit"] != meta["unit"]:
                raise ValueError(f"Conflicting units for prediction output {output!r}.")
            unit = (
                point.get("unit")
                or meta.get("unit")
                or declared_unit
                or ("probability" if probability else "unit unspecified")
            )
            semantics = semantics or ("probability" if probability else "regression")
            key = json.dumps([task, unit, semantics, None if probability else output])
            group = prediction_groups.setdefault(
                key,
                {
                    "task": task,
                    "label": humanize_output(task.removesuffix("_probs").removesuffix("_pred")),
                    "unit": unit,
                    "semantics": semantics,
                    "probability": probability,
                    "labels": {},
                    "series": {},
                },
            )
            group["labels"][output] = meta.get("label") or humanize_output(output.split(".")[-1])
            if class_id is not None:
                group.setdefault("classes", {})[output] = class_id

            group["series"].setdefault(output, []).append(point)

    groups = []
    for task in prediction_groups.values():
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

    for card in cards:
        task = card["key"]
        spec = specs.get(task)
        classification = card["kind"] == "classification"
        declared_value = card["kind"] == "value" and spec and spec.type == TaskType.REGRESSION
        if not classification and card["kind"] != "regression" and not declared_value:
            continue

        output = card.get("output_id")
        if any(
            group["task"] == task and (classification or output in group["labels"] or (output == task and group["raw"]))
            for group in groups
        ):
            continue

        group = {
            "task": task,
            "label": card["name"],
            "unit": card.get("unit")
            or (spec.unit if spec else None)
            or ("probability" if classification else "unit unspecified"),
            "probability": classification,
            "labels": {name: humanize_output(name) for name in card["class_ids"]}
            if classification
            else {output: card["output_label"]},
            "raw": [],
        }
        if classification:
            group["classes"] = card["class_ids"]

        groups.append(group)

    for group in groups:
        spec = specs.get(group["task"])
        classes = group.get("classes", {})
        if len(set(classes.values())) != len(classes):
            raise ValueError(f"Conflicting class identities for task {group['task']!r}.")

        if spec is None:
            continue

        if spec.classes and not set(group.get("classes", {}).values()) <= set(spec.classes):
            raise ValueError(f"Inference classes conflict with declaration for {spec.id!r}.")

        if spec.unit and group["unit"] not in (spec.unit, "unit unspecified"):
            raise ValueError(f"Inference unit conflicts with declaration for {spec.id!r}.")

        if spec.type == TaskType.REGRESSION and group.get("classes"):
            raise ValueError(f"Inference probabilities conflict with regression task {spec.id!r}.")

    order = {task.id: index for index, task in enumerate(tasks)}
    groups.sort(key=lambda group: order.get(group["task"], len(order)))
    xai = result.get("xai") or {}
    ranges = result.get("xai_sample_ranges")
    if ranges is None:
        ranges = extract_xai_sample_ranges(xai, result.get("artifacts", {}), predictions)

    metadata = xai.get("output_metadata", {})
    for output, meta in metadata.items():
        spec = specs.get(meta.get("task"))
        class_id = meta.get("class_id")
        if spec and class_id and (spec.type == TaskType.REGRESSION or (spec.classes and class_id not in spec.classes)):
            raise ValueError(f"XAI class {class_id!r} conflicts with task {spec.id!r} for output {output!r}.")

        prediction_meta = prediction_metadata.get(output, {})
        if (
            class_id
            and prediction_meta.get("task") == meta.get("task")
            and prediction_meta.get("class_id") not in (None, class_id)
        ):
            raise ValueError(f"Conflicting prediction and XAI class identities for output {output!r}.")

    xai_groups: dict[str, Any] = {}
    for sample in xai.get("samples", []):
        unexpected = sample.get("modalities", {}).keys() - set(modalities) if modalities else set()
        if unexpected:
            raise ValueError(f"Undeclared XAI modalities: {sorted(unexpected)}.")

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
                if meta.get("class_id"):
                    group["class_id"] = meta["class_id"]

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

        candidates = [index for index, group in enumerate(groups) if group["task"] == task]
        if explanation.get("class_id"):
            class_id = explanation["class_id"]
            output = explanation["output"]
            if any(groups[index].get("classes", {}).get(output) not in (None, class_id) for index in candidates):
                raise ValueError(f"Conflicting prediction and XAI class identities for output {output!r}.")

            candidates = [index for index in candidates if class_id in groups[index].get("classes", {}).values()]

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
    complete: bool = False,
    revision: int = 0,
) -> str:
    """Render the shared timeline and its controls with escaped serialized data."""
    data = {
        **(workspace or prepare_workspace({}, {})),
        "waveform": {key: waveform[key] for key in ("peaks", "status", "fps") if key in waveform},
        "duration": max(workspace.get("duration", 0), waveform.get("duration", 0)),
    }
    if translations:
        used = set()
        for prediction in data["predictions"]:
            task_key = f"tasks.{prediction['task']}"
            used.add(task_key)
            used.add(f"units.{prediction['unit']}")
            used.update(f"{task_key}.classes.{item}" for item in prediction.get("classes", {}).values())

        for explanation in data["xai"]:
            task_key = f"tasks.{explanation['task']}"
            used.add(task_key)
            used.add(f"units.{explanation['unit']}")
            if explanation.get("class_id"):
                used.add(f"{task_key}.classes.{explanation['class_id']}")

            used.update(f"modalities.{item}" for item in explanation["modalities"])

        for category, identifier in re.findall(r'data-label-kind="([a-z]+)" data-label-id="([^"]*)"', overview):
            used.add(f"{category}.{unescape(identifier)}")

        localized = {
            language: {key: value for key, value in labels.items() if key in used}
            for language, labels in translations.items()
        }
        if any(localized.values()):
            data["translations"] = localized

    return render_template(
        "workspace.html",
        {"workspace_json": json.dumps(data, separators=(",", ":")), "complete": complete, "revision": revision},
    )
