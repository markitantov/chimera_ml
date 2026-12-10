"""Prediction overview and temporal prediction extraction."""

import math
from collections.abc import Iterable
from typing import Any

from .timeline import humanize_output, render_template


def extract_timeline(artifacts: Any, predictions: Any) -> dict[str, dict[str, list[dict[str, float]]]]:
    """Extract real interval-valued series from inference results.

    Final predictions take precedence over explicit fusion timeline artifacts. It never fills gaps or creates
    samples between supplied intervals.
    """
    sources: list[tuple[str, Any]] = []
    if isinstance(predictions, dict):
        for key in ("windows", "segments"):
            if isinstance(predictions.get(key), list):
                sources.append(("fusion", predictions[key]))

    if not sources and isinstance(artifacts, dict):
        records = artifacts.get("fusion_predictions")
        if not isinstance(records, list):
            for key in ("timeline", "temporal_predictions"):
                value = artifacts.get(key)
                if isinstance(value, dict) and isinstance(value.get("fusion"), list):
                    records = value["fusion"]
                    break

        if isinstance(records, list):
            sources.append(("fusion", records))

    result: dict[str, dict[str, list[dict[str, float]]]] = {}
    for source_name, records in sources:
        for record_index, record in enumerate(records if isinstance(records, list) else []):
            if not isinstance(record, dict):
                continue

            start = record.get("start_sec", record.get("start"))
            end = record.get("end_sec", record.get("end"))
            if start is None:
                start = record.get("time_sec", record.get("timestamp"))
                end = start

            if not isinstance(start, (int, float)) or not isinstance(end, (int, float)):
                continue

            for output, value, probability in numeric_outputs(record):
                result.setdefault(source_name, {}).setdefault(output, []).append(
                    {
                        "start": float(start),
                        "end": float(end),
                        "value": value,
                        "probability": probability,
                        "record_id": f"{source_name}:{record_index}",
                        **({"sample_id": str(record["sample_id"])} if record.get("sample_id") is not None else {}),
                        **({"unit": record["unit"]} if record.get("unit") else {}),
                    }
                )

    return result


def numeric_outputs(
    record: dict[str, Any], prefix: str = "", probability: bool = False
) -> Iterable[tuple[str, float, bool]]:
    for key, value in record.items():
        if (
            key
            in {
                "start",
                "end",
                "start_sec",
                "end_sec",
                "time_sec",
                "timestamp",
                "index",
                "weight",
                "duration_sec",
                "speech_duration_sec",
                "num_windows",
                "num_faces",
                "num_frames",
                "source_frame_index",
                "class_index",
                "sample_id",
                "id",
                "window_id",
                "output_metadata",
            }
            or key.startswith("has_")
            or key.endswith("_index")
        ):
            continue

        output = f"{prefix}.{key}" if prefix else str(key)
        if isinstance(value, dict):
            if isinstance(value.get("probabilities"), dict):
                yield from numeric_outputs(value["probabilities"], output, True)
            else:
                yield from numeric_outputs(value, output, probability or key.endswith("_probs"))
        elif value is None or (isinstance(value, (int, float)) and not isinstance(value, bool)):
            yield output, float(value) if value is not None else None, probability


def prediction_identity(output: str, metadata: dict, probability: bool = False) -> tuple[str, str | None]:
    """Resolve source task and class identities without comparing labels or scores."""
    task = metadata.get("task") or (output.rsplit(".", 1)[0] if probability and "." in output else output)
    return task, metadata.get("class_id") or (output.rsplit(".", 1)[-1] if probability else None)


def prediction_cards(predictions: Any) -> list[dict[str, Any]]:
    """Collect final values and their inference identities."""
    cards: list[dict[str, Any]] = []
    metadata = predictions.get("output_metadata", {}) if isinstance(predictions, dict) else {}

    def collect(value: Any, prefix: str = "") -> None:
        if isinstance(value, dict):
            if isinstance(value.get("probabilities"), dict):
                identities = {
                    name: prediction_identity(f"{prefix}.{name}", metadata.get(f"{prefix}.{name}", {}), True)
                    for name in value["probabilities"]
                }
                tasks = {task for task, _ in identities.values()}
                if len(tasks) > 1:
                    raise ValueError(f"Conflicting task identities for classification {prefix!r}.")

                task = next(iter(tasks), prefix)
                cards.append(
                    {
                        "name": humanize_output(task or "output"),
                        "key": task,
                        "kind": "classification",
                        "class_ids": {name: class_id for name, (_, class_id) in identities.items()},
                        "label": value.get("label", value.get("class")),
                        "probabilities": [
                            {"name": str(name), "value": float(probability), "finite": math.isfinite(probability)}
                            for name, probability in value["probabilities"].items()
                            if isinstance(probability, (int, float)) and not isinstance(probability, bool)
                        ],
                    }
                )
                return

            if "value" in value and isinstance(value["value"], (int, float)) and not isinstance(value["value"], bool):
                meta = metadata.get(prefix, {})
                task, _ = prediction_identity(prefix, meta)
                if value.get("unit") and meta.get("unit") and value["unit"] != meta["unit"]:
                    raise ValueError(f"Conflicting units for prediction output {prefix!r}.")

                cards.append(
                    {
                        "name": humanize_output(task or "output"),
                        "key": task,
                        "output_id": prefix,
                        "output_label": meta.get("label") or humanize_output(prefix),
                        "kind": "regression",
                        "value": value["value"],
                        "finite": math.isfinite(value["value"]),
                        "unit": value.get("unit") or meta.get("unit", ""),
                    }
                )
                return

            for key, item in value.items():
                if (
                    key
                    in {
                        "segments",
                        "windows",
                        "timeline",
                        "debug",
                        "metadata",
                        "output_metadata",
                        "sample_id",
                        "input",
                        "artifacts",
                        "duration_sec",
                        "index",
                        "class_index",
                        "unit",
                        "units",
                    }
                    or key.startswith(("num_", "has_"))
                    or key.endswith("_index")
                ):
                    continue

                collect(item, f"{prefix}.{key}" if prefix else str(key))

            return

        if isinstance(value, (str, int, float)) and not isinstance(value, bool):
            meta = metadata.get(prefix, {}) if not isinstance(value, str) else {}
            task, _ = prediction_identity(prefix, meta)
            cards.append(
                {
                    "name": humanize_output(task or "result"),
                    "key": task,
                    "kind": "regression" if meta else "text" if isinstance(value, str) else "value",
                    "output_id": prefix,
                    "output_label": meta.get("label") or humanize_output(prefix),
                    "unit": meta.get("unit", ""),
                    "value": value,
                    "finite": not isinstance(value, str) and math.isfinite(value),
                }
            )

    collect(predictions)
    return cards


def render_prediction_overview(predictions: Any, *, units: dict[str, str] | None = None) -> str:
    """Render the final values using the same semantic identities as Analysis."""
    cards = prediction_cards(predictions)
    for card in cards:
        if card["kind"] == "regression":
            card["unit"] = card["unit"] or (units or {}).get(card["key"], "")
            card["independent"] = any(
                other is not card and other["kind"] == "regression" and other["key"] == card["key"] for other in cards
            )

    if not cards:
        return (
            '<div class="studio-empty-overview" data-i18n="result.no_final_predictions_available">'
            "No final predictions available.</div>"
        )

    return render_template("prediction_overview.html", {"cards": cards})
