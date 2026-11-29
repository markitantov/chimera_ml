"""Exact interval aggregation for presentation, independent of inference and plotting."""

from copy import deepcopy
from math import isfinite
from typing import Any


def finite_number(value: Any) -> bool:
    """Return whether a value is a finite real observation, excluding booleans."""
    return isinstance(value, (int, float)) and not isinstance(value, bool) and isfinite(value)


def aggregate_intervals(
    records: list[dict[str, Any]], *, boundaries: list[float] | None = None
) -> list[dict[str, Any]]:
    """Average compatible vectors on exact half-open intervals; keep points separate.

    Each record supplies ``start``, ``end`` and a ``values`` mapping. A vector is
    valid only when every component is finite and its status is ``evaluated``.
    Call separately for each task/modality/semantic group. Explicit identities
    deduplicate identical records and reject conflicts. The caller may supply
    shared boundaries to align independently aggregated tracks. The last interval
    includes its right boundary; point records always have zero duration.
    """
    if not records:
        return []

    unique: list[dict[str, Any]] = []
    identities: dict[str, dict[str, Any]] = {}
    keys = tuple(records[0]["values"])
    semantics = tuple(records[0].get(key) for key in ("unit", "policy", "semantics"))
    for record in records:
        start, end = record["start"], record["end"]
        if not finite_number(start) or not finite_number(end) or start < 0 or end < start:
            raise ValueError("Temporal records require finite 0 <= start <= end in seconds.")

        if set(record["values"]) != set(keys):
            raise ValueError("Temporal vectors must have identical output keys; missing values must be explicit nulls.")

        if tuple(record.get(key) for key in ("unit", "policy", "semantics")) != semantics:
            raise ValueError("Cannot aggregate different units, ablation policies or score semantics.")

        identity = record.get("sample_id")
        if identity is not None:
            identity = str(identity)
            if identity in identities:
                if record != identities[identity]:
                    raise ValueError(f"Conflicting temporal records for sample_id {identity!r}.")

                continue

            identities[identity] = record

        unique.append(record)

    starts: dict[float, list[int]] = {}
    ends: dict[float, list[int]] = {}
    points: dict[float, list[int]] = {}
    for index, record in enumerate(unique):
        start, end = record["start"], record["end"]
        if start == end:
            points.setdefault(start, []).append(index)
        else:
            starts.setdefault(start, []).append(index)
            ends.setdefault(end, []).append(index)

    edges = sorted(set(starts) | set(ends) | set(points) | set(boundaries or []))
    if any(not finite_number(edge) or edge < 0 for edge in edges):
        raise ValueError("Temporal boundaries must be finite nonnegative seconds.")

    score_fields = [field for field in ("baseline", "ablated") if any(field in record for record in unique)]
    result = []
    active: set[int] = set()
    for position, start in enumerate(edges):
        active.difference_update(ends.get(start, []))
        active.update(starts.get(start, []))
        groups = []
        if position + 1 < len(edges):
            groups.append((edges[position + 1], active))

        if start in points:
            groups.append((start, set(points[start])))

        for end, indices in groups:
            observations = [unique[index] for index in sorted(indices)]
            valid = [
                record
                for record in observations
                if record.get("status", "evaluated") == "evaluated"
                and all(finite_number(record["values"][key]) for key in keys)
            ]
            valid_ids = {id(record) for record in valid}
            values = {
                key: sum(record["values"][key] for record in valid) / len(valid) if valid else None for key in keys
            }
            item: dict[str, Any] = {
                "start": start,
                "end": end,
                "values": values,
                "active_count": len(observations),
                "valid_count": len(valid),
                "sample_ids": [str(record["sample_id"]) for record in valid if record.get("sample_id") is not None],
                "statuses": [
                    {"status": record.get("status", "evaluated"), "reason": record.get("reason")}
                    for record in observations
                    if id(record) not in valid_ids
                ],
                **{key: deepcopy(unique[0][key]) for key in ("unit", "policy", "semantics") if key in unique[0]},
            }
            for field in score_fields:
                item[field] = {
                    key: sum(record[field][key] for record in valid) / len(valid)
                    if valid and all(finite_number(record.get(field, {}).get(key)) for record in valid)
                    else None
                    for key in keys
                }

            result.append(item)

    return result
