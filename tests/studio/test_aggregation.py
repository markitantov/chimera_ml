"""Exact values, identities, missing data and immutability of temporal averaging."""

from copy import deepcopy

import pytest

from chimera_ml.studio.aggregation import aggregate_intervals


def record(start, end, value, **extra):
    return {"start": start, "end": end, "values": {"value": value}, **extra}


@pytest.mark.parametrize(
    ("records", "expected"),
    [
        ([record(0, 2, 20), record(2, 4, 24)], [(0, 2, 20), (2, 4, 24)]),
        ([record(0, 4, 20), record(2, 6, 24)], [(0, 2, 20), (2, 4, 22), (4, 6, 24)]),
        ([record(0, 4, 20), record(2, 6, 24), record(4, 8, 28)], [(0, 2, 20), (2, 4, 22), (4, 6, 26), (6, 8, 28)]),
        ([record(0, 6, -6), record(2, 4, 2)], [(0, 2, -6), (2, 4, -2), (4, 6, -6)]),
        ([record(0, 2, -2), record(0, 2, 4)], [(0, 2, 1)]),
        ([record(0, 1, 2), record(3, 4, 4)], [(0, 1, 2), (1, 3, None), (3, 4, 4)]),
        ([record(1, 1, 8), record(1, 1, 12)], [(1, 1, 10)]),
        ([record(0, 2, 2), record(1, 1, 10)], [(0, 1, 2), (1, 2, 2), (1, 1, 10)]),
    ],
)
def test_exact_elementary_intervals(records, expected):
    original = deepcopy(records)
    result = aggregate_intervals(records)
    assert [(item["start"], item["end"], item["values"]["value"]) for item in result] == expected
    assert records == original


def test_distribution_uses_one_valid_sample_set_and_preserves_argmax():
    records = [
        {"start": 0, "end": 2, "values": {"female": 0.8, "male": 0.2}},
        {"start": 1, "end": 3, "values": {"female": 0.4, "male": 0.6}},
        {"start": 1, "end": 2, "values": {"female": None, "male": 1}},
    ]
    overlap = aggregate_intervals(records)[1]
    assert overlap["values"] == pytest.approx({"female": 0.6, "male": 0.4})
    assert overlap["valid_count"] == 2
    assert overlap["active_count"] == 3
    assert max(overlap["values"], key=overlap["values"].get) == "female"


@pytest.mark.parametrize(
    "status,value",
    [
        ("unsupported", 1),
        ("already_missing", 0),
        ("evaluated", None),
        ("evaluated", float("nan")),
        ("evaluated", float("inf")),
    ],
)
def test_missing_xai_is_not_zero_and_baseline_uses_delta_sample_set(status, value):
    result = aggregate_intervals(
        [
            record(0, 2, -4, baseline={"value": 10}, ablated={"value": 14}),
            record(0, 2, value, status=status, reason="Unavailable", baseline={"value": 100}, ablated={"value": 100}),
        ]
    )[0]
    assert result["values"]["value"] == -4
    assert result["baseline"]["value"] == 10
    assert result["ablated"]["value"] == 14
    assert result["valid_count"] == 1
    assert result["active_count"] == 2
    assert result["statuses"][0] == {"status": status, "reason": "Unavailable"}


def test_only_missing_observations_remain_null():
    assert aggregate_intervals([record(0, 1, None)])[0]["values"]["value"] is None


def test_explicit_ids_deduplicate_identical_observations_and_reject_conflicts():
    item = record(0, 4, 20, sample_id="a")
    result = aggregate_intervals([item, deepcopy(item), record(0, 4, 24, sample_id="b")])[0]
    assert result["values"]["value"] == 22
    assert result["active_count"] == 2
    with pytest.raises(ValueError, match=r"Conflicting.*sample_id"):
        aggregate_intervals([item, record(0, 4, 24, sample_id="a")])


@pytest.mark.parametrize("field", ["unit", "policy", "semantics"])
def test_incompatible_semantics_are_never_averaged(field):
    with pytest.raises(ValueError, match="Cannot aggregate"):
        aggregate_intervals([record(0, 1, 1, **{field: "first"}), record(0, 1, 2, **{field: "second"})])


def test_independent_outputs_and_modalities_with_shared_boundaries():
    for values in ({"age": 20}, {"emotion": -2}, {"audio": 4}, {"video": None}):
        result = aggregate_intervals([{"start": 0, "end": 4, "values": values}], boundaries=[0, 1, 2, 4])
        assert [item["values"] for item in result] == [values] * 3


@pytest.mark.parametrize("start,end", [(2, 1), (-1, 1), (0, float("inf"))])
def test_invalid_temporal_coordinates_fail_clearly(start, end):
    with pytest.raises(ValueError, match="start <= end"):
        aggregate_intervals([record(start, end, 1)])
