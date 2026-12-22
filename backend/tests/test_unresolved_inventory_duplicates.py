"""Regression tests for issue #187.

Duplicate unresolved occurrences that share the synthesized comparison key
(same operation/callee, context/caller, and line) must be preserved as a
multiset: added/removed/retained, delta, and status have to agree with the
occurrence counts instead of collapsing duplicates through a dict.
"""

import pytest

from app.models.models import AnalysisResult
from app.services.comparison_service import ComparisonService


def _call(col_offset=None):
    item = {"callee_name": "run", "caller_id": "work@1", "lineno": 2}
    if col_offset is not None:
        item["col_offset"] = col_offset
    return item


def _cost(loop_depth=0, reason="unresolved receiver"):
    return {
        "operation": "run",
        "context": "sequential",
        "line": 2,
        "loop_depth": loop_depth,
        "reason": reason,
    }


def _diff(base_items, target_items, inventory_key="unresolved_calls"):
    if inventory_key == "unresolved_calls":
        key_fn = lambda c: f"{c.get('callee_name')}:{c.get('caller_id')}:{c.get('lineno')}"
    else:
        key_fn = lambda u: f"{u.get('operation')}:{u.get('context')}:{u.get('line')}"
    return ComparisonService._compare_unresolved_inventory(
        {inventory_key: base_items},
        {inventory_key: target_items},
        inventory_key,
        key_fn,
        schema_compatible=True,
    )


def _assert_agrees(diff):
    assert len(diff.retained) + len(diff.removed) == diff.base_count
    assert len(diff.retained) + len(diff.added) == diff.target_count
    assert len(diff.added) - len(diff.removed) == diff.delta
    assert diff.status == ("IDENTICAL" if not diff.added and not diff.removed else "CHANGED")


def test_two_identical_unresolved_calls_to_one_is_a_removal():
    # obj.run(); obj.run() on one line -> a single occurrence.
    diff = _diff([_call(), _call()], [_call()])
    assert diff.base_count == 2
    assert diff.target_count == 1
    assert diff.delta == -1
    assert diff.status == "CHANGED"
    assert len(diff.removed) == 1
    assert len(diff.retained) == 1
    assert diff.added == []
    _assert_agrees(diff)


def test_one_unresolved_call_to_two_identical_is_an_addition():
    diff = _diff([_call()], [_call(), _call()])
    assert diff.base_count == 1
    assert diff.target_count == 2
    assert diff.delta == 1
    assert diff.status == "CHANGED"
    assert len(diff.added) == 1
    assert len(diff.retained) == 1
    assert diff.removed == []
    _assert_agrees(diff)


def test_duplicate_unresolved_cost_count_increase_and_decrease():
    grown = _diff([_cost(), _cost()], [_cost(), _cost(), _cost()], "unresolved_costs")
    assert (grown.base_count, grown.target_count, grown.delta) == (2, 3, 1)
    assert len(grown.added) == 1
    assert len(grown.retained) == 2
    assert grown.status == "CHANGED"
    _assert_agrees(grown)

    shrunk = _diff([_cost(), _cost(), _cost()], [_cost()], "unresolved_costs")
    assert (shrunk.base_count, shrunk.target_count, shrunk.delta) == (3, 1, -2)
    assert len(shrunk.removed) == 2
    assert len(shrunk.retained) == 1
    assert shrunk.status == "CHANGED"
    _assert_agrees(shrunk)


def test_identical_duplicate_counts_on_both_sides_are_identical():
    diff = _diff([_call(), _call()], [_call(), _call()])
    assert diff.status == "IDENTICAL"
    assert diff.delta == 0
    assert len(diff.retained) == 2
    assert diff.added == []
    assert diff.removed == []
    _assert_agrees(diff)


def test_removed_same_line_occurrence_is_the_one_that_disappeared():
    # Same key, distinct columns: dropping the first call must report the
    # col_offset=4 occurrence as removed, not the surviving col_offset=16 one.
    diff = _diff([_call(col_offset=4), _call(col_offset=16)], [_call(col_offset=16)])
    assert diff.status == "CHANGED"
    assert diff.delta == -1
    assert [item["col_offset"] for item in diff.removed] == [4]
    assert [item["col_offset"] for item in diff.retained] == [16]
    _assert_agrees(diff)

    diff = _diff([_call(col_offset=4), _call(col_offset=16)], [_call(col_offset=4)])
    assert [item["col_offset"] for item in diff.removed] == [16]
    assert [item["col_offset"] for item in diff.retained] == [4]
    _assert_agrees(diff)


def test_removed_same_key_cost_keeps_its_own_details():
    shallow = _cost(loop_depth=0, reason="shallow")
    deep = _cost(loop_depth=2, reason="deep")
    diff = _diff([shallow, deep], [dict(deep)], "unresolved_costs")
    assert [item["reason"] for item in diff.removed] == ["shallow"]
    assert [item["reason"] for item in diff.retained] == ["deep"]
    _assert_agrees(diff)


@pytest.mark.parametrize(
    "base_items,target_items",
    [
        ([], []),
        ([_call()], []),
        ([], [_call(), _call()]),
        ([_call(), _call()], [_call(), _call(), _call()]),
        (
            [_call(col_offset=4), _call(col_offset=16), _call(col_offset=28)],
            [_call(col_offset=16)],
        ),
        (
            [_call(), {"callee_name": "other", "caller_id": "work@1", "lineno": 3}],
            [_call(), _call()],
        ),
    ],
)
def test_inventory_lists_always_agree_with_counts_delta_and_status(base_items, target_items):
    _assert_agrees(_diff(base_items, target_items))


def test_malformed_inventory_is_unavailable_not_collapsed():
    diff = _diff([_call(), "not-an-item"], [_call()])
    assert diff.status == "UNAVAILABLE"
    assert diff.delta is None
    assert diff.added == diff.removed == diff.retained == []

    diff = ComparisonService._compare_unresolved_inventory(
        {"unresolved_calls": "run"},
        {"unresolved_calls": [_call()]},
        "unresolved_calls",
        lambda c: f"{c.get('callee_name')}:{c.get('caller_id')}:{c.get('lineno')}",
        schema_compatible=True,
    )
    assert diff.status == "UNAVAILABLE"
    assert diff.base_count is None
    assert diff.delta is None


def _record(submission_id, unresolved_calls, unresolved_costs):
    return AnalysisResult(
        submission_id=submission_id,
        time_complexity="O(n)",
        space_complexity="O(1)",
        confidence="HIGH",
        complexity_reasoning="fixture",
        statistics={"loop_count": 0},
        structure={"nodes": [], "edges": []},
        graph_data={"active_complexity": "O(n)", "growth_points": []},
        detected_patterns=[],
        optimization_suggestions=[],
        comparison_snapshot={
            "schema_version": "1.0.0",
            "headline": {"time_complexity": "O(n)"},
            "statistics": {"loop_count": 0},
            "detected_patterns": [],
            "unresolved_calls": unresolved_calls,
            "unresolved_costs": unresolved_costs,
            "scope_metrics": [],
            "project_metrics": {},
        },
    )


def test_compare_records_preserves_duplicate_occurrences_end_to_end():
    base = _record("base", [_call(col_offset=4), _call(col_offset=16)], [_cost(), _cost()])
    target = _record("target", [_call(col_offset=16)], [_cost()])

    diff = ComparisonService.compare_records(base, target)

    assert diff.unresolved_calls_diff.status == "CHANGED"
    assert diff.unresolved_calls_diff.delta == -1
    assert [item["col_offset"] for item in diff.unresolved_calls_diff.removed] == [4]
    assert diff.unresolved_costs_diff.status == "CHANGED"
    assert diff.unresolved_costs_diff.delta == -1
    assert len(diff.unresolved_costs_diff.removed) == 1
    assert len(diff.unresolved_costs_diff.retained) == 1


def test_large_duplicate_group_matches_exact_payloads_first():
    # Stress: thousands of same-key occurrences whose payloads differ only
    # outside the key. Exact-payload matching must stay indexed (payload
    # fingerprint -> occurrence queue), not a nested scan, and the
    # occurrence left unmatched must be the one that actually disappeared.
    base = [_call(col_offset=i) for i in range(4000)]
    # Target keeps every occurrence except col_offset 0 and 3999, reversed
    # so a positional pairing would attribute the removals wrongly.
    target = [_call(col_offset=i) for i in range(3998, 0, -1)]

    diff = _diff(base, target)

    assert diff.base_count == 4000
    assert diff.target_count == 3998
    assert diff.delta == -2
    assert diff.status == "CHANGED"
    assert sorted(item["col_offset"] for item in diff.removed) == [0, 3999]
    assert diff.added == []
    assert len(diff.retained) == 3998
    _assert_agrees(diff)

    # Identical large group: everything retained, nothing added/removed.
    same = _diff(base, [_call(col_offset=i) for i in range(4000)])
    assert same.status == "IDENTICAL"
    assert same.delta == 0
    assert len(same.retained) == 4000
    _assert_agrees(same)
