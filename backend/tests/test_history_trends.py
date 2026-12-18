from fastapi.testclient import TestClient


def _create_analysis_run(client: TestClient, title: str, code: str) -> str:
    response = client.post(
        "/api/analyze",
        json={"title": title, "code": code},
    )
    assert response.status_code == 200, response.text
    return response.json()["submission_id"]


def test_history_trends_returns_ordered_runs_and_metric_points(client: TestClient):
    first_id = _create_analysis_run(
        client, "Trend run 1", "def first():\n    return 1\n"
    )
    second_id = _create_analysis_run(
        client, "Trend run 2", "def second():\n    for i in range(3):\n        pass\n"
    )
    third_id = _create_analysis_run(
        client, "Trend run 3", "def third():\n    if True:\n        return 3\n"
    )

    response = client.post(
        "/api/history/trends",
        json={"submission_ids": [first_id, second_id, third_id]},
    )

    assert response.status_code == 200, response.text
    data = response.json()

    assert [run["submission_id"] for run in data["runs"]] == [
        first_id, second_id, third_id
    ]
    assert [run["title"] for run in data["runs"]] == [
        "Trend run 1", "Trend run 2", "Trend run 3"
    ]
    assert data["series"]
    assert data["disclaimer"]

    for series in data["series"]:
        assert len(series["points"]) == 3
        assert [point["submission_id"] for point in series["points"]] == [
            first_id, second_id, third_id
        ]
        assert all(
            point["status"] in ("AVAILABLE", "UNAVAILABLE")
            for point in series["points"]
        )


def test_history_trends_rejects_duplicate_run_ids(client: TestClient):
    run_id = _create_analysis_run(
        client, "Duplicate test", "def duplicate():\n    return 1\n"
    )

    response = client.post(
        "/api/history/trends",
        json={"submission_ids": [run_id, run_id]},
    )

    assert response.status_code == 422
    assert "Duplicate" in response.text


def test_history_trends_returns_404_for_missing_run(client: TestClient):
    run_id = _create_analysis_run(
        client, "Existing run", "def existing():\n    return 1\n"
    )

    response = client.post(
        "/api/history/trends",
        json={
            "submission_ids": [
                run_id,
                "non-existent-analysis-run-212",
            ]
        },
    )

    assert response.status_code == 404


def test_history_trends_validates_submission_id_count(client: TestClient):
    too_few = client.post(
        "/api/history/trends",
        json={"submission_ids": ["only-one-run"]},
    )
    too_many = client.post(
        "/api/history/trends",
        json={"submission_ids": [f"run-{index}" for index in range(21)]},
    )

    assert too_few.status_code == 422
    assert too_many.status_code == 422
from datetime import datetime, timezone
from types import SimpleNamespace

import pytest

from app.models.models import AnalysisResult, CodeSubmission
from app.services.history_trends_service import HistoryTrendsService


def _trend_record(
    submission_id: str,
    statistics: dict | None = None,
    scope_metrics: list | None = None,
    snapshot: dict | None = None,
):
    if snapshot is None:
        snapshot = {
            "schema_version": "1.0.0",
            "statistics": statistics or {},
            "scope_metrics": scope_metrics or [],
        }

    submission = CodeSubmission(
        id=submission_id,
        title=submission_id,
        code="",
    )

    return AnalysisResult(
        id=f"result-{submission_id}",
        submission_id=submission_id,
        submission=submission,
        created_at=datetime.now(timezone.utc),
        comparison_snapshot=snapshot,
        statistics=statistics or {},
        structure={"nodes": [], "edges": []},
        graph_data={"active_complexity": "O(n)", "growth_points": []},
        detected_patterns=[],
        optimization_suggestions=[],
        time_complexity="O(n)",
        space_complexity="O(1)",
        confidence="HIGH",
        complexity_reasoning="Test record.",
        provenance=None,
    )


def _compatible_comparison(unavailable_groups=None):
    compatibility = SimpleNamespace(
        status="COMPARABLE",
        reasons=[],
        unavailable_groups=unavailable_groups or [],
    )
    return SimpleNamespace(provenance_compatibility=compatibility)


def test_trends_preserve_missing_metric_values_as_unavailable(monkeypatch):
    monkeypatch.setattr(
        "app.services.history_trends_service.ComparisonService.compare_records",
        lambda base, target: _compatible_comparison(),
    )

    first = _trend_record("run-1", {"function_count": 2, "loop_count": 3})
    second = _trend_record("run-2", {"function_count": 4})

    result = HistoryTrendsService.build([first, second])
    series = {item.metric: item for item in result.series}

    function_points = series["statistics.function_count"].points
    assert [point.value for point in function_points] == [2.0, 4.0]
    assert all(point.status == "AVAILABLE" for point in function_points)

    loop_points = series["statistics.loop_count"].points
    assert loop_points[0].value == 3.0
    assert loop_points[0].status == "AVAILABLE"
    assert loop_points[1].value is None
    assert loop_points[1].status == "UNAVAILABLE"
    assert "not present" in loop_points[1].reason


def test_trends_mark_non_numeric_statistics_unavailable(monkeypatch):
    monkeypatch.setattr(
        "app.services.history_trends_service.ComparisonService.compare_records",
        lambda base, target: _compatible_comparison(),
    )

    first = _trend_record("run-1", {"function_count": True})
    second = _trend_record("run-2", {"function_count": 5})

    result = HistoryTrendsService.build([first, second])
    metric = next(
        item for item in result.series
        if item.metric == "statistics.function_count"
    )

    assert metric.points[0].value is None
    assert metric.points[0].status == "UNAVAILABLE"
    assert "not numeric" in metric.points[0].reason
    assert metric.points[1].value == 5.0


def test_trends_mark_duplicate_normalized_scopes_unavailable(monkeypatch):
    monkeypatch.setattr(
        "app.services.history_trends_service.ComparisonService.compare_records",
        lambda base, target: _compatible_comparison(),
    )

    first_scopes = [
        {
            "scope_id": "build.process@3",
            "scope_type": "function",
            "name": "process",
            "cyclomatic": {"cyclomatic_complexity": 2},
        },
        {
            "scope_id": "build.process@6",
            "scope_type": "function",
            "name": "process",
            "cyclomatic": {"cyclomatic_complexity": 4},
        },
    ]
    second_scopes = [
        {
            "scope_id": "build.process@4",
            "scope_type": "function",
            "name": "process",
            "cyclomatic": {"cyclomatic_complexity": 3},
        }
    ]

    result = HistoryTrendsService.build([
        _trend_record("run-1", scope_metrics=first_scopes),
        _trend_record("run-2", scope_metrics=second_scopes),
    ])

    metric = next(
        item for item in result.series
        if item.metric.endswith(".cyclomatic_complexity")
    )

    assert metric.points[0].value is None
    assert metric.points[0].status == "UNAVAILABLE"
    assert "Ambiguous" in metric.points[0].reason
    assert metric.points[1].value == 3.0


def test_trends_respect_incompatible_metric_groups(monkeypatch):
    monkeypatch.setattr(
        "app.services.history_trends_service.ComparisonService.compare_records",
        lambda base, target: _compatible_comparison(
            ["code_statistics"]
        ),
    )

    first = _trend_record("run-1", {"function_count": 2})
    second = _trend_record("run-2", {"function_count": 5})

    result = HistoryTrendsService.build([first, second])
    metric = next(
        item for item in result.series
        if item.metric == "statistics.function_count"
    )

    assert metric.points[0].value == 2.0
    assert metric.points[0].status == "AVAILABLE"
    assert metric.points[1].value is None
    assert metric.points[1].status == "UNAVAILABLE"
    assert "incompatible" in metric.points[1].reason.lower()


def test_trends_include_categorical_headline_complexity(monkeypatch):
    monkeypatch.setattr(
        "app.services.history_trends_service.ComparisonService.compare_records",
        lambda base, target: _compatible_comparison(),
    )

    first = _trend_record("run-1")
    second = _trend_record("run-2")
    first.time_complexity = "O(n)"
    second.time_complexity = "O(n log n)"
    first.space_complexity = "O(1)"
    second.space_complexity = "O(n)"

    result = HistoryTrendsService.build([first, second])
    series = {item.metric: item for item in result.series}

    assert series["headline.time_complexity"].metric_group == "headline_complexity"
    assert [
        point.category_value
        for point in series["headline.time_complexity"].points
    ] == ["O(n)", "O(n log n)"]

    assert [
        point.category_value
        for point in series["headline.space_complexity"].points
    ] == ["O(1)", "O(n)"]

    assert all(
        point.value is None
        for point in series["headline.time_complexity"].points
    )


def test_trends_mark_missing_complexity_unavailable(monkeypatch):
    monkeypatch.setattr(
        "app.services.history_trends_service.ComparisonService.compare_records",
        lambda base, target: _compatible_comparison(),
    )

    first = _trend_record("run-1")
    second = _trend_record("run-2")
    second.time_complexity = None

    result = HistoryTrendsService.build([first, second])
    metric = next(
        item for item in result.series
        if item.metric == "headline.time_complexity"
    )

    assert metric.points[0].category_value == "O(n)"
    assert metric.points[0].status == "AVAILABLE"
    assert metric.points[1].category_value is None
    assert metric.points[1].status == "UNAVAILABLE"


def test_trends_respect_mixed_snapshot_schema_versions():
    first = _trend_record("run-1")
    second = _trend_record("run-2")

    first.comparison_snapshot["schema_version"] = "1.0.0"
    second.comparison_snapshot["schema_version"] = "2.0.0"

    result = HistoryTrendsService.build([first, second])
    series = {item.metric: item for item in result.series}

    for key in (
        "headline.time_complexity",
        "headline.space_complexity",
    ):
        points = series[key].points
        assert points[0].status == "AVAILABLE"
        assert points[1].status == "UNAVAILABLE"
        assert points[1].category_value is None
        assert "incompatible" in points[1].reason.lower()


def test_trends_keep_renamed_scopes_as_separate_series(monkeypatch):
    monkeypatch.setattr(
        "app.services.history_trends_service.ComparisonService.compare_records",
        lambda base, target: _compatible_comparison(),
    )

    first_scopes = [{
        "scope_id": "module.old_name@10",
        "scope_type": "function",
        "name": "old_name",
        "cyclomatic": {"cyclomatic_complexity": 2},
    }]

    second_scopes = [{
        "scope_id": "module.new_name@10",
        "scope_type": "function",
        "name": "new_name",
        "cyclomatic": {"cyclomatic_complexity": 5},
    }]

    result = HistoryTrendsService.build([
        _trend_record("run-1", scope_metrics=first_scopes),
        _trend_record("run-2", scope_metrics=second_scopes),
    ])

    series = {item.metric: item for item in result.series}
    old_key = "scope.function:module.old_name.cyclomatic_complexity"
    new_key = "scope.function:module.new_name.cyclomatic_complexity"

    assert old_key in series
    assert new_key in series

    assert series[old_key].points[0].value == 2.0
    assert series[old_key].points[1].status == "UNAVAILABLE"

    assert series[new_key].points[0].status == "UNAVAILABLE"
    assert series[new_key].points[1].value == 5.0
