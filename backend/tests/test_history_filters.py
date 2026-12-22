from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from app.models.models import AnalysisResult, CodeSubmission, Project


def _insert_history(
    db_session,
    *,
    title="History item",
    code="value = 1",
    time_complexity="O(1)",
    space_complexity="O(1)",
    confidence="HIGH",
    analysis_status="COMPLETE",
    created_at=None,
    project_id=None,
    user_id=None,
):
    submission = CodeSubmission(
        title=title,
        code=code,
        project_id=project_id,
        user_id=user_id,
    )
    db_session.add(submission)
    db_session.flush()

    snapshot = None
    if analysis_status is not None:
        snapshot = {
            "schema_version": "1.0.0",
            "headline": {"analysis_status": analysis_status},
        }

    result = AnalysisResult(
        submission_id=submission.id,
        time_complexity=time_complexity,
        space_complexity=space_complexity,
        confidence=confidence,
        complexity_reasoning="Test record.",
        statistics={},
        structure={},
        graph_data={},
        detected_patterns=[],
        optimization_suggestions=[],
        comparison_snapshot=snapshot,
        **({"created_at": created_at} if created_at else {}),
    )
    db_session.add(result)
    db_session.commit()
    return submission.id, result.id


def test_history_empty_filters_returns_page(client: TestClient):
    response = client.get("/api/history")

    assert response.status_code == 200
    data = response.json()
    assert isinstance(data["items"], list)
    assert data["next_cursor"] is None


def test_history_search_matches_title_and_code(client, db_session, dev_user_id):
    _insert_history(
        db_session,
        user_id=dev_user_id,
        title="UniqueTitleNeedle",
        code="value = 1",
    )
    _insert_history(
        db_session,
        user_id=dev_user_id,
        title="Another item",
        code="# UniqueCodeNeedle\nvalue = 2",
    )

    title_response = client.get(
        "/api/history",
        params={"q": "UniqueTitleNeedle"},
    )
    code_response = client.get(
        "/api/history",
        params={"q": "UniqueCodeNeedle"},
    )

    assert title_response.status_code == 200
    assert len(title_response.json()["items"]) == 1
    assert title_response.json()["items"][0]["title"] == "UniqueTitleNeedle"

    assert code_response.status_code == 200
    assert len(code_response.json()["items"]) == 1
    assert code_response.json()["items"][0]["title"] == "Another item"


def test_history_combines_project_date_complexity_confidence_and_status(
    client,
    db_session,
    dev_user_id,
):
    project = Project(name="Filter test project", user_id=dev_user_id)
    db_session.add(project)
    db_session.commit()

    matching_date = datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)

    _insert_history(
        db_session,
        user_id=dev_user_id,
        title="Matching record",
        time_complexity="O(n)",
        space_complexity="O(n)",
        confidence="HIGH",
        analysis_status="COMPLETE",
        created_at=matching_date,
        project_id=project.id,
    )
    _insert_history(
        db_session,
        user_id=dev_user_id,
        title="Wrong confidence",
        time_complexity="O(n)",
        space_complexity="O(n)",
        confidence="LOW",
        analysis_status="COMPLETE",
        created_at=matching_date,
        project_id=project.id,
    )
    _insert_history(
        db_session,
        user_id=dev_user_id,
        title="Wrong project",
        time_complexity="O(n)",
        space_complexity="O(n)",
        confidence="HIGH",
        analysis_status="COMPLETE",
        created_at=matching_date,
    )

    response = client.get(
        "/api/history",
        params={
            "project_id": project.id,
            "start_date": "2026-12-10",
            "end_date": "2026-12-10",
            "time_complexity": "O(n)",
            "space_complexity": "O(n)",
            "confidence": "HIGH",
            "analysis_status": "COMPLETE",
        },
    )

    assert response.status_code == 200
    items = response.json()["items"]
    assert len(items) == 1
    assert items[0]["title"] == "Matching record"


def test_history_legacy_status_matches_records_without_snapshot(
    client,
    db_session,
    dev_user_id,
):
    _insert_history(
        db_session,
        user_id=dev_user_id,
        title="Legacy record",
        analysis_status=None,
    )
    _insert_history(
        db_session,
        user_id=dev_user_id,
        title="Current record",
        analysis_status="COMPLETE",
    )

    response = client.get(
        "/api/history",
        params={"analysis_status": "LEGACY_RECORD"},
    )

    assert response.status_code == 200
    items = response.json()["items"]
    assert len(items) == 1
    assert items[0]["title"] == "Legacy record"


def test_history_rejects_reversed_date_range(client: TestClient):
    response = client.get(
        "/api/history",
        params={
            "start_date": "2026-12-12",
            "end_date": "2026-12-10",
        },
    )

    assert response.status_code == 422


@pytest.mark.parametrize("cursor", ["not-a-valid-cursor", "â˜ƒ"])
def test_history_rejects_invalid_cursor(client: TestClient, cursor: str):
    response = client.get(
        "/api/history",
        params={"cursor": cursor},
    )

    assert response.status_code == 422


def test_history_cursor_pagination_has_no_duplicates_or_missing_records(
    client,
    db_session,
    dev_user_id,
):
    tied_timestamp = datetime(2026, 12, 10, 12, 0, tzinfo=timezone.utc)

    for index in range(5):
        _insert_history(
            db_session,
            user_id=dev_user_id,
            title=f"Pagination record {index}",
            created_at=tied_timestamp,
        )

    first_response = client.get(
        "/api/history",
        params={"limit": 2},
    )
    assert first_response.status_code == 200

    first_page = first_response.json()
    assert len(first_page["items"]) == 2
    assert first_page["next_cursor"]

    second_response = client.get(
        "/api/history",
        params={
            "limit": 2,
            "cursor": first_page["next_cursor"],
        },
    )
    assert second_response.status_code == 200

    second_page = second_response.json()
    assert len(second_page["items"]) == 2
    assert second_page["next_cursor"]

    third_response = client.get(
        "/api/history",
        params={
            "limit": 2,
            "cursor": second_page["next_cursor"],
        },
    )
    assert third_response.status_code == 200

    third_page = third_response.json()
    assert len(third_page["items"]) == 1
    assert third_page["next_cursor"] is None

    all_ids = [
        item["id"]
        for page in (first_page, second_page, third_page)
        for item in page["items"]
    ]

    assert len(all_ids) == 5
    assert len(set(all_ids)) == 5
