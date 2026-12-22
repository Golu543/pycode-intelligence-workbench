"""Cross-user isolation tests for issue #54.

Two independently authenticated users exercise the analysis, history list,
history detail, history delete, comparison and project-association paths.
Legacy ownerless rows are included to prove they stay inaccessible.
"""

from datetime import datetime, timezone

import pytest
from fastapi.testclient import TestClient

from app.core.auth import get_or_create_user
from app.db.database import SessionLocal
from app.models.models import AnalysisResult, CodeSubmission, Project, User

from auth_test_utils import (
    TEST_ISSUER,
    bearer,
    history_items,
    make_token,
    oidc_config,  # noqa: F401 - fixture re-export
    user_a_headers,  # noqa: F401 - fixture re-export
    user_b_headers,  # noqa: F401 - fixture re-export
)

SAMPLE_CODE = "def add(a, b):\n    return a + b\n"


def _create_submission(client: TestClient, headers: dict[str, str], title: str) -> str:
    response = client.post(
        "/api/analyze",
        json={"title": title, "code": SAMPLE_CODE},
        headers=headers,
    )
    assert response.status_code == 200, response.text
    body = response.json()
    assert body["persistence_status"] == "saved", body
    return body["submission_id"]


def _user_id(subject: str) -> str:
    session = SessionLocal()
    try:
        user = get_or_create_user(session, issuer=TEST_ISSUER, subject=subject)
        return user.id
    finally:
        session.close()


def _insert_legacy_submission(title: str = "Legacy snippet") -> str:
    """Insert a pre-authentication row: no owner, exactly like legacy data."""

    session = SessionLocal()
    try:
        submission = CodeSubmission(title=title, code="def legacy():\n    return 1\n")
        session.add(submission)
        session.flush()
        session.add(
            AnalysisResult(
                submission_id=submission.id,
                time_complexity="O(1)",
                space_complexity="O(1)",
                confidence="HIGH",
                complexity_reasoning="Legacy row.",
                statistics={},
                structure={},
                graph_data={},
                detected_patterns=[],
                optimization_suggestions=[],
            )
        )
        session.commit()
        return submission.id
    finally:
        session.close()


# ---------------------------------------------------------------------------
# Submission ownership
# ---------------------------------------------------------------------------


def test_new_submission_belongs_to_authenticated_user(client: TestClient, user_a_headers):
    submission_id = _create_submission(client, user_a_headers, "Owned by A")

    session = SessionLocal()
    try:
        submission = session.query(CodeSubmission).filter_by(id=submission_id).one()
        user = session.query(User).filter_by(id=submission.user_id).one()
        assert user.issuer == TEST_ISSUER
        assert user.subject == "user-a"
    finally:
        session.close()


def test_request_supplied_user_id_cannot_override_identity(
    client: TestClient, user_a_headers
):
    victim_id = _user_id("user-b")

    response = client.post(
        "/api/analyze",
        json={
            "title": "Spoofed ownership",
            "code": SAMPLE_CODE,
            "user_id": victim_id,
        },
        headers={**user_a_headers, "X-User-Id": victim_id},
    )

    assert response.status_code == 200
    submission_id = response.json()["submission_id"]

    session = SessionLocal()
    try:
        submission = session.query(CodeSubmission).filter_by(id=submission_id).one()
        assert submission.user_id != victim_id
        owner = session.query(User).filter_by(id=submission.user_id).one()
        assert owner.subject == "user-a"
    finally:
        session.close()


# ---------------------------------------------------------------------------
# History listing
# ---------------------------------------------------------------------------


def test_user_sees_only_own_history(client: TestClient, user_a_headers, user_b_headers):
    a_submission = _create_submission(client, user_a_headers, "User A record")
    b_submission = _create_submission(client, user_b_headers, "User B record")

    a_items = history_items(client, user_a_headers)
    b_items = history_items(client, user_b_headers)

    assert [item["submission_id"] for item in a_items] == [a_submission]
    assert [item["submission_id"] for item in b_items] == [b_submission]
    assert a_submission not in [item["submission_id"] for item in b_items]


# ---------------------------------------------------------------------------
# History detail
# ---------------------------------------------------------------------------


def test_foreign_detail_is_indistinguishable_from_missing(
    client: TestClient, user_a_headers, user_b_headers
):
    a_submission = _create_submission(client, user_a_headers, "Private record")

    own = client.get(f"/api/history/{a_submission}", headers=user_a_headers)
    assert own.status_code == 200

    foreign = client.get(f"/api/history/{a_submission}", headers=user_b_headers)
    missing = client.get("/api/history/does-not-exist", headers=user_b_headers)

    assert foreign.status_code == 404
    assert missing.status_code == 404
    assert foreign.json() == missing.json()


# ---------------------------------------------------------------------------
# History deletion
# ---------------------------------------------------------------------------


def test_foreign_delete_is_indistinguishable_from_missing_and_preserves_record(
    client: TestClient, user_a_headers, user_b_headers
):
    a_submission = _create_submission(client, user_a_headers, "Protected record")

    foreign = client.delete(f"/api/history/{a_submission}", headers=user_b_headers)
    missing = client.delete("/api/history/does-not-exist", headers=user_b_headers)

    assert foreign.status_code == 404
    assert missing.status_code == 404
    assert foreign.json() == missing.json()

    still_there = client.get(f"/api/history/{a_submission}", headers=user_a_headers)
    assert still_there.status_code == 200
    assert still_there.json()["title"] == "Protected record"

    deleted = client.delete(f"/api/history/{a_submission}", headers=user_a_headers)
    assert deleted.status_code == 204
    assert client.get(f"/api/history/{a_submission}", headers=user_a_headers).status_code == 404


def test_user_cannot_delete_another_users_analysis_result(client: TestClient, user_a_headers, user_b_headers):
    a_submission = _create_submission(client, user_a_headers, "Keep me")

    session = SessionLocal()
    try:
        result = session.query(AnalysisResult).filter_by(submission_id=a_submission).one()
        result_id = result.id
    finally:
        session.close()

    response = client.delete(f"/api/history/{result_id}", headers=user_b_headers)
    assert response.status_code == 404

    session = SessionLocal()
    try:
        assert session.query(AnalysisResult).filter_by(id=result_id).count() == 1
    finally:
        session.close()


# ---------------------------------------------------------------------------
# Comparison
# ---------------------------------------------------------------------------


def test_comparison_is_scoped_to_the_authenticated_owner(
    client: TestClient, user_a_headers, user_b_headers
):
    a_submission = _create_submission(client, user_a_headers, "A base")

    response = client.post(
        "/api/history/compare",
        json={"base_submission_id": a_submission, "target_submission_id": a_submission},
        headers=user_b_headers,
    )
    assert response.status_code == 404

    own = client.post(
        "/api/history/compare",
        json={"base_submission_id": a_submission, "target_submission_id": a_submission},
        headers=user_a_headers,
    )
    assert own.status_code == 200


def test_owner_can_list_view_and_compare_while_other_user_is_denied(
    client: TestClient, user_a_headers, user_b_headers
):
    first_id = _create_submission(client, user_a_headers, "Owner First")
    second_id = _create_submission(client, user_a_headers, "Owner Second")

    # Owner can list both records with real titles and code snippets.
    owner_list = history_items(client, user_a_headers)
    assert {item["submission_id"] for item in owner_list} == {first_id, second_id}
    assert {item["title"] for item in owner_list} == {"Owner First", "Owner Second"}
    assert all("def add" in item["code_snippet"] for item in owner_list)

    # Owner can view detail for their records.
    owner_detail = client.get(f"/api/history/{first_id}", headers=user_a_headers)
    assert owner_detail.status_code == 200
    assert owner_detail.json()["submission_id"] == first_id
    assert owner_detail.json()["title"] == "Owner First"
    assert owner_detail.json()["code"] == SAMPLE_CODE

    # Owner can compare two distinct records via both POST and GET.
    post_compare = client.post(
        "/api/history/compare",
        json={"base_submission_id": first_id, "target_submission_id": second_id},
        headers=user_a_headers,
    )
    assert post_compare.status_code == 200
    assert post_compare.json()["base_id"] == first_id
    assert post_compare.json()["target_id"] == second_id

    get_compare = client.get(
        f"/api/history/compare?base_id={first_id}&target_id={second_id}",
        headers=user_a_headers,
    )
    assert get_compare.status_code == 200

    # Another user cannot list, view, or compare User A's records.
    assert history_items(client, user_b_headers) == []
    assert client.get(f"/api/history/{first_id}", headers=user_b_headers).status_code == 404
    assert (
        client.post(
            "/api/history/compare",
            json={"base_submission_id": first_id, "target_submission_id": second_id},
            headers=user_b_headers,
        ).status_code
        == 404
    )
    assert (
        client.get(
            f"/api/history/compare?base_id={first_id}&target_id={second_id}",
            headers=user_b_headers,
        ).status_code
        == 404
    )


# ---------------------------------------------------------------------------
# Project ownership
# ---------------------------------------------------------------------------


def _create_project(user_id: str | None, name: str) -> str:
    session = SessionLocal()
    try:
        project = Project(user_id=user_id, name=name)
        session.add(project)
        session.commit()
        return project.id
    finally:
        session.close()


def test_user_cannot_associate_submission_with_foreign_project(
    client: TestClient, user_a_headers
):
    b_user_id = _user_id("user-b")
    b_project = _create_project(b_user_id, "User B project")

    response = client.post(
        "/api/analyze",
        json={"title": "Cross-project", "code": SAMPLE_CODE, "project_id": b_project},
        headers=user_a_headers,
    )

    assert response.status_code == 404
    assert response.json()["detail"] == "Project not found."

    session = SessionLocal()
    try:
        assert session.query(CodeSubmission).count() == 0
    finally:
        session.close()


def test_user_can_associate_submission_with_own_project(client: TestClient, user_a_headers):
    a_user_id = _user_id("user-a")
    a_project = _create_project(a_user_id, "User A project")

    response = client.post(
        "/api/analyze",
        json={"title": "Own project", "code": SAMPLE_CODE, "project_id": a_project},
        headers=user_a_headers,
    )

    assert response.status_code == 200
    submission_id = response.json()["submission_id"]

    session = SessionLocal()
    try:
        submission = session.query(CodeSubmission).filter_by(id=submission_id).one()
        assert submission.project_id == a_project
        assert submission.user_id == a_user_id
    finally:
        session.close()


def test_legacy_project_cannot_be_used(client: TestClient, user_a_headers):
    legacy_project = _create_project(None, "Legacy ownerless project")

    response = client.post(
        "/api/analyze",
        json={"title": "Legacy project", "code": SAMPLE_CODE, "project_id": legacy_project},
        headers=user_a_headers,
    )

    assert response.status_code == 404


def test_missing_project_is_rejected(client: TestClient, user_a_headers):
    response = client.post(
        "/api/analyze",
        json={"title": "No project", "code": SAMPLE_CODE, "project_id": "missing-project"},
        headers=user_a_headers,
    )

    assert response.status_code == 404


# ---------------------------------------------------------------------------
# Legacy ownerless records
# ---------------------------------------------------------------------------


def test_legacy_ownerless_submission_is_invisible_and_cannot_be_deleted(
    client: TestClient, user_a_headers, user_b_headers
):
    legacy_id = _insert_legacy_submission()

    assert history_items(client, user_a_headers) == []
    assert history_items(client, user_b_headers) == []
    assert client.get(f"/api/history/{legacy_id}", headers=user_a_headers).status_code == 404
    assert client.delete(f"/api/history/{legacy_id}", headers=user_a_headers).status_code == 404

    session = SessionLocal()
    try:
        submission = session.query(CodeSubmission).filter_by(id=legacy_id).one()
        assert submission.user_id is None
    finally:
        session.close()


def test_legacy_records_are_not_assigned_to_the_first_signed_in_user(
    client: TestClient, user_a_headers
):
    legacy_id = _insert_legacy_submission("First login legacy")

    # First authenticated request of the deployment.
    assert history_items(client, user_a_headers) == []
    assert client.get(f"/api/history/{legacy_id}", headers=user_a_headers).status_code == 404

    session = SessionLocal()
    try:
        submission = session.query(CodeSubmission).filter_by(id=legacy_id).one()
        assert submission.user_id is None
        assert session.query(User).count() == 1
    finally:
        session.close()


def test_legacy_records_survive_owner_operations(client: TestClient, user_a_headers):
    legacy_id = _insert_legacy_submission("Preserved legacy")

    created = _create_submission(client, user_a_headers, "New record")
    client.delete(f"/api/history/{created}", headers=user_a_headers)

    session = SessionLocal()
    try:
        assert session.query(CodeSubmission).filter_by(id=legacy_id).count() == 1
    finally:
        session.close()

# ---------------------------------------------------------------------------
# Project lifecycle and ownership (issue #194)
# ---------------------------------------------------------------------------

def test_project_crud_is_owner_scoped(client, user_a_headers, user_b_headers):
    created = client.post(
        "/api/projects/",
        json={"name": "Project A", "description": "Owned by A"},
        headers=user_a_headers,
    )
    assert created.status_code == 201, created.text
    project_id = created.json()["id"]

    listed = client.get("/api/projects/", headers=user_a_headers)
    assert listed.status_code == 200
    assert any(item["id"] == project_id for item in listed.json())

    foreign_list = client.get("/api/projects/", headers=user_b_headers)
    assert foreign_list.status_code == 200
    assert all(item["id"] != project_id for item in foreign_list.json())

    foreign_detail = client.get(
        f"/api/projects/{project_id}", headers=user_b_headers
    )
    assert foreign_detail.status_code == 404

    updated = client.patch(
        f"/api/projects/{project_id}",
        json={"name": "Renamed Project"},
        headers=user_a_headers,
    )
    assert updated.status_code == 200
    assert updated.json()["name"] == "Renamed Project"


def test_history_rejects_foreign_or_missing_project(
    client, user_a_headers, user_b_headers
):
    created = client.post(
        "/api/projects/",
        json={"name": "Private project"},
        headers=user_a_headers,
    )
    assert created.status_code == 201
    project_id = created.json()["id"]

    foreign = client.get(
        f"/api/history?project_id={project_id}", headers=user_b_headers
    )
    missing = client.get(
        "/api/history?project_id=does-not-exist", headers=user_b_headers
    )
    assert foreign.status_code == 404
    assert missing.status_code == 404


def test_project_delete_cascades_to_submissions(
    client, user_a_headers
):
    created = client.post(
        "/api/projects/",
        json={"name": "Project to delete"},
        headers=user_a_headers,
    )
    assert created.status_code == 201, created.text
    project_id = created.json()["id"]

    analysis = client.post(
        "/api/analyze",
        json={
            "title": "Project submission",
            "code": SAMPLE_CODE,
            "project_id": project_id,
        },
        headers=user_a_headers,
    )
    assert analysis.status_code == 200, analysis.text
    submission_id = analysis.json()["submission_id"]

    deleted = client.delete(
        f"/api/projects/{project_id}", headers=user_a_headers
    )
    assert deleted.status_code == 204

    detail = client.get(
        f"/api/history/{submission_id}", headers=user_a_headers
    )
    assert detail.status_code == 404
