"""Regression tests for SQLite foreign-key enforcement (issue #175).

SQLite only enforces declared FOREIGN KEY constraints and their ON DELETE
actions when ``PRAGMA foreign_keys=ON`` is set on each connection. These
tests run against the shared application engine (the isolated SQLite test
database configured in conftest.py) and use Core statements, not ORM
session cascades, so they exercise the database-level behaviour that
PostgreSQL already enforces.
"""

import sqlite3

import pytest
from sqlalchemy import delete, insert, select, text
from sqlalchemy.exc import IntegrityError

from app.db.database import _enable_sqlite_foreign_keys, engine
from app.models.models import AnalysisResult, CodeSubmission, Project, User
from app.schemas.analysis import AnalyzeRequest
from app.services.analysis_service import AnalysisService


def _analysis_row(submission_id: str) -> dict:
    return {
        "id": f"result-{submission_id}",
        "submission_id": submission_id,
        "time_complexity": "O(n)",
        "space_complexity": "O(1)",
        "confidence": "HIGH",
        "complexity_reasoning": "single loop",
        "statistics": {},
        "structure": {},
        "graph_data": {},
        "detected_patterns": [],
        "optimization_suggestions": [],
    }


def test_application_engine_is_sqlite():
    # Guard: the rest of this module is only meaningful on SQLite.
    assert engine.dialect.name == "sqlite"
    print(f"SQLite library version: {sqlite3.sqlite_version}")


def test_every_pooled_connection_enables_foreign_keys():
    # Hold two connections at once so the pool has to open two distinct
    # DBAPI connections; each must have run the connect-event pragma.
    with engine.connect() as first, engine.connect() as second:
        assert first.connection.dbapi_connection is not second.connection.dbapi_connection
        assert first.execute(text("PRAGMA foreign_keys")).scalar() == 1
        assert second.execute(text("PRAGMA foreign_keys")).scalar() == 1

    # A connection opened after the pool is reset is also covered.
    engine.dispose()
    with engine.connect() as fresh:
        assert fresh.execute(text("PRAGMA foreign_keys")).scalar() == 1


def test_dangling_project_id_is_rejected():
    with pytest.raises(IntegrityError, match="FOREIGN KEY constraint failed"):
        with engine.begin() as conn:
            conn.execute(
                insert(CodeSubmission).values(
                    id="orphan-submission",
                    project_id="does-not-exist",
                    title="Orphan",
                    code="x = 1\n",
                )
            )

    with engine.connect() as conn:
        count = conn.execute(
            select(CodeSubmission.id).where(CodeSubmission.id == "orphan-submission")
        ).first()
    assert count is None


def test_dangling_submission_id_is_rejected():
    with pytest.raises(IntegrityError, match="FOREIGN KEY constraint failed"):
        with engine.begin() as conn:
            conn.execute(insert(AnalysisResult).values(**_analysis_row("missing-submission")))


def test_null_submission_id_is_rejected():
    with pytest.raises(IntegrityError, match="NOT NULL constraint failed"):
        with engine.begin() as conn:
            row = _analysis_row("null-submission")
            row["submission_id"] = None
            conn.execute(insert(AnalysisResult).values(**row))


def test_null_foreign_keys_remain_allowed():
    # Nullable FK columns (such as CodeSubmission.project_id) still accept NULL with enforcement on.
    with engine.begin() as conn:
        conn.execute(insert(CodeSubmission).values(id="standalone", project_id=None, code="x = 1\n"))
        conn.execute(insert(AnalysisResult).values(**_analysis_row("standalone")))

    with engine.connect() as conn:
        assert conn.execute(select(CodeSubmission.id)).scalars().all() == ["standalone"]
        assert conn.execute(select(AnalysisResult.submission_id)).scalars().all() == ["standalone"]


def test_deleting_project_cascades_to_submissions_and_results():
    with engine.begin() as conn:
        conn.execute(insert(Project).values(id="p1", name="Project 1"))
        conn.execute(insert(CodeSubmission).values(id="s1", project_id="p1", code="x = 1\n"))
        conn.execute(insert(AnalysisResult).values(**_analysis_row("s1")))

    # Core DELETE: no ORM relationship cascade is involved, only ON DELETE CASCADE.
    with engine.begin() as conn:
        conn.execute(delete(Project).where(Project.id == "p1"))

    with engine.connect() as conn:
        assert conn.execute(select(CodeSubmission.id)).first() is None
        assert conn.execute(select(AnalysisResult.id)).first() is None


def test_deleting_submission_cascades_to_results():
    with engine.begin() as conn:
        conn.execute(insert(CodeSubmission).values(id="s2", code="x = 1\n"))
        conn.execute(insert(AnalysisResult).values(**_analysis_row("s2")))

    with engine.begin() as conn:
        conn.execute(delete(CodeSubmission).where(CodeSubmission.id == "s2"))

    with engine.connect() as conn:
        assert conn.execute(select(AnalysisResult.id)).first() is None


def test_deleting_user_sets_project_user_id_to_null():
    with engine.begin() as conn:
        conn.execute(insert(User).values(id="u1", email="u1@example.com"))
        conn.execute(insert(Project).values(id="p2", user_id="u1", name="Owned"))

    with engine.begin() as conn:
        conn.execute(delete(User).where(User.id == "u1"))

    with engine.connect() as conn:
        row = conn.execute(select(Project.id, Project.user_id)).one()
    assert row.id == "p2"
    assert row.user_id is None


def test_foreign_key_listener_is_registered_on_application_engine():
    from sqlalchemy import event

    assert event.contains(engine, "connect", _enable_sqlite_foreign_keys)


def test_analysis_with_unknown_project_id_is_not_persisted(db_session):
    # With enforcement on, a submission pointing at a missing project is
    # rejected by the database; the service's existing rollback path reports
    # it as a persistence failure while the analysis itself still succeeds.
    req = AnalyzeRequest(title="Bad project", code="x = 1\n", project_id="missing-project")

    res = AnalysisService().analyze_code(req, db=db_session)

    assert res.success is True
    assert res.submission_id is None
    assert res.persistence_status == "failed"
    assert db_session.query(CodeSubmission).count() == 0
