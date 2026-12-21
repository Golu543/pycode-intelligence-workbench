"""Migration and constraint tests for issue #188 (NOT NULL analysis_results.submission_id).

All tests run against temporary SQLite databases created under ``tmp_path``.
PostgreSQL execution is not covered here unless a PostgreSQL server is
configured separately.
"""

import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
AUTH_REVISION = "5f3c9a1d7e42"
NOT_NULL_REVISION = "9a4e7c2b1d08"
TIMESTAMP = "2026-12-01 00:00:00.000000"


def _run_alembic(db_path: Path, *args: str) -> subprocess.CompletedProcess:
    env = dict(os.environ)
    env["DATABASE_URL"] = f"sqlite+pysqlite:///{db_path}"
    env.pop("APP_ENV", None)
    env.pop("AUTH_MODE", None)
    return subprocess.run(
        [sys.executable, "-m", "alembic", *args],
        cwd=str(BACKEND_DIR),
        env=env,
        capture_output=True,
        text=True,
        timeout=300,
    )


def _column_info(connection: sqlite3.Connection, table: str) -> dict[str, tuple]:
    return {
        row[1]: row
        for row in connection.execute(f"PRAGMA table_info({table})").fetchall()
    }


def _insert_submission(connection: sqlite3.Connection, submission_id: str, user_id: str | None = None) -> None:
    connection.execute(
        "INSERT INTO code_submissions (id, user_id, project_id, title, code, created_at)"
        " VALUES (?, ?, ?, ?, ?, ?)",
        (submission_id, user_id, None, f"Title {submission_id}", "x = 1\n", TIMESTAMP),
    )


def _insert_result(
    connection: sqlite3.Connection,
    result_id: str,
    submission_id: str | None,
) -> None:
    connection.execute(
        "INSERT INTO analysis_results (id, submission_id, time_complexity, space_complexity,"
        " confidence, complexity_reasoning, statistics, structure, graph_data,"
        " detected_patterns, optimization_suggestions, comparison_snapshot, provenance, created_at)"
        " VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        (
            result_id,
            submission_id,
            "O(1)",
            "O(1)",
            "HIGH",
            "Constant time.",
            "{}",
            "{}",
            "{}",
            "[]",
            "[]",
            None,
            None,
            TIMESTAMP,
        ),
    )


def _setup_at_auth_revision(db_path: Path) -> None:
    result = _run_alembic(db_path, "upgrade", AUTH_REVISION)
    assert result.returncode == 0, result.stderr


def test_upgrade_enforces_not_null_and_preserves_valid_records(tmp_path):
    db_path = tmp_path / "valid.db"
    _setup_at_auth_revision(db_path)

    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA foreign_keys=ON")
        conn.execute(
            "INSERT INTO users (id, issuer, subject, email, created_at) VALUES (?, ?, ?, ?, ?)",
            ("user-1", "https://issuer.example", "sub-1", None, TIMESTAMP),
        )
        _insert_submission(conn, "sub-1", user_id="user-1")
        _insert_submission(conn, "sub-2", user_id="user-1")
        _insert_result(conn, "res-1", "sub-1")
        _insert_result(conn, "res-2", "sub-2")
        conn.commit()
    finally:
        conn.close()

    upgrade = _run_alembic(db_path, "upgrade", NOT_NULL_REVISION)
    assert upgrade.returncode == 0, upgrade.stderr

    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA foreign_keys=ON")
        assert conn.execute("SELECT version_num FROM alembic_version").fetchone() == (
            NOT_NULL_REVISION,
        )

        # submission_id column is now NOT NULL (notnull flag == 1).
        cols = _column_info(conn, "analysis_results")
        assert cols["submission_id"][3] == 1

        # Foreign key and index survive SQLite table rebuild.
        fks = conn.execute("PRAGMA foreign_key_list(analysis_results)").fetchall()
        assert any(fk[2] == "code_submissions" and fk[3] == "submission_id" and fk[6] == "CASCADE" for fk in fks)
        indexes = conn.execute("PRAGMA index_list(analysis_results)").fetchall()
        assert any(idx[1] == "ix_analysis_results_submission_id" for idx in indexes)

        # All valid rows remain intact.
        rows = conn.execute(
            "SELECT id, submission_id FROM analysis_results ORDER BY id"
        ).fetchall()
        assert rows == [("res-1", "sub-1"), ("res-2", "sub-2")]

        # Enforced constraints reject NULL and dangling submission_id values.
        with pytest.raises(sqlite3.IntegrityError):
            _insert_result(conn, "res-null", None)
        with pytest.raises(sqlite3.IntegrityError):
            _insert_result(conn, "res-dangling", "missing-submission")
    finally:
        conn.close()


def test_upgrade_aborts_on_null_submission_id_without_modifying_data_or_schema(tmp_path):
    db_path = tmp_path / "null_ref.db"
    _setup_at_auth_revision(db_path)

    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA foreign_keys=ON")
        _insert_submission(conn, "sub-valid")
        _insert_result(conn, "res-valid", "sub-valid")
        _insert_result(conn, "res-null", None)
        conn.commit()
    finally:
        conn.close()

    upgrade = _run_alembic(db_path, "upgrade", "head")
    assert upgrade.returncode != 0
    combined_output = f"{upgrade.stdout}\n{upgrade.stderr}"
    assert "found 1 invalid record(s)" in combined_output
    assert "1 with submission_id IS NULL" in combined_output
    assert "0 with submission_id referencing a missing code_submissions row" in combined_output
    assert "SELECT ar.id, ar.submission_id, ar.created_at" in combined_output
    assert "explicit, approved recovery process" in combined_output

    conn = sqlite3.connect(db_path)
    try:
        assert conn.execute("SELECT version_num FROM alembic_version").fetchone() == (
            AUTH_REVISION,
        )
        assert _column_info(conn, "analysis_results")["submission_id"][3] == 0
        rows = conn.execute(
            "SELECT id, submission_id FROM analysis_results ORDER BY id"
        ).fetchall()
        assert rows == [("res-null", None), ("res-valid", "sub-valid")]
    finally:
        conn.close()


def test_upgrade_aborts_on_dangling_submission_id_without_modifying_data_or_schema(tmp_path):
    db_path = tmp_path / "dangling_ref.db"
    _setup_at_auth_revision(db_path)

    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA foreign_keys=OFF")
        _insert_submission(conn, "sub-valid")
        _insert_result(conn, "res-valid", "sub-valid")
        _insert_result(conn, "res-dangling", "missing-submission")
        conn.commit()
    finally:
        conn.close()

    upgrade = _run_alembic(db_path, "upgrade", "head")
    assert upgrade.returncode != 0
    combined_output = f"{upgrade.stdout}\n{upgrade.stderr}"
    assert "found 1 invalid record(s)" in combined_output
    assert "0 with submission_id IS NULL" in combined_output
    assert "1 with submission_id referencing a missing code_submissions row" in combined_output
    assert "SELECT ar.id, ar.submission_id, ar.created_at" in combined_output
    assert "explicit, approved recovery process" in combined_output

    conn = sqlite3.connect(db_path)
    try:
        assert conn.execute("SELECT version_num FROM alembic_version").fetchone() == (
            AUTH_REVISION,
        )
        assert _column_info(conn, "analysis_results")["submission_id"][3] == 0
        rows = conn.execute(
            "SELECT id, submission_id FROM analysis_results ORDER BY id"
        ).fetchall()
        assert rows == [("res-dangling", "missing-submission"), ("res-valid", "sub-valid")]
    finally:
        conn.close()


def test_upgrade_aborts_with_both_null_and_dangling_counts_without_double_counting(tmp_path):
    db_path = tmp_path / "both_invalid.db"
    _setup_at_auth_revision(db_path)

    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA foreign_keys=OFF")
        _insert_submission(conn, "sub-valid")
        _insert_result(conn, "res-valid", "sub-valid")
        _insert_result(conn, "res-null", None)
        _insert_result(conn, "res-dangling-1", "missing-1")
        _insert_result(conn, "res-dangling-2", "missing-2")
        conn.commit()
    finally:
        conn.close()

    upgrade = _run_alembic(db_path, "upgrade", "head")
    assert upgrade.returncode != 0
    combined_output = f"{upgrade.stdout}\n{upgrade.stderr}"
    assert "found 3 invalid record(s)" in combined_output
    assert "1 with submission_id IS NULL" in combined_output
    assert "2 with submission_id referencing a missing code_submissions row" in combined_output

    conn = sqlite3.connect(db_path)
    try:
        assert conn.execute("SELECT version_num FROM alembic_version").fetchone() == (
            AUTH_REVISION,
        )
        assert _column_info(conn, "analysis_results")["submission_id"][3] == 0
        assert conn.execute("SELECT COUNT(*) FROM analysis_results").fetchone()[0] == 4
    finally:
        conn.close()


def test_downgrade_restores_nullable_submission_id_and_preserves_rows(tmp_path):
    db_path = tmp_path / "downgrade.db"
    _setup_at_auth_revision(db_path)

    conn = sqlite3.connect(db_path)
    try:
        conn.execute("PRAGMA foreign_keys=ON")
        _insert_submission(conn, "sub-1")
        _insert_result(conn, "res-1", "sub-1")
        conn.commit()
    finally:
        conn.close()

    assert _run_alembic(db_path, "upgrade", "head").returncode == 0
    downgrade = _run_alembic(db_path, "downgrade", AUTH_REVISION)
    assert downgrade.returncode == 0, downgrade.stderr

    conn = sqlite3.connect(db_path)
    try:
        assert conn.execute("SELECT version_num FROM alembic_version").fetchone() == (
            AUTH_REVISION,
        )
        assert _column_info(conn, "analysis_results")["submission_id"][3] == 0
        assert conn.execute(
            "SELECT id, submission_id FROM analysis_results"
        ).fetchall() == [("res-1", "sub-1")]

        # NULL submission_id is permitted again after downgrade.
        _insert_result(conn, "res-null-after-downgrade", None)
        conn.commit()
        assert conn.execute(
            "SELECT COUNT(*) FROM analysis_results WHERE submission_id IS NULL"
        ).fetchone()[0] == 1
    finally:
        conn.close()
