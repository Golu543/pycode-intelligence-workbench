"""Stage 2 tests for persisting AnalysisProvenance, historical NULL compatibility,
API serialization, and Alembic migration / data preservation.
"""

import json
import logging
import os
import platform
import sqlite3
import sys
from pathlib import Path
from unittest.mock import patch

from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from fastapi.testclient import TestClient
from sqlalchemy import create_engine, inspect, text
from sqlalchemy.orm import Session

from app.analyzers.cost_composer import COST_MODEL_REVISION
from app.core.config import settings
from app.models.models import AnalysisResult, CodeSubmission
from app.schemas.analysis import AnalyzeRequest
from app.schemas.metrics import METRICS_SCHEMA_VERSION
from app.schemas.project import HistoryDetailResponse
from app.schemas.provenance import PROVENANCE_SCHEMA_VERSION, AnalysisProvenance
from app.services.analysis_service import AnalysisService
from app.services.comparison_service import ComparisonService
import pytest

BACKEND_DIR = Path(__file__).resolve().parents[1]
REPO_ROOT = BACKEND_DIR.parent
ALEMBIC_INI = BACKEND_DIR / "alembic.ini"
CI_WORKFLOW = REPO_ROOT / ".github" / "workflows" / "pull-request-ci.yml"

SAMPLE_CODE = """def sum_items(items):
    total = 0
    for item in items:
        total += item
    return total
"""


def _assert_no_sensitive_host_data(serialized: str, extra_secrets: dict[str, str] | None = None):
    assert os.getcwd() not in serialized
    assert sys.executable not in serialized
    assert sys.prefix not in serialized
    assert __file__ not in serialized
    assert "/" not in serialized
    assert "\\" not in serialized
    if extra_secrets:
        for key, value in extra_secrets.items():
            assert key not in serialized
            assert value not in serialized


def test_analysis_service_persists_provenance_to_db(db_session: Session):
    service = AnalysisService()
    req = AnalyzeRequest(title="Provenance Persisted", code=SAMPLE_CODE)

    res = service.analyze_code(req, db=db_session)

    assert res.success is True
    assert res.persistence_status == "saved"
    assert res.submission_id is not None
    assert isinstance(res.provenance, AnalysisProvenance)

    record = (
        db_session.query(AnalysisResult)
        .filter(AnalysisResult.submission_id == res.submission_id)
        .one()
    )
    assert isinstance(record.provenance, dict)
    assert record.provenance == res.provenance.model_dump()

    validated = AnalysisProvenance.model_validate(record.provenance)
    assert validated.provenance_schema_version == PROVENANCE_SCHEMA_VERSION
    assert validated.metrics_schema_version == METRICS_SCHEMA_VERSION
    assert validated.cost_model_revision == COST_MODEL_REVISION
    assert validated.analyzer_version == settings.VERSION
    assert validated.backend_python_version == platform.python_version()
    assert validated.backend_python_implementation == platform.python_implementation()
    assert validated.target_python_syntax_version == f"{sys.version_info[0]}.{sys.version_info[1]}"
    assert validated.target_python_syntax_explicit is False


def test_analysis_service_returns_provenance_when_db_skipped():
    service = AnalysisService()
    req = AnalyzeRequest(title="No DB Provenance", code=SAMPLE_CODE)

    res = service.analyze_code(req, db=None)

    assert res.success is True
    assert res.persistence_status == "skipped"
    assert isinstance(res.provenance, AnalysisProvenance)


def test_analysis_service_collects_provenance_if_analyzer_omits_it(db_session: Session):
    service = AnalysisService()
    original_analyze = service.analyzer.analyze

    def _analyze_without_provenance(tree):
        resp = original_analyze(tree)
        resp.provenance = None
        return resp

    with patch.object(service.analyzer, "analyze", side_effect=_analyze_without_provenance):
        res = service.analyze_code(
            AnalyzeRequest(title="Fallback Provenance", code=SAMPLE_CODE),
            db=db_session,
        )

    assert res.persistence_status == "saved"
    assert isinstance(res.provenance, AnalysisProvenance)
    record = (
        db_session.query(AnalysisResult)
        .filter(AnalysisResult.submission_id == res.submission_id)
        .one()
    )
    assert record.provenance == res.provenance.model_dump()


def test_static_analysis_boundary_never_executes_user_code_for_provenance(
    db_session: Session, tmp_path: Path
):
    marker_file = tmp_path / "should_never_exist.txt"
    hostile_code = f"""import os
raise SystemExit("must never execute")
open({str(marker_file)!r}, "w").write("executed")
def f(n):
    for i in range(n):
        pass
"""
    service = AnalysisService()
    res = service.analyze_code(AnalyzeRequest(title="Static Boundary", code=hostile_code), db=db_session)

    assert res.success is True
    assert res.persistence_status == "saved"
    assert not marker_file.exists()
    assert isinstance(res.provenance, AnalysisProvenance)
    _assert_no_sensitive_host_data(res.provenance.model_dump_json())


def test_historical_null_provenance_record_loads_and_serializes(
    client: TestClient, db_session: Session, dev_user_id: str
):
    sub = CodeSubmission(
        title="Historical Record", code="def f():\n    return 1\n", user_id=dev_user_id
    )
    db_session.add(sub)
    db_session.flush()

    legacy_row = AnalysisResult(
        submission_id=sub.id,
        time_complexity="O(1)",
        space_complexity="O(1)",
        confidence="HIGH",
        complexity_reasoning="Constant time.",
        statistics={"function_count": 1, "loop_count": 0},
        structure={"nodes": [], "edges": []},
        graph_data={"active_complexity": "O(1)", "growth_points": []},
        detected_patterns=[],
        optimization_suggestions=[],
        comparison_snapshot=None,
        provenance=None,
    )
    db_session.add(legacy_row)
    db_session.commit()

    db_session.expire_all()
    loaded = db_session.query(AnalysisResult).filter(AnalysisResult.id == legacy_row.id).one()
    assert loaded.provenance is None

    # HistoryDetailResponse validates cleanly when provenance is NULL
    detail_model = HistoryDetailResponse(
        id=loaded.id,
        submission_id=loaded.submission_id,
        title=sub.title,
        code=sub.code,
        time_complexity=loaded.time_complexity,
        space_complexity=loaded.space_complexity,
        confidence=loaded.confidence,
        complexity_reasoning=loaded.complexity_reasoning,
        statistics=loaded.statistics,
        structure=loaded.structure,
        graph_data=loaded.graph_data,
        detected_patterns=loaded.detected_patterns,
        optimization_suggestions=loaded.optimization_suggestions,
        comparison_snapshot=loaded.comparison_snapshot,
        provenance=loaded.provenance,
        created_at=loaded.created_at,
    )
    assert detail_model.provenance is None

    # API history list & detail remain backward compatible
    list_res = client.get("/api/history")
    assert list_res.status_code == 200
    assert any(item["submission_id"] == sub.id for item in list_res.json()["items"])

    detail_res = client.get(f"/api/history/{sub.id}")
    assert detail_res.status_code == 200
    detail_json = detail_res.json()
    assert detail_json["submission_id"] == sub.id
    assert detail_json["provenance"] is None

    # Comparison with a modern record still works unchanged
    new_res = AnalysisService().analyze_code(
        AnalyzeRequest(title="Modern Record", code=SAMPLE_CODE),
        db=db_session,
        user_id=dev_user_id,
    )
    modern_row = (
        db_session.query(AnalysisResult)
        .filter(AnalysisResult.submission_id == new_res.submission_id)
        .one()
    )
    diff = ComparisonService.compare_records(loaded, modern_row)
    assert diff.base_is_legacy is True
    assert diff.target_is_legacy is False


def test_api_analyze_and_history_detail_round_trip_provenance_without_secrets(
    client: TestClient, db_session: Session, monkeypatch
):
    secret_env = {
        "AWS_SECRET_ACCESS_KEY": "aws-secret-never-persist",
        "GITHUB_TOKEN": "ghp_supersecret_token",
        "SECRET_KEY": "app-secret-never-persist",
        "CUSTOM_API_TOKEN": "custom-token-value",
    }
    for key, value in secret_env.items():
        monkeypatch.setenv(key, value)

    analyze_res = client.post(
        "/api/analyze",
        json={"title": "API Provenance Round Trip", "code": SAMPLE_CODE},
    )
    assert analyze_res.status_code == 200
    analyze_data = analyze_res.json()
    assert analyze_data["persistence_status"] == "saved"
    assert analyze_data["provenance"] is not None

    prov = AnalysisProvenance.model_validate(analyze_data["provenance"])
    _assert_no_sensitive_host_data(prov.model_dump_json(), secret_env)

    submission_id = analyze_data["submission_id"]
    detail_res = client.get(f"/api/history/{submission_id}")
    assert detail_res.status_code == 200
    detail_data = detail_res.json()
    assert detail_data["provenance"] == analyze_data["provenance"]

    stored = (
        db_session.query(AnalysisResult)
        .filter(AnalysisResult.submission_id == submission_id)
        .one()
    )
    assert stored.provenance == analyze_data["provenance"]


def _make_alembic_config() -> Config:
    cfg = Config()
    cfg.set_main_option("script_location", str(BACKEND_DIR / "alembic"))
    return cfg


def test_alembic_upgrade_preserves_existing_rows_and_downgrade_removes_only_provenance(
    tmp_path: Path, monkeypatch
):
    db_file = tmp_path / "alembic_migration_test.db"
    db_url = f"sqlite+pysqlite:///{db_file}"
    monkeypatch.setattr(settings, "DATABASE_URL", db_url)

    cfg = _make_alembic_config()
    script = ScriptDirectory.from_config(cfg)
    head_rev = script.get_current_head()
    # The analysis snapshot follows the NOT NULL submission migration.
    # Chain: d8912ef54321 -> baf001584dee -> 5f3c9a1d7e42 -> 9a4e7c2b1d08 -> e210a6b9c4d1.
    assert head_rev == "e210a6b9c4d1"
    assert script.get_revision("5f3c9a1d7e42").down_revision == "baf001584dee"
    assert script.get_revision("9a4e7c2b1d08").down_revision == "5f3c9a1d7e42"
    assert script.get_revision(head_rev).down_revision == "9a4e7c2b1d08"

    # 1. Upgrade to pre-provenance revision d8912ef54321
    command.upgrade(cfg, "d8912ef54321")

    # 2. Seed pre-existing submission + analysis row before provenance column exists
    pre_engine = create_engine(db_url)
    try:
        with pre_engine.begin() as conn:
            conn.execute(
                text(
                    "INSERT INTO code_submissions (id, title, code, created_at) "
                    "VALUES ('pre-sub-1', 'Pre-migration Snippet', 'x = 1', '2026-12-01 10:00:00')"
                )
            )
            conn.execute(
                text(
                    "INSERT INTO analysis_results ("
                    "id, submission_id, time_complexity, space_complexity, confidence, "
                    "complexity_reasoning, statistics, structure, graph_data, "
                    "detected_patterns, optimization_suggestions, comparison_snapshot, created_at"
                    ") VALUES ("
                    "'pre-res-1', 'pre-sub-1', 'O(1)', 'O(1)', 'HIGH', 'Constant.', "
                    "'{\"loop_count\": 0}', '{}', '{}', '[]', '[]', "
                    "'{\"schema_version\": \"1.0.0\"}', '2026-12-01 10:00:00'"
                    ")"
                )
            )
    finally:
        pre_engine.dispose()

    # 3. Upgrade through the complete migration chain, including the analysis snapshot.
    command.upgrade(cfg, "head")

    post_engine = create_engine(db_url)
    try:
        cols = {col["name"]: col for col in inspect(post_engine).get_columns("analysis_results")}
        assert "provenance" in cols
        assert cols["provenance"]["nullable"] is True
        assert "comparison_snapshot" in cols

        with post_engine.connect() as conn:
            rev = conn.execute(text("SELECT version_num FROM alembic_version")).scalar_one()
            assert rev == "e210a6b9c4d1"

            row = conn.execute(
                text(
                    "SELECT time_complexity, space_complexity, comparison_snapshot, provenance "
                    "FROM analysis_results WHERE id = 'pre-res-1'"
                )
            ).one()
            assert row.time_complexity == "O(1)"
            assert row.space_complexity == "O(1)"
            assert json.loads(row.comparison_snapshot) == {"schema_version": "1.0.0"}
            assert row.provenance is None

        # Verify inserting a new row with provenance works on the migrated schema
        with post_engine.begin() as conn:
            sample_prov = json.dumps({"provenance_schema_version": "1.0.0"})
            conn.execute(
                text(
                    "INSERT INTO analysis_results ("
                    "id, submission_id, time_complexity, space_complexity, confidence, "
                    "complexity_reasoning, statistics, structure, graph_data, "
                    "detected_patterns, optimization_suggestions, provenance, created_at"
                    ") VALUES ("
                    "'post-res-1', 'pre-sub-1', 'O(n)', 'O(1)', 'HIGH', 'Linear.', "
                    "'{}', '{}', '{}', '[]', '[]', :prov, '2026-12-02 10:00:00'"
                    ")"
                ),
                {"prov": sample_prov},
            )
    finally:
        post_engine.dispose()

    # 4. Downgrade back to d8912ef54321 and verify only provenance is dropped
    command.downgrade(cfg, "d8912ef54321")

    with sqlite3.connect(db_file) as raw_conn:
        col_names = [r[1] for r in raw_conn.execute("PRAGMA table_info(analysis_results)").fetchall()]
        assert "provenance" not in col_names
        assert "comparison_snapshot" in col_names
        rev = raw_conn.execute("SELECT version_num FROM alembic_version").fetchone()[0]
        assert rev == "d8912ef54321"
        preserved = raw_conn.execute(
            "SELECT time_complexity, comparison_snapshot FROM analysis_results WHERE id = 'pre-res-1'"
        ).fetchone()
        assert preserved[0] == "O(1)"
        assert json.loads(preserved[1]) == {"schema_version": "1.0.0"}


def test_postgresql_alembic_sql_generation_and_ci_head_alignment(monkeypatch, capsys):
    monkeypatch.setattr(
        settings,
        "DATABASE_URL",
        "postgresql+psycopg://postgres:postgres@localhost:5432/migration_test",
    )

    cfg = _make_alembic_config()
    capsys.readouterr()
    command.upgrade(cfg, "d8912ef54321:baf001584dee", sql=True)
    upgrade_sql = capsys.readouterr().out

    assert "ALTER TABLE analysis_results ADD COLUMN provenance JSON" in upgrade_sql
    assert "DELETE FROM" not in upgrade_sql
    assert "UPDATE analysis_results" not in upgrade_sql
    assert "DROP COLUMN" not in upgrade_sql
    assert "UPDATE alembic_version SET version_num='baf001584dee'" in upgrade_sql

    command.downgrade(cfg, "baf001584dee:d8912ef54321", sql=True)
    downgrade_sql = capsys.readouterr().out

    assert "ALTER TABLE analysis_results DROP COLUMN provenance" in downgrade_sql
    assert "comparison_snapshot" not in downgrade_sql
    assert "UPDATE alembic_version SET version_num='d8912ef54321'" in downgrade_sql

    # Keep PostgreSQL CI verification aligned with Alembic head
    ci_text = CI_WORKFLOW.read_text(encoding="utf-8")
    assert 'expected_head_revision = "e210a6b9c4d1"' in ci_text
    assert 'assert revision == expected_head_revision' in ci_text
    assert '"provenance"' in ci_text


@pytest.mark.parametrize(
    ("bad_provenance", "leak_marker"),
    [
        (["unexpected-secret-list"], "unexpected-secret-list"),
        ("unexpected-secret-string", "unexpected-secret-string"),
        (99887766, "99887766"),
        ({"analyzer_version": "1.0.0"}, "analyzer_version"),
        ({"analyzer_version": "../secret/path-leak"}, "path-leak"),
        (
            {
                "provenance_schema_version": "2.0.0",
                "analyzer_version": "2.0.0",
                "analyzer_build_id": None,
                "backend_python_version": "3.14.0",
                "backend_python_implementation": "CPython",
                "target_python_syntax_version": "3.14",
                "target_python_syntax_explicit": False,
                "metrics_schema_version": "1.0.0",
                "cost_model_revision": "1.0.0",
                "future_secret_field": "future-secret-marker",
            },
            "future-secret-marker",
        ),
    ],
)
def test_history_detail_degrades_safely_on_malformed_or_future_provenance(
    client: TestClient,
    db_session: Session,
    dev_user_id: str,
    caplog,
    bad_provenance,
    leak_marker,
):
    sub = CodeSubmission(
        title="Corrupt Provenance Row", code=SAMPLE_CODE, user_id=dev_user_id
    )
    db_session.add(sub)
    db_session.flush()

    row = AnalysisResult(
        submission_id=sub.id,
        time_complexity="O(n)",
        space_complexity="O(1)",
        confidence="HIGH",
        complexity_reasoning="Linear loop.",
        statistics={"function_count": 1, "loop_count": 1},
        structure={"nodes": [], "edges": []},
        graph_data={"active_complexity": "O(n)", "growth_points": []},
        detected_patterns=["Single loop"],
        optimization_suggestions=[],
        comparison_snapshot=None,
        provenance=bad_provenance,
    )
    db_session.add(row)
    db_session.commit()

    with caplog.at_level(logging.WARNING, logger="app.api.routes.history"):
        detail_res = client.get(f"/api/history/{sub.id}")

    assert detail_res.status_code == 200
    data = detail_res.json()
    assert data["submission_id"] == sub.id
    assert data["title"] == "Corrupt Provenance Row"
    assert data["time_complexity"] == "O(n)"
    assert data["provenance"] is None

    # Raw malformed metadata / secrets must not leak in response or logs
    assert leak_marker not in detail_res.text
    assert leak_marker not in caplog.text
    assert sub.id in caplog.text

    # Stored database value must remain untouched (no silent DB overwrite)
    db_session.expire_all()
    persisted = db_session.query(AnalysisResult).filter(AnalysisResult.id == row.id).one()
    assert persisted.provenance == bad_provenance

    # Valid provenance on normal analysis records remains intact
    valid_res = client.post("/api/analyze", json={"title": "Valid Row", "code": SAMPLE_CODE})
    assert valid_res.status_code == 200
    valid_detail = client.get(f"/api/history/{valid_res.json()['submission_id']}")
    assert valid_detail.status_code == 200
    assert valid_detail.json()["provenance"] == valid_res.json()["provenance"]
