"""Exercise the PostgreSQL migration chain using a dedicated empty CI database."""

import os
from datetime import datetime, timezone
from pathlib import Path

from alembic import command
from alembic.config import Config
from alembic.script import ScriptDirectory
from sqlalchemy import MetaData, Table, create_engine, inspect, select, text
from sqlalchemy.engine import make_url

INITIAL_REVISION = "c79742664bb5"
STAMP = datetime(2026, 1, 1, 12, tzinfo=timezone.utc)

# Only historical columns are seeded. Current ORM models include fields that
# did not yet exist at the initial migration revision.
RECORDS = {
    "users": {
        "id": "fixture-user",
        "email": "migration-fixture@example.invalid",
        "created_at": STAMP,
    },
    "projects": {
        "id": "fixture-project",
        "user_id": "fixture-user",
        "name": "Migration fixture",
        "description": "Preserve this project through schema upgrades",
        "created_at": STAMP,
        "updated_at": STAMP,
    },
    "code_submissions": {
        "id": "fixture-submission",
        "project_id": "fixture-project",
        "title": "Fixture submission",
        "code": "for i in range(n):\n    pass\n",
        "created_at": STAMP,
    },
    "analysis_results": {
        "id": "fixture-result",
        "submission_id": "fixture-submission",
        "time_complexity": "O(n)",
        "space_complexity": "O(1)",
        "confidence": "high",
        "complexity_reasoning": "Single loop",
        "statistics": {"loops": 1},
        "structure": {"functions": []},
        "graph_data": {"nodes": [], "edges": []},
        "detected_patterns": ["loop"],
        "optimization_suggestions": [],
        "created_at": STAMP,
    },
}


def verify_upgrade() -> None:
    """Migrate an empty test database, seed data, upgrade, and compare."""
    url = make_url(os.environ["DATABASE_URL"])
    if (
        url.get_backend_name() != "postgresql"
        or url.host not in {"localhost", "127.0.0.1", "::1"}
        or url.database != "migration_upgrade_test"
    ):
        raise RuntimeError("Use a dedicated local PostgreSQL migration_upgrade_test database.")

    config = Config(str(Path(__file__).resolve().parents[1] / "alembic.ini"))
    expected_head = ScriptDirectory.from_config(config).get_current_head()
    engine = create_engine(url)
    try:
        # Refuse non-empty databases rather than resetting or downgrading them.
        with engine.connect() as connection:
            if inspect(connection).get_table_names(schema="public"):
                raise RuntimeError("Upgrade verification requires an empty public schema.")

        command.upgrade(config, INITIAL_REVISION)
        metadata = MetaData()
        with engine.begin() as connection:
            assert connection.execute(text("SELECT version_num FROM alembic_version")).scalar_one() == INITIAL_REVISION
            for name, record in RECORDS.items():
                table = Table(name, metadata, autoload_with=connection)
                connection.execute(table.insert().values(**record))

        command.upgrade(config, "head")
        # Reflect again; the schema now contains the newly added columns.
        metadata = MetaData()
        with engine.connect() as connection:
            revision = connection.execute(text("SELECT version_num FROM alembic_version")).scalar_one()
            assert revision == expected_head, (revision, expected_head)

            for name, expected in RECORDS.items():
                table = Table(name, metadata, autoload_with=connection)
                rows = connection.execute(
                    select(*(table.c[column] for column in expected))
                ).mappings().all()
                # Compare every historical field, including IDs/FKs and JSON.
                assert rows == [expected], f"{name} records changed: {rows!r}"

            users = Table("users", metadata, autoload_with=connection)
            submission = Table("code_submissions", metadata, autoload_with=connection)
            result = Table("analysis_results", metadata, autoload_with=connection)
            # New ownership and identity fields must not silently reassign old rows.
            assert connection.execute(select(users.c.issuer, users.c.subject)).one() == (None, None)
            assert connection.execute(select(submission.c.user_id)).scalar_one() is None
            assert connection.execute(
                select(result.c.comparison_snapshot, result.c.provenance, result.c.analysis_snapshot)
            ).one() == (None, None, None)
            comparison_column = connection.execute(text("""
                SELECT data_type, is_nullable
                FROM information_schema.columns
                WHERE table_schema = 'public'
                  AND table_name = 'analysis_results'
                  AND column_name = 'comparison_snapshot'
            """)).one()
            assert comparison_column == ("json", "YES"), comparison_column

            for table, column, target in (
                ("projects", "user_id", "users"),
                ("code_submissions", "project_id", "projects"),
                ("analysis_results", "submission_id", "code_submissions"),
            ):
                foreign_keys = inspect(connection).get_foreign_keys(table)
                assert any(
                    key["constrained_columns"] == [column]
                    and key["referred_table"] == target
                    and key["referred_columns"] == ["id"]
                    for key in foreign_keys
                ), f"{table}.{column} foreign key missing"

        print(f"Verified records, relationships, and nullable comparison snapshot through {revision}")
    finally:
        engine.dispose()


if __name__ == "__main__":
    verify_upgrade()
