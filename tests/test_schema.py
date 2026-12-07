"""Tests for migration-only transactional LangGraph schema DDL and read-only probes."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any

import pytest

from langgraph_tenant_memory.schema import (
    APP_ROLE_DEFAULT,
    CHECKPOINT_MIGRATIONS_TABLE,
    REFERENCE_CHECKPOINT_MIGRATIONS,
    REFERENCE_STORE_MIGRATIONS,
    STORE_MIGRATIONS_TABLE,
    MigrationGuardError,
    SchemaProvisioningPolicy,
    apply_langgraph_migrations,
    grant_and_revoke_roles,
    schema_status,
    strip_concurrently,
)


class FakePostgresConnection:
    """In-memory transactional Postgres simulator for schema DDL and version probes."""

    def __init__(
        self,
        *,
        roles: set[str] | None = None,
        search_path: str = '"$user", public',
    ) -> None:
        self.roles = set(roles or set())
        self.search_path = search_path
        self.schemas: dict[str, dict[str, list[int]]] = {}
        self.statements: list[tuple[str, Any]] = []
        self.tx_depth = 0

    @contextmanager
    def transaction(self):
        self.tx_depth += 1
        saved_path = self.search_path
        saved_schemas = {
            s: {t: list(vs) for t, vs in tables.items()} for s, tables in self.schemas.items()
        }
        try:
            yield
        except BaseException:
            self.search_path = saved_path
            self.schemas = saved_schemas
            raise
        finally:
            self.tx_depth -= 1

    @contextmanager
    def cursor(self):
        yield _FakePostgresCursor(self)


class _FakePostgresCursor:
    def __init__(self, conn: FakePostgresConnection) -> None:
        self._conn = conn
        self._row: Any = None

    def _active_schema(self) -> str:
        return self._conn.search_path.strip().strip('"')

    def execute(self, sql: str, params: Any = None) -> None:
        self._conn.statements.append((sql, params))
        self._row = None
        stripped = sql.strip()

        if stripped == "SELECT current_setting('search_path')":
            self._row = (self._conn.search_path,)
        elif stripped.startswith("SELECT set_config('search_path'"):
            self._conn.search_path = str(params[0])
            self._row = (self._conn.search_path,)
        elif stripped.startswith("CREATE SCHEMA IF NOT EXISTS"):
            schema = stripped.split()[-1].strip('"')
            self._conn.schemas.setdefault(schema, {})
        elif stripped.startswith("SELECT to_regclass("):
            schema, table = str(params[0]).split(".", 1)
            exists = table in self._conn.schemas.get(schema, {})
            self._row = (f"{schema}.{table}",) if exists else (None,)
        elif stripped.startswith("SELECT max(v) FROM "):
            target = stripped.removeprefix("SELECT max(v) FROM ").strip()
            schema_part, table_part = target.split(".", 1)
            schema = schema_part.strip('"')
            table = table_part.strip('"')
            versions = self._conn.schemas.get(schema, {}).get(table, [])
            self._row = (max(versions),) if versions else (None,)
        elif stripped.startswith("CREATE TABLE IF NOT EXISTS "):
            rest = stripped.removeprefix("CREATE TABLE IF NOT EXISTS ")
            table = rest.split()[0].split("(")[0].strip('"')
            self._conn.schemas.setdefault(self._active_schema(), {}).setdefault(table, [])
        elif stripped.startswith("INSERT INTO "):
            table = stripped.split()[2].strip('"')
            self._conn.schemas.setdefault(self._active_schema(), {}).setdefault(table, []).append(
                int(params[0])
            )
        elif "FROM pg_roles WHERE rolname" in stripped:
            self._row = (1,) if params and params[0] in self._conn.roles else None
        elif "CONCURRENTLY" in stripped.upper() and self._conn.tx_depth > 0:
            raise RuntimeError("CREATE INDEX CONCURRENTLY cannot run inside a transaction block")

    def fetchone(self) -> Any:
        return self._row


def test_strip_concurrently_removes_keyword_from_reference_statements() -> None:
    statements = [*REFERENCE_CHECKPOINT_MIGRATIONS, *REFERENCE_STORE_MIGRATIONS]
    assert any("CONCURRENTLY" in s for s in statements)
    for stmt in statements:
        assert "CONCURRENTLY" not in strip_concurrently(stmt).upper()
    assert (
        strip_concurrently("CREATE INDEX CONCURRENTLY IF NOT EXISTS idx ON t(c);")
        == "CREATE INDEX IF NOT EXISTS idx ON t(c);"
    )


@pytest.mark.parametrize("bad_schema", ["", "Langgraph", 'x"; DROP SCHEMA public; --', "a-b"])
def test_unsafe_schema_identifiers_are_refused(bad_schema: str) -> None:
    conn = FakePostgresConnection()
    with pytest.raises(ValueError):
        schema_status(conn, schema=bad_schema)
    with pytest.raises(ValueError):
        apply_langgraph_migrations(conn, schema=bad_schema)


def test_non_migrator_connection_is_refused_fail_closed() -> None:
    conn = FakePostgresConnection()
    with pytest.raises(MigrationGuardError):
        apply_langgraph_migrations(conn, is_migrator=False)
    assert conn.schemas == {}


def test_apply_is_idempotent_restores_search_path_and_updates_status() -> None:
    conn = FakePostgresConnection(
        roles={APP_ROLE_DEFAULT, "anon", "authenticated"},
        search_path='"$user", public',
    )
    before = schema_status(conn)
    assert before.provisioned is False
    assert before.stale is False

    first = apply_langgraph_migrations(conn)
    assert first.checkpoint == tuple(range(len(REFERENCE_CHECKPOINT_MIGRATIONS)))
    assert first.store == tuple(range(len(REFERENCE_STORE_MIGRATIONS)))
    # Caller's search_path is restored after transaction.
    assert conn.search_path == '"$user", public'
    assert "public" not in conn.schemas

    after = schema_status(conn)
    assert after.provisioned is True
    assert after.stale is False
    assert after.as_tuple() == (True, False)

    # Re-running is a no-op.
    second = apply_langgraph_migrations(conn)
    assert second.checkpoint == ()
    assert second.store == ()


def test_stale_schema_is_detected_and_brought_current_incrementally() -> None:
    conn = FakePostgresConnection()
    apply_langgraph_migrations(conn)
    last_v = len(REFERENCE_CHECKPOINT_MIGRATIONS) - 1
    conn.schemas["langgraph"][CHECKPOINT_MIGRATIONS_TABLE].remove(last_v)

    st = schema_status(conn)
    assert st.provisioned is True
    assert st.stale is True

    applied = apply_langgraph_migrations(conn)
    assert applied.checkpoint == (last_v,)
    assert applied.store == ()
    assert schema_status(conn).as_tuple() == (True, False)


def test_empty_migrations_table_reports_not_provisioned() -> None:
    conn = FakePostgresConnection()
    apply_langgraph_migrations(conn)
    conn.schemas["langgraph"][STORE_MIGRATIONS_TABLE].clear()

    st = schema_status(conn)
    assert st.provisioned is False
    assert st.stale is False


@pytest.mark.parametrize(
    "roles",
    [set(), {"app_runtime"}, {"app_runtime", "anon", "authenticated"}],
)
def test_grants_are_dml_only_and_conditional_on_role_existence(roles: set[str]) -> None:
    conn = FakePostgresConnection(roles=roles)
    with conn.cursor() as cur:
        grant_and_revoke_roles(cur, "langgraph", SchemaProvisioningPolicy(app_role="app_runtime"))

    ddl = [sql for sql, _ in conn.statements if "pg_roles" not in sql]
    has_app_grant = any("TO app_runtime" in s for s in ddl)
    assert has_app_grant is ("app_runtime" in roles)
    if "app_runtime" in roles:
        assert 'GRANT USAGE ON SCHEMA "langgraph" TO app_runtime' in ddl
        assert any(s.startswith("ALTER DEFAULT PRIVILEGES") for s in ddl)
        assert not any(
            "TRUNCATE" in s or "ALL PRIVILEGES" in s or "CREATE" in s
            for s in ddl
            if "TO app_runtime" in s
        )
    for role in ("anon", "authenticated"):
        revoked = any(s.endswith(f"FROM {role}") for s in ddl)
        assert revoked is (role in roles)
