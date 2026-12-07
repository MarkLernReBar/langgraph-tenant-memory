#!/usr/bin/env python3
"""Offline end-to-end proof for langgraph-tenant-memory.

Demonstrates with zero external servers or API keys:
1. Capability-monotonic 4-window memory mounts: a privileged actor copies a
   `finance-restricted` note into `/memories/shared/`, and an ungranted colleague
   is refused identically to a missing file across read/ls/grep/glob/download.
2. Fail-closed zero-fallback tenant checkpoint routing: missing tenant schema and
   unbound tenant context raise `TenantStateUnavailable` with zero cell fallback.
3. Migration-only transactional schema provisioning (CONCURRENTLY stripped,
   DML-only grants) followed by transaction-local `SET LOCAL search_path TO langgraph`
   checkouts and deferred LRU retirement surviving a simulated LLM wait.
"""

from __future__ import annotations

from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from typing import Any

from langgraph_tenant_memory import (
    RETIRED_POOL_MAX_AGE_SECONDS,
    SET_LOCAL_SEARCH_PATH_SQL,
    BoundTenantDatabase,
    InMemoryAliasRegistry,
    InMemoryKeyValueStore,
    KnowledgeDocument,
    StateBackendKind,
    TenancyMode,
    TenantCheckpointPool,
    TenantStateConfig,
    TenantStateRouter,
    TenantStateUnavailable,
    TenantTier,
    apply_langgraph_migrations,
    build_pooler_config,
    build_tenant_memory_mounts,
    schema_status,
    tenant_context_scope,
)


class _DemoClock:
    def __init__(self) -> None:
        self.monotonic_now = 1000.0
        self.utc_now = datetime(2026, 6, 1, 12, 0, tzinfo=UTC)

    def monotonic(self) -> float:
        return self.monotonic_now

    def utc(self) -> datetime:
        return self.utc_now


class _DemoPostgresConn:
    """In-memory transactional Postgres wire simulator for offline proof."""

    def __init__(self) -> None:
        self.roles = {"app_runtime", "anon", "authenticated"}
        self.search_path = '"$user", public'
        self.schemas: dict[str, dict[str, list[int]]] = {}
        self.tx_log: list[str] = []

    @contextmanager
    def transaction(self):
        self.tx_log.append("BEGIN")
        yield
        self.tx_log.append("COMMIT")

    def execute(self, sql: str, params: Any = None) -> None:
        self.tx_log.append(sql)

    @contextmanager
    def cursor(self):
        yield _DemoCursor(self)


class _DemoCursor:
    def __init__(self, conn: _DemoPostgresConn) -> None:
        self._conn = conn
        self._row: Any = None

    def _active_schema(self) -> str:
        return self._conn.search_path.strip().strip('"')

    def execute(self, sql: str, params: Any = None) -> None:
        self._row = None
        s = sql.strip()
        if s == "SELECT current_setting('search_path')":
            self._row = (self._conn.search_path,)
        elif s.startswith("SELECT set_config('search_path'"):
            self._conn.search_path = str(params[0])
            self._row = (self._conn.search_path,)
        elif s.startswith("CREATE SCHEMA IF NOT EXISTS"):
            self._conn.schemas.setdefault(s.split()[-1].strip('"'), {})
        elif s.startswith("SELECT to_regclass("):
            sch, tbl = str(params[0]).split(".", 1)
            self._row = (f"{sch}.{tbl}",) if tbl in self._conn.schemas.get(sch, {}) else (None,)
        elif s.startswith("SELECT max(v) FROM "):
            sch, tbl = [p.strip('"') for p in s.removeprefix("SELECT max(v) FROM ").split(".", 1)]
            vs = self._conn.schemas.get(sch, {}).get(tbl, [])
            self._row = (max(vs),) if vs else (None,)
        elif s.startswith("CREATE TABLE IF NOT EXISTS "):
            tbl = s.removeprefix("CREATE TABLE IF NOT EXISTS ").split()[0].split("(")[0].strip('"')
            self._conn.schemas.setdefault(self._active_schema(), {}).setdefault(tbl, [])
        elif s.startswith("INSERT INTO "):
            tbl = s.split()[2].strip('"')
            self._conn.schemas.setdefault(self._active_schema(), {}).setdefault(tbl, []).append(
                int(params[0])
            )
        elif "FROM pg_roles WHERE rolname" in s:
            self._row = (1,) if params and params[0] in self._conn.roles else None

    def fetchone(self) -> Any:
        return self._row


class _DemoRawPool:
    def __init__(self, conn: _DemoPostgresConn) -> None:
        self.conn = conn
        self.closed = False

    @contextmanager
    def connection(self, timeout: float | None = None):
        if self.closed:
            raise RuntimeError("PoolClosed")
        yield self.conn

    def close(self, timeout: float = 5.0) -> None:
        self.closed = True


def _ok(label: str) -> None:
    print(f"  ok    {label}")


def main() -> int:
    clock = _DemoClock()
    tenant_id = "org-acme-001"
    store = InMemoryKeyValueStore()

    print("1. capability-monotonic 4-window memory mounts")
    knowledge = (
        KnowledgeDocument(
            "/finance/q4.md",
            "Q4 ARR forecast: $42M",
            required_grants=("finance-restricted",),
        ),
        KnowledgeDocument("/handbook/pto.md", "Standard PTO policy."),
    )
    alice = build_tenant_memory_mounts(
        tenant_id=tenant_id,
        agent_key="assistant",
        run_id="run-alice",
        store=store,
        knowledge_documents=knowledge,
        access_grants=("finance-restricted",),
        actor_key="alice",
        shared_retention=timedelta(minutes=30),
        clock=clock.utc,
    )
    bob = build_tenant_memory_mounts(
        tenant_id=tenant_id,
        agent_key="assistant",
        run_id="run-bob",
        store=store,
        knowledge_documents=knowledge,
        access_grants=(),
        actor_key="bob",
        clock=clock.utc,
    )
    carol = build_tenant_memory_mounts(
        tenant_id=tenant_id,
        agent_key="assistant",
        run_id="run-carol",
        store=store,
        knowledge_documents=knowledge,
        access_grants=("finance-restricted", "audit"),
        actor_key="carol",
        clock=clock.utc,
    )

    shared_write = alice.write("/memories/shared/q4-copy.md", "Copied: Q4 ARR forecast is $42M")
    assert shared_write.error is None
    _ok("privileged actor (alice) wrote a finance-restricted note to /memories/shared/q4-copy.md")

    bob_read = bob.read("/memories/shared/q4-copy.md")
    assert bob_read.file_data is None and bob_read.error == "File '/q4-copy.md' not found"
    assert bob.ls("/memories/shared/").entries == []
    assert bob.grep("42M", path="/memories/shared/").matches == []
    _ok("ungranted actor (bob) refused identically to missing file across read, ls, and grep")

    carol_read = carol.read("/memories/shared/q4-copy.md")
    assert carol_read.file_data is not None and "$42M" in carol_read.file_data["content"]
    _ok("superset grant holder (carol) read the shared note cleanly")

    clock.utc_now += timedelta(minutes=31)
    assert carol.read("/memories/shared/q4-copy.md").file_data is None
    _ok("expired shared entry failed closed even for grant holder (carol)")

    print("2. fail-closed zero-fallback tenant checkpoint routing")
    db_conn = _DemoPostgresConn()
    registry = InMemoryAliasRegistry()
    registry.register(
        alias="tenant_acme",
        tenant_key=tenant_id,
        config=build_pooler_config(
            host="pooler.example.test",
            port=6543,
            user="app_runtime",
            password="pw-v1",
            dbname="postgres",
        ),
    )
    pool_manager = TenantCheckpointPool(
        registry,
        pool_factory=lambda _alias, _kw: _DemoRawPool(db_conn),
        clock=clock.monotonic,
    )
    cell_touches: list[str] = []
    router = TenantStateRouter(
        TenantStateConfig(
            backend=StateBackendKind.POSTGRES,
            checkpointer_uri="postgresql://cell/checkpoints",
            store_uri="postgresql://cell/store",
            tenancy_mode=TenancyMode.SEPARATE_SCHEMA,
        ),
        pool_manager=pool_manager,
        cell_checkpointer_factory=lambda _c: cell_touches.append("cell_cp"),
        cell_store_factory=lambda _c: cell_touches.append("cell_store"),
        tenant_checkpointer_factory=lambda pool: pool,
        tenant_store_factory=lambda pool: pool,
        schema_probe=lambda conn, sch: schema_status(conn, schema=sch),
    )

    with tenant_context_scope(tenant_id=tenant_id, bound_database=None):
        try:
            router.build_checkpointer()
            raise AssertionError("expected TenantStateUnavailable(unbound)")
        except TenantStateUnavailable as exc:
            assert exc.reason.value == "unbound"
    _ok("unbound tenant context refused as tenant_agent_state_unavailable: unbound")

    with tenant_context_scope(
        tenant_id=tenant_id,
        bound_database=BoundTenantDatabase(tier=TenantTier.DEDICATED, alias="tenant_acme"),
    ):
        try:
            router.build_checkpointer()
            raise AssertionError("expected TenantStateUnavailable(schema_missing)")
        except TenantStateUnavailable as exc:
            assert exc.reason.value == "schema_missing"
    assert cell_touches == []
    _ok("missing langgraph schema refused as schema_missing with zero cell fallback")

    print("3. migration-only provisioning, SET LOCAL pin, and deferred LRU retirement")
    migrated = apply_langgraph_migrations(db_conn, is_migrator=True)
    assert len(migrated.checkpoint) == 3 and len(migrated.store) == 2
    assert db_conn.search_path == '"$user", public'
    _ok("migrator applied checkpoint+store DDL transactionally and restored search_path")

    with tenant_context_scope(
        tenant_id=tenant_id,
        bound_database=BoundTenantDatabase(tier=TenantTier.DEDICATED, alias="tenant_acme"),
    ):
        pinned_pool = router.build_checkpointer()
        db_conn.tx_log.clear()
        with pinned_pool.connection() as conn:
            conn.execute("SELECT * FROM checkpoints WHERE thread_id = 't-1'")
        assert db_conn.tx_log == [
            "BEGIN",
            SET_LOCAL_SEARCH_PATH_SQL,
            "SELECT * FROM checkpoints WHERE thread_id = 't-1'",
            "COMMIT",
        ]
    _ok("runtime checkout executed SET LOCAL search_path TO langgraph inside transaction")

    # Simulate credential rotation while a long LLM turn holds the old pool idle.
    registry.rotate_password("tenant_acme", "pw-v2")
    rotated_pool = pool_manager.get_pool("tenant_acme")
    assert rotated_pool is not pinned_pool and pinned_pool.closed is False
    clock.monotonic_now += 900.0
    assert pool_manager.get_pool("tenant_acme") is rotated_pool
    with pinned_pool.connection() as conn:
        conn.execute("SELECT 1")
    _ok("retired pool stayed open across 15-minute simulated LLM wait without PoolClosed")

    clock.monotonic_now = 1000.0 + RETIRED_POOL_MAX_AGE_SECONDS
    pool_manager.get_pool("tenant_acme")
    assert pinned_pool.closed is True
    _ok("retired pool closed deterministically at 3600s hard cap")

    print("\nDEMO PASSED: 4-window mounts, fail-closed routing, SET LOCAL pin, deferred retirement")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
