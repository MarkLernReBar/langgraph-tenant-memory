"""Tests for fail-closed zero-fallback per-tenant checkpoint and store routing."""

from __future__ import annotations

from contextlib import contextmanager
from datetime import UTC, datetime, timedelta
from types import SimpleNamespace
from typing import Any

import pytest

from langgraph_tenant_memory.pool import (
    AgentStateAliasRefused,
    InMemoryAliasRegistry,
    SearchPathPinnedPool,
    TenantCheckpointPool,
    build_pooler_config,
)
from langgraph_tenant_memory.routing import (
    TENANT_STATE_UNAVAILABLE_LABEL,
    AgentStateTargetKind,
    BoundTenantDatabase,
    DurableStoreRequired,
    StateBackendKind,
    TenancyMode,
    TenantStateConfig,
    TenantStateRouter,
    TenantStateUnavailable,
    TenantStateUnavailableReason,
    TenantTier,
    current_tenant_id,
    require_durable_memory_store,
    resolve_agent_state_target,
    run_organization_scope,
    sweep_resolved_cell_checkpoints,
    tenant_context_scope,
    validate_state_config,
)
from langgraph_tenant_memory.store import InMemoryKeyValueStore

DEDICATED_ORG = "5d0f3c1e-8a7b-4c2d-9e6f-0a1b2c3d4e5f"
OTHER_ORG = "7e1a2b3c-4d5e-4f60-8a9b-0c1d2e3f4a5b"


class FakeConn:
    def __init__(self, *, dead: bool = False) -> None:
        self.closed = False
        self.broken = False
        self.dead = dead
        self.pings = 0

    @contextmanager
    def transaction(self):
        yield

    def execute(self, sql: str, params: Any = None) -> None:
        if sql == "SELECT 1":
            self.pings += 1
            if self.dead:
                raise ConnectionError("server terminated connection")


class FakeRawPool:
    def __init__(self, alias: str) -> None:
        self.alias = alias
        self.closed = False
        self.conn = FakeConn()

    @contextmanager
    def connection(self, timeout: float | None = None):
        yield self.conn

    def close(self, timeout: float = 5.0) -> None:
        self.closed = True


class FakeSaver:
    def __init__(self, pool: SearchPathPinnedPool) -> None:
        self.pool = pool

    def setup(self) -> None:
        raise AssertionError("setup() must never run on the dedicated tenant path")


class FakeStore:
    def __init__(self, pool: SearchPathPinnedPool) -> None:
        self.pool = pool

    def setup(self) -> None:
        raise AssertionError("setup() must never run on the dedicated tenant path")


def _separate_config(**overrides: Any) -> TenantStateConfig:
    defaults: dict[str, Any] = {
        "backend": StateBackendKind.POSTGRES,
        "checkpointer_uri": "postgresql://cell/checkpoints",
        "store_uri": "postgresql://cell/store",
        "tenancy_mode": TenancyMode.SEPARATE_SCHEMA,
        "tenant_db_routing_enabled": True,
    }
    defaults.update(overrides)
    return TenantStateConfig(**defaults)


def _pool_manager(*aliases: str) -> tuple[InMemoryAliasRegistry, TenantCheckpointPool]:
    reg = InMemoryAliasRegistry()
    for alias in aliases:
        reg.register(
            alias=alias,
            tenant_key=f"org:{alias}",
            config=build_pooler_config(
                host=f"{alias}.db.example.test",
                user="app_runtime",
                password="pw1",
                dbname="postgres",
            ),
        )
    manager = TenantCheckpointPool(reg, pool_factory=lambda a, _kw: FakeRawPool(a))
    return reg, manager


def test_target_resolution_matrix() -> None:
    # Routing off -> always CELL.
    with tenant_context_scope(
        tenant_id=DEDICATED_ORG,
        bound_database=BoundTenantDatabase(tier=TenantTier.DEDICATED, alias="tenant_d"),
    ):
        assert resolve_agent_state_target(routing_enabled=False).kind is AgentStateTargetKind.CELL

    # No org, no bind -> CELL.
    with tenant_context_scope(tenant_id=None, bound_database=None):
        assert resolve_agent_state_target().kind is AgentStateTargetKind.CELL

    # Org set, no bind -> UNBOUND.
    with tenant_context_scope(tenant_id=DEDICATED_ORG, bound_database=None):
        assert resolve_agent_state_target().kind is AgentStateTargetKind.UNBOUND

    # Shared tier (with or without shard alias) -> CELL.
    for shard in (None, "tenant_shard_1"):
        with tenant_context_scope(
            tenant_id=OTHER_ORG,
            bound_database=BoundTenantDatabase(tier=TenantTier.SHARED, alias=shard),
        ):
            assert resolve_agent_state_target().kind is AgentStateTargetKind.CELL

    # Dedicated with alias -> TENANT_ALIAS.
    with tenant_context_scope(
        tenant_id=DEDICATED_ORG,
        bound_database=BoundTenantDatabase(tier=TenantTier.DEDICATED, alias="tenant_d"),
    ):
        target = resolve_agent_state_target()
        assert target.kind is AgentStateTargetKind.TENANT_ALIAS
        assert target.alias == "tenant_d"

    # Dedicated with no alias -> raises TenantStateUnavailable(unbound).
    with tenant_context_scope(
        tenant_id=DEDICATED_ORG,
        bound_database=BoundTenantDatabase(tier=TenantTier.DEDICATED, alias=None),
    ):
        with pytest.raises(TenantStateUnavailable) as exc:
            resolve_agent_state_target()
        assert exc.value.reason is TenantStateUnavailableReason.UNBOUND

    # Dedicated bind without ambient org still follows the bind.
    with tenant_context_scope(
        tenant_id=None,
        bound_database=BoundTenantDatabase(tier=TenantTier.DEDICATED, alias="tenant_d"),
    ):
        target = resolve_agent_state_target()
        assert target.kind is AgentStateTargetKind.TENANT_ALIAS
        assert target.alias == "tenant_d"


def test_dedicated_tenant_routes_to_own_pool_and_never_touches_cell() -> None:
    _reg, pool_manager = _pool_manager("tenant_d")
    cell_touched: list[str] = []
    probe_calls = 0

    def probe(_conn: Any, _schema: str) -> tuple[bool, bool]:
        nonlocal probe_calls
        probe_calls += 1
        return (True, False)

    router = TenantStateRouter(
        _separate_config(),
        pool_manager=pool_manager,
        cell_checkpointer_factory=lambda _c: cell_touched.append("cp"),
        cell_store_factory=lambda _c: cell_touched.append("store"),
        tenant_checkpointer_factory=FakeSaver,
        tenant_store_factory=FakeStore,
        schema_probe=probe,
    )

    with tenant_context_scope(
        tenant_id=DEDICATED_ORG,
        bound_database=BoundTenantDatabase(tier=TenantTier.DEDICATED, alias="tenant_d"),
    ):
        saver = router.build_checkpointer()
        store = router.build_store()
        # Positive probe cached for the pool object.
        router.build_checkpointer()

    assert isinstance(saver, FakeSaver)
    assert isinstance(store, FakeStore)
    assert saver.pool is store.pool
    assert probe_calls == 1
    assert cell_touched == []


def test_credential_rotation_re_probes_schema_for_new_pool() -> None:
    reg, pool_manager = _pool_manager("tenant_d")
    probe_calls = 0

    def probe(_conn: Any, _schema: str) -> tuple[bool, bool]:
        nonlocal probe_calls
        probe_calls += 1
        return (True, False)

    router = TenantStateRouter(
        _separate_config(),
        pool_manager=pool_manager,
        tenant_checkpointer_factory=FakeSaver,
        tenant_store_factory=FakeStore,
        schema_probe=probe,
    )

    with tenant_context_scope(
        tenant_id=DEDICATED_ORG,
        bound_database=BoundTenantDatabase(tier=TenantTier.DEDICATED, alias="tenant_d"),
    ):
        router.build_checkpointer()
        assert probe_calls == 1
        reg.rotate_password("tenant_d", "pw2")
        router.build_store()
        assert probe_calls == 2


@pytest.mark.parametrize(
    ("probe_result", "expected_reason"),
    [
        ((False, False), TenantStateUnavailableReason.SCHEMA_MISSING),
        ((True, True), TenantStateUnavailableReason.SCHEMA_STALE),
    ],
)
def test_missing_or_stale_schema_refuses_zero_fallback_and_is_not_cached(
    probe_result: tuple[bool, bool],
    expected_reason: TenantStateUnavailableReason,
) -> None:
    _reg, pool_manager = _pool_manager("tenant_d")
    cell_touched: list[str] = []
    probe_calls = 0

    def probe(_conn: Any, _schema: str) -> tuple[bool, bool]:
        nonlocal probe_calls
        probe_calls += 1
        return probe_result

    router = TenantStateRouter(
        _separate_config(),
        pool_manager=pool_manager,
        cell_checkpointer_factory=lambda _c: cell_touched.append("cp"),
        cell_store_factory=lambda _c: cell_touched.append("store"),
        tenant_checkpointer_factory=FakeSaver,
        tenant_store_factory=FakeStore,
        schema_probe=probe,
    )

    with tenant_context_scope(
        tenant_id=DEDICATED_ORG,
        bound_database=BoundTenantDatabase(tier=TenantTier.DEDICATED, alias="tenant_d"),
    ):
        with pytest.raises(TenantStateUnavailable) as first:
            router.build_store()
        with pytest.raises(TenantStateUnavailable):
            router.build_checkpointer()
        with pytest.raises(TenantStateUnavailable):
            router.build_store()

    assert first.value.reason is expected_reason
    assert first.value.label == TENANT_STATE_UNAVAILABLE_LABEL
    assert probe_calls == 3
    assert not router.store_setup_recently_failed(tenant_alias="tenant_d")
    assert cell_touched == []


def test_org_without_bind_refuses_unbound_zero_fallback() -> None:
    cell_touched: list[str] = []
    router = TenantStateRouter(
        _separate_config(),
        cell_checkpointer_factory=lambda _c: cell_touched.append("cp"),
        cell_store_factory=lambda _c: cell_touched.append("store"),
    )

    with tenant_context_scope(tenant_id=DEDICATED_ORG, bound_database=None):
        with pytest.raises(TenantStateUnavailable) as cp_exc:
            router.build_checkpointer()
        with pytest.raises(TenantStateUnavailable) as st_exc:
            router.build_store()

    assert cp_exc.value.reason is TenantStateUnavailableReason.UNBOUND
    assert st_exc.value.reason is TenantStateUnavailableReason.UNBOUND
    assert cell_touched == []


def test_run_organization_scope_refuses_ambient_org_mismatch() -> None:
    _reg, pool_manager = _pool_manager("tenant_other")
    config = _separate_config()
    router = TenantStateRouter(
        config,
        pool_manager=pool_manager,
        tenant_checkpointer_factory=FakeSaver,
        tenant_store_factory=FakeStore,
        schema_probe=lambda _c, _s: (True, False),
    )

    with tenant_context_scope(
        tenant_id=OTHER_ORG,
        bound_database=BoundTenantDatabase(tier=TenantTier.DEDICATED, alias="tenant_other"),
    ):
        with run_organization_scope(DEDICATED_ORG, config=config):
            with pytest.raises(TenantStateUnavailable) as exc:
                router.build_store()
            assert exc.value.reason is TenantStateUnavailableReason.UNBOUND
        # Outside mismatched scope, ambient org resolves normally again.
        assert router.build_store().pool.name == "agent_state:tenant_other"

    # When no ambient org is set, run_organization_scope binds the run org.
    with tenant_context_scope(tenant_id=None, bound_database=None):
        with run_organization_scope(DEDICATED_ORG, config=config):
            assert current_tenant_id() == DEDICATED_ORG
        assert current_tenant_id() is None


def test_non_refusal_tenant_store_fault_degrades_per_tenant_without_disabling_cell() -> None:
    empty_reg = InMemoryAliasRegistry()
    pool_manager = TenantCheckpointPool(empty_reg, pool_factory=lambda a, _kw: FakeRawPool(a))
    cell_store = object()
    router = TenantStateRouter(
        _separate_config(),
        pool_manager=pool_manager,
        cell_store_factory=lambda _c: cell_store,
        tenant_store_factory=FakeStore,
    )

    with tenant_context_scope(
        tenant_id=DEDICATED_ORG,
        bound_database=BoundTenantDatabase(tier=TenantTier.DEDICATED, alias="unregistered"),
    ):
        assert router.build_store() is None
        assert router.store_setup_recently_failed(tenant_alias="unregistered")
        assert not router.store_setup_recently_failed()
        # Checkpointer still raises the underlying error instead of swallowing.
        with pytest.raises(AgentStateAliasRefused):
            router.build_checkpointer()

    # Cell store remains unaffected.
    with tenant_context_scope(tenant_id=None, bound_database=None):
        assert router.build_store() is cell_store


def test_cell_resource_pings_and_rebuilds_server_terminated_connection() -> None:
    created: list[Any] = []
    exits: list[int] = []

    def cell_factory(_cfg: TenantStateConfig) -> Any:
        idx = len(created)
        conn = FakeConn(dead=(idx == 0))
        resource = SimpleNamespace(conn=conn, idx=idx, setup=lambda: None)

        class Ctx:
            def __enter__(self) -> Any:
                created.append(resource)
                return resource

            def __exit__(self, *args: Any) -> bool:
                exits.append(idx)
                return False

        return Ctx()

    router = TenantStateRouter(
        _separate_config(tenancy_mode=TenancyMode.THREAD_CONFIG),
        cell_checkpointer_factory=cell_factory,
    )

    first = router.build_checkpointer()
    assert first.idx == 0
    # Second call pings conn 0 -> fails -> closes ctx 0 and builds conn 1.
    second = router.build_checkpointer()
    assert second.idx == 1
    assert exits == [0]
    # Third call pings conn 1 -> succeeds -> reuses conn 1.
    assert router.build_checkpointer() is second
    assert second.conn.pings == 1


def test_validate_state_config_and_durable_store_gate() -> None:
    bad_mode = validate_state_config(
        TenantStateConfig(backend=StateBackendKind.MEMORY, tenancy_mode=TenancyMode.SEPARATE_SCHEMA)
    )
    assert bad_mode.ok is False
    assert any("separate_schema requires backend=postgres" in issue for issue in bad_mode.issues)

    good = validate_state_config(_separate_config())
    assert good.ok is True
    assert good.durable is True

    with pytest.raises(DurableStoreRequired):
        require_durable_memory_store(None)
    with pytest.raises(DurableStoreRequired):
        require_durable_memory_store(InMemoryKeyValueStore())
    durable = object()
    assert require_durable_memory_store(durable) is durable


def test_sweep_is_cell_only_and_deletes_only_old_resolved_threads() -> None:
    now = datetime(2026, 8, 1, 12, 0, tzinfo=UTC)
    deleted: list[str] = []

    checkpoints = [
        SimpleNamespace(
            config={"configurable": {"thread_id": "old-resolved"}},
            metadata={"status": "resolved", "resolved_at": (now - timedelta(days=45)).isoformat()},
        ),
        SimpleNamespace(
            config={"configurable": {"thread_id": "recent-resolved"}},
            metadata={"status": "resolved", "resolved_at": (now - timedelta(days=5)).isoformat()},
        ),
        SimpleNamespace(
            config={"configurable": {"thread_id": "old-active"}},
            metadata={"status": "active", "created_at": (now - timedelta(days=45)).isoformat()},
        ),
    ]

    class FakeCellCheckpointer:
        def list(self, _cfg: Any, *, limit: int = 1000) -> list[Any]:
            return checkpoints[:limit]

        def delete_thread(self, thread_id: str) -> None:
            deleted.append(thread_id)

    router = TenantStateRouter(
        _separate_config(),
        cell_checkpointer_factory=lambda _c: FakeCellCheckpointer(),
    )

    # Even inside a dedicated tenant bind, sweep targets the cell checkpointer only.
    with tenant_context_scope(
        tenant_id=DEDICATED_ORG,
        bound_database=BoundTenantDatabase(tier=TenantTier.DEDICATED, alias="tenant_d"),
    ):
        dry = sweep_resolved_cell_checkpoints(router, older_than_days=30, now=now, dry_run=True)
        assert dry.deleted == 1
        assert dry.deleted_threads == ("old-resolved",)
        assert deleted == []

        live = sweep_resolved_cell_checkpoints(router, older_than_days=30, now=now, dry_run=False)
        assert live.deleted == 1
        assert live.skipped_recent == 1
        assert live.skipped_unresolved == 1
        assert deleted == ["old-resolved"]
