"""Tests for transaction-local search_path pinning and deferred LRU pool retirement."""

from __future__ import annotations

from contextlib import contextmanager
from typing import Any

import pytest

from langgraph_tenant_memory.pool import (
    DEFAULT_DB_ALIAS,
    LANGGRAPH_SCHEMA,
    POOL_LRU_CAP,
    RETIRED_POOL_MAX_AGE_SECONDS,
    SET_LOCAL_SEARCH_PATH_SQL,
    AgentStateAliasRefused,
    AgentStateConnection,
    CredentialClass,
    InMemoryAliasRegistry,
    SearchPathPinnedPool,
    TenantCheckpointPool,
    TenantDatabaseConfig,
    build_pooler_config,
    set_local_search_path_sql,
    validate_schema_name,
)


class FakeConnection:
    def __init__(self) -> None:
        self.log: list[Any] = []

    @contextmanager
    def transaction(self):
        self.log.append("BEGIN")
        try:
            yield
        except BaseException:
            self.log.append("ROLLBACK")
            raise
        self.log.append("COMMIT")

    def execute(self, sql: str, params: Any = None) -> None:
        self.log.append(("execute", str(sql)))


class FakeRawPool:
    def __init__(self, alias: str, kwargs: dict[str, Any]) -> None:
        self.alias = alias
        self.kwargs = dict(kwargs)
        self.closed = False
        self.conn = FakeConnection()
        self.checked_out = 0

    @contextmanager
    def connection(self, timeout: float | None = None):
        if self.closed:
            raise RuntimeError("PoolClosed")
        self.checked_out += 1
        self.conn.log.append("checkout")
        try:
            yield self.conn
        finally:
            self.conn.log.append("return")
            self.checked_out -= 1

    def close(self, timeout: float = 5.0) -> None:
        self.closed = True


class ManualClock:
    def __init__(self, now: float = 1000.0) -> None:
        self.now = now

    def __call__(self) -> float:
        return self.now


def _registry_with(
    *aliases: str,
    password: str = "secret-pw-1",
    credential_class: CredentialClass = CredentialClass.APP,
) -> InMemoryAliasRegistry:
    reg = InMemoryAliasRegistry()
    for alias in aliases:
        cfg = build_pooler_config(
            host=f"{alias}.pooler.example.test",
            user="app_runtime",
            password=password,
            dbname="postgres",
        )
        reg.register(
            alias=alias,
            tenant_key=f"tenant:{alias}",
            config=cfg,
            credential_class=credential_class,
        )
    return reg


def test_checkout_opens_transaction_and_pins_search_path_first() -> None:
    raw = FakeRawPool("tenant_a", {})
    pool = SearchPathPinnedPool(raw, name="agent_state:tenant_a", kwargs={})

    with pool.connection() as conn:
        conn.execute("SELECT * FROM checkpoints")

    assert raw.conn.log == [
        "checkout",
        "BEGIN",
        ("execute", SET_LOCAL_SEARCH_PATH_SQL),
        ("execute", "SELECT * FROM checkpoints"),
        "COMMIT",
        "return",
    ]


def test_every_checkout_re_pins_transaction_local_search_path() -> None:
    raw = FakeRawPool("tenant_a", {})
    pool = SearchPathPinnedPool(raw, name="agent_state:tenant_a", kwargs={})

    with pool.connection() as conn:
        conn.execute("SELECT 1")
    with pool.connection() as conn:
        conn.execute("SELECT 2")

    assert raw.conn.log.count(("execute", SET_LOCAL_SEARCH_PATH_SQL)) == 2


def test_error_inside_checkout_rolls_back_and_never_commits() -> None:
    raw = FakeRawPool("tenant_a", {})
    pool = SearchPathPinnedPool(raw, name="agent_state:tenant_a", kwargs={})

    with pytest.raises(RuntimeError, match="boom"):
        with pool.connection():
            raise RuntimeError("boom")

    assert raw.conn.log[:3] == ["checkout", "BEGIN", ("execute", SET_LOCAL_SEARCH_PATH_SQL)]
    assert "ROLLBACK" in raw.conn.log
    assert "COMMIT" not in raw.conn.log


def test_schema_identifier_validation_and_constant() -> None:
    assert LANGGRAPH_SCHEMA == "langgraph"
    assert set_local_search_path_sql() == "SET LOCAL search_path TO langgraph"
    assert set_local_search_path_sql("tenant_lg") == "SET LOCAL search_path TO tenant_lg"

    for bad in ("", "Langgraph", 'x"; DROP SCHEMA public; --', "a-b", "1bad"):
        with pytest.raises(ValueError):
            validate_schema_name(bad)


def test_pooler_config_refuses_session_mode_port_5432() -> None:
    with pytest.raises(AgentStateAliasRefused, match="5432"):
        build_pooler_config(
            host="db.example.test",
            port=5432,
            user="app_runtime",
            password="pw",
            dbname="postgres",
        )


def test_registry_kwargs_and_redacted_repr() -> None:
    reg = _registry_with("tenant_alpha", password="super-secret-password")
    conn = reg.resolve_connection("tenant_alpha")

    assert isinstance(conn, AgentStateConnection)
    assert conn.kwargs["prepare_threshold"] is None
    assert conn.kwargs["autocommit"] is True
    assert conn.kwargs["port"] == 6543
    assert len(conn.fingerprint) == 64
    assert "super-secret-password" not in repr(conn)
    assert conn.fingerprint not in repr(conn)

    cfg = TenantDatabaseConfig(
        host="db.example.test", port=6543, user="u", password="super-secret-password", dbname="db"
    )
    assert "super-secret-password" not in repr(cfg)


@pytest.mark.parametrize("alias", [DEFAULT_DB_ALIAS, "", "tenant_unregistered"])
def test_refused_aliases_raise_and_build_no_pool(alias: str) -> None:
    reg = InMemoryAliasRegistry()
    manager = TenantCheckpointPool(reg, pool_factory=lambda a, kw: FakeRawPool(a, dict(kw)))

    with pytest.raises(AgentStateAliasRefused):
        manager.get_pool(alias)
    assert manager.active_aliases == ()


def test_migrator_alias_cannot_open_runtime_agent_state_pool() -> None:
    reg = _registry_with("tenant_mig", credential_class=CredentialClass.MIGRATOR)
    manager = TenantCheckpointPool(reg, pool_factory=lambda a, kw: FakeRawPool(a, dict(kw)))

    assert reg.is_migrator_alias("tenant_mig") is True
    assert reg.is_migrator_alias("tenant_mig_spoof") is False
    with pytest.raises(AgentStateAliasRefused, match="migrator"):
        manager.get_pool("tenant_mig")
    assert manager.active_aliases == ()


def test_registry_refuses_cross_tenant_alias_collision() -> None:
    reg = _registry_with("tenant_a")
    cfg = build_pooler_config(host="other.example.test", user="u", password="p", dbname="postgres")
    with pytest.raises(AgentStateAliasRefused, match="different tenant"):
        reg.register(alias="tenant_a", tenant_key="tenant:evil", config=cfg)


def test_password_rotation_builds_new_pool_and_defers_retiring_old_pool_across_llm_wait() -> None:
    clock = ManualClock(1000.0)
    reg = _registry_with("tenant_rot", password="old-password")
    manager = TenantCheckpointPool(
        reg,
        pool_factory=lambda a, kw: FakeRawPool(a, dict(kw)),
        clock=clock,
    )

    old_pool = manager.get_pool("tenant_rot")
    assert manager.get_pool("tenant_rot") is old_pool
    assert "old-password" not in old_pool.name

    reg.rotate_password("tenant_rot", "new-password")
    new_pool = manager.get_pool("tenant_rot")

    assert new_pool is not old_pool
    assert new_pool.kwargs["password"] == "new-password"
    assert old_pool.closed is False
    assert manager.retired_pools == (old_pool,)

    # Simulate an agent waiting 10 minutes on an LLM with 0 active checkouts,
    # then resuming its checkpoint write on the retired pool.
    clock.now += 600.0
    assert manager.get_pool("tenant_rot") is new_pool
    assert old_pool.closed is False
    with old_pool.connection() as conn:
        conn.execute("INSERT INTO checkpoints VALUES (1)")

    # One second before hard cap: still open.
    clock.now = 1000.0 + RETIRED_POOL_MAX_AGE_SECONDS - 1.0
    manager.get_pool("tenant_rot")
    assert old_pool.closed is False

    # At hard cap: retired pool is closed.
    clock.now = 1000.0 + RETIRED_POOL_MAX_AGE_SECONDS
    manager.get_pool("tenant_rot")
    assert old_pool.closed is True
    assert manager.retired_pools == ()
    assert new_pool.closed is False


def test_lru_evicted_pool_stays_open_until_hard_cap() -> None:
    clock = ManualClock(1000.0)
    reg = _registry_with("t_a", "t_b", "t_c", "t_d")
    manager = TenantCheckpointPool(
        reg,
        pool_factory=lambda a, kw: FakeRawPool(a, dict(kw)),
        lru_cap=3,
        clock=clock,
    )

    pools = {name: manager.get_pool(name) for name in ("t_a", "t_b", "t_c")}
    # Touch t_a so t_b becomes least recently used.
    assert manager.get_pool("t_a") is pools["t_a"]

    manager.get_pool("t_d")
    assert set(manager.active_aliases) == {"t_a", "t_c", "t_d"}
    assert manager.retired_pools == (pools["t_b"],)
    assert pools["t_b"].closed is False

    # Still usable during a long LLM wait.
    clock.now = 1000.0 + RETIRED_POOL_MAX_AGE_SECONDS - 1.0
    manager.get_pool("t_a")
    assert pools["t_b"].closed is False
    with pools["t_b"].connection() as conn:
        conn.execute("SELECT 1")

    clock.now = 1000.0 + RETIRED_POOL_MAX_AGE_SECONDS
    manager.get_pool("t_a")
    assert pools["t_b"].closed is True
    assert manager.retired_pools == ()


def test_each_retired_pool_ages_from_its_own_retirement_timestamp() -> None:
    clock = ManualClock(1000.0)
    reg = _registry_with("tenant_multi", password="v1")
    manager = TenantCheckpointPool(
        reg,
        pool_factory=lambda a, kw: FakeRawPool(a, dict(kw)),
        clock=clock,
    )

    first = manager.get_pool("tenant_multi")
    reg.rotate_password("tenant_multi", "v2")
    second = manager.get_pool("tenant_multi")  # retires first at t=1000

    clock.now = 2800.0
    reg.rotate_password("tenant_multi", "v3")
    manager.get_pool("tenant_multi")  # retires second at t=2800

    clock.now = 1000.0 + RETIRED_POOL_MAX_AGE_SECONDS
    manager.get_pool("tenant_multi")
    assert first.closed is True
    assert second.closed is False
    assert manager.retired_pools == (second,)

    clock.now = 2800.0 + RETIRED_POOL_MAX_AGE_SECONDS
    manager.get_pool("tenant_multi")
    assert second.closed is True
    assert manager.retired_pools == ()


def test_close_all_closes_active_and_retired_pools_regardless_of_age() -> None:
    clock = ManualClock(1000.0)
    reg = _registry_with("t_1", "t_2", password="old")
    manager = TenantCheckpointPool(
        reg,
        pool_factory=lambda a, kw: FakeRawPool(a, dict(kw)),
        clock=clock,
    )
    retired = manager.get_pool("t_1")
    reg.rotate_password("t_1", "new")
    active_1 = manager.get_pool("t_1")
    active_2 = manager.get_pool("t_2")

    manager.close_all()
    assert retired.closed is True
    assert active_1.closed is True
    assert active_2.closed is True
    assert manager.active_aliases == ()
    assert manager.retired_pools == ()


def test_default_constants_match_contract() -> None:
    assert POOL_LRU_CAP == 32
    assert RETIRED_POOL_MAX_AGE_SECONDS == 3600.0
