"""Transaction-local schema-pinned Postgres pools with deferred LRU retirement.

A dedicated-tier tenant keeps its LangGraph checkpoints and long-term store in a
dedicated schema (default ``langgraph``) inside its own database. Every checkout
runs inside a transaction whose first statement is ``SET LOCAL search_path TO
<schema>``. On PgBouncer or Supavisor transaction poolers (:6543), a session-level
``SET`` would leak across clients; a transaction-local pin ends at commit or
rollback, and ``prepare_threshold=None`` keeps server-side prepared statements off.

Superseded (rotated) and LRU-evicted pools are retired rather than closed
immediately. An agent run waiting on an LLM call holds its saver/store over the
pool with zero active checkouts, so idleness says nothing about liveness. A
retired pool is closed only after :data:`RETIRED_POOL_MAX_AGE_SECONDS` (default
3600s) or on explicit shutdown (:meth:`TenantCheckpointPool.close_all`).
"""

from __future__ import annotations

import hashlib
import json
import logging
import re
import threading
import time
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping
from contextlib import AbstractContextManager, contextmanager
from dataclasses import dataclass
from enum import StrEnum
from typing import Any, Protocol, runtime_checkable

logger = logging.getLogger(__name__)

LANGGRAPH_SCHEMA = "langgraph"
SET_LOCAL_SEARCH_PATH_SQL = "SET LOCAL search_path TO langgraph"

TRANSACTION_POOLER_PORT = 6543
SESSION_MODE_PORT = 5432
DEFAULT_DB_ALIAS = "default"

POOL_MIN_SIZE = 0
POOL_MAX_SIZE = 4
POOL_MAX_IDLE_SECONDS = 60.0
POOL_LRU_CAP = 32
POOL_CLOSE_TIMEOUT_SECONDS = 5.0
RETIRED_POOL_MAX_AGE_SECONDS = 3600.0

_SCHEMA_IDENTIFIER_RE = re.compile(r"^[a-z_][a-z0-9_]{0,62}$")


class CredentialClass(StrEnum):
    """Separates runtime DML-only credentials from migration DDL credentials."""

    APP = "app"
    MIGRATOR = "migrator"


class AgentStateAliasRefused(ValueError):
    """Raised when an alias is not authorized to carry runtime agent-state pools.

    Messages never carry passwords or credential material.
    """


def validate_schema_name(schema: str) -> str:
    """Return a validated lowercase SQL identifier for a Postgres schema."""
    if not isinstance(schema, str) or not _SCHEMA_IDENTIFIER_RE.fullmatch(schema):
        raise ValueError(f"not a safe schema identifier: {schema!r}")
    return schema


def set_local_search_path_sql(schema: str = LANGGRAPH_SCHEMA) -> str:
    """Return the exact transaction-local ``SET LOCAL search_path`` statement."""
    validated = validate_schema_name(schema)
    if validated == LANGGRAPH_SCHEMA:
        return SET_LOCAL_SEARCH_PATH_SQL
    return f"SET LOCAL search_path TO {validated}"


@dataclass(frozen=True, repr=False)
class TenantDatabaseConfig:
    """Connection tuple for one registered tenant database alias.

    ``repr`` redacts the password so config objects never leak into logs.
    """

    host: str
    port: int
    user: str
    password: str
    dbname: str

    def __post_init__(self) -> None:
        host = str(self.host or "").strip()
        user = str(self.user or "").strip()
        password = str(self.password or "")
        dbname = str(self.dbname or "").strip()
        if isinstance(self.port, bool) or not isinstance(self.port, int) or self.port <= 0:
            raise AgentStateAliasRefused("database port must be a positive integer")
        if not (host and user and password and dbname):
            raise AgentStateAliasRefused("the registered alias config is incomplete")
        object.__setattr__(self, "host", host)
        object.__setattr__(self, "user", user)
        object.__setattr__(self, "password", password)
        object.__setattr__(self, "dbname", dbname)

    def __repr__(self) -> str:
        return f"TenantDatabaseConfig(host={self.host!r}, port={self.port}, dbname={self.dbname!r})"


def build_pooler_config(
    *,
    host: str,
    user: str,
    password: str,
    dbname: str,
    port: int | None = TRANSACTION_POOLER_PORT,
    refuse_session_mode_port: bool = True,
) -> TenantDatabaseConfig:
    """Construct a transaction-pooler-safe tenant database config.

    Refuses the session-mode port (5432) by default because session state leaks
    across clients on session-mode poolers.
    """
    resolved_port = TRANSACTION_POOLER_PORT if port is None else port
    if isinstance(resolved_port, bool) or not isinstance(resolved_port, int):
        raise AgentStateAliasRefused("database port must be an integer")
    if refuse_session_mode_port and resolved_port == SESSION_MODE_PORT:
        raise AgentStateAliasRefused(
            "session-mode port 5432 is refused; use a transaction pooler port (6543)"
        )
    return TenantDatabaseConfig(
        host=host,
        port=resolved_port,
        user=user,
        password=password,
        dbname=dbname,
    )


@dataclass(frozen=True, repr=False)
class AgentStateConnection:
    """Driver connection kwargs for an agent-state pool, plus its credential fingerprint.

    ``kwargs`` contains the password, so ``repr`` is redacted. ``fingerprint`` is
    a one-way SHA-256 digest covering host, port, user, dbname, and ``sha256(password)``,
    so any rotation including a password-only change builds a new pool and retires
    the superseded one.
    """

    kwargs: Mapping[str, Any]
    fingerprint: str

    def __repr__(self) -> str:
        return "AgentStateConnection(<redacted>)"


def compute_credential_fingerprint(
    *,
    host: str,
    port: int,
    user: str,
    dbname: str,
    password: str,
) -> str:
    """Compute a password-sensitive SHA-256 fingerprint without storing raw secrets."""
    material = json.dumps(
        {
            "host": host,
            "port": port,
            "user": user,
            "dbname": dbname,
            "password_sha256": hashlib.sha256(password.encode("utf-8")).hexdigest(),
        },
        sort_keys=True,
        separators=(",", ":"),
    )
    return hashlib.sha256(material.encode("utf-8")).hexdigest()


@dataclass(frozen=True)
class TenantAliasRegistration:
    """Authoritative registry entry separating app and migrator credentials."""

    alias: str
    tenant_key: str
    credential_class: CredentialClass
    config: TenantDatabaseConfig


class ConnectionConfigProvider(Protocol):
    """Boundary that turns a registered runtime alias into connection kwargs."""

    def resolve_connection(self, alias: str) -> AgentStateConnection: ...


class InMemoryAliasRegistry:
    """Thread-safe reference registry enforcing app/migrator separation and collision guards.

    Decisions come from registered rows rather than alias naming conventions, so
    a spoofed alias name without a registry row or with a migrator credential
    class is always refused.
    """

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._registrations: dict[str, TenantAliasRegistration] = {}

    def register(
        self,
        *,
        alias: str,
        tenant_key: str,
        config: TenantDatabaseConfig,
        credential_class: CredentialClass = CredentialClass.APP,
    ) -> str:
        token = str(alias or "").strip()
        if not token or token == DEFAULT_DB_ALIAS:
            raise AgentStateAliasRefused("agent state never registers the default database alias")
        tenant = str(tenant_key or "").strip()
        if not tenant:
            raise AgentStateAliasRefused("tenant_key is required")
        with self._lock:
            existing = self._registrations.get(token)
            if existing is not None:
                if existing.tenant_key != tenant:
                    raise AgentStateAliasRefused(
                        f"alias {token!r} is already bound to a different tenant"
                    )
                if existing.credential_class != credential_class:
                    raise AgentStateAliasRefused(
                        f"alias {token!r} cannot switch credential class"
                    )
            self._registrations[token] = TenantAliasRegistration(
                alias=token,
                tenant_key=tenant,
                credential_class=credential_class,
                config=config,
            )
        return token

    def rotate_password(self, alias: str, new_password: str) -> None:
        """Rotate the stored password for a registered alias in place."""
        token = str(alias or "").strip()
        with self._lock:
            existing = self._registrations.get(token)
            if existing is None:
                raise AgentStateAliasRefused(f"alias {token!r} is not registered")
            updated = TenantDatabaseConfig(
                host=existing.config.host,
                port=existing.config.port,
                user=existing.config.user,
                password=new_password,
                dbname=existing.config.dbname,
            )
            self._registrations[token] = TenantAliasRegistration(
                alias=existing.alias,
                tenant_key=existing.tenant_key,
                credential_class=existing.credential_class,
                config=updated,
            )

    def is_migrator_alias(self, alias: str) -> bool:
        """True only when the registry row itself has ``CredentialClass.MIGRATOR``."""
        token = str(alias or "").strip()
        with self._lock:
            row = self._registrations.get(token)
            return row is not None and row.credential_class is CredentialClass.MIGRATOR

    def resolve_connection(self, alias: str) -> AgentStateConnection:
        token = str(alias or "").strip()
        if not token or token == DEFAULT_DB_ALIAS:
            raise AgentStateAliasRefused("agent state never uses the default database alias")
        with self._lock:
            row = self._registrations.get(token)
        if row is None:
            raise AgentStateAliasRefused(
                "agent state requires an alias registered by the connection manager"
            )
        if row.credential_class is not CredentialClass.APP:
            raise AgentStateAliasRefused("agent state never uses a migrator credential alias")
        cfg = row.config
        kwargs: dict[str, Any] = {
            "host": cfg.host,
            "port": cfg.port,
            "user": cfg.user,
            "password": cfg.password,
            "dbname": cfg.dbname,
            "prepare_threshold": None,
            "autocommit": True,
        }
        return AgentStateConnection(
            kwargs=kwargs,
            fingerprint=compute_credential_fingerprint(
                host=cfg.host,
                port=cfg.port,
                user=cfg.user,
                dbname=cfg.dbname,
                password=cfg.password,
            ),
        )


@runtime_checkable
class TransactionalConnection(Protocol):
    """Minimal DB connection interface required by :class:`SearchPathPinnedPool`."""

    def transaction(self) -> AbstractContextManager[Any]: ...

    def execute(self, sql: str, params: Any = None) -> Any: ...


@runtime_checkable
class RawConnectionPool(Protocol):
    """Minimal pool interface wrapped by :class:`SearchPathPinnedPool`."""

    @property
    def closed(self) -> bool: ...

    def connection(
        self, timeout: float | None = None
    ) -> AbstractContextManager[TransactionalConnection]: ...

    def close(self, timeout: float = POOL_CLOSE_TIMEOUT_SECONDS) -> None: ...


class SearchPathPinnedPool:
    """Connection pool wrapper that pins ``SET LOCAL search_path`` on every checkout.

    Each ``connection()`` call opens ``conn.transaction()`` and executes
    ``SET LOCAL search_path TO <schema>`` before yielding ``conn``. Unqualified
    LangGraph table names resolve to the tenant schema for the duration of the
    checkout and vanish at commit or rollback. Nested ``conn.transaction()`` calls
    become savepoints and retain the pin.
    """

    def __init__(
        self,
        raw_pool: RawConnectionPool,
        *,
        name: str,
        kwargs: Mapping[str, Any],
        schema: str = LANGGRAPH_SCHEMA,
        min_size: int = POOL_MIN_SIZE,
        max_size: int = POOL_MAX_SIZE,
        max_idle: float = POOL_MAX_IDLE_SECONDS,
    ) -> None:
        self._raw_pool = raw_pool
        self.name = name
        self.kwargs = dict(kwargs)
        self.schema = validate_schema_name(schema)
        self.set_local_sql = set_local_search_path_sql(self.schema)
        self.min_size = min_size
        self.max_size = max_size
        self.max_idle = max_idle

    @property
    def closed(self) -> bool:
        return bool(self._raw_pool.closed)

    @contextmanager
    def connection(self, timeout: float | None = None) -> Iterator[TransactionalConnection]:
        if self.closed:
            raise RuntimeError(f"pool {self.name!r} is closed")
        with self._raw_pool.connection(timeout=timeout) as conn:
            with conn.transaction():
                conn.execute(self.set_local_sql)
                yield conn

    def close(self, timeout: float = POOL_CLOSE_TIMEOUT_SECONDS) -> None:
        self._raw_pool.close(timeout=timeout)


def build_psycopg_raw_pool(
    alias: str,
    kwargs: Mapping[str, Any],
    *,
    min_size: int = POOL_MIN_SIZE,
    max_size: int = POOL_MAX_SIZE,
    max_idle: float = POOL_MAX_IDLE_SECONDS,
) -> RawConnectionPool:
    """Construct a real ``psycopg_pool.ConnectionPool`` when optional Postgres deps exist."""
    try:
        from psycopg.rows import dict_row
        from psycopg_pool import ConnectionPool
    except ImportError as exc:
        raise RuntimeError(
            "psycopg and psycopg_pool are required for live Postgres pools; "
            "install langgraph-tenant-memory[postgres] or pass a custom pool_factory"
        ) from exc
    pool_kwargs = dict(kwargs)
    pool_kwargs.setdefault("row_factory", dict_row)
    return ConnectionPool(
        kwargs=pool_kwargs,
        min_size=min_size,
        max_size=max_size,
        max_idle=max_idle,
        name=f"agent_state:{alias}",
        open=True,
    )


PoolFactory = Callable[[str, Mapping[str, Any]], RawConnectionPool]


class TenantCheckpointPool:
    """LRU-bounded cache of schema-pinned tenant pools with deferred retirement.

    Pools are keyed by ``alias`` and validated against the credential fingerprint
    on every lookup. Credential rotations and LRU evictions move the old pool to
    a retired queue instead of closing it immediately. Retired pools stay open
    until :attr:`retired_max_age_seconds` elapses, protecting runs that wait on
    an LLM with zero checked-out connections.
    """

    def __init__(
        self,
        provider: ConnectionConfigProvider,
        *,
        pool_factory: PoolFactory = build_psycopg_raw_pool,
        schema: str = LANGGRAPH_SCHEMA,
        lru_cap: int = POOL_LRU_CAP,
        retired_max_age_seconds: float = RETIRED_POOL_MAX_AGE_SECONDS,
        min_size: int = POOL_MIN_SIZE,
        max_size: int = POOL_MAX_SIZE,
        max_idle: float = POOL_MAX_IDLE_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        if lru_cap < 1:
            raise ValueError("lru_cap must be at least 1")
        if retired_max_age_seconds <= 0:
            raise ValueError("retired_max_age_seconds must be positive")
        self._provider = provider
        self._pool_factory = pool_factory
        self._schema = validate_schema_name(schema)
        self._lru_cap = lru_cap
        self._retired_max_age_seconds = retired_max_age_seconds
        self._min_size = min_size
        self._max_size = max_size
        self._max_idle = max_idle
        self._clock = clock
        self._lock = threading.Lock()
        self._pools: OrderedDict[str, tuple[str, SearchPathPinnedPool]] = OrderedDict()
        self._retired: list[tuple[float, SearchPathPinnedPool]] = []

    @property
    def active_aliases(self) -> tuple[str, ...]:
        with self._lock:
            return tuple(self._pools.keys())

    @property
    def retired_pools(self) -> tuple[SearchPathPinnedPool, ...]:
        with self._lock:
            return tuple(pool for _at, pool in self._retired)

    def _take_closable_retired_locked(self, now: float) -> list[SearchPathPinnedPool]:
        closable: list[SearchPathPinnedPool] = []
        keep: list[tuple[float, SearchPathPinnedPool]] = []
        for retired_at, pool in self._retired:
            if now - retired_at >= self._retired_max_age_seconds:
                closable.append(pool)
            else:
                keep.append((retired_at, pool))
        self._retired[:] = keep
        return closable

    @staticmethod
    def _close_quietly(pool: SearchPathPinnedPool) -> None:
        try:
            pool.close(timeout=POOL_CLOSE_TIMEOUT_SECONDS)
        except Exception:
            logger.warning("closing a retired tenant pool failed", exc_info=True)

    def get_pool(self, alias: str) -> SearchPathPinnedPool:
        """Return the active pinned pool for ``alias``, retiring superseded pools safely."""
        connection = self._provider.resolve_connection(alias)
        with self._lock:
            now = self._clock()
            cached = self._pools.get(alias)
            if cached is not None and cached[0] == connection.fingerprint:
                self._pools.move_to_end(alias)
                pool = cached[1]
            else:
                if cached is not None:
                    self._retired.append((now, cached[1]))
                    del self._pools[alias]
                raw_pool = self._pool_factory(alias, connection.kwargs)
                pool = SearchPathPinnedPool(
                    raw_pool,
                    name=f"agent_state:{alias}",
                    kwargs=connection.kwargs,
                    schema=self._schema,
                    min_size=self._min_size,
                    max_size=self._max_size,
                    max_idle=self._max_idle,
                )
                self._pools[alias] = (connection.fingerprint, pool)
                while len(self._pools) > self._lru_cap:
                    _evicted_alias, (_fp, evicted) = self._pools.popitem(last=False)
                    self._retired.append((now, evicted))
            to_close = self._take_closable_retired_locked(now)
        for stale in to_close:
            self._close_quietly(stale)
        return pool

    def close_all(self) -> None:
        """Close every active and retired pool immediately (process shutdown)."""
        with self._lock:
            pools = [pool for _fp, pool in self._pools.values()]
            pools.extend(pool for _at, pool in self._retired)
            self._pools.clear()
            self._retired.clear()
        for pool in pools:
            self._close_quietly(pool)


__all__ = [
    "AgentStateAliasRefused",
    "AgentStateConnection",
    "ConnectionConfigProvider",
    "CredentialClass",
    "DEFAULT_DB_ALIAS",
    "InMemoryAliasRegistry",
    "LANGGRAPH_SCHEMA",
    "POOL_CLOSE_TIMEOUT_SECONDS",
    "POOL_LRU_CAP",
    "POOL_MAX_IDLE_SECONDS",
    "POOL_MAX_SIZE",
    "POOL_MIN_SIZE",
    "PoolFactory",
    "RETIRED_POOL_MAX_AGE_SECONDS",
    "RawConnectionPool",
    "SESSION_MODE_PORT",
    "SET_LOCAL_SEARCH_PATH_SQL",
    "SearchPathPinnedPool",
    "TRANSACTION_POOLER_PORT",
    "TenantAliasRegistration",
    "TenantCheckpointPool",
    "TenantDatabaseConfig",
    "TransactionalConnection",
    "build_pooler_config",
    "build_psycopg_raw_pool",
    "compute_credential_fingerprint",
    "set_local_search_path_sql",
    "validate_schema_name",
]
