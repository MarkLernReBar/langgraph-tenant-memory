"""Fail-closed zero-fallback per-tenant checkpoint and store routing.

Under ``TenancyMode.THREAD_CONFIG`` (default), every tenant's checkpoints and
long-term store share the cell-wide URI isolated by tenant-keyed thread IDs and
namespaces.

Under ``TenancyMode.SEPARATE_SCHEMA`` (Postgres only), routing is decided from
the bound tenant's tier and organization ContextVars:

- Platform work with neither an organization nor a DB bind uses the cell URI.
- A ``TenantTier.SHARED`` tenant (with or without a tier-1 shard alias) uses
  the cell URI.
- A ``TenantTier.DEDICATED`` tenant uses the pinned schema inside its own
  database via :class:`~langgraph_tenant_memory.pool.TenantCheckpointPool`. The
  schema is never created at runtime; a missing or stale schema raises
  :class:`TenantStateUnavailable` (``schema_missing`` / ``schema_stale``) and
  never falls back to the cell.
- An organization with no DB bind, a dedicated bind with no resolved alias, or
  a run whose organization disagrees with the ambient organization raises
  :class:`TenantStateUnavailable` (``unbound``) and never falls back to the cell.
"""

from __future__ import annotations

import logging
import threading
import time
import weakref
from collections.abc import Callable, Iterator, Mapping
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from enum import StrEnum
from typing import Any

from .pool import DEFAULT_DB_ALIAS, LANGGRAPH_SCHEMA, SearchPathPinnedPool, TenantCheckpointPool
from .schema import SchemaStatus, schema_status
from .store import InMemoryKeyValueStore

logger = logging.getLogger(__name__)

TENANT_STATE_UNAVAILABLE_LABEL = "tenant_agent_state_unavailable"
RESOLVED_CHECKPOINT_STATUSES = frozenset({"resolved", "expired"})
DEFAULT_STORE_SETUP_FAILURE_TTL_SECONDS = 300.0
DEFAULT_CELL_PING_LOCK_TIMEOUT_SECONDS = 5.0


class TenantTier(StrEnum):
    SHARED = "shared"
    DEDICATED = "dedicated"


class TenancyMode(StrEnum):
    THREAD_CONFIG = "thread_config"
    SEPARATE_SCHEMA = "separate_schema"
    SEPARATE_DATABASE = "separate_database"


class StateBackendKind(StrEnum):
    MEMORY = "memory"
    POSTGRES = "postgres"
    REDIS = "redis"


class AgentStateTargetKind(StrEnum):
    CELL = "cell"
    TENANT_ALIAS = "tenant_alias"
    UNBOUND = "unbound"


class TenantStateUnavailableReason(StrEnum):
    UNBOUND = "unbound"
    SCHEMA_MISSING = "schema_missing"
    SCHEMA_STALE = "schema_stale"


class TenantStateUnavailable(RuntimeError):
    """Raised when a dedicated tenant's agent state cannot be reached.

    Callers must never fall back to the shared cell backend. Messages never
    contain aliases, credentials, or organization identifiers.
    """

    label = TENANT_STATE_UNAVAILABLE_LABEL

    def __init__(self, reason: TenantStateUnavailableReason | str) -> None:
        try:
            normalized = TenantStateUnavailableReason(reason)
        except ValueError as exc:
            raise ValueError(f"unknown tenant agent-state reason: {reason!r}") from exc
        self.reason = normalized
        super().__init__(f"{self.label}: {normalized.value}")


class DurableStoreRequired(RuntimeError):
    """Raised when durable memory is required but missing or process-local."""

    reason = "durable_memory_store_required"

    def __init__(self) -> None:
        super().__init__(
            f"{self.reason}: configure a durable Postgres or Redis store; "
            "process-local memory stores are test-only."
        )


@dataclass(frozen=True)
class BoundTenantDatabase:
    """Tri-state bound database token carried in ContextVar scope.

    ``alias`` may be ``None`` for a shared tenant or for a dedicated tenant
    whose alias failed to resolve. Keeping both states distinct prevents a
    dedicated failure from silently degrading onto the cell store.
    """

    tier: TenantTier
    alias: str | None = None


@dataclass(frozen=True)
class AgentStateTarget:
    """Resolved destination for a run's checkpoints and long-term store."""

    kind: AgentStateTargetKind
    alias: str | None = None


_CELL_TARGET = AgentStateTarget(kind=AgentStateTargetKind.CELL)
_UNBOUND_TARGET = AgentStateTarget(kind=AgentStateTargetKind.UNBOUND)

_CURRENT_TENANT_ID: ContextVar[str | None] = ContextVar("ltm_current_tenant_id", default=None)
_BOUND_TENANT_DB: ContextVar[BoundTenantDatabase | None] = ContextVar(
    "ltm_bound_tenant_db", default=None
)
_TENANT_STATE_REFUSED: ContextVar[bool] = ContextVar("ltm_tenant_state_refused", default=False)


def current_tenant_id() -> str | None:
    return _CURRENT_TENANT_ID.get()


def current_bound_database() -> BoundTenantDatabase | None:
    return _BOUND_TENANT_DB.get()


@contextmanager
def tenant_context_scope(
    *,
    tenant_id: str | None = None,
    bound_database: BoundTenantDatabase | None = None,
    bind_tenant: bool = True,
    bind_database: bool = True,
) -> Iterator[None]:
    """Bind the ambient tenant id and/or database tier for the active context."""
    org_token = None
    db_token = None
    if bind_tenant:
        normalized = str(tenant_id).strip() if tenant_id is not None else None
        org_token = _CURRENT_TENANT_ID.set(normalized or None)
    if bind_database:
        db_token = _BOUND_TENANT_DB.set(bound_database)
    try:
        yield
    finally:
        if db_token is not None:
            _BOUND_TENANT_DB.reset(db_token)
        if org_token is not None:
            _CURRENT_TENANT_ID.reset(org_token)


@dataclass(frozen=True)
class TenantStateConfig:
    """Configuration for checkpointer and store routing."""

    backend: StateBackendKind = StateBackendKind.MEMORY
    checkpointer_uri: str = ""
    store_uri: str = ""
    require_durable_state: bool = False
    tenancy_mode: TenancyMode = TenancyMode.THREAD_CONFIG
    tenant_db_routing_enabled: bool = True
    schema: str = LANGGRAPH_SCHEMA

    def __post_init__(self) -> None:
        object.__setattr__(self, "backend", StateBackendKind(self.backend))
        object.__setattr__(self, "tenancy_mode", TenancyMode(self.tenancy_mode))
        object.__setattr__(self, "checkpointer_uri", str(self.checkpointer_uri or "").strip())
        object.__setattr__(self, "store_uri", str(self.store_uri or "").strip())

    @property
    def durable(self) -> bool:
        return self.backend is not StateBackendKind.MEMORY


@dataclass(frozen=True)
class TenantStateValidation:
    ok: bool
    backend: str
    durable: bool
    tenancy_mode: str
    tenant_scoped: bool
    store_configured: bool
    require_durable_state: bool
    issues: tuple[str, ...]
    warnings: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "ok": self.ok,
            "backend": self.backend,
            "durable": self.durable,
            "tenancy_mode": self.tenancy_mode,
            "tenant_scoped": self.tenant_scoped,
            "store_configured": self.store_configured,
            "require_durable_state": self.require_durable_state,
            "issues": list(self.issues),
            "warnings": list(self.warnings),
        }


@dataclass(frozen=True)
class CheckpointRetentionSummary:
    scanned: int
    deleted: int
    skipped_recent: int
    skipped_unresolved: int
    skipped_missing_thread: int
    skipped_missing_timestamp: int
    dry_run: bool
    deleted_threads: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "scanned": self.scanned,
            "deleted": self.deleted,
            "skipped_recent": self.skipped_recent,
            "skipped_unresolved": self.skipped_unresolved,
            "skipped_missing_thread": self.skipped_missing_thread,
            "skipped_missing_timestamp": self.skipped_missing_timestamp,
            "dry_run": self.dry_run,
            "deleted_threads": list(self.deleted_threads),
        }


def validate_state_config(config: TenantStateConfig) -> TenantStateValidation:
    """Validate backend, durability, URI, and tenancy-mode compatibility."""
    issues: list[str] = []
    warnings: list[str] = []

    if config.require_durable_state and not config.durable:
        issues.append("require_durable_state is true but backend is memory.")
    if config.backend in {StateBackendKind.POSTGRES, StateBackendKind.REDIS}:
        if not config.checkpointer_uri:
            issues.append(f"checkpointer_uri is required when backend={config.backend.value}.")
        if not config.store_uri:
            warnings.append("store_uri is not set; long-term cell store will remain disabled.")
    if config.backend is StateBackendKind.MEMORY:
        warnings.append("state backend is process-local memory; use only for local or test runs.")
    if (
        config.tenancy_mode is TenancyMode.SEPARATE_SCHEMA
        and config.backend is not StateBackendKind.POSTGRES
    ):
        issues.append("tenancy_mode=separate_schema requires backend=postgres.")
    elif config.tenancy_mode is TenancyMode.SEPARATE_SCHEMA:
        warnings.append(
            "tenancy_mode=separate_schema: checkpointer_uri and store_uri serve shared-tier "
            "tenants only. Each dedicated tenant schema is checked at runtime and refuses as "
            f"{TENANT_STATE_UNAVAILABLE_LABEL} without falling back to the cell."
        )

    return TenantStateValidation(
        ok=not issues,
        backend=config.backend.value,
        durable=config.durable,
        tenancy_mode=config.tenancy_mode.value,
        tenant_scoped=True,
        store_configured=bool(config.store_uri),
        require_durable_state=config.require_durable_state,
        issues=tuple(issues),
        warnings=tuple(warnings),
    )


def resolve_agent_state_target(*, routing_enabled: bool = True) -> AgentStateTarget:
    """Resolve the agent-state target from the active tenant ContextVars.

    Outcomes in strict priority order:
    1. Routing disabled -> CELL.
    2. Explicit mismatch refusal flag -> UNBOUND.
    3. Bound database present with SHARED tier (even with shard alias) -> CELL.
    4. Bound database present with DEDICATED tier -> TENANT_ALIAS if a valid
       non-default alias is set, otherwise raises :class:`TenantStateUnavailable`
       with reason ``unbound``.
    5. No DB bind and no ambient tenant id -> CELL (platform work).
    6. Ambient tenant id with no DB bind -> UNBOUND (fail closed).
    """
    if not routing_enabled:
        return _CELL_TARGET
    if _TENANT_STATE_REFUSED.get():
        return _UNBOUND_TARGET
    bound = _BOUND_TENANT_DB.get()
    if bound is None:
        if _CURRENT_TENANT_ID.get() is None:
            return _CELL_TARGET
        return _UNBOUND_TARGET
    if bound.tier is TenantTier.SHARED:
        return _CELL_TARGET
    alias = str(bound.alias or "").strip()
    if not alias or alias == DEFAULT_DB_ALIAS:
        raise TenantStateUnavailable(TenantStateUnavailableReason.UNBOUND)
    return AgentStateTarget(kind=AgentStateTargetKind.TENANT_ALIAS, alias=alias)


@contextmanager
def run_organization_scope(
    tenant_id: str | None,
    *,
    config: TenantStateConfig,
) -> Iterator[None]:
    """Bind the run's tenant under ``separate_schema`` and refuse cross-tenant ambient mismatch.

    If a run names tenant B while the ambient context already holds tenant A,
    this scope sets a refusal flag so every resolver inside raises
    :class:`TenantStateUnavailable` (``unbound``) rather than writing B's
    checkpoints into A's database or the shared cell.
    """
    run_tenant = str(tenant_id or "").strip()
    if not run_tenant or config.tenancy_mode is not TenancyMode.SEPARATE_SCHEMA:
        yield
        return
    ambient = _CURRENT_TENANT_ID.get()
    if ambient and ambient != run_tenant:
        token = _TENANT_STATE_REFUSED.set(True)
        try:
            yield
        finally:
            _TENANT_STATE_REFUSED.reset(token)
        return
    if ambient:
        yield
        return
    with tenant_context_scope(tenant_id=run_tenant, bind_tenant=True, bind_database=False):
        yield


def require_durable_memory_store(store: Any) -> Any:
    """Refuse ``None`` or process-local in-memory stores on durable code paths."""
    if store is None or isinstance(store, InMemoryKeyValueStore):
        raise DurableStoreRequired()
    if type(store).__name__ == "InMemoryStore":
        raise DurableStoreRequired()
    return store


def _default_postgres_saver_factory(pool: SearchPathPinnedPool) -> Any:
    try:
        from langgraph.checkpoint.postgres import PostgresSaver
    except ImportError as exc:
        raise RuntimeError(
            "langgraph-checkpoint-postgres is required for default PostgresSaver; "
            "install langgraph-tenant-memory[langgraph] or supply tenant_checkpointer_factory"
        ) from exc
    return PostgresSaver(pool)


def _default_postgres_store_factory(pool: SearchPathPinnedPool) -> Any:
    try:
        from langgraph.store.postgres import PostgresStore
    except ImportError as exc:
        raise RuntimeError(
            "langgraph-checkpoint-postgres is required for default PostgresStore; "
            "install langgraph-tenant-memory[langgraph] or supply tenant_store_factory"
        ) from exc
    return PostgresStore(pool)


SchemaProbe = Callable[[Any, str], SchemaStatus | tuple[bool, bool]]


class TenantStateRouter:
    """Routes checkpointer and store resolution with zero fallback on dedicated faults.

    Caches positive schema probes per pool object (via ``WeakKeyDictionary``) so
    credential rotation automatically triggers a fresh probe while negative probes
    are never cached (so newly applied migrations take effect immediately).
    """

    def __init__(
        self,
        config: TenantStateConfig,
        *,
        pool_manager: TenantCheckpointPool | None = None,
        cell_checkpointer_factory: Callable[[TenantStateConfig], Any] | None = None,
        cell_store_factory: Callable[[TenantStateConfig], Any] | None = None,
        tenant_checkpointer_factory: Callable[[SearchPathPinnedPool], Any] = (
            _default_postgres_saver_factory
        ),
        tenant_store_factory: Callable[[SearchPathPinnedPool], Any] = (
            _default_postgres_store_factory
        ),
        schema_probe: SchemaProbe | None = None,
        store_failure_ttl_seconds: float = DEFAULT_STORE_SETUP_FAILURE_TTL_SECONDS,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.config = config
        self._pool_manager = pool_manager
        self._cell_checkpointer_factory = cell_checkpointer_factory
        self._cell_store_factory = cell_store_factory
        self._tenant_checkpointer_factory = tenant_checkpointer_factory
        self._tenant_store_factory = tenant_store_factory
        self._schema_probe = schema_probe or self._default_schema_probe
        self._store_failure_ttl_seconds = store_failure_ttl_seconds
        self._clock = clock

        self._provisioned_pools: weakref.WeakKeyDictionary[SearchPathPinnedPool, bool] = (
            weakref.WeakKeyDictionary()
        )
        self._provisioned_lock = threading.Lock()
        self._store_setup_failures: dict[str, float] = {}
        self._cell_resources: dict[tuple[str, str, str], Any] = {}
        self._cell_lock = threading.Lock()

    @staticmethod
    def _default_schema_probe(conn: Any, schema: str) -> SchemaStatus:
        return schema_status(conn, schema=schema)

    def _resolve_tenant_alias(self) -> str | None:
        if (
            self.config.tenancy_mode is not TenancyMode.SEPARATE_SCHEMA
            or self.config.backend is not StateBackendKind.POSTGRES
        ):
            return None
        target = resolve_agent_state_target(
            routing_enabled=self.config.tenant_db_routing_enabled
        )
        if target.kind is AgentStateTargetKind.UNBOUND:
            raise TenantStateUnavailable(TenantStateUnavailableReason.UNBOUND)
        if target.kind is AgentStateTargetKind.TENANT_ALIAS and target.alias:
            return target.alias
        return None

    def _ready_tenant_pool(self, alias: str) -> SearchPathPinnedPool:
        if self._pool_manager is None:
            raise TenantStateUnavailable(TenantStateUnavailableReason.UNBOUND)
        pool = self._pool_manager.get_pool(alias)
        with self._provisioned_lock:
            if self._provisioned_pools.get(pool):
                return pool
        with pool.connection() as conn:
            result = self._schema_probe(conn, self.config.schema)
        if isinstance(result, SchemaStatus):
            provisioned, stale = result.provisioned, result.stale
        else:
            provisioned, stale = result
        if not provisioned:
            raise TenantStateUnavailable(TenantStateUnavailableReason.SCHEMA_MISSING)
        if stale:
            raise TenantStateUnavailable(TenantStateUnavailableReason.SCHEMA_STALE)
        with self._provisioned_lock:
            self._provisioned_pools[pool] = True
        return pool

    def _store_failure_key(self, tenant_alias: str | None) -> str:
        if tenant_alias:
            return f"{self.config.backend.value}:tenant:{tenant_alias}"
        return f"{self.config.backend.value}:{self.config.store_uri}"

    def note_store_setup_failure(self, *, tenant_alias: str | None = None) -> None:
        self._store_setup_failures[self._store_failure_key(tenant_alias)] = self._clock()

    def store_setup_recently_failed(self, *, tenant_alias: str | None = None) -> bool:
        key = self._store_failure_key(tenant_alias)
        marked = self._store_setup_failures.get(key)
        if marked is None:
            return False
        if (self._clock() - marked) >= self._store_failure_ttl_seconds:
            self._store_setup_failures.pop(key, None)
            return False
        return True

    @staticmethod
    def _cell_resource_healthy(resource: Any) -> bool:
        conn = getattr(resource, "conn", None)
        if conn is None:
            return True
        if getattr(conn, "closed", False) or getattr(conn, "broken", False):
            return False
        ping = getattr(conn, "execute", None)
        if not callable(ping):
            return True
        lock = getattr(resource, "lock", None)
        acquired = False
        try:
            if lock is not None:
                acquired = lock.acquire(timeout=DEFAULT_CELL_PING_LOCK_TIMEOUT_SECONDS)
                if not acquired:
                    return True
            ping("SELECT 1")
            return True
        except Exception:
            logger.warning("cell state connection failed liveness ping; rebuilding", exc_info=True)
            return False
        finally:
            if acquired and lock is not None:
                lock.release()

    @staticmethod
    def _close_resource_quietly(resource: Any) -> None:
        ctx = getattr(resource, "_ltm_resource_context", None)
        if ctx is None:
            return
        try:
            ctx.__exit__(None, None, None)
        except Exception:
            logger.debug("closing stale cell resource failed", exc_info=True)

    def _cached_cell_resource(self, kind: str, uri: str, factory: Callable[[], Any]) -> Any:
        key = (kind, self.config.backend.value, uri)
        with self._cell_lock:
            cached = self._cell_resources.get(key)
            if cached is not None and self._cell_resource_healthy(cached):
                return cached
            if cached is not None:
                self._cell_resources.pop(key, None)
                self._close_resource_quietly(cached)
            raw = factory()
            if hasattr(raw, "__enter__") and hasattr(raw, "__exit__"):
                resource = raw.__enter__()
                try:
                    resource._ltm_resource_context = raw
                except Exception:
                    pass
            else:
                resource = raw
            try:
                setup = getattr(resource, "setup", None)
                if callable(setup):
                    setup()
            except BaseException:
                self._close_resource_quietly(resource)
                raise
            self._cell_resources[key] = resource
            return resource

    def build_cell_checkpointer(self) -> Any:
        """Resolve the shared cell checkpointer regardless of ambient tenant scope."""
        validation = validate_state_config(self.config)
        if not validation.ok and (self.config.require_durable_state or self.config.durable):
            raise RuntimeError("; ".join(validation.issues))
        if self._cell_checkpointer_factory is None:
            raise RuntimeError("no cell_checkpointer_factory configured")
        return self._cached_cell_resource(
            "checkpointer",
            self.config.checkpointer_uri,
            lambda: self._cell_checkpointer_factory(self.config),  # type: ignore[misc]
        )

    def build_checkpointer(self) -> Any:
        """Resolve the checkpointer for the active run (dedicated pool or cell)."""
        validation = validate_state_config(self.config)
        if not validation.ok and (self.config.require_durable_state or self.config.durable):
            raise RuntimeError("; ".join(validation.issues))
        tenant_alias = self._resolve_tenant_alias()
        if tenant_alias is not None:
            return self._tenant_checkpointer_factory(self._ready_tenant_pool(tenant_alias))
        return self.build_cell_checkpointer()

    def build_store(self) -> Any:
        """Resolve the long-term store, propagating :class:`TenantStateUnavailable` fail-closed.

        Non-refusal setup faults (for example missing DDL rights on a cell store)
        are cached per target and degrade to ``None``. Dedicated tenant target
        resolution runs before the cell ``store_uri`` early return.
        """
        tenant_alias = self._resolve_tenant_alias()
        if tenant_alias is not None:
            if self.store_setup_recently_failed(tenant_alias=tenant_alias):
                return None
            try:
                return self._tenant_store_factory(self._ready_tenant_pool(tenant_alias))
            except TenantStateUnavailable:
                raise
            except Exception as exc:
                logger.error(
                    "tenant store setup failed (%s); degrading without long-term memory",
                    type(exc).__name__,
                )
                self.note_store_setup_failure(tenant_alias=tenant_alias)
                return None

        if (
            self.config.backend not in {StateBackendKind.POSTGRES, StateBackendKind.REDIS}
            or not self.config.store_uri
            or self._cell_store_factory is None
        ):
            return None
        if self.store_setup_recently_failed():
            return None
        try:
            return self._cached_cell_resource(
                "store",
                self.config.store_uri,
                lambda: self._cell_store_factory(self.config),  # type: ignore[misc]
            )
        except Exception as exc:
            logger.error(
                "cell store setup failed (%s); degrading without long-term memory",
                type(exc).__name__,
            )
            self.note_store_setup_failure()
            return None

    def close_cell_resources(self) -> None:
        with self._cell_lock:
            resources = list(self._cell_resources.values())
            self._cell_resources.clear()
        for resource in resources:
            self._close_resource_quietly(resource)


def _checkpoint_thread_id(checkpoint: Any) -> str:
    config = getattr(checkpoint, "config", None)
    if not isinstance(config, Mapping):
        return ""
    configurable = config.get("configurable")
    if not isinstance(configurable, Mapping):
        return ""
    return str(configurable.get("thread_id") or "").strip()


def _checkpoint_status(checkpoint: Any) -> str:
    metadata = getattr(checkpoint, "metadata", None)
    if not isinstance(metadata, Mapping):
        return ""
    return str(metadata.get("status") or metadata.get("checkpoint_status") or "").strip()


def _parse_timestamp(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        parsed = value
    elif isinstance(value, str) and value.strip():
        raw = value.strip()
        if raw.endswith("Z"):
            raw = raw[:-1] + "+00:00"
        try:
            parsed = datetime.fromisoformat(raw)
        except ValueError:
            return None
    else:
        return None
    if parsed.tzinfo is None:
        return parsed.replace(tzinfo=UTC)
    return parsed.astimezone(UTC)


def _checkpoint_timestamp(checkpoint: Any) -> datetime | None:
    metadata = getattr(checkpoint, "metadata", None)
    checkpoint_data = getattr(checkpoint, "checkpoint", None)
    candidates: list[Any] = []
    if isinstance(metadata, Mapping):
        candidates.extend(
            [
                metadata.get("resolved_at"),
                metadata.get("expired_at"),
                metadata.get("created_at"),
                metadata.get("ts"),
            ]
        )
    if isinstance(checkpoint_data, Mapping):
        candidates.extend([checkpoint_data.get("ts"), checkpoint_data.get("created_at")])
    for candidate in candidates:
        parsed = _parse_timestamp(candidate)
        if parsed is not None:
            return parsed
    return None


def sweep_resolved_cell_checkpoints(
    router_or_checkpointer: TenantStateRouter | Any,
    *,
    older_than_days: int = 30,
    now: datetime | None = None,
    limit: int = 1000,
    dry_run: bool = False,
) -> CheckpointRetentionSummary:
    """Delete old resolved/expired checkpoint threads from the CELL checkpointer only."""
    checkpointer = (
        router_or_checkpointer.build_cell_checkpointer()
        if isinstance(router_or_checkpointer, TenantStateRouter)
        else router_or_checkpointer
    )
    list_checkpoints = getattr(checkpointer, "list", None)
    delete_thread = getattr(checkpointer, "delete_thread", None)
    if not callable(list_checkpoints) or not callable(delete_thread):
        raise RuntimeError("checkpoint retention sweep requires list() and delete_thread()")

    reference_time = (now or datetime.now(UTC)).astimezone(UTC)
    cutoff = reference_time - timedelta(days=older_than_days)
    scanned = 0
    skipped_recent = 0
    skipped_unresolved = 0
    skipped_missing_thread = 0
    skipped_missing_timestamp = 0
    deleted_threads: list[str] = []
    seen_threads: set[str] = set()

    for checkpoint in list_checkpoints(None, limit=limit):
        scanned += 1
        thread_id = _checkpoint_thread_id(checkpoint)
        if not thread_id or thread_id in seen_threads:
            skipped_missing_thread += 1
            continue
        if _checkpoint_status(checkpoint) not in RESOLVED_CHECKPOINT_STATUSES:
            skipped_unresolved += 1
            continue
        ts = _checkpoint_timestamp(checkpoint)
        if ts is None:
            skipped_missing_timestamp += 1
            continue
        if ts > cutoff:
            skipped_recent += 1
            continue
        seen_threads.add(thread_id)
        deleted_threads.append(thread_id)
        if not dry_run:
            delete_thread(thread_id)

    return CheckpointRetentionSummary(
        scanned=scanned,
        deleted=len(deleted_threads),
        skipped_recent=skipped_recent,
        skipped_unresolved=skipped_unresolved,
        skipped_missing_thread=skipped_missing_thread,
        skipped_missing_timestamp=skipped_missing_timestamp,
        dry_run=dry_run,
        deleted_threads=tuple(deleted_threads),
    )


__all__ = [
    "AgentStateTarget",
    "AgentStateTargetKind",
    "BoundTenantDatabase",
    "CheckpointRetentionSummary",
    "DEFAULT_CELL_PING_LOCK_TIMEOUT_SECONDS",
    "DEFAULT_STORE_SETUP_FAILURE_TTL_SECONDS",
    "DurableStoreRequired",
    "RESOLVED_CHECKPOINT_STATUSES",
    "SchemaProbe",
    "StateBackendKind",
    "TENANT_STATE_UNAVAILABLE_LABEL",
    "TenancyMode",
    "TenantStateConfig",
    "TenantStateRouter",
    "TenantStateUnavailable",
    "TenantStateUnavailableReason",
    "TenantStateValidation",
    "TenantTier",
    "current_bound_database",
    "current_tenant_id",
    "require_durable_memory_store",
    "resolve_agent_state_target",
    "run_organization_scope",
    "sweep_resolved_cell_checkpoints",
    "tenant_context_scope",
    "validate_state_config",
]
