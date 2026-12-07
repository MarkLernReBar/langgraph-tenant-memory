"""Migration-only transactional LangGraph schema DDL under a DML-only runtime role.

LangGraph's built-in ``setup()`` cannot run on a search_path-pinned runtime pool:
every runtime checkout executes inside a transaction (where ``CREATE INDEX
CONCURRENTLY`` is rejected) and uses a DML-only runtime role with no DDL rights.

This module provisions the tenant schema exclusively through a migrator
connection inside one transaction:

1. Saves the connection's current ``search_path`` and sets a transaction-local
   ``search_path`` to the validated tenant schema.
2. Applies only unapplied checkpoint and base store migrations (never vector
   migrations), stripping ``CONCURRENTLY`` so index creation succeeds inside the
   transaction and recording each version index in ``checkpoint_migrations`` and
   ``store_migrations``.
3. Grants DML-only privileges (``USAGE`` + ``SELECT, INSERT, UPDATE, DELETE``)
   to the runtime application role when present, and revokes all access from
   public API roles (``anon``, ``authenticated``).
4. Restores the caller's original ``search_path`` before returning.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from contextlib import AbstractContextManager, nullcontext
from dataclasses import dataclass
from typing import Any, Protocol

from .pool import LANGGRAPH_SCHEMA, validate_schema_name

APP_ROLE_DEFAULT = "app_runtime"
REVOKED_ROLES_DEFAULT: tuple[str, ...] = ("anon", "authenticated")

CHECKPOINT_MIGRATIONS_TABLE = "checkpoint_migrations"
STORE_MIGRATIONS_TABLE = "store_migrations"

_CONCURRENTLY_RE = re.compile(r"\bCONCURRENTLY\s+", re.IGNORECASE)

#: Minimal reference DDL matching LangGraph's versioned migration table contract
#: so callers can test and run offline without installing ``langgraph``.
REFERENCE_CHECKPOINT_MIGRATIONS: tuple[str, ...] = (
    "CREATE TABLE IF NOT EXISTS checkpoint_migrations (v INTEGER PRIMARY KEY);",
    (
        "CREATE TABLE IF NOT EXISTS checkpoints ("
        "thread_id TEXT NOT NULL, checkpoint_ns TEXT NOT NULL DEFAULT '', "
        "checkpoint_id TEXT NOT NULL, checkpoint JSONB NOT NULL, "
        "PRIMARY KEY (thread_id, checkpoint_ns, checkpoint_id));"
    ),
    (
        "CREATE INDEX CONCURRENTLY IF NOT EXISTS checkpoints_thread_id_idx "
        "ON checkpoints(thread_id);"
    ),
)

REFERENCE_STORE_MIGRATIONS: tuple[str, ...] = (
    (
        "CREATE TABLE IF NOT EXISTS store ("
        "prefix TEXT NOT NULL, key TEXT NOT NULL, value JSONB NOT NULL, "
        "PRIMARY KEY (prefix, key));"
    ),
    "CREATE INDEX CONCURRENTLY IF NOT EXISTS store_prefix_idx ON store(prefix);",
)


class MigrationGuardError(RuntimeError):
    """Raised when schema DDL is attempted through a non-migrator connection."""


@dataclass(frozen=True)
class SchemaProvisioningPolicy:
    """Role grant and revocation rules applied after DDL succeeds."""

    app_role: str = APP_ROLE_DEFAULT
    revoked_roles: tuple[str, ...] = REVOKED_ROLES_DEFAULT

    def __post_init__(self) -> None:
        if self.app_role:
            validate_schema_name(self.app_role)
        for role in self.revoked_roles:
            validate_schema_name(role)


DEFAULT_PROVISIONING_POLICY = SchemaProvisioningPolicy()


@dataclass(frozen=True)
class SchemaStatus:
    """Read-only status of a tenant's LangGraph schema."""

    provisioned: bool
    stale: bool
    checkpoint_version: int
    store_version: int
    expected_checkpoint_version: int
    expected_store_version: int

    def as_tuple(self) -> tuple[bool, bool]:
        return (self.provisioned, self.stale)


@dataclass(frozen=True)
class MigrationResult:
    """Versions applied during one idempotent migration run."""

    schema: str
    checkpoint: tuple[int, ...]
    store: tuple[int, ...]

    def as_dict(self) -> dict[str, list[int]]:
        return {
            "checkpoint": list(self.checkpoint),
            "store": list(self.store),
        }


class DBConnectionProtocol(Protocol):
    """Connection surface accepted by :func:`schema_status` and migrations."""

    def cursor(self) -> AbstractContextManager[Any]: ...


def checkpoint_migrations() -> Sequence[str]:
    """Return installed LangGraph checkpoint migrations, or reference DDL offline."""
    try:
        from langgraph.checkpoint.postgres.base import BasePostgresSaver
    except ImportError:
        return REFERENCE_CHECKPOINT_MIGRATIONS
    return tuple(BasePostgresSaver.MIGRATIONS)


def store_migrations() -> Sequence[str]:
    """Return installed LangGraph BASE store migrations (never vector migrations)."""
    try:
        from langgraph.store.postgres.base import MIGRATIONS
    except ImportError:
        return REFERENCE_STORE_MIGRATIONS
    return tuple(MIGRATIONS)


def strip_concurrently(statement: str) -> str:
    """Remove ``CONCURRENTLY`` so index creation can run inside one transaction."""
    return _CONCURRENTLY_RE.sub("", statement)


def _quoted_identifier(name: str) -> str:
    return f'"{validate_schema_name(name)}"'


def _first_value(row: Any) -> Any:
    if row is None:
        return None
    if isinstance(row, dict):
        return next(iter(row.values()), None)
    return row[0]


def _fetch_value(cursor: Any, sql: str, params: Sequence[Any] = ()) -> Any:
    if params:
        cursor.execute(sql, list(params))
    else:
        cursor.execute(sql)
    return _first_value(cursor.fetchone())


def _role_exists(cursor: Any, role: str) -> bool:
    return bool(_fetch_value(cursor, "SELECT 1 FROM pg_roles WHERE rolname = %s", [role]))


def _max_version(cursor: Any, schema: str, table: str) -> int:
    qualified = f"{schema}.{table}"
    if _fetch_value(cursor, "SELECT to_regclass(%s)", [qualified]) is None:
        return -1
    value = _fetch_value(
        cursor,
        f"SELECT max(v) FROM {_quoted_identifier(schema)}.{_quoted_identifier(table)}",
    )
    return -1 if value is None else int(value)


def schema_status(
    connection: DBConnectionProtocol,
    *,
    schema: str = LANGGRAPH_SCHEMA,
    checkpoint_statements: Sequence[str] | None = None,
    store_statements: Sequence[str] | None = None,
) -> SchemaStatus:
    """Read-only probe returning whether ``schema`` is provisioned and current.

    Uses schema-qualified queries so the caller's ``search_path`` has no effect.
    ``provisioned`` is False when either migrations table is missing or empty.
    ``stale`` is True when a provisioned schema records fewer versions than the
    expected migration lists.
    """
    validated = validate_schema_name(schema)
    expected_cp = (
        len(checkpoint_migrations() if checkpoint_statements is None else checkpoint_statements) - 1
    )
    expected_st = (
        len(store_migrations() if store_statements is None else store_statements) - 1
    )
    with connection.cursor() as cursor:
        cp_version = _max_version(cursor, validated, CHECKPOINT_MIGRATIONS_TABLE)
        st_version = _max_version(cursor, validated, STORE_MIGRATIONS_TABLE)
    if cp_version < 0 or st_version < 0:
        return SchemaStatus(
            provisioned=False,
            stale=False,
            checkpoint_version=cp_version,
            store_version=st_version,
            expected_checkpoint_version=expected_cp,
            expected_store_version=expected_st,
        )
    stale = cp_version < expected_cp or st_version < expected_st
    return SchemaStatus(
        provisioned=True,
        stale=stale,
        checkpoint_version=cp_version,
        store_version=st_version,
        expected_checkpoint_version=expected_cp,
        expected_store_version=expected_st,
    )


def _apply_list(cursor: Any, schema: str, table: str, statements: Sequence[str]) -> list[int]:
    version = _max_version(cursor, schema, table)
    applied: list[int] = []
    for v in range(version + 1, len(statements)):
        cursor.execute(strip_concurrently(statements[v]))
        cursor.execute(f"INSERT INTO {table} (v) VALUES (%s)", [v])
        applied.append(v)
    return applied


def grant_and_revoke_roles(
    cursor: Any,
    schema: str,
    policy: SchemaProvisioningPolicy = DEFAULT_PROVISIONING_POLICY,
) -> None:
    """Grant DML-only rights to the runtime role and revoke public API roles."""
    quoted = _quoted_identifier(schema)
    if policy.app_role and _role_exists(cursor, policy.app_role):
        role = policy.app_role
        cursor.execute(f"GRANT USAGE ON SCHEMA {quoted} TO {role}")
        cursor.execute(
            f"GRANT SELECT, INSERT, UPDATE, DELETE ON ALL TABLES IN SCHEMA {quoted} TO {role}"
        )
        cursor.execute(
            f"ALTER DEFAULT PRIVILEGES IN SCHEMA {quoted} "
            f"GRANT SELECT, INSERT, UPDATE, DELETE ON TABLES TO {role}"
        )
    for role in policy.revoked_roles:
        if _role_exists(cursor, role):
            cursor.execute(f"REVOKE ALL ON SCHEMA {quoted} FROM {role}")
            cursor.execute(f"REVOKE ALL ON ALL TABLES IN SCHEMA {quoted} FROM {role}")


def _transaction_context(connection: Any) -> AbstractContextManager[Any]:
    tx_factory = getattr(connection, "transaction", None)
    if callable(tx_factory):
        return tx_factory()
    return nullcontext()


def apply_langgraph_migrations(
    connection: DBConnectionProtocol,
    *,
    schema: str = LANGGRAPH_SCHEMA,
    is_migrator: bool = True,
    checkpoint_statements: Sequence[str] | None = None,
    store_statements: Sequence[str] | None = None,
    policy: SchemaProvisioningPolicy = DEFAULT_PROVISIONING_POLICY,
) -> MigrationResult:
    """Create ``schema`` and bring its checkpoint and store tables up to date.

    Refuses non-migrator connections fail-closed. Executes inside one
    transaction, sets ``search_path`` transaction-locally via ``set_config``,
    applies missing versions idempotently with ``CONCURRENTLY`` stripped, grants
    DML-only permissions to the runtime role, and restores ``prior_search_path``.
    """
    if not is_migrator:
        raise MigrationGuardError(
            "apply_langgraph_migrations requires a migrator-credential connection"
        )
    validated = validate_schema_name(schema)
    quoted = _quoted_identifier(validated)
    cp_list = tuple(
        checkpoint_migrations() if checkpoint_statements is None else checkpoint_statements
    )
    st_list = tuple(store_migrations() if store_statements is None else store_statements)
    if not cp_list:
        raise ValueError("checkpoint_statements cannot be empty")
    if not st_list:
        raise ValueError("store_statements cannot be empty")

    with _transaction_context(connection):
        with connection.cursor() as cursor:
            prior_search_path = _fetch_value(cursor, "SELECT current_setting('search_path')")
            cursor.execute(f"CREATE SCHEMA IF NOT EXISTS {quoted}")
            cursor.execute("SELECT set_config('search_path', %s, true)", [quoted])
            cursor.execute(strip_concurrently(cp_list[0]))
            applied_checkpoint = _apply_list(
                cursor, validated, CHECKPOINT_MIGRATIONS_TABLE, cp_list
            )
            cursor.execute(
                f"CREATE TABLE IF NOT EXISTS {STORE_MIGRATIONS_TABLE} (v INTEGER PRIMARY KEY)"
            )
            applied_store = _apply_list(cursor, validated, STORE_MIGRATIONS_TABLE, st_list)
            grant_and_revoke_roles(cursor, validated, policy=policy)
            cursor.execute("SELECT set_config('search_path', %s, true)", [prior_search_path])
    return MigrationResult(
        schema=validated,
        checkpoint=tuple(applied_checkpoint),
        store=tuple(applied_store),
    )


__all__ = [
    "APP_ROLE_DEFAULT",
    "CHECKPOINT_MIGRATIONS_TABLE",
    "DBConnectionProtocol",
    "MigrationGuardError",
    "MigrationResult",
    "REFERENCE_CHECKPOINT_MIGRATIONS",
    "REFERENCE_STORE_MIGRATIONS",
    "REVOKED_ROLES_DEFAULT",
    "STORE_MIGRATIONS_TABLE",
    "SchemaProvisioningPolicy",
    "SchemaStatus",
    "apply_langgraph_migrations",
    "checkpoint_migrations",
    "grant_and_revoke_roles",
    "schema_status",
    "store_migrations",
    "strip_concurrently",
]
