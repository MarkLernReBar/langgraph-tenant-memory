"""Persistence-neutral key-value store protocol plus in-memory and SQLite stores.

The ``MemoryStoreProtocol`` matches the subset of LangGraph's ``BaseStore``
interface used by :class:`~langgraph_tenant_memory.mounts.AuthorityScopedMemoryBackend`
(``get``, ``put``, ``search``, ``delete`` and their async twins), so callers can
run tests and offline demos with zero external dependencies or plug in a real
LangGraph ``PostgresStore`` / ``InMemoryStore`` directly.
"""

from __future__ import annotations

import copy
import json
import sqlite3
import threading
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import Any, Protocol, runtime_checkable


@dataclass(frozen=True)
class StoreItem:
    """One stored record inside a hierarchical tuple namespace."""

    namespace: tuple[str, ...]
    key: str
    value: dict[str, Any]
    created_at: datetime
    updated_at: datetime


@runtime_checkable
class MemoryStoreProtocol(Protocol):
    """Minimal sync + async contract compatible with LangGraph ``BaseStore``."""

    def get(self, namespace: tuple[str, ...], key: str) -> Any | None: ...

    async def aget(self, namespace: tuple[str, ...], key: str) -> Any | None: ...

    def put(self, namespace: tuple[str, ...], key: str, value: dict[str, Any]) -> None: ...

    async def aput(self, namespace: tuple[str, ...], key: str, value: dict[str, Any]) -> None: ...

    def search(
        self,
        namespace_prefix: tuple[str, ...],
        *,
        limit: int = 100,
        offset: int = 0,
    ) -> Sequence[Any]: ...

    async def asearch(
        self,
        namespace_prefix: tuple[str, ...],
        *,
        limit: int = 100,
        offset: int = 0,
    ) -> Sequence[Any]: ...

    def delete(self, namespace: tuple[str, ...], key: str) -> None: ...

    async def adelete(self, namespace: tuple[str, ...], key: str) -> None: ...


class InMemoryKeyValueStore:
    """Thread-safe in-memory reference store for tests and offline demos."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._data: dict[tuple[tuple[str, ...], str], StoreItem] = {}

    def get(self, namespace: tuple[str, ...], key: str) -> StoreItem | None:
        ns = tuple(str(part) for part in namespace)
        with self._lock:
            item = self._data.get((ns, key))
            if item is None:
                return None
            return StoreItem(
                namespace=item.namespace,
                key=item.key,
                value=copy.deepcopy(item.value),
                created_at=item.created_at,
                updated_at=item.updated_at,
            )

    async def aget(self, namespace: tuple[str, ...], key: str) -> StoreItem | None:
        return self.get(namespace, key)

    def put(self, namespace: tuple[str, ...], key: str, value: dict[str, Any]) -> None:
        ns = tuple(str(part) for part in namespace)
        now = datetime.now(UTC)
        with self._lock:
            existing = self._data.get((ns, key))
            created = existing.created_at if existing is not None else now
            self._data[(ns, key)] = StoreItem(
                namespace=ns,
                key=key,
                value=copy.deepcopy(dict(value)),
                created_at=created,
                updated_at=now,
            )

    async def aput(self, namespace: tuple[str, ...], key: str, value: dict[str, Any]) -> None:
        self.put(namespace, key, value)

    def search(
        self,
        namespace_prefix: tuple[str, ...],
        *,
        limit: int = 100,
        offset: int = 0,
    ) -> list[StoreItem]:
        prefix = tuple(str(part) for part in namespace_prefix)
        with self._lock:
            matches = [
                StoreItem(
                    namespace=item.namespace,
                    key=item.key,
                    value=copy.deepcopy(item.value),
                    created_at=item.created_at,
                    updated_at=item.updated_at,
                )
                for (ns, _key), item in sorted(self._data.items())
                if len(ns) >= len(prefix) and ns[: len(prefix)] == prefix
            ]
        return matches[offset : offset + limit]

    async def asearch(
        self,
        namespace_prefix: tuple[str, ...],
        *,
        limit: int = 100,
        offset: int = 0,
    ) -> list[StoreItem]:
        return self.search(namespace_prefix, limit=limit, offset=offset)

    def delete(self, namespace: tuple[str, ...], key: str) -> None:
        ns = tuple(str(part) for part in namespace)
        with self._lock:
            self._data.pop((ns, key), None)

    async def adelete(self, namespace: tuple[str, ...], key: str) -> None:
        self.delete(namespace, key)


class SQLiteKeyValueStore:
    """Durable single-file SQLite reference store using Python's built-in ``sqlite3``."""

    def __init__(self, path: str = ":memory:") -> None:
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(path, check_same_thread=False)
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS kv_store (
                namespace_json TEXT NOT NULL,
                item_key TEXT NOT NULL,
                value_json TEXT NOT NULL,
                created_at TEXT NOT NULL,
                updated_at TEXT NOT NULL,
                PRIMARY KEY (namespace_json, item_key)
            )
            """
        )
        self._conn.commit()

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    @staticmethod
    def _encode_ns(namespace: tuple[str, ...]) -> str:
        return json.dumps([str(part) for part in namespace], separators=(",", ":"))

    @staticmethod
    def _decode_row(row: tuple[Any, ...]) -> StoreItem:
        ns_json, key, value_json, created_at, updated_at = row
        ns = tuple(str(part) for part in json.loads(ns_json))
        value = json.loads(value_json)
        if not isinstance(value, Mapping):
            raise ValueError("stored JSON value must be a mapping")
        return StoreItem(
            namespace=ns,
            key=str(key),
            value=dict(value),
            created_at=datetime.fromisoformat(created_at),
            updated_at=datetime.fromisoformat(updated_at),
        )

    def get(self, namespace: tuple[str, ...], key: str) -> StoreItem | None:
        encoded = self._encode_ns(namespace)
        with self._lock:
            row = self._conn.execute(
                "SELECT namespace_json, item_key, value_json, created_at, updated_at "
                "FROM kv_store WHERE namespace_json = ? AND item_key = ?",
                (encoded, key),
            ).fetchone()
        return self._decode_row(row) if row is not None else None

    async def aget(self, namespace: tuple[str, ...], key: str) -> StoreItem | None:
        return self.get(namespace, key)

    def put(self, namespace: tuple[str, ...], key: str, value: dict[str, Any]) -> None:
        encoded = self._encode_ns(namespace)
        now = datetime.now(UTC).isoformat()
        payload = json.dumps(dict(value), sort_keys=True, separators=(",", ":"))
        with self._lock:
            existing = self._conn.execute(
                "SELECT created_at FROM kv_store WHERE namespace_json = ? AND item_key = ?",
                (encoded, key),
            ).fetchone()
            created = existing[0] if existing is not None else now
            self._conn.execute(
                """
                INSERT INTO kv_store (namespace_json, item_key, value_json, created_at, updated_at)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(namespace_json, item_key) DO UPDATE SET
                    value_json = excluded.value_json,
                    updated_at = excluded.updated_at
                """,
                (encoded, key, payload, created, now),
            )
            self._conn.commit()

    async def aput(self, namespace: tuple[str, ...], key: str, value: dict[str, Any]) -> None:
        self.put(namespace, key, value)

    def search(
        self,
        namespace_prefix: tuple[str, ...],
        *,
        limit: int = 100,
        offset: int = 0,
    ) -> list[StoreItem]:
        prefix = tuple(str(part) for part in namespace_prefix)
        with self._lock:
            rows = self._conn.execute(
                "SELECT namespace_json, item_key, value_json, created_at, updated_at "
                "FROM kv_store ORDER BY namespace_json, item_key"
            ).fetchall()
        matches: list[StoreItem] = []
        for row in rows:
            item = self._decode_row(row)
            if len(item.namespace) >= len(prefix) and item.namespace[: len(prefix)] == prefix:
                matches.append(item)
        return matches[offset : offset + limit]

    async def asearch(
        self,
        namespace_prefix: tuple[str, ...],
        *,
        limit: int = 100,
        offset: int = 0,
    ) -> list[StoreItem]:
        return self.search(namespace_prefix, limit=limit, offset=offset)

    def delete(self, namespace: tuple[str, ...], key: str) -> None:
        encoded = self._encode_ns(namespace)
        with self._lock:
            self._conn.execute(
                "DELETE FROM kv_store WHERE namespace_json = ? AND item_key = ?",
                (encoded, key),
            )
            self._conn.commit()

    async def adelete(self, namespace: tuple[str, ...], key: str) -> None:
        self.delete(namespace, key)


__all__ = [
    "InMemoryKeyValueStore",
    "MemoryStoreProtocol",
    "SQLiteKeyValueStore",
    "StoreItem",
]
