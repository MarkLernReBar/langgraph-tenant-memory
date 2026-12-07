"""Capability-monotonic 4-window agent memory mounts.

Every agent run gets a composite filesystem composed of four distinct surfaces:

1. ``/knowledge/`` (or custom prefix): read-only, grant-filtered accepted
   knowledge wrapped in :class:`KnowledgeMountAdapter` with a per-run
   :class:`TraversalBudget`. Restricted entries return the exact same not-found
   answer as absent entries across ``read``, ``ls``, ``grep``, ``glob``, and
   ``download_files``.
2. ``/memories/agent/``: :class:`AuthorityScopedMemoryBackend` private notepad
   scoped per ``(tenant_id, agent_key, actor_segment)``. Actor A's private notes
   are unreachable by Actor B.
3. ``/memories/shared/``: :class:`AuthorityScopedMemoryBackend` explicitly shared
   organization memory scoped per ``(tenant_id, agent_key)``. Every write stamps
   an authority envelope carrying actor identity, writer's active source grants,
   provenance, and expiry. Reads fail closed unless the reader holds a superset
   of ``source_grants`` and the entry has not expired, so copying restricted
   text into shared memory can never widen its audience.
4. Default route (``/``): :class:`EphemeralStateBackend`, run-local scratch
   discarded when the run ends.
"""

from __future__ import annotations

import base64
import fnmatch
import hashlib
import logging
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from typing import Any, Literal, Protocol

from .store import InMemoryKeyValueStore, MemoryStoreProtocol

logger = logging.getLogger(__name__)

KNOWLEDGE_MOUNT_ROUTE = "/knowledge/"
AGENT_NOTEPAD_ROUTE = "/memories/agent/"
AGENT_SHARED_MEMORY_ROUTE = "/memories/shared/"

AGENT_NOTEPAD_NAMESPACE_ROOT = "agent-memory"
AGENT_SHARED_MEMORY_NAMESPACE_ROOT = "agent-shared-memory"
AGENT_LEGACY_DISPOSITION_NAMESPACE_ROOT = "agent-memory-disposition"

SOURCE_GRANT_METADATA_KEY = "memory_authority"
MEMORY_AUTHORITY_SCHEMA_VERSION = "agent-memory-authority.v1"

PRIVATE_MEMORY_AUDIENCE: Literal["private"] = "private"
SHARED_MEMORY_AUDIENCE: Literal["shared"] = "shared"
SYSTEM_ACTOR_SEGMENT = "system"

AGENT_PRIVATE_MEMORY_RETENTION = timedelta(days=180)
AGENT_SHARED_MEMORY_RETENTION = timedelta(days=30)

_HTML_COMMENT_RE = re.compile(r"<!--.*?-->", re.DOTALL)


class MemoryReadUnavailable(RuntimeError):
    """Raised on store transport errors, distinct from authority refusals."""


class KnowledgeWriteRefusedError(PermissionError):
    """Raised when a caller attempts to mutate the read-only knowledge mount."""


class TraversalBudgetExhausted(RuntimeError):
    """Raised when a run exceeds its read-only knowledge traversal budget."""


@dataclass
class TraversalBudget:
    """Bounded per-run operation counter for read-only knowledge traversal."""

    max_operations: int = 50
    used: int = 0

    def consume(self, operation: str = "read") -> None:
        if self.used >= self.max_operations:
            raise TraversalBudgetExhausted(
                f"knowledge traversal budget exhausted ({self.used}/{self.max_operations}) "
                f"before {operation}"
            )
        self.used += 1


@dataclass(frozen=True)
class ReadResult:
    file_data: dict[str, Any] | None = None
    error: str | None = None


@dataclass(frozen=True)
class WriteResult:
    path: str | None = None
    error: str | None = None


@dataclass(frozen=True)
class EditResult:
    path: str | None = None
    occurrences: int = 0
    error: str | None = None


@dataclass(frozen=True)
class DeleteResult:
    path: str | None = None
    error: str | None = None


@dataclass(frozen=True)
class LsResult:
    entries: list[dict[str, Any]] | None = None
    error: str | None = None


@dataclass(frozen=True)
class GrepMatch:
    path: str
    line_number: int
    line: str


@dataclass(frozen=True)
class GrepResult:
    matches: list[GrepMatch] | None = None
    error: str | None = None


@dataclass(frozen=True)
class GlobResult:
    matches: list[str] | None = None
    error: str | None = None


@dataclass(frozen=True)
class FileDownloadResponse:
    path: str
    content: bytes | None = None
    error: str | None = None


@dataclass(frozen=True)
class FileUploadResponse:
    path: str
    error: str | None = None


@dataclass(frozen=True)
class MemoryPermission:
    """First-match filesystem permission rule for mounted agent paths."""

    operations: tuple[Literal["read", "write"], ...]
    paths: tuple[str, ...]
    mode: Literal["allow", "deny"]


def _match_glob_path(pattern: str, path: str) -> bool:
    if pattern.endswith("/**"):
        prefix = pattern[:-3]
        if prefix == "":
            return path.startswith("/")
        return path == prefix or path.startswith(prefix + "/")
    return fnmatch.fnmatch(path, pattern)


def check_permission(
    permissions: Sequence[MemoryPermission],
    operation: Literal["read", "write"],
    path: str,
) -> Literal["allow", "deny"]:
    """Evaluate permission rules in declaration order (first match wins, default deny)."""
    for rule in permissions:
        if operation not in rule.operations:
            continue
        if any(_match_glob_path(pattern, path) for pattern in rule.paths):
            return rule.mode
    return "deny"


def default_mount_permissions(
    *,
    knowledge_route: str = KNOWLEDGE_MOUNT_ROUTE,
    private_route: str = AGENT_NOTEPAD_ROUTE,
    shared_route: str = AGENT_SHARED_MEMORY_ROUTE,
) -> tuple[MemoryPermission, ...]:
    """Read-only knowledge mount, read+write private/shared memory, default deny writes."""
    return (
        MemoryPermission(
            operations=("write",),
            paths=(knowledge_route.rstrip("/") + "/**",),
            mode="deny",
        ),
        MemoryPermission(
            operations=("read", "write"),
            paths=(private_route.rstrip("/") + "/**",),
            mode="allow",
        ),
        MemoryPermission(
            operations=("read", "write"),
            paths=(shared_route.rstrip("/") + "/**",),
            mode="allow",
        ),
        MemoryPermission(operations=("read",), paths=("/**",), mode="allow"),
        MemoryPermission(operations=("write",), paths=("/**",), mode="deny"),
    )


def unavailable_mount_permissions(
    *,
    knowledge_route: str = KNOWLEDGE_MOUNT_ROUTE,
) -> tuple[MemoryPermission, ...]:
    """Deny memory and knowledge writes when a run has no durable backend."""
    return (
        MemoryPermission(operations=("write",), paths=("/memories/**",), mode="deny"),
        MemoryPermission(
            operations=("write",),
            paths=(knowledge_route.rstrip("/") + "/**",),
            mode="deny",
        ),
        MemoryPermission(operations=("read",), paths=("/**",), mode="allow"),
        MemoryPermission(operations=("write",), paths=("/**",), mode="deny"),
    )


class GrantAuthorityProtocol(Protocol):
    """Server-side membership authority that resolves an actor's effective grants."""

    def effective_grants(self, *, tenant_id: str, actor_id: str) -> Sequence[str]: ...


def resolve_run_access_grants(
    *,
    tenant_id: str,
    actor_id: str | None,
    is_authenticated: bool,
    authority: GrantAuthorityProtocol | None = None,
) -> tuple[str, ...]:
    """Resolve an invoking actor's grants once per run from the server authority.

    Unauthenticated/system runs always receive ``()``. If the grant authority
    raises an error, visibility fails closed to ``()`` with a warning rather
    than assuming access.
    """
    actor = str(actor_id or "").strip()
    if not actor or not is_authenticated or authority is None:
        return ()
    try:
        return _normalized_grants(authority.effective_grants(tenant_id=tenant_id, actor_id=actor))
    except Exception as exc:
        logger.warning("run access grants unavailable; restricted entries stay hidden: %s", exc)
        return ()


def _utc_now() -> datetime:
    return datetime.now(UTC)


def _agent_key_text(agent_key: Any) -> str:
    return str(agent_key or "").strip() or "default_assistant"


def _actor_segment(actor: Any) -> str:
    text = str(actor or "").strip()
    return f"user:{text}" if text else SYSTEM_ACTOR_SEGMENT


def _normalized_grants(grants: Any) -> tuple[str, ...]:
    return tuple(sorted({str(grant).strip() for grant in (grants or ()) if str(grant).strip()}))


def _normalize_rel_path(path: str) -> str:
    cleaned = "/" + str(path or "").lstrip("/")
    return cleaned


def _not_found(file_path: str) -> str:
    return f"File '{file_path}' not found"


def _strip_html_comments(text: str) -> str:
    return _HTML_COMMENT_RE.sub("", text)


def _slice_lines(content: str, offset: int, limit: int) -> str:
    lines = content.splitlines()
    return "\n".join(lines[offset : offset + limit])


@dataclass(frozen=True)
class KnowledgeDocument:
    """One accepted knowledge page with optional required access grants."""

    path: str
    content: str
    required_grants: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        object.__setattr__(self, "path", _normalize_rel_path(self.path))
        object.__setattr__(self, "required_grants", _normalized_grants(self.required_grants))


class ReadOnlyKnowledgeBackend:
    """Accepted-only, grant-filtered, budget-bounded read-only knowledge mount."""

    def __init__(
        self,
        *,
        tenant_id: str,
        documents: Sequence[KnowledgeDocument],
        access_grants: Sequence[str] = (),
        budget: TraversalBudget | None = None,
    ) -> None:
        self.tenant_id = str(tenant_id)
        self._grants = set(_normalized_grants(access_grants))
        self._budget = budget or TraversalBudget()
        self._docs = {doc.path: doc for doc in documents}

    def _visible_docs(self) -> list[KnowledgeDocument]:
        return [
            doc
            for doc in sorted(self._docs.values(), key=lambda d: d.path)
            if set(doc.required_grants).issubset(self._grants)
        ]

    def read(self, file_path: str, offset: int = 0, limit: int = 2000) -> ReadResult:
        self._budget.consume("read")
        rel = _normalize_rel_path(file_path)
        doc = self._docs.get(rel)
        if doc is None or not set(doc.required_grants).issubset(self._grants):
            return ReadResult(error=_not_found(rel))
        return ReadResult(
            file_data={"content": _slice_lines(doc.content, offset, limit), "encoding": "utf-8"}
        )

    async def aread(self, file_path: str, offset: int = 0, limit: int = 2000) -> ReadResult:
        return self.read(file_path, offset=offset, limit=limit)

    def ls(self, path: str = "/") -> LsResult:
        self._budget.consume("ls")
        prefix = _normalize_rel_path(path).rstrip("/")
        entries = [
            {"path": doc.path, "size": len(doc.content.encode("utf-8"))}
            for doc in self._visible_docs()
            if prefix == "" or doc.path == prefix or doc.path.startswith(prefix + "/")
        ]
        return LsResult(entries=entries)

    def grep(
        self,
        pattern: str,
        path: str | None = None,
        glob: str | None = None,
        *,
        max_count: int | None = None,
    ) -> GrepResult:
        self._budget.consume("grep")
        compiled = re.compile(pattern)
        prefix = _normalize_rel_path(path).rstrip("/") if path else ""
        matches: list[GrepMatch] = []
        for doc in self._visible_docs():
            if prefix and not (doc.path == prefix or doc.path.startswith(prefix + "/")):
                continue
            if glob and not fnmatch.fnmatch(doc.path.lstrip("/"), glob.lstrip("/")):
                continue
            for idx, line in enumerate(doc.content.splitlines(), start=1):
                if compiled.search(line):
                    matches.append(GrepMatch(path=doc.path, line_number=idx, line=line))
                    if max_count is not None and len(matches) >= max_count:
                        return GrepResult(matches=matches)
        return GrepResult(matches=matches)

    def glob(self, pattern: str, path: str | None = None) -> GlobResult:
        self._budget.consume("glob")
        prefix = _normalize_rel_path(path).rstrip("/") if path else ""
        matched: list[str] = []
        for doc in self._visible_docs():
            if prefix and not (doc.path == prefix or doc.path.startswith(prefix + "/")):
                continue
            candidate = doc.path[len(prefix) :].lstrip("/") if prefix else doc.path.lstrip("/")
            if fnmatch.fnmatch(candidate, pattern) or fnmatch.fnmatch(doc.path, pattern):
                matched.append(doc.path)
        return GlobResult(matches=matched)

    def download_files(self, paths: Sequence[str]) -> list[FileDownloadResponse]:
        self._budget.consume("download_files")
        responses: list[FileDownloadResponse] = []
        for raw_path in paths:
            rel = _normalize_rel_path(raw_path)
            doc = self._docs.get(rel)
            if doc is None or not set(doc.required_grants).issubset(self._grants):
                responses.append(
                    FileDownloadResponse(path=raw_path, content=None, error="file_not_found")
                )
            else:
                responses.append(
                    FileDownloadResponse(path=raw_path, content=doc.content.encode("utf-8"))
                )
        return responses

    def write(self, file_path: str, content: str) -> WriteResult:
        raise KnowledgeWriteRefusedError(
            f"knowledge mount is read-only; submit corrections for '{file_path}' via review queue"
        )

    def edit(
        self,
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,
    ) -> EditResult:
        raise KnowledgeWriteRefusedError(
            f"knowledge mount is read-only; submit corrections for '{file_path}' via review queue"
        )

    def upload_files(self, files: Sequence[tuple[str, bytes]]) -> list[FileUploadResponse]:
        raise KnowledgeWriteRefusedError("knowledge mount is read-only; uploads are refused")

    def delete(self, file_path: str) -> DeleteResult:
        raise KnowledgeWriteRefusedError(
            f"knowledge mount is read-only; cannot delete '{file_path}'"
        )


class KnowledgeMountAdapter:
    """Converts typed read-only and budget refusals into structured result errors.

    Prevents expected model-facing refusals from crashing agent middleware while
    allowing unexpected infrastructure exceptions to propagate.
    """

    def __init__(self, backend: ReadOnlyKnowledgeBackend) -> None:
        self._backend = backend

    def ls(self, path: str = "/") -> LsResult:
        try:
            return self._backend.ls(path)
        except TraversalBudgetExhausted as exc:
            return LsResult(entries=None, error=str(exc))

    def read(self, file_path: str, offset: int = 0, limit: int = 2000) -> ReadResult:
        try:
            return self._backend.read(file_path, offset=offset, limit=limit)
        except TraversalBudgetExhausted as exc:
            return ReadResult(error=str(exc))

    async def aread(self, file_path: str, offset: int = 0, limit: int = 2000) -> ReadResult:
        return self.read(file_path, offset=offset, limit=limit)

    def grep(
        self,
        pattern: str,
        path: str | None = None,
        glob: str | None = None,
        *,
        max_count: int | None = None,
    ) -> GrepResult:
        try:
            return self._backend.grep(pattern, path, glob, max_count=max_count)
        except TraversalBudgetExhausted as exc:
            return GrepResult(error=str(exc))

    def glob(self, pattern: str, path: str | None = None) -> GlobResult:
        try:
            return self._backend.glob(pattern, path)
        except TraversalBudgetExhausted as exc:
            return GlobResult(error=str(exc))

    def download_files(self, paths: Sequence[str]) -> list[FileDownloadResponse]:
        try:
            return self._backend.download_files(paths)
        except TraversalBudgetExhausted as exc:
            return [FileDownloadResponse(path=str(p), content=None, error=str(exc)) for p in paths]

    def write(self, file_path: str, content: str) -> WriteResult:
        try:
            return self._backend.write(file_path, content)
        except KnowledgeWriteRefusedError as exc:
            return WriteResult(error=str(exc))

    async def awrite(self, file_path: str, content: str) -> WriteResult:
        return self.write(file_path, content)

    def edit(
        self,
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,
    ) -> EditResult:
        try:
            return self._backend.edit(file_path, old_string, new_string, replace_all=replace_all)
        except KnowledgeWriteRefusedError as exc:
            return EditResult(error=str(exc))

    async def aedit(
        self,
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,
    ) -> EditResult:
        return self.edit(file_path, old_string, new_string, replace_all=replace_all)

    def upload_files(self, files: Sequence[tuple[str, bytes]]) -> list[FileUploadResponse]:
        try:
            return self._backend.upload_files(files)
        except KnowledgeWriteRefusedError as exc:
            return [FileUploadResponse(path=str(p), error=str(exc)) for p, _ in files]

    async def aupload_files(self, files: Sequence[tuple[str, bytes]]) -> list[FileUploadResponse]:
        return self.upload_files(files)

    def delete(self, file_path: str) -> DeleteResult:
        try:
            return self._backend.delete(file_path)
        except KnowledgeWriteRefusedError as exc:
            return DeleteResult(error=str(exc))

    async def adelete(self, file_path: str) -> DeleteResult:
        return self.delete(file_path)


class EphemeralStateBackend:
    """Run-local scratchpad backend that never persists across runs."""

    def __init__(self) -> None:
        self._files: dict[str, dict[str, Any]] = {}

    def write(self, file_path: str, content: str) -> WriteResult:
        rel = _normalize_rel_path(file_path)
        self._files[rel] = {"content": content, "encoding": "utf-8"}
        return WriteResult(path=rel)

    async def awrite(self, file_path: str, content: str) -> WriteResult:
        return self.write(file_path, content)

    def read(self, file_path: str, offset: int = 0, limit: int = 2000) -> ReadResult:
        rel = _normalize_rel_path(file_path)
        data = self._files.get(rel)
        if data is None:
            return ReadResult(error=_not_found(rel))
        return ReadResult(
            file_data={"content": _slice_lines(data["content"], offset, limit), "encoding": "utf-8"}
        )

    async def aread(self, file_path: str, offset: int = 0, limit: int = 2000) -> ReadResult:
        return self.read(file_path, offset=offset, limit=limit)

    def edit(
        self,
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,
    ) -> EditResult:
        rel = _normalize_rel_path(file_path)
        data = self._files.get(rel)
        if data is None:
            return EditResult(error=f"Error: File '{rel}' not found")
        content = str(data["content"])
        if old_string not in content:
            return EditResult(error=f"String not found in '{rel}'")
        count = content.count(old_string) if replace_all else 1
        updated = (
            content.replace(old_string, new_string)
            if replace_all
            else content.replace(old_string, new_string, 1)
        )
        self._files[rel] = {"content": updated, "encoding": "utf-8"}
        return EditResult(path=rel, occurrences=count)

    async def aedit(
        self,
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,
    ) -> EditResult:
        return self.edit(file_path, old_string, new_string, replace_all=replace_all)

    def ls(self, path: str = "/") -> LsResult:
        prefix = _normalize_rel_path(path).rstrip("/")
        entries = [
            {"path": p, "size": len(str(data["content"]).encode("utf-8"))}
            for p, data in sorted(self._files.items())
            if prefix == "" or p == prefix or p.startswith(prefix + "/")
        ]
        return LsResult(entries=entries)

    def grep(
        self,
        pattern: str,
        path: str | None = None,
        glob: str | None = None,
        *,
        max_count: int | None = None,
    ) -> GrepResult:
        compiled = re.compile(pattern)
        prefix = _normalize_rel_path(path).rstrip("/") if path else ""
        matches: list[GrepMatch] = []
        for p, data in sorted(self._files.items()):
            if prefix and not (p == prefix or p.startswith(prefix + "/")):
                continue
            if glob and not fnmatch.fnmatch(p.lstrip("/"), glob.lstrip("/")):
                continue
            for idx, line in enumerate(str(data["content"]).splitlines(), start=1):
                if compiled.search(line):
                    matches.append(GrepMatch(path=p, line_number=idx, line=line))
                    if max_count is not None and len(matches) >= max_count:
                        return GrepResult(matches=matches)
        return GrepResult(matches=matches)

    def glob(self, pattern: str, path: str | None = None) -> GlobResult:
        prefix = _normalize_rel_path(path).rstrip("/") if path else ""
        matched: list[str] = []
        for p in sorted(self._files):
            if prefix and not (p == prefix or p.startswith(prefix + "/")):
                continue
            candidate = p[len(prefix) :].lstrip("/") if prefix else p.lstrip("/")
            if fnmatch.fnmatch(candidate, pattern) or fnmatch.fnmatch(p, pattern):
                matched.append(p)
        return GlobResult(matches=matched)

    def upload_files(self, files: Sequence[tuple[str, bytes]]) -> list[FileUploadResponse]:
        responses: list[FileUploadResponse] = []
        for raw_path, payload in files:
            rel = _normalize_rel_path(raw_path)
            self._files[rel] = {"content": payload.decode("utf-8"), "encoding": "utf-8"}
            responses.append(FileUploadResponse(path=raw_path))
        return responses

    def download_files(self, paths: Sequence[str]) -> list[FileDownloadResponse]:
        responses: list[FileDownloadResponse] = []
        for raw_path in paths:
            rel = _normalize_rel_path(raw_path)
            data = self._files.get(rel)
            if data is None:
                responses.append(
                    FileDownloadResponse(path=raw_path, content=None, error="file_not_found")
                )
            else:
                responses.append(
                    FileDownloadResponse(
                        path=raw_path,
                        content=str(data["content"]).encode("utf-8"),
                    )
                )
        return responses

    def delete(self, file_path: str) -> DeleteResult:
        rel = _normalize_rel_path(file_path)
        self._files.pop(rel, None)
        return DeleteResult(path=rel)


@dataclass(frozen=True)
class LegacyNotepadDisposition:
    """Non-destructive disposition manifest for pre-boundary depth-3 notes."""

    tenant_id: str
    agent_key: str
    namespace: tuple[str, ...]
    keys: tuple[str, ...]
    disposition: str
    marker_written: bool

    def as_dict(self) -> dict[str, Any]:
        return {
            "schema_version": MEMORY_AUTHORITY_SCHEMA_VERSION,
            "tenant_id": self.tenant_id,
            "agent_key": self.agent_key,
            "legacy_namespace": list(self.namespace),
            "keys": list(self.keys),
            "count": len(self.keys),
            "disposition": self.disposition,
            "marker_written": self.marker_written,
        }


class AuthorityScopedMemoryBackend:
    """Store-backed memory surface stamping authority envelopes and enforcing grant-superset reads.

    Two audiences share this backend:

    - ``private`` (``/memories/agent/``): namespace is
      ``(private_root, tenant_id, agent_key, actor_segment)``.
    - ``shared`` (``/memories/shared/``): namespace is
      ``(shared_root, tenant_id, agent_key)``. Requires an authenticated actor
      to write.

    Every write stamps ``SOURCE_GRANT_METADATA_KEY`` with ``schema_version``,
    ``audience``, ``actor_id``, ``source_grants``, ``provenance``, and
    ``expires_at``. Every read, list, grep, glob, edit, and download fails closed
    when an entry is unstamped, expired, belongs to another audience/actor, or
    carries any source grant the reader does not hold.
    """

    def __init__(
        self,
        *,
        store: MemoryStoreProtocol,
        tenant_id: str,
        agent_key: str,
        audience: Literal["private", "shared"],
        actor_key: str = "",
        source_grants: Sequence[str] = (),
        retention: timedelta | None = None,
        run_id: str = "",
        clock: Callable[[], datetime] | None = None,
        actor_resolver: Callable[[], str] | None = None,
    ) -> None:
        if audience not in (PRIVATE_MEMORY_AUDIENCE, SHARED_MEMORY_AUDIENCE):
            raise ValueError(f"unsupported memory audience: {audience!r}")
        self._store = store
        self._tenant_text = str(tenant_id)
        self._agent_text = _agent_key_text(agent_key)
        self._audience = audience
        self._actor_key = str(actor_key or "").strip()
        self._source_grants = _normalized_grants(source_grants)
        self._retention = retention
        self._run_id = str(run_id or "")
        self._clock = clock or _utc_now
        self._actor_resolver = actor_resolver

    @property
    def audience(self) -> str:
        return self._audience

    @property
    def tenant_id(self) -> str:
        return self._tenant_text

    @property
    def agent_key(self) -> str:
        return self._agent_text

    def _resolved_actor_text(self) -> str:
        if self._actor_resolver is not None:
            resolved = str(self._actor_resolver() or "").strip()
            if resolved:
                return resolved
        return self._actor_key

    def namespace(self) -> tuple[str, ...]:
        if self._audience == SHARED_MEMORY_AUDIENCE:
            return (
                AGENT_SHARED_MEMORY_NAMESPACE_ROOT,
                self._tenant_text,
                self._agent_text,
            )
        return (
            AGENT_NOTEPAD_NAMESPACE_ROOT,
            self._tenant_text,
            self._agent_text,
            _actor_segment(self._resolved_actor_text()),
        )

    def for_actor(self, actor_key: str) -> AuthorityScopedMemoryBackend:
        return AuthorityScopedMemoryBackend(
            store=self._store,
            tenant_id=self._tenant_text,
            agent_key=self._agent_text,
            audience=self._audience,  # type: ignore[arg-type]
            actor_key=actor_key,
            source_grants=self._source_grants,
            retention=self._retention,
            run_id=self._run_id,
            clock=self._clock,
            actor_resolver=self._actor_resolver,
        )

    def _envelope(self) -> dict[str, Any]:
        now = self._clock()
        actor = self._resolved_actor_text()
        return {
            "schema_version": MEMORY_AUTHORITY_SCHEMA_VERSION,
            "audience": self._audience,
            "actor_id": actor,
            "source_grants": list(self._source_grants),
            "provenance": {
                "writer": f"actor:{actor}" if actor else "actor:unknown",
                "agent_key": self._agent_text,
                "run_id": self._run_id,
                "written_at": now.isoformat(),
            },
            "expires_at": (
                (now + self._retention).isoformat() if self._retention is not None else None
            ),
        }

    def _encode_value(self, content: str, *, encoding: str = "utf-8") -> dict[str, Any]:
        return {
            "content": content,
            "encoding": encoding,
            SOURCE_GRANT_METADATA_KEY: self._envelope(),
        }

    def _item_eligible(self, item: Any) -> bool:
        value = getattr(item, "value", None)
        envelope = value.get(SOURCE_GRANT_METADATA_KEY) if isinstance(value, Mapping) else None
        if not isinstance(envelope, Mapping):
            return False
        if envelope.get("audience") != self._audience:
            return False
        if self._audience == PRIVATE_MEMORY_AUDIENCE:
            if str(envelope.get("actor_id") or "") != self._resolved_actor_text():
                return False
        expires_at = envelope.get("expires_at")
        if expires_at:
            try:
                expiry = datetime.fromisoformat(str(expires_at))
            except ValueError:
                return False
            if self._clock() >= expiry:
                return False
        required = _normalized_grants(envelope.get("source_grants") or ())
        return set(required).issubset(set(self._source_grants))

    def _shared_writer_refusal(self) -> str | None:
        if self._audience == SHARED_MEMORY_AUDIENCE and not self._resolved_actor_text():
            return "shared memory requires an authenticated actor; nothing was written"
        return None

    def _eligible_items(self) -> list[Any]:
        ns = self.namespace()
        try:
            items = self._store.search(ns, limit=1000)
        except (ConnectionError, TimeoutError, OSError) as exc:
            raise MemoryReadUnavailable("memory_read_unavailable") from exc
        return [
            item
            for item in items
            if tuple(str(part) for part in item.namespace) == ns and self._item_eligible(item)
        ]

    @staticmethod
    def _extract_content(item: Any) -> tuple[str, str]:
        value = item.value
        encoding = str(value.get("encoding") or "utf-8")
        raw = value.get("content", "")
        if isinstance(raw, list):
            return "\n".join(str(line) for line in raw), encoding
        return str(raw), encoding

    def write(self, file_path: str, content: str) -> WriteResult:
        refusal = self._shared_writer_refusal()
        if refusal is not None:
            return WriteResult(error=refusal)
        rel = _normalize_rel_path(file_path)
        self._store.put(self.namespace(), rel, self._encode_value(content))
        return WriteResult(path=rel)

    async def awrite(self, file_path: str, content: str) -> WriteResult:
        refusal = self._shared_writer_refusal()
        if refusal is not None:
            return WriteResult(error=refusal)
        rel = _normalize_rel_path(file_path)
        await self._store.aput(self.namespace(), rel, self._encode_value(content))
        return WriteResult(path=rel)

    def read(self, file_path: str, offset: int = 0, limit: int = 2000) -> ReadResult:
        rel = _normalize_rel_path(file_path)
        try:
            item = self._store.get(self.namespace(), rel)
        except (ConnectionError, TimeoutError, OSError) as exc:
            raise MemoryReadUnavailable("memory_read_unavailable") from exc
        if item is None or not self._item_eligible(item):
            return ReadResult(error=_not_found(rel))
        text, encoding = self._extract_content(item)
        return ReadResult(
            file_data={"content": _slice_lines(text, offset, limit), "encoding": encoding}
        )

    async def aread(self, file_path: str, offset: int = 0, limit: int = 2000) -> ReadResult:
        rel = _normalize_rel_path(file_path)
        try:
            item = await self._store.aget(self.namespace(), rel)
        except (ConnectionError, TimeoutError, OSError) as exc:
            raise MemoryReadUnavailable("memory_read_unavailable") from exc
        if item is None or not self._item_eligible(item):
            return ReadResult(error=_not_found(rel))
        text, encoding = self._extract_content(item)
        return ReadResult(
            file_data={"content": _slice_lines(text, offset, limit), "encoding": encoding}
        )

    def edit(
        self,
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,
    ) -> EditResult:
        refusal = self._shared_writer_refusal()
        if refusal is not None:
            return EditResult(error=refusal)
        rel = _normalize_rel_path(file_path)
        item = self._store.get(self.namespace(), rel)
        if item is None or not self._item_eligible(item):
            return EditResult(error=f"Error: File '{rel}' not found")
        text, _encoding = self._extract_content(item)
        if old_string not in text:
            return EditResult(error=f"String not found in '{rel}'")
        count = text.count(old_string) if replace_all else 1
        updated = (
            text.replace(old_string, new_string)
            if replace_all
            else text.replace(old_string, new_string, 1)
        )
        self._store.put(self.namespace(), rel, self._encode_value(updated))
        return EditResult(path=rel, occurrences=count)

    async def aedit(
        self,
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,
    ) -> EditResult:
        refusal = self._shared_writer_refusal()
        if refusal is not None:
            return EditResult(error=refusal)
        rel = _normalize_rel_path(file_path)
        item = await self._store.aget(self.namespace(), rel)
        if item is None or not self._item_eligible(item):
            return EditResult(error=f"Error: File '{rel}' not found")
        text, _encoding = self._extract_content(item)
        if old_string not in text:
            return EditResult(error=f"String not found in '{rel}'")
        count = text.count(old_string) if replace_all else 1
        updated = (
            text.replace(old_string, new_string)
            if replace_all
            else text.replace(old_string, new_string, 1)
        )
        await self._store.aput(self.namespace(), rel, self._encode_value(updated))
        return EditResult(path=rel, occurrences=count)

    def ls(self, path: str = "/") -> LsResult:
        prefix = _normalize_rel_path(path).rstrip("/")
        entries: list[dict[str, Any]] = []
        for item in self._eligible_items():
            key = _normalize_rel_path(str(item.key))
            if prefix == "" or key == prefix or key.startswith(prefix + "/"):
                text, _ = self._extract_content(item)
                entries.append({"path": key, "size": len(text.encode("utf-8"))})
        return LsResult(entries=entries)

    def grep(
        self,
        pattern: str,
        path: str | None = None,
        glob: str | None = None,
        *,
        max_count: int | None = None,
    ) -> GrepResult:
        compiled = re.compile(pattern)
        prefix = _normalize_rel_path(path).rstrip("/") if path else ""
        matches: list[GrepMatch] = []
        for item in self._eligible_items():
            key = _normalize_rel_path(str(item.key))
            if prefix and not (key == prefix or key.startswith(prefix + "/")):
                continue
            if glob and not fnmatch.fnmatch(key.lstrip("/"), glob.lstrip("/")):
                continue
            text, _ = self._extract_content(item)
            for idx, line in enumerate(text.splitlines(), start=1):
                if compiled.search(line):
                    matches.append(GrepMatch(path=key, line_number=idx, line=line))
                    if max_count is not None and len(matches) >= max_count:
                        return GrepResult(matches=matches)
        return GrepResult(matches=matches)

    def glob(self, pattern: str, path: str | None = None) -> GlobResult:
        prefix = _normalize_rel_path(path).rstrip("/") if path else ""
        matched: list[str] = []
        for item in self._eligible_items():
            key = _normalize_rel_path(str(item.key))
            if prefix and not (key == prefix or key.startswith(prefix + "/")):
                continue
            candidate = key[len(prefix) :].lstrip("/") if prefix else key.lstrip("/")
            if fnmatch.fnmatch(candidate, pattern) or fnmatch.fnmatch(key, pattern):
                matched.append(key)
        return GlobResult(matches=matched)

    def upload_files(self, files: Sequence[tuple[str, bytes]]) -> list[FileUploadResponse]:
        refusal = self._shared_writer_refusal()
        if refusal is not None:
            return [FileUploadResponse(path=str(path), error=refusal) for path, _ in files]
        responses: list[FileUploadResponse] = []
        for raw_path, payload in files:
            rel = _normalize_rel_path(raw_path)
            try:
                content = payload.decode("utf-8")
                encoding = "utf-8"
            except UnicodeDecodeError:
                content = base64.standard_b64encode(payload).decode("ascii")
                encoding = "base64"
            self._store.put(self.namespace(), rel, self._encode_value(content, encoding=encoding))
            responses.append(FileUploadResponse(path=raw_path))
        return responses

    def download_files(self, paths: Sequence[str]) -> list[FileDownloadResponse]:
        ns = self.namespace()
        responses: list[FileDownloadResponse] = []
        for raw_path in paths:
            rel = _normalize_rel_path(raw_path)
            try:
                item = self._store.get(ns, rel)
            except (ConnectionError, TimeoutError, OSError) as exc:
                raise MemoryReadUnavailable("memory_read_unavailable") from exc
            if item is None or not self._item_eligible(item):
                responses.append(
                    FileDownloadResponse(path=raw_path, content=None, error="file_not_found")
                )
                continue
            text, encoding = self._extract_content(item)
            content_bytes = (
                base64.standard_b64decode(text) if encoding == "base64" else text.encode("utf-8")
            )
            responses.append(FileDownloadResponse(path=raw_path, content=content_bytes))
        return responses

    def delete(self, file_path: str) -> DeleteResult:
        refusal = self._shared_writer_refusal()
        if refusal is not None:
            return DeleteResult(error=refusal)
        rel = _normalize_rel_path(file_path)
        item = self._store.get(self.namespace(), rel)
        if item is None or not self._item_eligible(item):
            return DeleteResult(error=_not_found(rel))
        self._store.delete(self.namespace(), rel)
        return DeleteResult(path=rel)


def disposition_legacy_notepad(
    store: MemoryStoreProtocol,
    *,
    tenant_id: str,
    agent_key: str,
    record: bool = True,
) -> LegacyNotepadDisposition:
    """Fence pre-boundary depth-3 ``(agent-memory, tenant, agent)`` notes without deleting them.

    New actor-scoped entries sit at depth 4 and are ignored here.
    """
    tenant_text = str(tenant_id)
    agent_text = _agent_key_text(agent_key)
    namespace = (AGENT_NOTEPAD_NAMESPACE_ROOT, tenant_text, agent_text)
    items = store.search(namespace, limit=1000)
    keys = tuple(
        sorted(
            str(item.key)
            for item in items
            if tuple(str(part) for part in item.namespace) == namespace
        )
    )
    disposition = "retained_unread_requires_operator_review"
    marker_written = False
    if record:
        store.put(
            (AGENT_LEGACY_DISPOSITION_NAMESPACE_ROOT, tenant_text, agent_text),
            "disposition.json",
            {
                "schema_version": MEMORY_AUTHORITY_SCHEMA_VERSION,
                "disposition": disposition,
                "legacy_namespace": list(namespace),
                "keys": list(keys),
                "count": len(keys),
            },
        )
        marker_written = True
    return LegacyNotepadDisposition(
        tenant_id=tenant_text,
        agent_key=agent_text,
        namespace=namespace,
        keys=keys,
        disposition=disposition,
        marker_written=marker_written,
    )


@dataclass(frozen=True)
class RecallReceipt:
    """Audit record emitted when a durable note is actually injected into a prompt."""

    run_id: str
    tenant_id: str
    agent_key: str
    actor_id: str
    audience: str
    path: str
    note_id: str


@dataclass
class TenantMemoryMounts:
    """Composite 4-window filesystem routing reads/writes across isolated surfaces."""

    default: EphemeralStateBackend
    routes: dict[str, Any] = field(default_factory=dict)

    def _resolve_route(self, path: str) -> tuple[str, Any, str]:
        normalized = _normalize_rel_path(path)
        for prefix in sorted(self.routes.keys(), key=len, reverse=True):
            bare = prefix.rstrip("/")
            if normalized == bare or normalized.startswith(prefix):
                rel = normalized[len(bare) :] or "/"
                return prefix, self.routes[prefix], _normalize_rel_path(rel)
        return "/", self.default, normalized

    def for_actor(self, actor_key: str) -> TenantMemoryMounts:
        return TenantMemoryMounts(
            default=self.default,
            routes={
                route: (
                    backend.for_actor(actor_key)
                    if isinstance(backend, AuthorityScopedMemoryBackend)
                    else backend
                )
                for route, backend in self.routes.items()
            },
        )

    def read(self, file_path: str, offset: int = 0, limit: int = 2000) -> ReadResult:
        _prefix, backend, rel = self._resolve_route(file_path)
        return backend.read(rel, offset=offset, limit=limit)

    async def aread(self, file_path: str, offset: int = 0, limit: int = 2000) -> ReadResult:
        _prefix, backend, rel = self._resolve_route(file_path)
        return await backend.aread(rel, offset=offset, limit=limit)

    def write(self, file_path: str, content: str) -> WriteResult:
        _prefix, backend, rel = self._resolve_route(file_path)
        return backend.write(rel, content)

    async def awrite(self, file_path: str, content: str) -> WriteResult:
        _prefix, backend, rel = self._resolve_route(file_path)
        return await backend.awrite(rel, content)

    def edit(
        self,
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,
    ) -> EditResult:
        _prefix, backend, rel = self._resolve_route(file_path)
        return backend.edit(rel, old_string, new_string, replace_all=replace_all)

    async def aedit(
        self,
        file_path: str,
        old_string: str,
        new_string: str,
        replace_all: bool = False,
    ) -> EditResult:
        _prefix, backend, rel = self._resolve_route(file_path)
        return await backend.aedit(rel, old_string, new_string, replace_all=replace_all)

    def delete(self, file_path: str) -> DeleteResult:
        _prefix, backend, rel = self._resolve_route(file_path)
        return backend.delete(rel)

    def ls(self, path: str = "/") -> LsResult:
        _prefix, backend, rel = self._resolve_route(path)
        return backend.ls(rel)

    def grep(
        self,
        pattern: str,
        path: str | None = None,
        glob: str | None = None,
        *,
        max_count: int | None = None,
    ) -> GrepResult:
        _prefix, backend, rel = self._resolve_route(path or "/")
        return backend.grep(pattern, rel, glob, max_count=max_count)

    def glob(self, pattern: str, path: str | None = None) -> GlobResult:
        _prefix, backend, rel = self._resolve_route(path or "/")
        return backend.glob(pattern, rel)

    def upload_files(self, files: Sequence[tuple[str, bytes]]) -> list[FileUploadResponse]:
        responses: list[FileUploadResponse] = []
        for raw_path, payload in files:
            _prefix, backend, rel = self._resolve_route(raw_path)
            sub = backend.upload_files([(rel, payload)])[0]
            responses.append(FileUploadResponse(path=raw_path, error=sub.error))
        return responses

    def download_files(self, paths: Sequence[str]) -> list[FileDownloadResponse]:
        responses: list[FileDownloadResponse] = []
        for raw_path in paths:
            _prefix, backend, rel = self._resolve_route(raw_path)
            sub = backend.download_files([rel])[0]
            responses.append(
                FileDownloadResponse(path=raw_path, content=sub.content, error=sub.error)
            )
        return responses

    def memory_sources(self, permissions: Sequence[MemoryPermission]) -> list[str]:
        """Discover authority-eligible durable notes respecting effective read permissions."""
        sources: list[str] = []
        for route, backend in self.routes.items():
            if not isinstance(backend, AuthorityScopedMemoryBackend):
                continue
            for item in backend._eligible_items():
                full_path = route + str(item.key).lstrip("/")
                if check_permission(permissions, "read", full_path) == "allow":
                    sources.append(full_path)
        return sorted(set(sources))

    def load_run_memory(
        self,
        *,
        run_id: str,
        permissions: Sequence[MemoryPermission],
    ) -> tuple[dict[str, str], tuple[RecallReceipt, ...]]:
        """Refresh eligible notes for a run and return deterministic recall receipts.

        Re-evaluates grants, expiry, and actor scope from the store every run so
        stale checkpoint state can never leak revoked or expired notes.
        """
        sources = self.memory_sources(permissions)
        contents: dict[str, str] = {}
        receipts: list[RecallReceipt] = []
        for path in sources:
            res = self.read(path)
            if res.file_data is None:
                continue
            text = str(res.file_data.get("content") or "")
            contents[path] = text
            if not _strip_html_comments(text).strip():
                continue
            _prefix, backend, rel = self._resolve_route(path)
            if not isinstance(backend, AuthorityScopedMemoryBackend):
                continue
            note_id = hashlib.sha256(
                "\0".join((*backend.namespace(), rel)).encode("utf-8")
            ).hexdigest()
            receipts.append(
                RecallReceipt(
                    run_id=run_id,
                    tenant_id=backend.tenant_id,
                    agent_key=backend.agent_key,
                    actor_id=backend._resolved_actor_text(),
                    audience=backend.audience,
                    path=path,
                    note_id=note_id,
                )
            )
        return contents, tuple(receipts)


def build_tenant_memory_mounts(
    *,
    tenant_id: str,
    agent_key: str,
    run_id: str,
    store: MemoryStoreProtocol | None = None,
    knowledge_documents: Sequence[KnowledgeDocument] = (),
    budget: TraversalBudget | None = None,
    access_grants: Sequence[str] = (),
    actor_key: str = "",
    private_retention: timedelta | None = AGENT_PRIVATE_MEMORY_RETENTION,
    shared_retention: timedelta | None = AGENT_SHARED_MEMORY_RETENTION,
    clock: Callable[[], datetime] | None = None,
    actor_resolver: Callable[[], str] | None = None,
    knowledge_route: str = KNOWLEDGE_MOUNT_ROUTE,
    private_route: str = AGENT_NOTEPAD_ROUTE,
    shared_route: str = AGENT_SHARED_MEMORY_ROUTE,
) -> TenantMemoryMounts:
    """Assemble the four isolated mounts for one agent run."""
    backing_store: MemoryStoreProtocol = (
        store if store is not None else InMemoryKeyValueStore()
    )
    normalized_grants = _normalized_grants(access_grants)
    knowledge = KnowledgeMountAdapter(
        ReadOnlyKnowledgeBackend(
            tenant_id=tenant_id,
            documents=knowledge_documents,
            access_grants=normalized_grants,
            budget=budget,
        )
    )
    private_backend = AuthorityScopedMemoryBackend(
        store=backing_store,
        tenant_id=tenant_id,
        agent_key=agent_key,
        audience=PRIVATE_MEMORY_AUDIENCE,
        actor_key=actor_key,
        source_grants=normalized_grants,
        retention=private_retention,
        run_id=run_id,
        clock=clock,
        actor_resolver=actor_resolver,
    )
    shared_backend = AuthorityScopedMemoryBackend(
        store=backing_store,
        tenant_id=tenant_id,
        agent_key=agent_key,
        audience=SHARED_MEMORY_AUDIENCE,
        actor_key=actor_key,
        source_grants=normalized_grants,
        retention=shared_retention,
        run_id=run_id,
        clock=clock,
        actor_resolver=actor_resolver,
    )
    return TenantMemoryMounts(
        default=EphemeralStateBackend(),
        routes={
            knowledge_route: knowledge,
            private_route: private_backend,
            shared_route: shared_backend,
        },
    )


__all__ = [
    "AGENT_LEGACY_DISPOSITION_NAMESPACE_ROOT",
    "AGENT_NOTEPAD_NAMESPACE_ROOT",
    "AGENT_NOTEPAD_ROUTE",
    "AGENT_PRIVATE_MEMORY_RETENTION",
    "AGENT_SHARED_MEMORY_NAMESPACE_ROOT",
    "AGENT_SHARED_MEMORY_RETENTION",
    "AGENT_SHARED_MEMORY_ROUTE",
    "AuthorityScopedMemoryBackend",
    "DeleteResult",
    "EditResult",
    "EphemeralStateBackend",
    "FileDownloadResponse",
    "FileUploadResponse",
    "GlobResult",
    "GrantAuthorityProtocol",
    "GrepMatch",
    "GrepResult",
    "KNOWLEDGE_MOUNT_ROUTE",
    "KnowledgeDocument",
    "KnowledgeMountAdapter",
    "KnowledgeWriteRefusedError",
    "LegacyNotepadDisposition",
    "LsResult",
    "MEMORY_AUTHORITY_SCHEMA_VERSION",
    "MemoryPermission",
    "MemoryReadUnavailable",
    "PRIVATE_MEMORY_AUDIENCE",
    "ReadOnlyKnowledgeBackend",
    "ReadResult",
    "RecallReceipt",
    "SHARED_MEMORY_AUDIENCE",
    "SOURCE_GRANT_METADATA_KEY",
    "SYSTEM_ACTOR_SEGMENT",
    "TenantMemoryMounts",
    "TraversalBudget",
    "TraversalBudgetExhausted",
    "WriteResult",
    "build_tenant_memory_mounts",
    "check_permission",
    "default_mount_permissions",
    "disposition_legacy_notepad",
    "resolve_run_access_grants",
    "unavailable_mount_permissions",
]
