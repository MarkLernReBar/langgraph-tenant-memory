"""Tests for capability-monotonic 4-window memory mounts and actor/grant isolation."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime, timedelta
from typing import Any

import pytest

from langgraph_tenant_memory.mounts import (
    AGENT_LEGACY_DISPOSITION_NAMESPACE_ROOT,
    AGENT_NOTEPAD_NAMESPACE_ROOT,
    AGENT_SHARED_MEMORY_NAMESPACE_ROOT,
    SOURCE_GRANT_METADATA_KEY,
    KnowledgeDocument,
    MemoryReadUnavailable,
    TraversalBudget,
    build_tenant_memory_mounts,
    check_permission,
    default_mount_permissions,
    disposition_legacy_notepad,
    resolve_run_access_grants,
    unavailable_mount_permissions,
)
from langgraph_tenant_memory.store import (
    InMemoryKeyValueStore,
    MemoryStoreProtocol,
    SQLiteKeyValueStore,
)

TENANT_ID = "11111111-1111-1111-1111-111111111111"
AGENT_KEY = "workspace_assistant"
FINANCE_GRANT = "finance-restricted"
LEGAL_GRANT = "legal-restricted"
PRIVATE_PATH = "/memories/agent/notes.md"
SHARED_PATH = "/memories/shared/q4-forecast.md"


class AdvanceableClock:
    def __init__(self) -> None:
        self.now = datetime(2026, 1, 1, 12, 0, tzinfo=UTC)

    def __call__(self) -> datetime:
        return self.now

    def advance(self, delta: timedelta) -> None:
        self.now += delta


@pytest.fixture(params=["memory", "sqlite"])
def store(request: pytest.FixtureRequest) -> Any:
    if request.param == "memory":
        yield InMemoryKeyValueStore()
    else:
        s = SQLiteKeyValueStore(":memory:")
        yield s
        s.close()


def _mounts(
    store: MemoryStoreProtocol,
    *,
    actor: str,
    grants: tuple[str, ...] = (),
    clock: AdvanceableClock | None = None,
    private_retention: timedelta | None = timedelta(days=180),
    shared_retention: timedelta | None = timedelta(days=30),
    knowledge_docs: tuple[KnowledgeDocument, ...] = (),
    budget: TraversalBudget | None = None,
    actor_resolver: Any = None,
):
    return build_tenant_memory_mounts(
        tenant_id=TENANT_ID,
        agent_key=AGENT_KEY,
        run_id="run-1",
        store=store,
        knowledge_documents=knowledge_docs,
        budget=budget,
        access_grants=grants,
        actor_key=actor,
        private_retention=private_retention,
        shared_retention=shared_retention,
        clock=clock,
        actor_resolver=actor_resolver,
    )


def test_private_notepad_isolates_two_actors_in_same_tenant(store: MemoryStoreProtocol) -> None:
    alice = _mounts(store, actor="alice")
    bob = _mounts(store, actor="bob")

    assert alice.write(PRIVATE_PATH, "alice-private-draft").error is None
    assert "alice-private-draft" in alice.read(PRIVATE_PATH).file_data["content"]  # type: ignore[index]

    denied = bob.read(PRIVATE_PATH)
    assert denied.file_data is None
    assert denied.error == "File '/notes.md' not found"
    assert bob.ls("/memories/agent/").entries == []
    assert bob.grep("alice-private", path="/memories/agent/").matches == []
    assert bob.glob("*.md", path="/memories/agent/").matches == []
    dl = bob.download_files([PRIVATE_PATH])[0]
    assert dl.content is None
    assert dl.error == "file_not_found"


def test_async_private_paths_enforce_actor_boundary(store: MemoryStoreProtocol) -> None:
    alice = _mounts(store, actor="alice")
    bob = _mounts(store, actor="bob")

    async def scenario():
        w = await alice.awrite(PRIVATE_PATH, "async-secret")
        assert w.error is None
        return await alice.aread(PRIVATE_PATH), await bob.aread(PRIVATE_PATH)

    ok, denied = asyncio.run(scenario())
    assert ok.file_data is not None and "async-secret" in ok.file_data["content"]
    assert denied.file_data is None


def test_copying_restricted_note_into_shared_memory_cannot_widen_audience(
    store: MemoryStoreProtocol,
) -> None:
    alice = _mounts(store, actor="alice", grants=(FINANCE_GRANT,))
    carol = _mounts(store, actor="carol", grants=(FINANCE_GRANT, LEGAL_GRANT))
    bob = _mounts(store, actor="bob", grants=())

    write = alice.write(SHARED_PATH, "Q4 ARR projection: $42M (confidential)")
    assert write.error is None

    # Envelope carries writer's actor, source grants, provenance, and expiry.
    item = store.get((AGENT_SHARED_MEMORY_NAMESPACE_ROOT, TENANT_ID, AGENT_KEY), "/q4-forecast.md")
    assert item is not None
    envelope = item.value[SOURCE_GRANT_METADATA_KEY]
    assert envelope["audience"] == "shared"
    assert envelope["actor_id"] == "alice"
    assert envelope["source_grants"] == [FINANCE_GRANT]
    assert envelope["provenance"]["agent_key"] == AGENT_KEY
    assert envelope["expires_at"]

    # Superset holder reads cleanly.
    carol_read = carol.read(SHARED_PATH)
    assert carol_read.error is None
    assert carol_read.file_data is not None
    assert "$42M" in carol_read.file_data["content"]

    # Non-holder is refused across every read/discovery/edit/delete operation.
    bob_read = bob.read(SHARED_PATH)
    assert bob_read.file_data is None
    assert bob_read.error == "File '/q4-forecast.md' not found"
    assert bob.ls("/memories/shared/").entries == []
    assert bob.grep("42M", path="/memories/shared/").matches == []
    assert bob.glob("*.md", path="/memories/shared/").matches == []
    assert bob.edit(SHARED_PATH, "42M", "99M").error is not None
    assert bob.delete(SHARED_PATH).error is not None
    assert bob.download_files([SHARED_PATH])[0].error == "file_not_found"


def test_unrestricted_shared_note_reaches_other_actors(store: MemoryStoreProtocol) -> None:
    alice = _mounts(store, actor="alice", grants=())
    bob = _mounts(store, actor="bob", grants=())
    assert alice.write(SHARED_PATH, "Weekly standup is Tuesdays at 10am.").error is None
    res = bob.read(SHARED_PATH)
    assert res.error is None and res.file_data is not None
    assert "Tuesdays" in res.file_data["content"]


def test_revoked_grant_hides_actors_own_previous_private_note(store: MemoryStoreProtocol) -> None:
    granted = _mounts(store, actor="alice", grants=(FINANCE_GRANT,))
    assert granted.write(PRIVATE_PATH, "draft written while granted").error is None

    revoked = _mounts(store, actor="alice", grants=())
    denied = revoked.read(PRIVATE_PATH)
    assert denied.file_data is None
    assert denied.error == "File '/notes.md' not found"


def test_expired_shared_and_private_entries_fail_closed(store: MemoryStoreProtocol) -> None:
    clock = AdvanceableClock()
    writer = _mounts(
        store,
        actor="alice",
        grants=(),
        clock=clock,
        shared_retention=timedelta(minutes=5),
        private_retention=timedelta(minutes=10),
    )
    reader = _mounts(store, actor="bob", grants=(), clock=clock)

    writer.write(SHARED_PATH, "ephemeral-shared")
    writer.write(PRIVATE_PATH, "ephemeral-private")
    assert reader.read(SHARED_PATH).error is None
    assert writer.read(PRIVATE_PATH).error is None

    clock.advance(timedelta(minutes=6))
    assert reader.read(SHARED_PATH).file_data is None
    assert writer.read(PRIVATE_PATH).error is None

    clock.advance(timedelta(minutes=5))
    assert writer.read(PRIVATE_PATH).file_data is None


def test_system_run_cannot_write_shared_memory(store: MemoryStoreProtocol) -> None:
    system = _mounts(store, actor="", grants=())
    w = system.write(SHARED_PATH, "unattributable")
    assert w.error is not None and "authenticated actor" in w.error
    u = system.upload_files([(SHARED_PATH, b"unattributable")])[0]
    assert u.error is not None and "authenticated actor" in u.error


def test_unstamped_entries_fail_closed(store: MemoryStoreProtocol) -> None:
    ns = (AGENT_SHARED_MEMORY_NAMESPACE_ROOT, TENANT_ID, AGENT_KEY)
    store.put(ns, "/raw.md", {"content": "unstamped-entry", "encoding": "utf-8"})
    reader = _mounts(store, actor="alice", grants=(FINANCE_GRANT,))
    assert reader.read("/memories/shared/raw.md").file_data is None
    assert reader.ls("/memories/shared/").entries == []


def test_legacy_depth3_notepad_is_fenced_and_dispositioned_without_deletion(
    store: MemoryStoreProtocol,
) -> None:
    legacy_ns = (AGENT_NOTEPAD_NAMESPACE_ROOT, TENANT_ID, AGENT_KEY)
    store.put(legacy_ns, "/legacy.md", {"content": "pre-boundary shared note", "encoding": "utf-8"})

    alice = _mounts(store, actor="alice")
    alice.write(PRIVATE_PATH, "new-actor-scoped-note")
    assert alice.read("/memories/agent/legacy.md").file_data is None

    disp = disposition_legacy_notepad(store, tenant_id=TENANT_ID, agent_key=AGENT_KEY)
    assert disp.keys == ("/legacy.md",)
    assert disp.disposition == "retained_unread_requires_operator_review"
    assert disp.marker_written is True
    # Non-destructive: raw legacy row stays untouched.
    assert store.get(legacy_ns, "/legacy.md") is not None
    marker = store.get(
        (AGENT_LEGACY_DISPOSITION_NAMESPACE_ROOT, TENANT_ID, AGENT_KEY),
        "disposition.json",
    )
    assert marker is not None and marker.value["count"] == 1


def test_read_only_knowledge_mount_filters_grants_refuses_writes_and_bounds_budget(
    store: MemoryStoreProtocol,
) -> None:
    docs = (
        KnowledgeDocument("/public/overview.md", "Public company overview."),
        KnowledgeDocument(
            "/finance/q4.md",
            "Confidential Q4 ledger: $42M.",
            required_grants=(FINANCE_GRANT,),
        ),
    )
    granted = _mounts(store, actor="alice", grants=(FINANCE_GRANT,), knowledge_docs=docs)
    ungranted = _mounts(
        store,
        actor="bob",
        grants=(),
        knowledge_docs=docs,
        budget=TraversalBudget(max_operations=3),
    )

    assert granted.read("/knowledge/finance/q4.md").error is None
    # Restricted page behaves identically to absent page for non-holder.
    r_secret = ungranted.read("/knowledge/finance/q4.md")
    r_missing = ungranted.read("/knowledge/finance/does-not-exist.md")
    assert r_secret.file_data is None and r_missing.file_data is None
    assert r_secret.error == "File '/finance/q4.md' not found"
    assert ungranted.grep("ledger", path="/knowledge/").matches == []

    # 4th op hits traversal budget and converts cleanly to error result instead of raising.
    exhausted = ungranted.ls("/knowledge/")
    assert exhausted.entries is None
    assert exhausted.error is not None and "budget exhausted" in exhausted.error

    # Writes are refused as error results.
    w = granted.write("/knowledge/public/overview.md", "tampered")
    assert w.error is not None and "read-only" in w.error


def test_ephemeral_scratch_window_is_isolated_per_run(store: MemoryStoreProtocol) -> None:
    run1 = _mounts(store, actor="alice")
    run2 = _mounts(store, actor="alice")
    assert run1.write("/scratch/tmp.txt", "temp-only").error is None
    assert run1.read("/scratch/tmp.txt").file_data is not None
    assert run2.read("/scratch/tmp.txt").file_data is None


def test_grant_authority_resolution_fails_closed_on_error() -> None:
    class WorkingAuthority:
        def effective_grants(self, *, tenant_id: str, actor_id: str) -> tuple[str, ...]:
            return (FINANCE_GRANT, " ", FINANCE_GRANT)

    class BrokenAuthority:
        def effective_grants(self, *, tenant_id: str, actor_id: str) -> tuple[str, ...]:
            raise RuntimeError("RLS unavailable")

    assert resolve_run_access_grants(
        tenant_id=TENANT_ID, actor_id="alice", is_authenticated=True, authority=WorkingAuthority()
    ) == (FINANCE_GRANT,)
    assert (
        resolve_run_access_grants(
            tenant_id=TENANT_ID, actor_id=None, is_authenticated=False, authority=WorkingAuthority()
        )
        == ()
    )
    assert (
        resolve_run_access_grants(
            tenant_id=TENANT_ID,
            actor_id="alice",
            is_authenticated=True,
            authority=BrokenAuthority(),
        )
        == ()
    )


def test_permissions_and_recall_receipts_and_transport_errors(store: MemoryStoreProtocol) -> None:
    perms = default_mount_permissions()
    assert check_permission(perms, "write", "/knowledge/doc.md") == "deny"
    assert check_permission(perms, "read", "/knowledge/doc.md") == "allow"
    assert check_permission(perms, "write", PRIVATE_PATH) == "allow"
    assert check_permission(perms, "write", SHARED_PATH) == "allow"
    assert check_permission(perms, "write", "/other/file.txt") == "deny"

    unavail = unavailable_mount_permissions()
    assert check_permission(unavail, "write", PRIVATE_PATH) == "deny"
    assert check_permission(unavail, "write", SHARED_PATH) == "deny"

    alice = _mounts(store, actor="alice", grants=(FINANCE_GRANT,))
    alice.write(PRIVATE_PATH, "Remember quarterly close checklist.")
    alice.write("/memories/agent/empty.md", "<!-- comment only -->")
    contents, receipts = alice.load_run_memory(run_id="run-99", permissions=perms)
    assert PRIVATE_PATH in contents
    assert len(receipts) == 1
    assert receipts[0].path == PRIVATE_PATH
    assert receipts[0].audience == "private"
    assert len(receipts[0].note_id) == 64

    # Transport error surfaces as MemoryReadUnavailable instead of pretending empty memory.
    class FlakyStore(InMemoryKeyValueStore):
        def get(self, namespace: tuple[str, ...], key: str) -> Any:
            raise ConnectionError("redis timeout")

    flaky = _mounts(FlakyStore(), actor="alice")
    with pytest.raises(MemoryReadUnavailable):
        flaky.read(PRIVATE_PATH)
