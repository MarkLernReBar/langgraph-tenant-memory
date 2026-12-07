# langgraph-tenant-memory

**Stop multi-tenant LangGraph agents from leaking Postgres search paths on transaction poolers, falling back onto shared checkpoint tables, or widening access when an actor copies restricted text into shared memory.**

`langgraph-tenant-memory` runs on Python 3.11+ with zero runtime dependencies and optional Postgres and LangGraph adapters. It combines transaction-local `SET LOCAL search_path` connection pools, deferred 3600-second pool retirement, migration-only DDL under a DML-only runtime role, fail-closed tenant routing, and capability-monotonic 4-window memory mounts.

[![CI](https://github.com/MarkLernReBar/langgraph-tenant-memory/actions/workflows/ci.yml/badge.svg)](https://github.com/MarkLernReBar/langgraph-tenant-memory/actions/workflows/ci.yml)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)
![Tests: 64 passed](https://img.shields.io/badge/tests-64%20passed-brightgreen)
![Dependencies: stdlib only](https://img.shields.io/badge/deps-stdlib%20only-brightgreen)
[![License: MIT](https://img.shields.io/badge/license-MIT-lightgrey)](LICENSE)

## Why standard approaches break

| Failure mode | What naive setups do | What langgraph-tenant-memory guarantees mechanically |
| --- | --- | --- |
| Cross-tenant schema leak on PgBouncer or Supavisor | Run session-level `SET search_path` or prepared statements on a transaction pooler (`:6543`), so backend state leaks onto the next client's transaction. | `SearchPathPinnedPool` opens a transaction on every checkout, runs the constant `SET LOCAL search_path TO langgraph` as the first statement, and keeps `prepare_threshold=None`. `build_pooler_config` refuses session-mode port `5432`. |
| Mid-run `PoolClosed` crashes during LLM waits | Close rotated or LRU-evicted pools once active checkouts drop to zero, even though a live run holds its saver while waiting minutes on an LLM response. | `TenantCheckpointPool` moves rotated and LRU-evicted pools into a retired queue and closes them only after `RETIRED_POOL_MAX_AGE_SECONDS` (3600s) or on `close_all()`. Zero active checkouts never triggers early close. |
| Silent fallback onto shared cell checkpoints | Catch missing tenant binds or unprovisioned schemas and fall back to the default checkpointer URI, mixing dedicated tenant threads into shared storage. | `TenantStateRouter` raises `TenantStateUnavailable` (`unbound`, `schema_missing`, or `schema_stale`) with zero fallback to cell factories. Negative schema probes are never cached, so a freshly migrated schema works on the next run. |
| Runtime DDL failures under a least-privilege role | Call LangGraph's `setup()` from application workers, which fails inside transactions on `CREATE INDEX CONCURRENTLY` or requires DDL grants on the app role. | `apply_langgraph_migrations` refuses non-migrator connections (`MigrationGuardError`), strips `CONCURRENTLY`, applies missing versions in one transaction, grants DML-only privileges to `app_runtime`, revokes `anon` and `authenticated`, and restores `search_path`. |
| Audience widening through shared agent memory | Store agent notes under one `(tenant, agent)` key, letting Actor B read Actor A's private notes or read restricted data copied into shared memory. | `AuthorityScopedMemoryBackend` isolates private notes at `(agent-memory, tenant, agent, user:<actor>)` and stamps every write with `memory_authority` (`actor_id`, `source_grants`, `provenance`, `expires_at`). Reads fail closed unless the reader holds a superset of `source_grants` and the entry is unexpired. |

## Verify in 30 seconds

Run the offline demo, test suite, linter, and type checker with Python 3.11+ and zero API keys:

```bash
git clone https://github.com/MarkLernReBar/langgraph-tenant-memory.git
cd langgraph-tenant-memory
python3 -m pip install -e ".[dev]"

# Offline proof: grant-monotonic shared memory, fail-closed routing,
# transactional migrations, SET LOCAL pin, and deferred pool retirement
PYTHONPATH=src python3 examples/demo.py

# Full test, lint, and type-check gates
PYTHONPATH=src python3 -m pytest -q
ruff check src tests examples
mypy src --ignore-missing-imports
```

Captured output from `PYTHONPATH=src python3 examples/demo.py`:

```text
1. capability-monotonic 4-window memory mounts
  ok    privileged actor (alice) wrote a finance-restricted note to /memories/shared/q4-copy.md
  ok    ungranted actor (bob) refused identically to missing file across read, ls, and grep
  ok    superset grant holder (carol) read the shared note cleanly
  ok    expired shared entry failed closed even for grant holder (carol)
2. fail-closed zero-fallback tenant checkpoint routing
  ok    unbound tenant context refused as tenant_agent_state_unavailable: unbound
  ok    missing langgraph schema refused as schema_missing with zero cell fallback
3. migration-only provisioning, SET LOCAL pin, and deferred LRU retirement
  ok    migrator applied checkpoint+store DDL transactionally and restored search_path
  ok    runtime checkout executed SET LOCAL search_path TO langgraph inside transaction
  ok    retired pool stayed open across 15-minute simulated LLM wait without PoolClosed
  ok    retired pool closed deterministically at 3600s hard cap

DEMO PASSED: 4-window mounts, fail-closed routing, SET LOCAL pin, deferred retirement
```

Install optional Postgres or LangGraph adapters when connecting to live databases:

```bash
python3 -m pip install -e ".[postgres,langgraph]"
```

## Architecture

Each agent run resolves both its durable persistence route and its four mounted memory windows from server-side tenant and actor context.

```mermaid
flowchart LR
    C["Run context<br/>tenant_id, tier, actor_id, grants"]
    R["TenantStateRouter<br/>fail-closed target resolver"]
    P["TenantCheckpointPool<br/>LRU cap 32, 3600s deferred retire"]
    S["SearchPathPinnedPool<br/>BEGIN + SET LOCAL search_path"]
    M["TenantMemoryMounts<br/>4 isolated windows"]

    C --> R
    R -->|"dedicated + probed"| P --> S
    R -->|"unbound / missing / stale"| X["TenantStateUnavailable<br/>zero cell fallback"]
    C --> M
    M --> W1["/knowledge/<br/>read-only, grant-filtered, budgeted"]
    M --> W2["/memories/agent/<br/>per-actor private, stamped"]
    M --> W3["/memories/shared/<br/>grant-superset reads, expiring"]
    M --> W4["/ (default)<br/>ephemeral run scratch"]
```

### Transaction-local pools and deferred retirement

`TenantCheckpointPool` caches one `SearchPathPinnedPool` per registered runtime alias and validates its SHA-256 credential fingerprint on every lookup. The fingerprint covers `host`, `port`, `user`, `dbname`, and `sha256(password)`, so a password-only rotation builds a replacement pool without restarting the process. `AgentStateConnection.__repr__` and `TenantDatabaseConfig.__repr__` redact passwords and fingerprints.

Superseded and LRU-evicted pools move to a retired list and remain open for `RETIRED_POOL_MAX_AGE_SECONDS` (3600s). An agent turn spends most of its wall clock waiting on model inference with zero connections checked out, so checking idle counts would close pools out from under active runs. With `min_size=0` and `max_idle=60.0`, retired pools hold no idle sockets while waiting for the 3600s cap.

### Migration-only transactional schema DDL

`apply_langgraph_migrations` provisions the tenant's `langgraph` schema during migrations rather than at runtime. It enforces four rules:

1. Reject non-migrator connections with `MigrationGuardError`.
2. Strip `CONCURRENTLY` from index statements so all checkpoint and base store migrations execute inside one transaction without applying `VECTOR_MIGRATIONS`.
3. Grant `USAGE` and `SELECT, INSERT, UPDATE, DELETE` (plus matching default privileges) to `app_runtime`, never `CREATE`, `TRUNCATE`, or `ALL PRIVILEGES`, and revoke `anon` and `authenticated`.
4. Restore the caller's original `search_path` before exiting the transaction.

`schema_status` runs read-only, schema-qualified probes (`to_regclass` and `max(v)`). `TenantStateRouter` caches positive probes in a `WeakKeyDictionary` keyed by pool object so credential rotation triggers a fresh probe, while missing or stale schemas are never cached.

### Fail-closed tenant routing

Under `TenancyMode.SEPARATE_SCHEMA`, `resolve_agent_state_target` resolves the active `ContextVar` state in strict order:

1. Routing disabled returns `CELL`.
2. Cross-tenant mismatch inside `run_organization_scope` returns `UNBOUND`.
3. A `TenantTier.SHARED` bind (even with a shard alias) returns `CELL`.
4. A `TenantTier.DEDICATED` bind returns `TENANT_ALIAS` only when a non-default alias is present, and raises `TenantStateUnavailable("unbound")` otherwise.
5. No database bind and no ambient tenant returns `CELL` for platform jobs.
6. An ambient tenant with no database bind returns `UNBOUND`, refusing to guess the shared cell.

### Capability-monotonic 4-window memory mounts

`build_tenant_memory_mounts` composes four isolated surfaces over one store (`MemoryStoreProtocol`, with built-in `InMemoryKeyValueStore` and `SQLiteKeyValueStore` or any LangGraph `BaseStore`):

- `/knowledge/` wraps `ReadOnlyKnowledgeBackend` inside `KnowledgeMountAdapter`. Restricted documents return the exact same `File '<path>' not found` error as absent files across `read`, `ls`, `grep`, `glob`, and `download_files`. Writes and `TraversalBudget` exhaustion return structured error results instead of crashing tool middleware.
- `/memories/agent/` namespaces entries under `(agent-memory, tenant_id, agent_key, user:<actor_id>)`. Pre-boundary depth-3 notes are fenced and can be recorded non-destructively with `disposition_legacy_notepad`.
- `/memories/shared/` namespaces entries under `(agent-shared-memory, tenant_id, agent_key)` and refuses unauthenticated system writes. Every write stamps `memory_authority` with `actor_id`, `source_grants`, `provenance`, and `expires_at`. Reads fail closed unless `set(required_grants).issubset(reader_grants)` and `clock() < expires_at`.
- `/` defaults to `EphemeralStateBackend`, isolated to a single run.

### Layout

```text
src/langgraph_tenant_memory/
  py.typed      PEP 561 typed marker
  pool.py       SearchPathPinnedPool, TenantCheckpointPool, InMemoryAliasRegistry
  schema.py     apply_langgraph_migrations, schema_status, grant_and_revoke_roles
  routing.py    TenantStateRouter, ContextVar scopes, cell-only retention sweep
  mounts.py     TenantMemoryMounts, AuthorityScopedMemoryBackend, KnowledgeMountAdapter
  store.py      MemoryStoreProtocol, InMemoryKeyValueStore, SQLiteKeyValueStore
examples/
  demo.py       offline proof covering all 4 mount windows, fail-closed routing, and retirement
tests/          64 tests covering pools, schema DDL, routing, and memory mounts
.github/workflows/ci.yml   ruff, mypy, pytest, demo, and wheel build on Python 3.11-3.14
```

<!-- PORTFOLIO_STACK_START -->
## Part of the Proof-Carrying Agents stack

This repository belongs to **Layer 3. Governed memory, proactive loops, and operator workspaces** in Mark Lerner's open-source [Proof-Carrying Agents portfolio](https://github.com/MarkLernReBar). Every repository replaces prompt guesswork with a mechanical check you can verify offline.

| Repository | Mechanical guarantee |
| --- | --- |
| [proactive-agent-loop](https://github.com/MarkLernReBar/proactive-agent-loop) | Self-hosted proactive agent runtime with quiet attention budgets, nightly dreaming, 2-hop procedural graphs, and skill ablation linting |
| [living-rulebook](https://github.com/MarkLernReBar/living-rulebook) | Human-in-the-loop rule calibration from spreadsheet and English edits to frozen scenario forks, AST logic docs, and SHA-256 bundles |
| [binah](https://github.com/MarkLernReBar/binah) | Full-stack RLS organizational memory engine with pairwise Trainer and nightly consolidation |
| **langgraph-tenant-memory** (this repo) | PgBouncer-safe SET LOCAL LangGraph pools and grant-monotonic 4-window memory mounts |
| [scoped-agent-kg](https://github.com/MarkLernReBar/scoped-agent-kg) | Transactional Neo4j agent KG with NodeIndexSeek tenant lenses and canonical edge dedup |
| [decisions-harness](https://github.com/MarkLernReBar/decisions-harness) | 19-ADR operator agent workspace with live source-backed artifacts and step rewind |

Explore all 6 layers and the complete 50-repository architecture map on the [MarkLernReBar profile](https://github.com/MarkLernReBar).
<!-- PORTFOLIO_STACK_END -->

## License

MIT. See [LICENSE](LICENSE).
