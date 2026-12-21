# STAM/TIDE — Architecture

This document maps the packages in the repository. See the module docstrings and
tests for exact behavior.

## Package layout

```
samia/
  __init__.py            namespace marker
  cli.py                 `samia` command: init / daemon / mcp-server / status
  mcp_server_main.py     packaged stdio MCP server
  _install_probe.py      install capability probe used by `samia status`
  core/                  pure library plane (importable without the daemon)
  runtime/               process/runtime plane (maintenance daemon, REM, IPC client)
```

### core/

- `core/tier.py` — relevance tiers and decay.
- `core/attention.py` — working-set attention helpers.
- `core/vector.py`, `vector_contextual.py`, `vector_llm.py` — vector index build and
  query helpers.
- `core/context_extension/` — chainogram retrieval and budget/scheduling/replay
  primitives.
- `core/chain.py`, `core/temporal*.py`, `core/successor.py` — chain manifests,
  bi-temporal intervals, temporal recall and substrate helpers.
- `core/semantic_recall.py` — semantic atom arm and composer.
- `core/fact_extractor.py` — fact extraction producer.
- `core/ia.py` — compression, freeze/thaw, merge, forget, restore.
- `core/consolidation.py`, `core/merge_consumer/` — near-duplicate candidate
  detection and merge-candidate drain.
- `core/integrity/` — content-integrity decay and anchor repair.
- `core/hippocampus/` — Tier-1 engram and ring stores.
- `core/bio/` — Hebbian and Epiphanies associative-shadow modules.
- `core/web_store.py` — co-activation edge storage.
- `core/entity_index.py`, `core/external_ingest.py`, `core/ingest_*.py` — entity
  lookup and ingest pipeline/detector modules.
- `core/verification_chain.py` — operator promotion/verification records.
- `core/mcp_server/` — MCP tool backend functions.
- `core/*test_*.py`, `core/bio/test_*.py` — unit tests for the library plane.

### runtime/

- `runtime/maintenanced.py` — maintenance daemon (scheduler + watcher + REM loop).
- `runtime/scheduler.py`, `runtime/watcher.py`, `runtime/sleep_pressure.py` —
  scheduled jobs, filesystem watch, and REM pressure calculation.
- `runtime/rem_cycle/` — WAKE/REM state machine and offline-op registry.
- `runtime/rem_subscribers/` — REM-gated maintenance subscribers.
- `runtime/contradiction/` — contradiction detection, judge, and supersession store.
- `runtime/memory_guard.py` — pre-write validation staging.
- `runtime/inference.py`, `runtime/model_fetch.py`, `runtime/*_backend.py` —
  local inference backends and model registry/download gate.
- `runtime/ipc.py`, `runtime/client.py` — JSON-line Unix-socket IPC primitives and
  client library.
- `runtime/migrations/`, `runtime/backfill_salience_2026_06_11.py` — store
  migrations and salience backfill.
- `runtime/test_*.py` — runtime tests.

## Memory store layout

A memory directory contains:

- `nodes/` — one Markdown node per memory, with YAML frontmatter.
- `chains/` — chain manifests.
- `biomimetic/` — co-activation edges, archive records, and derived indexes.
- `archive/` — restorable archived nodes and superseded snapshots.
- `index.json` — vector/index manifest.

`samia init` creates the skeleton (`nodes/`, `chains/`, `index.json`, `config.json`)
and prints MCP wiring instructions. It does not modify client configuration.

## Runtime flow

1. `samia-mcp-server` serves MCP tool calls over stdio; each tool delegates to
   `samia.core.mcp_server` with a resolved memory directory.
2. Writes pass through frontmatter validation and `runtime.memory_guard` staging.
3. Retrieval combines term lookup, vector similarity, chain/context retrieval,
   semantic atoms, and indexed co-activation signals where enabled.
4. `runtime.maintenanced` runs scheduled decay, watcher-driven index updates, and
   REM-gated maintenance subscribers.

## Configuration

Environment variables control store location, model loading, and feature flags.
Common variables:

- `ASTHENOS_MEMORY_DIR` — memory store root.
- `ASTHENOS_MODEL_AUTOFETCH` — `0` refuse downloads, `1` allow, unset prompt/refuse
  in non-interactive runs.
- `ASTHENOS_SEMANTIC_ARM_ENABLED` — enable the semantic atom arm.
- `ASTHENOS_FACT_EXTRACT_ENABLED`, `ASTHENOS_CONTRADICTION_ENABLED` — enable
  model-dependent maintenance arms.
- `ASTHENOS_CONTRADICTION_THRESHOLD`, `ASTHENOS_CONTRADICTION_JUDGE` — contradiction
  thresholds and judge gate.
