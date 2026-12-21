# STAM/TIDE Report — 2026-12-21

**Package:** `samia` (`asthenos-memory` MCP server)

## 1. Overview

**STAM/TIDE** (**Sparse Temporal Associative Memory / Tiered Integrity Decay Engine**)
is a local-first, file-backed memory system over Markdown nodes with YAML
frontmatter. It stores memory nodes, retrieves them with lexical and vector
signals, decays and repairs them over time, and preserves superseded records for
historical queries.

The deployed Python package name (`samia`) and MCP server name
(`asthenos-memory`) are retained for compatibility.

## 2. Core mechanisms

### 2.1 Semantic vector index (`samia.core.vector`)

Each node is embedded with `sentence-transformers/all-MiniLM-L6-v2`
(`MAX_TOKENS = 256`, mean-pooled, 384 dimensions) and stored in
`embeddings.npy` with SHA-256 incremental caching. Queries use inner-product
cosine similarity over non-tombstoned rows. Cross-embedder queries raise
`EmbedModelMismatch` against the manifest (`model_id`, `dim`).

### 2.2 Tiered decay (`samia.core.tier`)

Relevance $r \in [0, 1]$ maps to four tiers (`hot` $\ge 0.75$,
`warm` $\ge 0.50$, `cold` $\ge 0.25$, `frozen` $< 0.25$). The decay interval is
`TIER_DECAY_INTERVAL_S = 21,600 s` (6 h). Per-grade decay rates are:

| grade | rate |
|---|---|
| enriched | 0.001 |
| fertile | 0.01 |
| natural | 0.05 |
| depleted | 0.10 |
| waste | 0.20 |

Salience damping is 0.9, Synaptic Tagging & Capture (STC) damping is 0.5, and
the combined damping cap is 0.95. A node with `salience >= 0.85`
(`SALIENCE_FREEZE_EXEMPT`) is exempt from auto-freeze.

### 2.3 Valid-time history (`samia.core.temporal`)

Nodes carry `(valid_from, valid_to)` intervals supporting point-in-time (`at`)
and range queries. The helper refresh path `decay_tick` and the store skeleton
live in `samia.core.tier` and `samia.cli`.

### 2.4 SITH temporal context (`samia.core.temporal_recall_sith`)

The SITH module maintains a bank of $K = 6$ leaky-integrator context vectors
with log-spaced time constants (15 min, 2 h, 12 h, 3 d, 14 d, 60 d) and a
recall jump-back reinstatement constant `SITH_JUMPBACK_BETA = 0.3`.

### 2.5 Hybrid retrieval and re-ranking (`samia.core.mcp_server.search`)

`memory_search` combines the term index, dense vector cosine, engram-RAG, and
ring-RAG hits, records genuine co-activation in `edges.db`, and applies
post-retrieval re-ranking:

- acronym exact-match boost for a single uppercase acronym token;
- type multipliers: `reference` / `feedback` 1.2, `project` / `user` 1.0,
  `bug` / `session_offload` 0.8;
- canonical source bonus: `source: docs` adds 0.05.

## 3. Isolated-store evaluations

The scripts under `benchmarks/stamtide_demo/` run against temporary stores on
CPU and write their JSON results next to the script. They do not read or modify
a live memory store.

### 3.1 Supersession comparison on synthetic scenarios (`stamtide_multi_demo.py`)

Six synthetic scenarios (2 easy, 2 medium, 2 hard; the hard scenarios use
3-step `v1 -> v2 -> v3` chains), evaluated at `top_k = 2`. All arms are
implemented in `stamtide_multi_demo.py` and share the same scenario data.

| Arm | Recovered current | No resurrection | Clean pass | Easy | Medium | Hard |
|---|---:|---:|---:|---:|---:|---:|
| recent_only | 0/6 | 6/6 | 0/6 | 0/2 | 0/2 | 0/2 |
| bm25 | 4/6 | 1/6 | 1/6 | 1/2 | 0/2 | 0/2 |
| flat_vector | 5/6 | 0/6 | 0/6 | 0/2 | 0/2 | 0/2 |
| recency_vector | 6/6 | 0/6 | 0/6 | 0/2 | 0/2 | 0/2 |
| valid_time_vector | 6/6 | 6/6 | 6/6 | 2/2 | 2/2 | 2/2 |
| stam_tide | 6/6 | 6/6 | 6/6 | 2/2 | 2/2 | 2/2 |

The machine-readable output is in `stamtide_multi_demo_results.json`.

### 3.2 Uncleaned-handoff case (`stamtide_uncleaned_handoff_demo.py`)

When a newer plan arrives without a prefilled `valid_to` on the older plan
(both initially `valid_to: null`):

- `uncleaned_valid_time_filtered_vector` returned `["plan_v1.md", "plan_v2.md"]`
  (`resurrected_old_plan_v1: true`).
- `stam_tide_maintained` recorded `supersedes` / `superseded_by`, closed
  `valid_to` on `plan_v1.md`, and tombstoned `plan_v1.md` in the vector index:
  - current query: `["plan_v2.md"]` (`resurrected_old_plan_v1: false`);
  - historical query for `2026-12-05`: `["plan_v1.md"]`
    (`preserved_v1_for_history: true`).

The output is in `stamtide_uncleaned_handoff_demo_results.json`.

### 3.3 Three-arm supersession and abstention demo (`stamtide_supersession_demo.py`)

The script exercises a recent-only arm, a flat-vector arm, and the STAM/TIDE
maintained path on a temporary store. Machine-readable output is in
`stamtide_supersession_demo_results.json`.

## 4. Reproducing the demos

From the repository root, with the package dependencies installed:

```sh
python3 benchmarks/stamtide_demo/stamtide_multi_demo.py
python3 benchmarks/stamtide_demo/stamtide_uncleaned_handoff_demo.py
python3 benchmarks/stamtide_demo/stamtide_supersession_demo.py
```

The first run builds the default MiniLM embedder cache if needed; see the main
README for the model download controls.
