# STAM/TIDE Technical Specification

**Package:** `samia` (`asthenos-memory` MCP server)

## 1. System overview

STAM/TIDE is a file-backed associative memory engine over Markdown +
YAML-frontmatter nodes (`nodes/*.md`). It consists of:

1. **Semantic vector index** (`samia.core.vector`) — L2-normalized dense
   embeddings (`embeddings.npy` + `manifest.json`) with SHA-256 incremental
   caching and cross-embedder guards.
2. **Tiered decay engine** (`samia.core.tier`) — continuous relevance decay over
   `hot`, `warm`, `cold`, `frozen` tiers, modulated by material grade, salience,
   and Synaptic Tagging & Capture (STC).
3. **Bi-temporal validity** (`samia.core.temporal`) — `(valid_from, valid_to)`
   point-in-time and range queries.
4. **SITH multi-timescale temporal context** (`samia.core.temporal_recall_sith`)
   — leaky-integrator bank over log-spaced timescales with recall jump-back
   reinstatement.
5. **Hybrid retrieval and re-ranking** (`samia.core.mcp_server.search`) —
   term index, dense vector cosine, engram-RAG, ring-RAG, and bounded Hebbian
   co-activation neighbor expansion.

## 2. Mathematical formulation

### 2.1 Semantic vector space (`samia.core.vector`)

Each memory node $i$ maps to an L2-normalized embedding
$\mathbf{e}_i \in \mathbb{R}^d$ using
`sentence-transformers/all-MiniLM-L6-v2` by default ($d = 384$,
`MAX_TOKENS = 256`, mean-pooled). For a query $q$ with normalized embedding
$\mathbf{e}_q$, similarity is inner-product cosine over non-tombstoned rows:

$$s_{\text{vec}}(q, i) = \langle \mathbf{e}_q, \mathbf{e}_i \rangle = \sum_{j=1}^{d} e_{q,j} e_{i,j}$$

The manifest records `model_id` and `dim`; querying with a different embedder
raises `EmbedModelMismatch`.

### 2.2 Tiered decay — TIDE (`samia.core.tier`)

Node relevance $r \in [0, 1]$ maps to:

- `hot`: $r \ge 0.75$
- `warm`: $0.50 \le r < 0.75$
- `cold`: $0.25 \le r < 0.50$
- `frozen`: $0.00 \le r < 0.25$

`TIER_DECAY_INTERVAL_S = 21,600` s (6 h). If a node is untouched today,
$r_{t+1} = r_t$; otherwise the base rate $\alpha_g$ depends on grade:

- `enriched`: 0.001
- `fertile`: 0.01
- `natural` (default): 0.05
- `depleted`: 0.10
- `waste`: 0.20

Salience $s$ (`SALIENCE_DECAY_DAMPING = 0.9`) and STC capture score $c_{\text{STC}}$
(`STC_DECAY_DAMPING = 0.5`) combine additively under `DAMP_CAP = 0.95`:

$$D(s, c_{\text{STC}}) = \min\big(0.9 \cdot s + 0.5 \cdot c_{\text{STC}}, \; 0.95\big)$$

$$\alpha_{\text{eff}} = \alpha_g \cdot \big(1 - D(s, c_{\text{STC}})\big)$$

With `WARM_FRESHNESS_DAYS = 7` and `NEUTRAL = 0.5`:

$$T = \begin{cases} 0.5 & \text{if } \text{days\_since\_access} \le 7 \\ 0.0 & \text{if } \text{days\_since\_access} > 7 \end{cases}$$

$$r_{t+1} = r_t + (T - r_t) \cdot \alpha_{\text{eff}}$$

Nodes with `salience >= 0.85` (`SALIENCE_FREEZE_EXEMPT`) are exempt from
auto-freeze.

### 2.3 SITH temporal context (`samia.core.temporal_recall_sith`)

The SITH bank keeps $K = 6$ leaky-integrator context vectors
$\mathbf{t}_k \in \mathbb{S}^{d-1}$ with time constants

$$\tau = (900,\; 7200,\; 43200,\; 259200,\; 1209600,\; 5184000)\ \text{s}$$

(15 min, 2 h, 12 h, 3 d, 14 d, 60 d).

For elapsed wall-clock time $\Delta t$ and mean input vector $\bar{\mathbf{q}}$:

$$\rho_k = \exp\left(-\frac{\Delta t}{\tau_k}\right), \qquad
\tilde{\mathbf{t}}_k = \rho_k \mathbf{t}_k + \sqrt{1 - \rho_k^2}\,\bar{\mathbf{q}}, \qquad
\mathbf{t}_k \leftarrow \frac{\tilde{\mathbf{t}}_k}{\|\tilde{\mathbf{t}}_k\|_2}$$

At encode time (`hippocampus.materialize`), each engram stores an immutable
sidecar snapshot $\{\mathbf{c}_{h,k}\}_{k=1}^K$. At query time, with recall
jump-back reinstatement $\beta = 0.3$ (`SITH_JUMPBACK_BETA`), the probe vector
is nudged toward the chain's best encode snapshot:

$$\mathbf{t}_k' = (1 - \beta)\mathbf{t}_k + \beta \mathbf{c}_{\text{best},k}$$

The additive temporal-context cue for chain $c$ is:

$$\widehat{TC}_c = \sum_{h \in \text{hits} \cap c} g_h \sum_{k=1}^{K} \omega_k \cos(\mathbf{t}_k', \mathbf{c}_{h,k})$$

### 2.4 Hybrid retrieval and re-ranking (`samia.core.mcp_server.search`)

`memory_search` folds term-index, dense vector, engram-RAG, and ring-RAG hits,
records co-activation in `edges.db` before neighbor expansion, and applies three
post-retrieval re-ranking adjustments in `_rerank_hits`:

1. **Acronym match:** for a single uppercase acronym token, a matching node
   `term:` entry adds 0.30.
2. **Type weighting:** `reference` / `feedback` $\times 1.2$;
   `project` / `user` $\times 1.0$; `bug` / `session_offload` $\times 0.8$.
3. **Canonical source:** `source: docs` adds 0.05.

## 3. Evaluation artifacts

Isolated-store comparison scripts and their JSON results are under
`benchmarks/stamtide_demo/`. Summary tables and the run commands are in
`docs/STAM_TIDE_REPORT_2026-12-21.md`.

## 4. Implementation notes

- `samia.core.paths.resolve_memory_root` resolves the store root from
  `ASTHENOS_MEMORY_DIR` and default user-data paths.
- The CLI front end is `samia.cli`; the packaged MCP server is
  `samia.mcp_server_main`.
- The maintenance daemon is `samia.runtime.maintenanced`.
- Node frontmatter, chain manifests, vector manifests, integrity anchors, and
  biomimetic sidecars live under the configured memory directory.
