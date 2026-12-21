# Epiphanies — live turn-on readiness

_2026-06-16. The observational layer (P5 wiring + P6 correction) is built, tested, and
**certified safe to enable on the live store**. It is OFF by default. This is the operator's
go/no-go guide. Do not enable without the operator's explicit go-ahead._

## What it is

The harness-proven v3 episodic-binding model (`bio/balancing.py`) folded over the real
co-activation stream into a **separate** analysis store (`biomimetic/epiphanies_edges.json`).
It measures whether the graph heals — cg climbing past the diseased `count_genuine` mean of 0.05
— **without changing what the memory system does**.

## The defining safety guarantee

**Enabling the flag cannot change recall or promotion behavior.** The two hooks in `hebbian.py`
only (a) append each co-activation to a side archive and (b) write a separate analysis file.
They never touch `edge_weights.json`, the chains, the promotion path, or any node. Verified by
the additive audit (`test_epiphanies_scale.py`): after consolidate, node mtimes are unchanged and
only `epiphanies_*` files exist.

## Certification (all green)

| dimension | result |
|---|---|
| zero impact when OFF | regression test: flag off ⇒ byte-for-byte old behavior; hooks are no-ops |
| additive when ON | nodes untouched; only `epiphanies_*` written; no `edge_weights`/`chains` |
| recall hot-path cost | **42 µs/call** flag-on (one JSONL append); 1.4 µs flag-off |
| consolidate steady-state | persistent salience cache ⇒ **0** index queries on an unchanged store (0.69s→0.03s) |
| consolidate cold-start | warm budget (default 400 nodes/run) spreads first warm-up across runs — no single run stalls |
| consolidate cadence | throttled to ≥600 s between folds (rides the ~30 s pulse without re-running each time) |
| explosion control | 1,500 random co-activations ⇒ 0 attractors |
| fail-soft isolation | every entrypoint try/except; the consolidate hook is wrapped in `hebbian_consolidate` |
| full-suite regression | **737 passed, 1 skipped** across all of `samia/` |
| disk growth | archive pruned to 120 days; salience cache ≤ one entry/node |

## How to enable (a measurement window)

The live code runs inside the **`asthenos-memory` MCP server**
(`…/memory/tools/memory_mcp_server.py`, store at `…/memory/`). Enabling is two parts:

1. **Flag** — either a sentinel file (preferred, reversible, no config edit):
   ```
   touch  …/memory/biomimetic/.epiphanies_enabled      # (already created)
   ```
   or the env var `ASTHENOS_EPI_ENABLED=1` in the server's `env` block in `~/.claude.json`.
2. **Respawn the server** — the running process holds the old code in memory, so it must
   re-import: **restart Claude Code** (most reliable), or reconnect `asthenos-memory` via `/mcp`.

Optional tuning (sane defaults built in):
- `ASTHENOS_EPI_CONSOLIDATE_MIN_S` — min seconds between folds (default 600)
- `ASTHENOS_EPI_SAL_WARM_BUDGET` — max new node-salience computes per fold (default 400)

After respawn every recall is archived; the fold runs (throttled) at consolidation and writes
`biomimetic/epiphanies_edges.json`. Baseline for comparison: `results/live_baseline_pre_shadow.json`
(1 promotable attractor, cg-mean 0.0455).

## What to watch

- `epiphanies_edges.json` — per-edge `{cg, w, promotable, repetition_only, suppressed, terms}`.
  Compare the `cg` distribution and `promotable` count against the diseased baseline
  (`count_genuine` mean 0.05, 1 attractor). **A rising count of promotable edges = the heal.**
- `epiphanies.list_repetition_only(memory_dir)` — the Decision-A watch list: bindings carried by
  frequency alone. Eyeball these; if any is a genuine false association, call
  `epiphanies.reject_binding(memory_dir, a, b, reason)` (it re-promotes only if the association
  keeps recurring ≥3 more sittings — the K-recurrence override).
- First fold after enabling is the cold one (bounded by the warm budget); subsequent folds are
  cache-fast.

## Rollback

Unset `ASTHENOS_EPI_ENABLED` (or set 0) and restart the daemon — instant return to default
behavior. The `epiphanies_*` files can be deleted freely; nothing else references them.

## Not yet built (enhancements — do NOT gate turn-on)

P2 richer salience trajectories · P4 cohort edges + genuine-once ledger · P5-rem `edges.db` source
column + recall-lane (only load-bearing once L3/cohort produce non-genuine edges) · L3 linker.
The promotion of the measured cg into the **live** chain layer is deliberately deferred until the
heal is confirmed in a measurement window.
