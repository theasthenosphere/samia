"""samia.runtime.rem_subscribers.due — the subscriber due-conditions + cycle guards.

Layer 1 (Owns / Depends):
    Owns:    every REM subscriber's due_condition — the cheap predicates the
             driver calls to decide whether a subscriber genuinely has work this
             cycle (_due_consolidation / _due_tier2_merge / _merge_drainable /
             _due_contradiction_passive / _due_integrity_repair / _due_replay /
             _due_fact_extract / _due_consolidation_footing + the three
             skill-catalog due-conditions _due_skill_retirement / _due_skill_foundry
             / _due_keep_learning), the vector-index drift helpers (_live_node_count
             / _vector_index_node_count / _vector_index_drift), and the
             exactly-once-per-REM-cycle READ guards the skill due-conditions share
             (_rem_cycle_id / _already_ran_this_cycle / _mem_is_populated).
    Depends: .config (_integrity_repair_enabled + the re-exported rem_cycle/
             sleep_pressure), and — lazily, inside each predicate — the existing
             ops whose enable-flag / backlog the due-condition reads
             (merge_consumer.is_enabled/load_candidates, contradiction.passive_has_work,
             fact_extractor.fact_extract_enabled, vector._load_manifest,
             skill_retirement.queue_has_work, keep_learning.has_decisions).

Layer 2 (What / Why):
    What: each due_condition reads the SAME backlog signal the op itself drains, so
          a subscriber only runs when it has real work (no wasted REM cycles). The
          gated ops (tier2_merge / contradiction_passive / integrity_repair /
          fact_extract) read their enable flag here too — the DUE half of the
          double gate (the REM gate is the other half, at the subscriber's entry).
          The three skill-catalog ops AND-in a per-mem populated gate + an
          exactly-once-per-cycle cursor marker so a global-state op never re-snoozes
          a quiet memory.
    Why:  Q3 / the proposal's P2 — drift-gating keeps every subscriber a no-op when
          it has nothing to do, so a REM cycle with no backlog does little. The
          predicates fail-soft (an import/read error => not due, except replay which
          defaults due since a no-op replay is cheap) so a transient error never
          holds REM awake nor silently starves a due op.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .config import _integrity_repair_enabled, rem_cycle, sleep_pressure


# ---------------------------------------------------------------------------
# Due-conditions — each reads the SAME backlog sleep_pressure reads, so a
# subscriber only runs when it genuinely has work (no wasted REM cycles).
# ---------------------------------------------------------------------------


def _due_consolidation(mem: Path) -> bool:
    """Consolidation is due iff there are chains to audit (the surfacer's input).

    What: true when a chains/ dir with at least one chain file exists. The
          surfacer (re)produces .consolidation_candidates.json from chains.
    Why:  no chains => nothing to surface; skip the cycle.
    """
    chains = mem / "chains"
    if not chains.is_dir():
        return False
    try:
        return any(chains.glob("*.json"))
    except OSError:
        return False


def _due_tier2_merge(mem: Path) -> bool:
    """P1 dup-merge is due iff there are candidates to drain AND it is ENABLED.

    What: delegates the enable half to merge_consumer.is_enabled
          (ASTHENOS_TIER2_MERGE_ENABLED) and the work half to a non-empty
          .consolidation_candidates.json (the surfacer's output). True only when
          BOTH hold.
    Why:  Q5a — the DOUBLE gate's due half: the merge subscriber never enters the
          run loop unless the operator enabled the feature AND the surfacer has
          surfaced near-dup pairs to drain (the REM gate is the other half).
          Inert by default, mirroring the contradiction passive sweep.
    """
    try:
        from samia.core import merge_consumer as _mc
        if not _mc.is_enabled():
            return False
        return len(_mc.load_candidates(mem)) > 0
    except Exception:
        return False


def _merge_drainable(mem: Path) -> bool:
    """True iff a future machine REM cycle can drain the surfaced near-dup backlog.

    What: True only when the tier2_merge consumer is ENABLED
          (ASTHENOS_TIER2_MERGE_ENABLED via merge_consumer.is_enabled). The
          surfacer produces near-dup candidates; the tier2_merge subscriber drains
          them — but ONLY when merge is enabled. When merge is off the surfaced
          backlog is operator-gated (confirm-via-MCP), not machine-drainable.
    Why:  G2-2026-06-11 — the consolidation surfacer must report cursor-remaining
          work ONLY for the portion a machine cycle can actually drain. Gating the
          surfacer's "remaining" on this lets evaluate() reach REST when the only
          backlog left is operator-gated. Fail-soft to False (treat as NOT
          machine-drainable) so an import/read error never holds REM awake.
    """
    try:
        from samia.core import merge_consumer as _mc
        return bool(_mc.is_enabled())
    except Exception:
        return False


def _due_contradiction_passive(mem: Path) -> bool:
    """P3c is due iff there are nodes to sweep AND contradiction detection is ON.

    What: delegates to contradiction.passive_has_work — True only when
          ASTHENOS_CONTRADICTION_ENABLED is set (gate b) AND nodes/ is non-empty.
    Why:  the DOUBLE gate's due half — the sweep never even enters the run loop
          unless the operator enabled the feature and there is an index to
          reconcile (the REM gate is the other half). Inert by default.
    """
    try:
        from samia.runtime import contradiction as _con
        return _con.passive_has_work(mem)
    except Exception:
        return False


def _due_integrity_repair(mem: Path) -> bool:
    """Integrity consolidation-repair is due iff ENABLED AND there are nodes to repair.

    What: True only when ASTHENOS_INTEGRITY_REPAIR_ENABLED is set (the enable half of
          the double gate) AND nodes/ has at least one .md file (something to consolidate).
    Why:  FEAT-2026-06-07 granular-recall-repaired-decay P2 / Q3a — the subscriber never
          enters the run loop unless the operator enabled integrity repair and there is a
          corpus to heal (the REM gate is the other half). Inert by default, mirroring the
          contradiction passive sweep + tier2 merge.
    """
    if not _integrity_repair_enabled():
        return False
    nodes = mem / "nodes"
    if not nodes.is_dir():
        return False
    try:
        return any(nodes.glob("*.md"))
    except OSError:
        return False


def _due_replay(mem: Path) -> bool:
    """Replay/dreaming is due iff there is graph clutter to reconcile.

    What: true when the coactivation log has depth OR edges-grown-without-
          promotion is non-zero (the two signals replay/hebbian drain), read via
          sleep_pressure's own signal readers (single source of truth).
    Why:  replay is the heaviest op; only run it when there is genuine SWR /
          consolidation work to do.
    """
    try:
        coact, _ = sleep_pressure._read_coactivation_depth(mem)
        edges, _ = sleep_pressure._read_edges_unpromoted(mem)
        return (coact > 0.0) or (edges > 0.0)
    except Exception:
        # If the signal readers are unavailable, default to due (decay/consolidate
        # already ran first; a no-op replay is cheap relative to missing work).
        return True


def _due_fact_extract(mem: Path) -> bool:
    """Fact-extract is due iff the queue has work AND extraction is ENABLED.

    What: True only when ASTHENOS_FACT_EXTRACT_ENABLED is set (the enable half of
          the double gate, via fact_extractor.fact_extract_enabled) AND
          <mem>/.fact_extract_queue.jsonl exists with >= 1 line (the work half).
    Why:  FEAT-2026-06-10 P1 / Q4c — the DOUBLE gate's due half: the subscriber
          never enters the run loop unless the operator enabled extraction AND a
          producer has queued text (the REM gate is the other half; the drain
          re-checks the flag at its own entry — the single-layer gate the tree
          prefers). Cheap: a flag read short-circuits before any I/O when off.
          Inert by default, mirroring tier2_merge / contradiction_passive.
    """
    try:
        from samia.core import fact_extractor
        if not fact_extractor.fact_extract_enabled():
            return False
    except Exception:
        return False
    q = mem / ".fact_extract_queue.jsonl"
    if not q.exists():
        return False
    try:
        with q.open("rb") as f:
            return any(line.strip() for line in f)
    except OSError:
        return False


def _due_consolidation_footing(mem: Path) -> bool:
    """Consolidation-footing is due iff there is at least one node to consider.

    What: True when mem/nodes/ has at least one .md file (there are memories the
          GPU-FREE footing bookkeeping + enrichment-gated curriculum SELECTION can
          consider). Cheap — a single dir-glob short-circuit.
    Why:  FEAT-2026-06-13 P1-LIVE — no nodes => nothing to decay/select; skip the
          cycle. SINGLE-gate (NOT double-gated): the P1 bookkeeping is GPU-free and
          always safe to run inside REM; the GPU TRAINING half is the part gated by
          ASTHENOS_CONSOLIDATION_DISPATCH_ENABLED (read inside the helper, default
          OFF), so the due-condition only checks for work, not the dispatch flag.
    """
    nodes = mem / "nodes"
    if not nodes.is_dir():
        return False
    try:
        return any(nodes.glob("*.md"))
    except OSError:
        return False


# ---------------------------------------------------------------------------
# FEAT-2026-06-13-sewe-prune-keep-signal Phases 3+4 — exactly-once-per-REM-cycle
# READ guard + due-conditions for the three skill-catalog offline ops. (The
# matching WRITE guard _stamp_cycle lives in subscribers.py, since only the
# subscriber callables stamp the marker.)
# ---------------------------------------------------------------------------


def _rem_cycle_id(mem: Path) -> str:
    """The current REM-session id (rem_state.cycle_id), "" outside a cycle.

    What: reads rem_cycle.current_state(mem)["cycle_id"] — a fresh 12-hex id
          assigned at each enter_rem (a snooze-resume keeps the same id), cleared
          to None on wake.
    Why:  Phases 3+4 / integration note #3 — run_due_subscribers re-runs every DUE
          subscriber on EVERY STAY_REM tick of one sleep window, so an
          always-True due_fn would fire foundry_evaluate (heavy) many times per
          cycle. These ops are EXACTLY-ONCE-PER-CYCLE: the due_fn returns True only
          when the cursor's stored cycle marker != the current cycle_id, and the
          subscriber stamps the marker after running. Fail-soft to "".
    """
    try:
        cid = rem_cycle.current_state(Path(mem)).get("cycle_id")
    except Exception:
        return ""
    return str(cid) if cid else ""


def _already_ran_this_cycle(mem: Path, cursor_key: str) -> bool:
    """True iff this op already ran in the CURRENT REM cycle (cursor marker match).

    What: compares the cursor's stored "cycle_id" against the live REM cycle_id.
          A fresh cycle (id differs, or no cursor yet) => not-yet-run => not
          already ran. Outside REM (cycle_id == "") => treat as already-ran so the
          op never claims to be due when there is no cycle.
    Why:  the dedup half of the exactly-once-per-cycle contract (integration note
          #3). Fail-soft to False (allow the run) on any read error — a wasteful
          double-run is safe (foundry self-dedups emissions; retirement +
          aggregate are idempotent), a missed run is not.
    """
    cid = _rem_cycle_id(mem)
    if not cid:
        return True  # no live cycle -> nothing is due
    try:
        cur = rem_cycle.read_cursor(Path(mem), cursor_key)
    except Exception:
        return False
    return isinstance(cur, dict) and cur.get("cycle_id") == cid


def _mem_is_populated(mem: Path) -> bool:
    """True iff this memory has at least one node (mem/nodes/*.md).

    What: the cheap per-mem "there is memory worth a REM cycle" signal that
          consolidation_footing / vector_maintenance already use to settle a quiet
          system to REST.
    Why:  Phases 3+4 — the three skill-catalog ops read GLOBAL SEWE state (the
          retirement queue / review log), NOT per-mem state, so without a per-mem
          gate they would report work_remaining on EVERY memory whenever any SEWE
          history exists, perpetually re-snoozing REM (risk-3). AND-ing each due_fn
          with this per-mem signal keeps an empty/quiet mem at REST while letting a
          populated mem ride a cycle that is already justified by memory work.
    """
    nodes = Path(mem) / "nodes"
    if not nodes.is_dir():
        return False
    try:
        return any(nodes.glob("*.md"))
    except OSError:
        return False


def _due_skill_retirement(mem: Path) -> bool:
    """Retirement sweep is due iff the queue has work AND it has not run this cycle.

    What: True only when (a) this memory is populated (mem/nodes/*.md — the per-mem
          cycle-justification gate), (b) skill_retirement.queue_has_work() (>= 1
          queued approved-prune retirement) AND (c) the op has not already run in
          the current REM cycle (cursor cycle_id marker). Inert by default.
    Why:  Phase 3 / integration note #3 — the work-half + the exactly-once-per-
          cycle half + the per-mem gate (so an empty/quiet mem settles to REST
          rather than re-snoozing on a global queue). Fail-soft to False so a read
          error never holds REM awake.
    """
    if _already_ran_this_cycle(mem, "skill_retirement"):
        return False
    if not _mem_is_populated(mem):
        return False
    try:
        from samia.runtime import skill_retirement
        return skill_retirement.queue_has_work()
    except Exception:
        return False


def _due_skill_foundry(mem: Path) -> bool:
    """Foundry emission is due ONCE per REM cycle on a POPULATED memory.

    What: True iff (a) the op has not already run in the current REM cycle AND
          (b) this memory has at least one node (mem/nodes/*.md). The foundry
          recomputes skill scores + self-dedups emissions, so it has no per-mem
          BACKLOG — but it must NOT hold REM awake on a quiet/empty system. Gating
          on a populated mem (the same cheap signal footing/vector_maintenance
          use) means an empty mem reports NOT due, so work_remains settles to REST
          (it would otherwise be perpetually-due and re-snooze forever, risk-3).
    Why:  Phase 4a / integration note #3 — emission rides the REM cadence exactly
          once per sleep window on a system that has memory worth a cycle, off the
          50-tick heartbeat. Fail-soft to False on any read error — a missed
          emission simply re-fires next cycle.
    """
    if _already_ran_this_cycle(mem, "skill_foundry"):
        return False
    return _mem_is_populated(mem)


def _due_keep_learning(mem: Path) -> bool:
    """Keep-rate aggregator is due iff there is signal AND it has not run this cycle.

    What: True only when (a) this memory is populated (mem/nodes/*.md — the per-mem
          cycle-justification gate), (b) keep_learning.has_decisions() (>= 1 prune
          decision in the review log) AND (c) the op has not already run in the
          current REM cycle. Inert by default (no log == no work).
    Why:  Phase 4b / integration note #3 — advisory aggregation runs once per cycle
          over the review log; the per-mem gate keeps a quiet mem at REST rather
          than re-snoozing on the global review log. Fail-soft to False on error.
    """
    if _already_ran_this_cycle(mem, "keep_learning"):
        return False
    if not _mem_is_populated(mem):
        return False
    try:
        from samia.runtime import keep_learning
        return keep_learning.has_decisions()
    except Exception:
        return False


def _live_node_count(mem: Path) -> int:
    """Count live nodes/*.md files (the index's intended size). 0 on a missing dir."""
    nodes = mem / "nodes"
    if not nodes.is_dir():
        return 0
    try:
        return sum(1 for _ in nodes.glob("*.md"))
    except OSError:
        return 0


def _vector_index_node_count(mem: Path) -> int | None:
    """The vector index's recorded node_count (None when no index exists yet)."""
    try:
        from samia.core import vector as _vec
        m = _vec._load_manifest(mem)
    except Exception:
        return None
    nc = m.get("node_count") if isinstance(m, dict) else None
    return int(nc) if isinstance(nc, int) else None


def _vector_index_drift(mem: Path) -> bool:
    """due_condition: the vector index has drifted from the live node set.

    What: True iff the index's recorded node_count != the live nodes/*.md count
          (a cheap count comparison — NO per-node hashing), OR no index exists yet
          but live nodes do (the index must be built). The incremental build then
          re-syncs (manifest-cached, embeds only new/changed). This is the standing
          due-signal — drift is the only thing that warrants the (bounded) build.
    Why:  G4-2026-06-11 (operator choice 4a) — the index drifted because nothing
          rebuilt it automatically (today's atoms only entered via a MANUAL rebuild).
          Gating on a count-mismatch keeps the subscriber a no-op when the index is
          already in sync, so it never burns a REM cycle needlessly.
    """
    # DriftDecision — What: three-way — empty corpus => not due, live nodes but no
    #     index => due (first build), else due iff the recorded count != the live count.
    live = _live_node_count(mem)
    if live == 0:
        return False  # nothing to index -> not due (no thrash on an empty corpus)
    indexed = _vector_index_node_count(mem)
    if indexed is None:
        return True  # live nodes exist but no index -> due (first build)
    return indexed != live
# DriftDecision — Why: a bare count comparison (not per-node hashing) is the cheap drift
#     proxy that keeps this a no-op when the index is already in sync, so it never burns a
#     REM cycle needlessly; the no-index-but-nodes-exist case must trigger the first build.


def _due_entity_index(mem: Path) -> bool:
    """due_condition: the EMBED-FREE entity-bridge index is stale (cadence elapsed).

    What: True iff (a) this memory is populated (mem/nodes/*.md), (b) the op has not
          already run in the current REM cycle (cursor cycle_id marker), AND (c) the
          rebuild cadence (ASTHENOS_ENTITY_INDEX_REBUILD_S, default 1 day, cursor-
          tracked under "entity_index") has elapsed since the last rebuild — OR no
          index has ever been built (last_build_ts == 0). A populated mem with a
          fresh-enough index is NOT due.
    Why:  the include_vector=False fast recall path reads vector_index/entity_bridges
          .json (entity_index) to surface bridge hits for SENTENCE prompts. The
          entity index has NO cheap incremental path (build_index always rescans the
          whole tree), so unlike vector_maintenance it is gated purely on a long
          cadence rather than on count-drift — a daily rebuild keeps it fresh without
          rebuilding on every REM tick. Fail-soft to False (a missed rebuild simply
          re-fires next cycle; the one-shot install build keeps it working meanwhile).
    """
    if _already_ran_this_cycle(mem, "entity_index"):
        return False
    if not _mem_is_populated(mem):
        return False
    try:
        import time as _time
        from .config import _entity_index_rebuild_interval_s
        cur = rem_cycle.read_cursor(Path(mem), "entity_index")
        last = float(cur.get("last_build_ts", 0.0)) if isinstance(cur, dict) else 0.0
        return (_time.time() - last) >= _entity_index_rebuild_interval_s()
    except Exception:
        return False


# ─────────────────────────────────────────────
# [Asthenosphere] samia.runtime.rem_subscribers.due
# Author:     code_warrior
# Project:    Asthenosphere — STAM/TIDE
# Version:    1.0.0
# Phase:      Phase-B modularization — due-conditions carved from the
#             rem_subscribers monolith (ZERO behavior change in the carve), built
#             over FEAT-2026-06-07 REM cycle + the gated ops (tier2_merge /
#             contradiction_passive / integrity_repair / fact_extract) +
#             G2/G4-2026-06-11 drift gating + FEAT-2026-06-13-sewe-prune-keep-signal
#             Phases 3+4 (the exactly-once-per-cycle skill-catalog due-conditions).
# Layer:      runtime (REM subscriber plane — pure predicates, no daemon loop)
# Role:       the DUE half of every REM subscriber — the cheap drift/backlog
#             predicates the driver calls before running a subscriber, the
#             vector-index drift helpers, and the exactly-once-per-cycle READ
#             guards the three skill-catalog due-conditions share. The gated ops
#             read their enable flag here too (the due half of each double gate).
# Stability:  stable — pure predicates; the carve preserved every gate (the
#             enable-flag checks, the count comparison, the replay-defaults-due
#             fallback, the cycle_id marker + per-mem populated gate) byte-identical
#             to the monolith.
# ErrorModel: fail-soft — an import/read error => not due (so a transient fault
#             never starves a due op nor holds REM awake), EXCEPT _due_replay which
#             defaults due (a no-op replay is cheap vs missing work) and
#             _already_ran_this_cycle which fail-softs to False (a double-run is
#             safe; a missed run is not).
# Depends:    pathlib, typing (stdlib). .config (_integrity_repair_enabled,
#             rem_cycle, sleep_pressure). samia.core.{merge_consumer,fact_extractor,
#             vector} + samia.runtime.{contradiction,skill_retirement,keep_learning}
#             (all lazy, inside the predicate).
# Exposes:    _due_consolidation, _due_tier2_merge, _merge_drainable,
#             _due_contradiction_passive, _due_integrity_repair, _due_replay,
#             _due_fact_extract, _due_consolidation_footing, _due_skill_retirement,
#             _due_skill_foundry, _due_keep_learning, _live_node_count,
#             _vector_index_node_count, _vector_index_drift, _rem_cycle_id,
#             _already_ran_this_cycle, _mem_is_populated.
# Lines:      435
# ─────────────────────────────────────────────
# Updated:    2026-06-14
# Status:     active
