"""samia.runtime.rem_subscribers.subscribers — the REM subscriber callables.

Layer 1 (Owns / Depends):
    Owns:    the non-fact-extract subscriber callables (fn(mem) -> dict) — the
             thin gated wrappers that adapt each existing offline op to the REM
             driver's tick shape: _sub_consolidation / _sub_tier2_merge /
             _sub_contradiction_passive / _sub_integrity_repair /
             _sub_vector_maintenance / _sub_replay / _sub_consolidation_footing and
             the three skill-catalog ops _sub_skill_retirement / _sub_skill_foundry
             / _sub_keep_learning — plus the exactly-once-per-cycle WRITE guard
             _stamp_cycle (the skill ops stamp the cursor marker after running).
             (The fact-extract subscriber + its persistence subsystem live in the
             sibling fact_extract.py.)
    Depends: .config (rem_cycle gate/cursor, sleep_pressure signal readers, _log,
             _integrity_repair_enabled, _vector_full_rebuild_interval_s, the budgets
             + the consolidation threshold), .due (_rem_cycle_id, for the WRITE
             guard's marker), and — lazily, inside each callable — the existing ops
             each wraps (consolidation, merge_consumer, contradiction, integrity,
             vector, context_extension.idle_replay_tick,
             consolidation.footing_subscriber, skill_retirement, skill_foundry,
             keep_learning).

Layer 2 (What / Why):
    What: each callable refuses outside REM (rem_cycle.gate_offline_op), runs ONE
          budgeted/cursor-tracked slice (or a single pass) of the op it wraps, and
          returns a dict carrying "work_remaining" so the driver can OR it into
          evaluate()'s work_remains. None of these rewrites an op's internals.
    Why:  the migration (Q3 / proposal P2) — the strengthening/abstracting offline
          ops run behind REM. Wrapping (not rewriting) keeps each op's own internal
          cadence/gates; the registry just schedules them in priority order inside
          the sleep window.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from .config import (
    rem_cycle,
    sleep_pressure,
    _log,
    _integrity_repair_enabled,
    _vector_full_rebuild_interval_s,
    _CONSOLIDATION_THRESHOLD,
    _TIER2_MERGE_BUDGET,
    _INTEGRITY_REPAIR_BUDGET,
)
from .due import _merge_drainable, _rem_cycle_id


def _stamp_cycle(mem: Path, cursor_key: str, extra: dict[str, Any]) -> None:
    """Checkpoint this op as DONE for the current REM cycle (cursor marker write).

    What: writes {cycle_id, ran_at, remaining:False, done:True, **extra} under
          cursor_key so _already_ran_this_cycle is True for the rest of this
          cycle. remaining:False/done:True => these ops never hold REM awake (they
          are single-pass per cycle, no resumable backlog). Fail-soft.
    Why:  Phases 3+4 — exactly-once-per-cycle marker + observability telemetry.
    """
    rec = {
        "cycle_id": _rem_cycle_id(mem),
        "ran_at": rem_cycle._now(),
        "remaining": False,
        "done": True,
    }
    rec.update(extra)
    try:
        rem_cycle.write_cursor(Path(mem), cursor_key, rec)
    except Exception:
        _log.debug("rem_subscribers: %s cursor stamp failed (non-fatal)",
                   cursor_key, exc_info=True)


# ---------------------------------------------------------------------------
# Subscriber callables — wrap/adapt existing ops to the fn(mem) -> dict shape.
# Each returns a dict carrying "work_remaining" so the driver can OR it into
# evaluate()'s work_remains. None of these rewrites an op's internals.
# ---------------------------------------------------------------------------


def _sub_consolidation(mem: Path) -> dict[str, Any]:
    """REM subscriber: near-dup consolidation surfacer (the 600-pair backlog).

    What: gated batch wrapper around consolidation.audit_all -> surface. Refuses
          outside REM (logged), then re-audits chains for near-dup pairs and
          writes .consolidation_candidates.json. Checkpoints a cursor recording
          the candidate count so an interrupt + the work_remains signal reflect
          the backlog.
    Why:  this surfacer had NO live scheduled caller; REM is its first home
          (Q3 / proposal P2). It is the producer of the Tier-2 abstractive
          backlog; draining/merging the surfaced pairs is a later subscriber.
    """
    if not rem_cycle.gate_offline_op(Path(mem), "consolidation_surface"):
        return {"fired": False, "refused": "not_in_rem"}
    from samia.core import consolidation
    findings = consolidation.audit_all(Path(mem), threshold=_CONSOLIDATION_THRESHOLD)
    consolidation.surface(Path(mem), findings, _CONSOLIDATION_THRESHOLD)
    n = len(findings)
    # Cursor (G2-2026-06-11, MACHINE-DRAINABLE ONLY): the surfacer is a single-pass
    # PRODUCER — it regenerates the whole candidate file and drains nothing itself, so
    # its OWN remaining work is always 0. The surfaced pairs are drainable by the
    # tier2_merge subscriber ONLY when the operator has enabled merge
    # (ASTHENOS_TIER2_MERGE_ENABLED); when merge is OFF the surfaced backlog is
    # OPERATOR-GATED (confirm-via-MCP), so it must NOT count as cursor-remaining work
    # that holds REM awake. We therefore report "remaining" as the surfaced count ONLY
    # when a machine cycle (tier2_merge) can actually drain it; otherwise 0. (The raw
    # surfaced count is still carried as "surfaced" telemetry for observability.)
    # DrainableRemaining — What: count the surfaced pairs as cursor-remaining work ONLY
    #     when a machine cycle (tier2_merge) can actually drain them; else report 0.
    machine_drainable = _merge_drainable(Path(mem))
    remaining = n if machine_drainable else 0
    rem_cycle.write_cursor(Path(mem), "consolidation",
                           {"surfaced": n, "remaining": remaining,
                            "done": True})  # surfacing itself is done this pass
    # DrainableRemaining — Why: when merge is OFF the surfaced backlog is OPERATOR-GATED
    #     (confirm-via-MCP), so counting it as remaining would hold REM awake forever on
    #     work no machine cycle will ever drain; the raw count stays as telemetry.
    return {"fired": True, "surfaced": n,
            "operator_gated_backlog": (n if not machine_drainable else 0),
            "work_remaining": False}


def _sub_tier2_merge(mem: Path) -> dict[str, Any]:
    """REM subscriber: Tier-2 pick-winner dup-merge — DRAIN the near-dup backlog.

    What: gated batch wrapper around merge_consumer.drain — refuses outside REM
          (logged), then drains ONE budgeted, cursor-tracked slice of
          .consolidation_candidates.json: AUTO pick-winner-merges the true-dup
          (high-similarity) pairs via the RESTORABLE supersede path + provenance
          edge, records below-bar distinct pairs for P2, and removes every
          dispatched pair from the candidate file so the backlog SHRINKS. drain
          itself is a no-op unless ASTHENOS_TIER2_MERGE_ENABLED is set (the
          enable half of the double gate). Checkpoints the cursor (key
          "tier2_merge") with the remaining count so an interrupt resumes mid-
          batch and work_remaining reflects the real backlog. Then (P2)
          SYNTHESIZES — PROPOSES, never applies — abstractions for the queued
          'abstract' pairs via merge_consumer.synthesize_pending; the operator
          CONFIRM is MCP-only (memory_confirm_merge), never automatic here.
    Why:  FEAT-2026-06-07 P1+P2 / Q3a/Q2c — P1 is the missing DRAIN. The surfacer
          (priority 20) re-produces the candidates each cycle; this consumer
          (priority 22) drains them in the SAME cycle so work_remaining can
          finally go false and REM reach REST. P2 then proposes (operator-gated)
          abstractions for the distinct-but-overlapping minority. Wraps the
          consumer; rewrites no op internals (pick-winner, the restorable forget,
          the provenance edge, the synthesis entrypoint, and the cursor helpers
          all already exist).
    """
    if not rem_cycle.gate_offline_op(Path(mem), "tier2_merge"):
        return {"fired": False, "refused": "not_in_rem"}
    from samia.core import merge_consumer as _mc
    cur = rem_cycle.read_cursor(Path(mem), "tier2_merge")
    start = int(cur.get("index", 0)) if isinstance(cur, dict) else 0
    res = _mc.drain(Path(mem), budget=_TIER2_MERGE_BUDGET, cursor=start)
    rem_cycle.write_cursor(Path(mem), "tier2_merge", {
        "index": res.get("cursor", 0),
        "remaining": res.get("remaining", 0),
        "done": not res.get("work_remaining", False),
    })
    # FEAT-2026-06-07 P2 — after the P1 dup drain, SYNTHESIZE (propose, NOT apply)
    # abstractions for the 'abstract' pairs P1 queued. PROPOSE-only: a draft is
    # surfaced for operator confirm via the MCP merge surface; nothing is created
    # or superseded automatically. Double-gated (REM here + enable flag inside
    # synthesize_pending) AND inference-availability gated (a no-op leaving the
    # pair pending when the synthesis backend is off — same posture as the judge).
    synth = _mc.synthesize_pending(Path(mem), budget=_TIER2_MERGE_BUDGET)
    return {"fired": True, **res, "synthesis": synth}


def _sub_contradiction_passive(mem: Path) -> dict[str, Any]:
    """REM subscriber: PASSIVE supersession sweep (FEAT-2026-06-07 P3c).

    What: gated wrapper around contradiction.passive_sweep — refuses outside REM
          (logged), then runs ONE budgeted, cursor-tracked slice of the whole
          nodes/ index: cosine candidate-find (scope=None) + LLM judge ->
          auto-supersede the loser via the RESTORABLE forget path; weaker /
          unjudged hits recorded (mode="passive"). passive_sweep itself reads +
          checkpoints its cursor (key "contradiction_passive") and is a no-op
          unless ASTHENOS_CONTRADICTION_ENABLED is set (gate b).
    Why:  Q3 + the Q4 override. The passive arm is the exhaustive global
          reconciler; it lives behind REM (this subscriber) AND behind the enable
          flag (passive_sweep's own guard) — both inert by default. Wraps the op,
          never rewrites it (the cosine finder, judge, restorable forget, store,
          and cursor helpers all already exist).
    """
    if not rem_cycle.gate_offline_op(Path(mem), "contradiction_passive"):
        return {"fired": False, "refused": "not_in_rem"}
    from samia.runtime import contradiction as _con
    res = _con.passive_sweep(Path(mem))
    return {"fired": True, **res}


def _sub_integrity_repair(mem: Path) -> dict[str, Any]:
    """REM subscriber: CONSOLIDATION integrity-repair — sleep heals what it touches.

    What: gated wrapper around integrity.consolidation_repair_pass — refuses outside
          REM (logged), no-ops unless ASTHENOS_INTEGRITY_REPAIR_ENABLED is set (the
          enable half), then PARTIALLY repairs (strength < 1.0, anchor-first) the
          integrity of a budgeted, cursor-tracked slice of eroded nodes. Checkpoints
          the cursor (key "integrity_repair") so an interrupt resumes mid-pass and
          work_remaining reflects whether a full pass has wrapped.
    Why:  FEAT-2026-06-07 granular-recall-repaired-decay P2 / Q3a — CONSOLIDATION is a
          PARTIAL repair trigger (distinct from RECALL, which is full): a REM pass heals
          a little of the integrity of the nodes it consolidates. Double-gated (REM here
          + the enable flag), inert by default. Wraps the pure pass; rewrites nothing
          (the partial-repair primitive + cursor helpers already exist). Anchor-first
          only — NO generative repair (that is P3).
    """
    if not rem_cycle.gate_offline_op(Path(mem), "integrity_repair"):
        return {"fired": False, "refused": "not_in_rem"}
    if not _integrity_repair_enabled():
        return {"fired": False, "refused": "not_enabled", "work_remaining": False}
    from samia.core import integrity as _integrity
    cur = rem_cycle.read_cursor(Path(mem), "integrity_repair")
    start = int(cur.get("index", 0)) if isinstance(cur, dict) else 0
    res = _integrity.consolidation_repair_pass(
        Path(mem), budget=_INTEGRITY_REPAIR_BUDGET, cursor=start)
    rem_cycle.write_cursor(Path(mem), "integrity_repair", {
        "index": res.get("cursor", 0),
        "remaining": res.get("work_remaining", False),
        "done": not res.get("work_remaining", False),
    })
    return {"fired": True, **res}


def _sub_vector_maintenance(mem: Path) -> dict[str, Any]:
    """REM subscriber: keep the vector index in sync with the live node set (G4).

    What: gated wrapper around samia.core.vector.build. Refuses outside REM (logged).
          Runs an INCREMENTAL build (rebuild=False) each cycle the index has drifted
          (vector.build is manifest-cached: it embeds ONLY new/changed nodes, so the
          common case is cheap). On a long cadence (ASTHENOS_VECTOR_FULL_REBUILD_S,
          default 7 days, cursor-tracked under key "vector_maintenance") it instead
          runs a FULL build (rebuild=True) that re-embeds the whole corpus. The cursor
          records last_full_ts so the cadence survives restarts. Reports
          work_remaining=False (a build either fully syncs the index or is a no-op —
          there is no resumable backlog the next cycle must finish).
    Why:  G4-2026-06-11 (operator choice 4a) — the index drifted because NOTHING
          rebuilt it automatically (today's 5.8k atoms entered only via a manual
          rebuild). This is the automatic maintenance loop the operator said "that's
          where it was intended": incremental on drift every cycle + a periodic full
          rebuild. Wraps the existing build; rewrites no vector internals.
    """
    if not rem_cycle.gate_offline_op(Path(mem), "vector_maintenance"):
        return {"fired": False, "refused": "not_in_rem"}
    import time as _time
    from samia.core import vector as _vec

    # RebuildCadence — What: do a FULL re-embed only when the long-cadence interval has
    #     elapsed since last_full (cursor-tracked); otherwise a cheap manifest-cached
    #     incremental embed of just new/changed nodes.
    cur = rem_cycle.read_cursor(Path(mem), "vector_maintenance")
    last_full = float(cur.get("last_full_ts", 0.0)) if isinstance(cur, dict) else 0.0
    now = _time.time()
    interval = _vector_full_rebuild_interval_s()
    do_full = (now - last_full) >= interval

    if do_full:
        manifest = _vec.build(Path(mem), rebuild=True)
        last_full = now
        mode = "full_rebuild"
    else:
        manifest = _vec.build(Path(mem), rebuild=False)
        mode = "incremental"
    # RebuildCadence — Why: a full re-embed every cycle would be wasteful, but pure
    #     incrementals let drift accumulate, so a periodic full rebuild bounds the drift;
    #     persisting last_full_ts to the cursor makes the cadence survive restarts.

    node_count = int(manifest.get("node_count", 0)) if isinstance(manifest, dict) else 0
    rem_cycle.write_cursor(Path(mem), "vector_maintenance", {
        "last_full_ts": last_full,
        "last_run_ts": now,
        "last_mode": mode,
        "node_count": node_count,
        # No resumable backlog: a build syncs the whole index in one call.
        "remaining": False,
        "done": True,
    })
    return {"fired": True, "mode": mode, "node_count": node_count,
            "work_remaining": False}


def _sub_entity_index(mem: Path) -> dict[str, Any]:
    """REM subscriber: keep the EMBED-FREE entity-bridge index fresh for fast recall.

    What: gated wrapper around samia.core.entity_index.build_index. Refuses outside
          REM (logged). When due (cadence elapsed, see _due_entity_index), runs ONE
          full rebuild of vector_index/entity_bridges.json — a stdlib-only rescan of
          nodes/*.md (NO embedder, GPU-free). Stamps the cursor (key "entity_index")
          with last_build_ts (so the cadence survives restarts) + the cycle_id marker
          (so it runs exactly once per REM cycle) + the build's node/entity counts.
          Reports work_remaining=False — a build fully rebuilds the index in one pass;
          there is no resumable backlog.
    Why:  the include_vector=False fast recall path (the auto-recall hook) reads this
          index to surface bridge hits for normal SENTENCE prompts. The hot path must
          stay sub-second, so it NEVER rebuilds — this REM subscriber is the freshness
          loop, on a long cadence inside the sleep window. Mirrors _sub_vector_
          maintenance (an index-sync op) but always does a full rebuild (the entity
          index has no incremental path). Fail-soft: a build error is logged + the op
          reports not-fired, never raising into the REM driver.
    """
    if not rem_cycle.gate_offline_op(Path(mem), "entity_index"):
        return {"fired": False, "refused": "not_in_rem"}
    import os as _os
    import time as _time
    # When the proper-noun/subject family is ENABLED, the rebuild changes which atoms bridge — a live
    # recall-path behavior change (FEAT-2026-06-21). Use the REVERSIBLE path: snapshot the prior index
    # + write a PENDING marker for operator confirm-or-rollback on wake (Q5). Flag OFF -> bare rebuild,
    # byte-identical to today's behavior (no snapshot, no pending).
    _reversible = _os.environ.get("ASTHENOS_ENTITY_PROPERNOUN", "0") not in ("0", "", "false", "False")
    pending = None
    try:
        from samia.core import entity_index as _ei
        if _reversible:
            pending = _ei.rem_reindex(Path(mem), ts=_time.time())
            out = {"n_nodes": pending["after"]["n_nodes"],
                   "n_bridge_entities": pending["after"]["n_bridge_entities"]}
        else:
            out = _ei.build_index(Path(mem))
    except Exception:
        _log.debug("rem_subscribers: entity_index rebuild failed (non-fatal)",
                   exc_info=True)
        return {"fired": False, "error": "build_failed", "work_remaining": False}
    n_nodes = int(out.get("n_nodes", 0)) if isinstance(out, dict) else 0
    n_bridges = int(out.get("n_bridge_entities", 0)) if isinstance(out, dict) else 0
    _stamp_cycle(Path(mem), "entity_index", {
        "last_build_ts": _time.time(),
        "n_nodes": n_nodes,
        "n_bridge_entities": n_bridges,
        "reversible": bool(_reversible),
        "pending_confirm": bool(pending),
    })
    res = {"fired": True, "n_nodes": n_nodes, "n_bridge_entities": n_bridges,
           "work_remaining": False}
    if pending:
        res["pending_confirm"] = True
        res["before"] = pending["before"]
        res["after"] = pending["after"]
    return res


def _sub_replay(mem: Path) -> dict[str, Any]:
    """REM subscriber: replay/dreaming + hebbian consolidate.

    What: calls the existing context_extension.idle_replay_tick (which is gated
          on is_rem at its own entry and runs replay_sweep +
          replay_sweep_interleaved + replay-coactivation reseed +
          hebbian_consolidate). Returns its telemetry + a work_remaining derived
          from the coactivation/edge signals.
    Why:  migration without rewrite — the compound op keeps its internal cadence
          (idle_replay 30s gate) and hebbian's HEBB_MIN_INTERVAL gate; the REM
          gate is additive. The registry just schedules it inside REM.
    """
    from samia.core.context_extension import idle_replay_tick
    res = idle_replay_tick(mem)
    coact, _ = sleep_pressure._read_coactivation_depth(mem)
    edges, _ = sleep_pressure._read_edges_unpromoted(mem)
    return {**(res if isinstance(res, dict) else {"result": res}),
            "work_remaining": (coact > 0.0) or (edges > 0.0)}


def _sub_consolidation_footing(mem: Path) -> dict[str, Any]:
    """REM subscriber: GPU-FREE consolidation footing bookkeeping (P1-LIVE).

    What: gated, thin wrapper around the consolidation arm's GPU-FREE P1 pass —
          refuses outside REM (logged), then delegates to
          consolidation.footing_subscriber.run_footing_tick(mem), which sources
          the high-enrichment candidate nodes (material_grade in {enriched,
          natural} OR relevance >= 0.6, bounded top-N by relevance), maps each to a
          0..1 enrichment, constructs a ConsolidationController over the XDG-
          persisted FootingLedger (~/.local/share/asthenos/consolidation/footing_
          ledger.json — NEVER the memory tree), and runs ONE rem_tick: footing
          DECAY -> ELIGIBILITY recompute -> enrichment-gated curriculum SELECTION
          -> capacity-pressure reclaim. That is the ONLY thing P1 does — pure
          bookkeeping; it NEVER trains. The DISPATCH GATE
          (ASTHENOS_CONSOLIDATION_DISPATCH_ENABLED, default OFF) is the P1/P2
          boundary: with it OFF (the default) the selected curriculum is RECORDED
          to the cursor (the units that WOULD consolidate) and NOTHING is
          dispatched. Checkpoints a cursor (key "consolidation_footing") recording
          the curriculum size, newly_eligible, live_count, done:True,
          remaining:False — selection is a single pass with no resumable backlog.
    Why:  FEAT-2026-06-13 P1-LIVE — the consolidation arm's GPU-FREE bookkeeping
          goes LIVE as a REM subscriber while the GPU TRAINING (P2) stays gated,
          default OFF. Runs LAST (priority 45, after fact_extract's heavy
          reconciliation) so SELECTION sees the already-reconciled node set. The
          live-file diff is kept minimal: the real work (candidate sourcing,
          enrichment map, controller/ledger wiring, dispatch gate) lives in
          samia.runtime.consolidation.footing_subscriber, which imports NO
          torch/transformers/peft and writes only the XDG ledger json. This
          subscriber NEVER triggers GPU training — the deliberate
          consolidate_unit(dry_run=False) GPU proof is run separately by the main
          loop, one unit at a time, main-thread.
    """
    if not rem_cycle.gate_offline_op(Path(mem), "consolidation_footing"):
        return {"fired": False, "refused": "not_in_rem"}
    # Lazy import keeps the consolidation package (and its inert P2 arm) off the
    # module-import path entirely until a real REM cycle runs this subscriber.
    from samia.runtime.consolidation import footing_subscriber as _cf
    res = _cf.run_footing_tick(Path(mem))
    # Cursor: SELECTION is a single pass — no resumable backlog (remaining False,
    # done True). Records the curriculum size + newly_eligible + live_count + the
    # dispatch-gate state (default OFF) for operator observability.
    rem_cycle.write_cursor(Path(mem), "consolidation_footing", {
        "curriculum": int(res.get("curriculum_size", 0)),
        "newly_eligible": int(res.get("newly_eligible", 0)),
        "live_count": int(res.get("live_count", 0)),
        "dispatch_enabled": bool(res.get("dispatch_enabled", False)),
        "done": True,
        "remaining": False,
    })
    return {"fired": True,
            "curriculum": int(res.get("curriculum_size", 0)),
            "newly_eligible": int(res.get("newly_eligible", 0)),
            "live_count": int(res.get("live_count", 0)),
            "candidates": int(res.get("candidates", 0)),
            "dispatch_enabled": bool(res.get("dispatch_enabled", False)),
            "work_remaining": False}


# ---------------------------------------------------------------------------
# FEAT-2026-06-13-sewe-prune-keep-signal Phases 3+4 — the three skill-catalog
# REM subscribers. Each self-gates on REM, runs EXACTLY ONCE per cycle (cursor
# cycle_id marker via _stamp_cycle), checkpoints remaining:False/done:True (no
# resumable backlog), and FAIL-SOFT — a failure is wrapped per-subscriber by the
# driver, never aborting the rest of the REM cycle.
# ---------------------------------------------------------------------------


def _sub_skill_retirement(mem: Path) -> dict[str, Any]:
    """REM subscriber: DRAIN the approved-prune retirement queue (reversible).

    What: gated wrapper around skill_retirement.drain — refuses outside REM
          (logged), then (once per cycle) ARCHIVES every queued approved-prune
          skill reversibly to the SIBLING skills_archive (with a restore-manifest)
          and removes it from the live registry. NEVER hard-deletes; SKIPS + logs
          a protected_skills.is_protected skill (defense — protect wins). The
          whole queue is drained per sweep (every item idempotent + fail-soft).
    Why:  FEAT-2026-06-13-sewe-prune-keep-signal Phase 3 / Q3 — the approved-prune
          retirement applies HERE, behind the sleep boundary and in a reversible
          batch, NEVER on the review click. Empty queue == byte-identical no-op.
          The real archive/queue logic lives in samia.runtime.skill_retirement;
          this wrapper just schedules it inside REM and stamps the cycle marker.
    """
    if not rem_cycle.gate_offline_op(Path(mem), "skill_retirement"):
        return {"fired": False, "refused": "not_in_rem"}
    from samia.runtime import skill_retirement
    res = skill_retirement.drain()
    _stamp_cycle(Path(mem), "skill_retirement", {
        "processed": int(res.get("processed", 0)),
        "archived": int(res.get("archived", 0)),
        "skipped_protected": int(res.get("skipped_protected", 0)),
    })
    return {"fired": True, **res, "work_remaining": False}


def _sub_skill_foundry(mem: Path) -> dict[str, Any]:
    """REM subscriber: foundry prune/merge/revise EMISSION (moved off the tick).

    What: gated wrapper around skill_foundry.foundry_evaluate — refuses outside
          REM (logged), then (EXACTLY ONCE per cycle) recomputes skill scores and
          DRAFTS the prune/merge/revise SEWE proposals (operator-gated; it moves/
          deletes no SKILL.md). foundry_evaluate self-dedups its emissions
          (IdempotencyGuard + protected_skills + telemetry maturation), so a
          double-run is wasteful-but-safe; the cycle marker makes it once-per-cycle.
    Why:  FEAT-2026-06-13-sewe-prune-keep-signal Phase 4a / Q4 — emission moves
          OFF the 50-tick PostToolUse heartbeat cadence onto the REM cycle (the
          heartbeat call site + the EVAL_TICK_INTERVAL trigger are removed in
          skill_foundry.on_heartbeat_tick, now a no-op), so the audits are created
          exactly once per sleep window, never on both cadences (integration note
          #1 — the double-run hazard). force= behaviour is preserved for tests
          (they call foundry_evaluate directly). Heavy + FAIL-SOFT: a failure is
          wrapped per-subscriber by the driver and logged loudly.
    """
    if not rem_cycle.gate_offline_op(Path(mem), "skill_foundry"):
        return {"fired": False, "refused": "not_in_rem"}
    from samia.runtime import skill_foundry
    try:
        paths = skill_foundry.foundry_evaluate()
    except Exception:
        # Loud log (integration note #5) — but never abort the REM cycle.
        _log.error("rem_subscribers: skill_foundry emission failed", exc_info=True)
        _stamp_cycle(Path(mem), "skill_foundry", {"emitted": 0, "error": True})
        return {"fired": True, "emitted": 0, "error": True,
                "work_remaining": False}
    n = len(paths) if isinstance(paths, list) else 0
    _stamp_cycle(Path(mem), "skill_foundry", {"emitted": n})
    return {"fired": True, "emitted": n, "work_remaining": False}


def _sub_keep_learning(mem: Path) -> dict[str, Any]:
    """REM subscriber: ADVISORY keep-rate aggregator over the review log.

    What: gated wrapper around keep_learning.aggregate — refuses outside REM
          (logged), then (once per cycle) recomputes per-domain + per-reason-code
          KEEP-rate priors from review_decisions.jsonl and persists
          learned_priors.json. STRICTLY ADVISORY: the priors are NOT consumed by
          the prune heuristic here (active heuristic refinement is a later phase).
    Why:  FEAT-2026-06-13-sewe-prune-keep-signal Phase 4b / Q4 — the "log the
          signal, defer active learning" foundation. A full recompute each cycle
          (idempotent, drift-free — the log is canonical). No log == empty priors
          == prior behaviour. Logic lives in samia.runtime.keep_learning.
    """
    if not rem_cycle.gate_offline_op(Path(mem), "keep_learning"):
        return {"fired": False, "refused": "not_in_rem"}
    from samia.runtime import keep_learning
    priors = keep_learning.aggregate()
    total = int(priors.get("total_decisions", 0)) if isinstance(priors, dict) else 0
    _stamp_cycle(Path(mem), "keep_learning", {"total_decisions": total})
    return {"fired": True, "total_decisions": total, "advisory_only": True,
            "work_remaining": False}


# ─────────────────────────────────────────────
# [Asthenosphere] samia.runtime.rem_subscribers.subscribers
# Author:     code_warrior
# Project:    Asthenosphere — STAM/TIDE
# Version:    1.0.0
# Phase:      Phase-B modularization — subscriber callables carved from the
#             rem_subscribers monolith (ZERO behavior change), over
#             FEAT-2026-06-07 REM P2 + the gated ops (tier2_merge / contradiction /
#             integrity / vector) + FEAT-2026-06-13 P1-LIVE (consolidation_footing)
#             + sewe-prune-keep-signal Phases 3+4 (the three skill-catalog ops).
# Layer:      runtime (REM subscriber plane — gated op-wrapper callables)
# Role:       the REM subscriber callables (except fact-extract) — the thin gated
#             wrappers that adapt each existing offline op to the driver's
#             fn(mem) -> dict tick shape (consolidation surfacer, tier2_merge drain,
#             contradiction passive sweep, integrity repair, vector maintenance,
#             replay/dreaming, consolidation footing, + the three skill-catalog ops)
#             and the exactly-once-per-cycle WRITE guard _stamp_cycle.
# Stability:  stable — the carve preserved every gate / budget / cursor key / return
#             shape byte-identical to the monolith; none of these rewrites an op's
#             internals.
# ErrorModel: each callable refuses outside REM (gate_offline_op) returning
#             {fired:False, refused:"not_in_rem"}; the gated ops add an enable-flag
#             no-op; _sub_skill_foundry is FAIL-SOFT (a foundry_evaluate failure is
#             logged loudly + stamped, never aborts the REM cycle). _stamp_cycle is
#             fail-soft (a cursor-write failure is debug-logged, non-fatal).
# Depends:    pathlib, typing (stdlib). .config (rem_cycle, sleep_pressure, _log,
#             _integrity_repair_enabled, _vector_full_rebuild_interval_s, the budgets
#             + threshold). .due (_merge_drainable, _rem_cycle_id). Lazily: the ops
#             each callable wraps (consolidation, merge_consumer, contradiction,
#             integrity, vector, context_extension, consolidation.footing_subscriber,
#             skill_retirement, skill_foundry, keep_learning).
# Exposes:    _sub_consolidation, _sub_tier2_merge, _sub_contradiction_passive,
#             _sub_integrity_repair, _sub_vector_maintenance, _sub_replay,
#             _sub_consolidation_footing, _sub_skill_retirement, _sub_skill_foundry,
#             _sub_keep_learning, _stamp_cycle.
# Lines:      481
# ─────────────────────────────────────────────
# Updated:    2026-06-14
# Status:     active
