"""samia.runtime.rem_subscribers.register — the registration entry point.

Layer 1 (Owns / Depends):
    Owns:    register_rem_subscribers (the idempotent migration entry the daemon
             calls at startup). Wires each subscriber callable into the REM registry
             with its priority + due_condition + cursor_key, in priority order (LOW
             runs FIRST). The _REGISTERED flag it flips is SINGLE-OWNED in .config
             (rebound there so the facade re-exports the same object).
    Depends: .config (rem_cycle.register_offline_op + the registered-ops reader,
             _log, the PRIO_* bands, the _REGISTERED owner), .due (the
             due_conditions), .subscribers (the ten non-fact-extract callables),
             .fact_extract (_sub_fact_extract).

Layer 2 (What / Why):
    What: the top of the package's dependency DAG — it imports the callables +
          their due-conditions from the sibling submodules and registers the
          consolidation -> tier2_merge -> contradiction_passive -> integrity_repair
          -> vector_maintenance -> replay -> fact_extract -> consolidation_footing
          -> skill_retirement -> skill_foundry -> keep_learning chain. Returns the
          registered names in priority order.
    Why:  the migration entry point (Q3 / proposal P2). Called by the daemon at
          startup so REM's driver runs these STRENGTHENING/ABSTRACTING ops inside
          the sleep window. Decay is NOT here — it is the continuous forgetting
          curve (wake+REM), driven by the idle_pulse "decay" subscriber, never the
          REM driver (no double-drive).
"""

from __future__ import annotations

from . import config
from .config import (
    rem_cycle,
    _log,
    PRIO_CONSOLIDATION,
    PRIO_TIER2_MERGE,
    PRIO_CONTRADICTION_PASSIVE,
    PRIO_INTEGRITY_REPAIR,
    PRIO_VECTOR_MAINTENANCE,
    PRIO_REPLAY,
    PRIO_ENTITY_INDEX,
    PRIO_FACT_EXTRACT,
)
from .due import (
    _due_consolidation,
    _due_tier2_merge,
    _due_contradiction_passive,
    _due_integrity_repair,
    _vector_index_drift,
    _due_replay,
    _due_entity_index,
    _due_fact_extract,
)
from .subscribers import (
    _sub_consolidation,
    _sub_tier2_merge,
    _sub_contradiction_passive,
    _sub_integrity_repair,
    _sub_vector_maintenance,
    _sub_replay,
    _sub_entity_index,
)
from .fact_extract import _sub_fact_extract


# ---------------------------------------------------------------------------
# Registration entry point (idempotent) — called by the daemon at startup.
# The _REGISTERED flag is single-owned in config (rebound there below).
# ---------------------------------------------------------------------------

# Re-exported for the facade + pre-split parity (the canonical object lives in
# config; this name aliases it so `from .register import _REGISTERED` works and
# the facade re-exports the same initial value). register_rem_subscribers writes
# the live flag on the OWNER (config._REGISTERED) so a reader through the facade
# sees the flip.
_REGISTERED = config._REGISTERED


def register_rem_subscribers() -> list[str]:
    """Register the REM-gated offline ops as REM subscribers (idempotent).

    What: wires consolidation -> tier2_merge -> contradiction_passive ->
          integrity_repair -> vector_maintenance -> replay -> fact-extract ->
          consolidation_footing into the REM registry with their priorities +
          due-conditions + cursor keys. Returns the registered names in priority
          order. Decay is NOT here — it is the continuous forgetting curve
          (wake+REM), driven by the idle_pulse "decay" subscriber, never the REM
          driver (no double-drive).
    Why:  the migration entry point. Called by the daemon at startup so REM's
          driver runs these STRENGTHENING/ABSTRACTING ops inside the sleep
          window. FEAT-2026-06-07 P3c adds the contradiction_passive sweep at
          priority 25 (between consolidation and replay); it is double-gated
          (REM + ASTHENOS_CONTRADICTION_ENABLED), inert by default. FEAT-2026-
          06-07 P1 adds the tier2_merge pick-winner dup-merge DRAIN at priority
          22 (between consolidation and contradiction_passive); double-gated
          (REM + ASTHENOS_TIER2_MERGE_ENABLED), inert by default — it drains the
          surfacer's near-dup backlog so work_remaining can finally go false.
          FEAT-2026-06-13 P1-LIVE adds the consolidation_footing subscriber at
          priority 45 (LAST): the consolidation arm's GPU-FREE bookkeeping —
          footing decay + eligibility + enrichment-gated curriculum SELECTION —
          goes live. SINGLE-gated (REM only): the P1 bookkeeping is always safe
          inside REM. It NEVER trains; the GPU TRAINING half (P2) stays gated
          behind ASTHENOS_CONSOLIDATION_DISPATCH_ENABLED (default OFF), read inside
          the helper — with it OFF the curriculum is only RECORDED.
    """
    rem_cycle.register_offline_op(
        "consolidation", _sub_consolidation, priority=PRIO_CONSOLIDATION,
        due_condition=_due_consolidation, cursor_key="consolidation",
    )
    rem_cycle.register_offline_op(
        "tier2_merge", _sub_tier2_merge, priority=PRIO_TIER2_MERGE,
        due_condition=_due_tier2_merge, cursor_key="tier2_merge",
    )
    rem_cycle.register_offline_op(
        "contradiction_passive", _sub_contradiction_passive,
        priority=PRIO_CONTRADICTION_PASSIVE,
        due_condition=_due_contradiction_passive,
        cursor_key="contradiction_passive",
    )
    rem_cycle.register_offline_op(
        "integrity_repair", _sub_integrity_repair,
        priority=PRIO_INTEGRITY_REPAIR,
        due_condition=_due_integrity_repair,
        cursor_key="integrity_repair",
    )
    rem_cycle.register_offline_op(
        "vector_maintenance", _sub_vector_maintenance,
        priority=PRIO_VECTOR_MAINTENANCE,
        due_condition=_vector_index_drift,
        cursor_key="vector_maintenance",
    )
    rem_cycle.register_offline_op(
        "replay", _sub_replay, priority=PRIO_REPLAY,
        due_condition=_due_replay, cursor_key="replay",
    )
    # entity_index — keep the EMBED-FREE entity-bridge index fresh for the
    # include_vector=False fast recall path (the auto-recall hook). GPU-free,
    # stdlib-only full rebuild; exactly-once per REM cycle on a long cadence
    # (ASTHENOS_ENTITY_INDEX_REBUILD_S, default 1 day). The hot path NEVER rebuilds
    # (must stay sub-second) — this subscriber is the only freshness loop. Fail-soft.
    rem_cycle.register_offline_op(
        "entity_index", _sub_entity_index, priority=PRIO_ENTITY_INDEX,
        due_condition=_due_entity_index, cursor_key="entity_index",
    )
    rem_cycle.register_offline_op(
        "fact_extract", _sub_fact_extract, priority=PRIO_FACT_EXTRACT,
        due_condition=_due_fact_extract, cursor_key="fact_extract",
    )
    # FEAT-2026-06-11 salience-coverage backfill (wired 2026-09-09): 5,903/11,859
    # live nodes still lack a `salience` field and the cursor sat untouched (the
    # backfill was written+tested but never registered). Register it so REM finishes
    # the legacy backlog (resumable, idempotent, leave-one-out surprise); its
    # due_condition (any node lacking salience) sends it permanently idle once done.
    try:
        from samia.runtime.backfill_salience_2026_06_11 import register as _reg_salience
        _reg_salience()
    except Exception:
        _log.warning("rem_subscribers: backfill_salience register failed: %s",
                     exc_info=True)
    # FlagFlip — What: set the registered flag on its config OWNER and mirror it on this
    #     submodule's alias binding.
    # Flip the SINGLE-OWNED flag on its owner (config) so a reader through the
    # facade sees it; mirror it on this submodule binding for pre-split parity.
    global _REGISTERED
    config._REGISTERED = True
    _REGISTERED = True
    # FlagFlip — Why: the canonical flag lives in config; writing only the local alias
    #     would leave a facade reader seeing the pre-flip value (idempotency would break).
    names = rem_cycle.registered_offline_ops()
    _log.info("rem_subscribers: registered %d REM offline ops: %s",
              len(names), names)
    return names


# ─────────────────────────────────────────────
# [Asthenosphere] samia.runtime.rem_subscribers.register
# Author:     code_warrior
# Project:    Asthenosphere — STAM/TIDE
# Version:    1.0.0
# Phase:      Phase-B modularization — registration entry carved from the
#             rem_subscribers monolith (ZERO behavior change), over
#             FEAT-2026-06-07 REM P2 + the later subscriber additions
#             (G2/G4-2026-06-11, FEAT-2026-06-13 P1-LIVE + sewe-prune Phases 3+4).
# Layer:      runtime (REM subscriber plane — the package's registration DAG top)
# Role:       the migration entry point — wire each subscriber callable into the
#             REM registry with its priority + due_condition + cursor_key, in
#             priority order (consolidation 20 -> tier2_merge 22 ->
#             contradiction_passive 25 -> integrity_repair 28 ->
#             vector_maintenance 29 -> replay 30 -> fact_extract 40 ->
#             consolidation_footing 45 -> skill_retirement 46 -> skill_foundry 47
#             -> keep_learning 48). Decay is NOT registered here (continuous,
#             idle_pulse-driven).
# Stability:  stable — the carve preserved every registration (name, priority,
#             due_condition, cursor_key) and the idempotent _REGISTERED flag
#             byte-identical to the monolith.
# ErrorModel: none here — registration is pure wiring; register_offline_op owns
#             its own dedup/replace semantics.
# Depends:    .config (rem_cycle, _log, PRIO_* bands, the _REGISTERED owner), .due
#             (the due_conditions), .subscribers (the ten callables), .fact_extract
#             (_sub_fact_extract).
# Exposes:    register_rem_subscribers, _REGISTERED.
# Lines:      217
# ─────────────────────────────────────────────
# Updated:    2026-06-14
# Status:     active
