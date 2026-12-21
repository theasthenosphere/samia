"""Build-time LIVE-PARITY test for samia.core.bio.balancing (Epiphanies v3).

The calibration harness (~/Asthenosphere/calibration/epiphanies_v3/calibration_harness.py)
proved a feasible-interior curve over its hard fixtures (8 v2-revalidated + 3 continuous-model +
3 OPTION 3 two-tier). This test runs those SAME fixtures through the ACTUAL live module
(balancing.accrue) and asserts:
  (1) PARITY: is_promotable agrees, edge-for-edge, between the harness simulate() and
      balancing.accrue() under the identical (harness-recommended == EPI_*) tuple. A wiring
      that silently drops the score-gate / mat-floor / sel / familiarity-decay would diverge
      here and FAIL.
  (2) INTENT: each fixture's designed outcome holds in the live module (heal/under-bind/
      hub-important promote; no_launder/stale_fade/recurring-junk are blocked; the marathon
      mints no attractors).

Run:  python3 samia/core/bio/test_balancing_parity.py        (from the tree root)
  or  pytest samia/core/bio/test_balancing_parity.py
"""
import os
import sys
import pathlib
from pathlib import Path

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
_cal = os.environ.get("ASTHENOS_CALIBRATION_DIR")
if _cal:
    sys.path.insert(0, _cal)

try:
    import calibration_harness as H                  # noqa: E402
except Exception:
    import pytest
    pytest.skip("calibration_harness not available (set ASTHENOS_CALIBRATION_DIR)", allow_module_level=True)
from samia.core.bio import balancing as B            # noqa: E402

# The harness Tuple that equals the module's pinned EPI_* feasible tuple (parity must use it).
PARITY_TUPLE = H.Tuple(
    bar=B.EPI_BAR, d_sat=B.EPI_D_SAT, c_sel=B.EPI_C_SEL, sel_floor=B.EPI_SEL_FLOOR,
    surprise_fam=B.EPI_SURPRISE_FAM, P_cohort=B.EPI_P_COHORT, P_op=B.EPI_P_OP,
    mat_floor=B.EPI_MAT_FLOOR,
)


def _to_balancing(nodes, sittings):
    """Convert a harness fixture into balancing.Sitting list + a salience_of over its NodeSpecs.

    Carries the harness occasion's ABSOLUTE timestamp (Sitting.abs_t() -> day*DAY_S or an explicit
    intra-day t) into balancing.Sitting.t so the continuous curve sees the IDENTICAL gaps the
    harness sees — this is what pins simulate() == accrue() (the FEAT-2026-06-18 parity)."""
    bsit = [B.Sitting(day=s.day, events=s.events, provenance=s.provenance, t=s.abs_t())
            for s in sittings]

    def salience_of(nid, recalls_before):
        n = nodes[nid]
        return B.composite_salience(n.surprise, n.contradiction, n.access,
                                    n.tagged, recalls_before, fam=B.EPI_SURPRISE_FAM)
    return bsit, salience_of


def _run_all():
    rows = []
    parity_ok = True
    intent_ok = True
    for name, build, check in H.FIXTURES:
        nodes, sittings, qday, meta = build()
        # harness side
        hres = H.simulate(nodes, sittings, PARITY_TUPLE, query_day=qday)
        # live module side
        bsit, sal_of = _to_balancing(nodes, sittings)
        bres = B.accrue(bsit, sal_of, query_day=qday)

        # (1) parity over the union of edge keys
        keys = set(hres["edges"]) | set(bres)
        diverged = []
        for k in keys:
            h_prom = H.promotable(hres["edges"].get(k))
            b_prom = B.is_promotable(bres[k]) if k in bres else False
            if h_prom != b_prom:
                diverged.append(k)
        # (2) intent: re-use the harness checker on the harness result (it encodes the design intent)
        intent, _detail = check(hres, meta)

        # (3) the live module must independently satisfy the same intent on the target edges
        live_intent = _live_intent(name, meta, bres)

        ok_parity = not diverged
        rows.append((name, ok_parity, intent, live_intent, diverged))
        parity_ok = parity_ok and ok_parity
        intent_ok = intent_ok and intent and live_intent
    return rows, parity_ok, intent_ok


def _live_intent(name, meta, bres):
    """The fixture's designed outcome, evaluated on the LIVE module's edge states.

    FEAT-2026-06-18 re-validated intents: heal promotes (now needs 4 sustained days);
    under_bind_interleaved (4-day-spaced, matched to tau_d growth) promotes as a DURABLE edge;
    under_bind_spaced (14-day, too sparse — the gap outruns tau_d, run repeatedly resets) does
    NOT promote; + the 3 new continuous-model regimes (burst/run-break/tau_d-growth)."""
    def prom(key):
        return key in bres and B.is_promotable(bres[key])
    if name == "heal":
        return prom(meta["t"])
    if name == "no_launder":
        return not prom(meta["t"])
    if name == "edge_count_stability":
        return sum(1 for st in bres.values() if B.is_promotable(st)) <= 5
    if name in ("under_bind_interleaved", "hub_important"):
        return prom(meta["t"])
    if name == "under_bind_spaced":
        return not prom(meta["t"])          # too-sparse 14-day spacing -> labile, no promote
    if name == "sign_recurring":
        return prom(meta["mat"]) and not prom(meta["jnk"])
    if name == "stale_fade":
        return not prom(meta["t"])
    if name == "burst_promotes_weak":
        st = bres.get(meta["t"])
        return bool(st) and B.is_promotable(st) and st.tau_d < B.EPI_TAU_D_MAX_S
    if name == "run_break_then_fresh_run":
        st = bres.get(meta["t"])
        return bool(st) and st.run_id >= 1 and st.reps == 1 and st.cg == 2
    if name == "tau_d_growth_survives_silence":
        st = bres.get(meta["t"])
        return bool(st) and st.run_id == 0 and B.is_promotable(st)
    # OPTION 3 two-tier (2026-06-18): the live module's promotion_tier must agree with the study
    # S-table — a within-session full-day burst promotes only WEAK; a genuine cross-session run
    # promotes STRONG (via the spaced boost) with margin; dense junk is excluded from both tiers.
    if name == "weak_tier_full_day_burst":
        st = bres.get(meta["t"])
        return bool(st) and B.promotion_tier(st) == B.EPI_TIER_WEAK
    if name == "strong_tier_cross_session_run":
        st = bres.get(meta["t"])
        return bool(st) and B.promotion_tier(st) == B.EPI_TIER_STRONG and st.S >= B.EPI_PROMOTE_S
    if name == "dense_junk_excluded":
        st = bres.get(meta["t"])
        return B.promotion_tier(st) == B.EPI_TIER_NONE if st else True
    return False


def main():
    rows, parity_ok, intent_ok = _run_all()
    print("=" * 72)
    print(f"BALANCING.PY LIVE-PARITY TEST (Epiphanies v3, {len(H.FIXTURES)} harness fixtures)")
    print("=" * 72)
    print(f"{'fixture':24s} {'parity':8s} {'intent(H)':10s} {'intent(live)':12s}")
    for name, ok_p, intent, live_intent, diverged in rows:
        d = f"  diverged={diverged}" if diverged else ""
        print(f"{name:24s} {'OK' if ok_p else 'DIVERGE':8s} "
              f"{'PASS' if intent else 'FAIL':10s} {'PASS' if live_intent else 'FAIL':12s}{d}")
    allok = parity_ok and intent_ok
    print("-" * 72)
    print(f"PARITY: {'OK' if parity_ok else 'DIVERGED'}   "
          f"INTENT: {'PASS' if intent_ok else 'FAIL'}   => "
          f"{'ALL GREEN' if allok else 'FAILED'}")
    return allok


def test_balancing_live_parity():
    """pytest entrypoint."""
    assert main(), "balancing.py diverged from the calibration harness or failed a fixture intent"


if __name__ == "__main__":
    sys.exit(0 if main() else 1)
