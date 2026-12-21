"""Tests for samia.core.bio.linker (Epiphanies Feature 2 / L3) + its shadow wiring.

Covers the candidate state machine (propose/validate/decay/reject+override), the structural
anti-confabulation invariant (a candidate can never reach the promotion bar and never enters the
genuine store), boundedness, and the end-to-end DISCOVERY flow: predict a never-co-occurred link,
then a real co-activation confirms it -> validated.
"""
import os
import sys
import json
import tempfile
import shutil
import datetime as dt
from pathlib import Path

import pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
from samia.core.bio import linker as L            # noqa: E402
from samia.core.bio import epiphanies as E        # noqa: E402
from samia.core.bio.config import REPLAY_ONLY_W_CEILING  # noqa: E402


def test_propose_filters_and_bounds():
    cands = {}
    # neighbor below floor -> not minted; connected pair -> not minted; novel high-cos -> minted
    nf = lambda n: {"a.md": [("b.md", 0.9), ("c.md", 0.5), ("d.md", 0.7)]}.get(n, [])
    connected = {"a.md::d.md"}                          # a-d already co-occurred
    minted = L.propose(["a.md"], nf, connected, cands, occ=1)
    assert "a.md::b.md" in cands                        # novel, 0.9 >= floor
    assert "c.md" not in str(cands)                     # 0.5 < floor -> filtered
    assert "a.md::d.md" not in cands                    # already connected -> filtered
    assert minted == 1


def test_anti_confab_invariant():
    cands = {}
    nf = lambda n: [("z.md", 0.95)]
    L.propose(["a.md"], nf, set(), cands, occ=1)
    c = cands["a.md::z.md"]
    # a candidate's weight is below the replay ceiling (which is below the promotion bar 0.85):
    assert c.weight < REPLAY_ONLY_W_CEILING < 0.85
    # and it is NOT in any genuine/promotable structure — it lives only in the candidate store.
    assert c.state == "candidate"


def test_validate_on_real_coactivation():
    cands = {}
    nf = lambda n: [("z.md", 0.9)]
    L.propose(["a.md"], nf, set(), cands, occ=1)
    # later a::z earns a REAL genuine co-activation -> validated
    n = L.validate(cands, genuine_edge_keys={"a.md::z.md"}, occ=5)
    assert n == 1 and cands["a.md::z.md"].state == "validated"
    assert cands["a.md::z.md"].validated_occ == 5


def test_decay_evaporates_unvalidated():
    cands = {}
    L.propose(["a.md"], lambda n: [("z.md", 0.9)], set(), cands, occ=1)
    for occ in range(2, 12):
        L.decay(cands, occ)
    assert cands["a.md::z.md"].state == "decayed"


def test_reject_and_k_override():
    cands = {}
    nf = lambda n: [("z.md", 0.9)]
    L.propose(["a.md"], nf, set(), cands, occ=1)
    assert L.reject(cands, "a.md::z.md", occ=2)
    assert cands["a.md::z.md"].state == "suppressed"
    # re-minted K times despite the veto -> override back to candidate
    for occ in range(3, 3 + L.LINK_SUPPRESS_K):
        L.propose(["a.md"], nf, set(), cands, occ=occ)
    assert cands["a.md::z.md"].state == "candidate"


def test_evict_decayed_preserves_live_drops_corpses():
    """evict_decayed drops ONLY state=='decayed'; validated discoveries + active candidates +
    suppression vetoes survive (the 2026-06-19 tombstone-leak fix)."""
    cands = {}
    L.propose(["a.md"], lambda n: [("z.md", 0.9)], set(), cands, occ=1)   # -> decay to 'decayed'
    for occ in range(2, 12):
        L.decay(cands, occ)
    assert cands["a.md::z.md"].state == "decayed"
    L.propose(["p.md"], lambda n: [("q.md", 0.9)], set(), cands, occ=12)  # active candidate
    L.propose(["r.md"], lambda n: [("s.md", 0.9)], set(), cands, occ=12)
    L.validate(cands, genuine_edge_keys={"r.md::s.md"}, occ=12)           # validated
    assert L.reject(cands, "p.md::q.md", occ=12)                          # -> suppressed (veto)

    evicted = L.evict_decayed(cands)
    assert evicted == 1
    assert "a.md::z.md" not in cands                 # decayed corpse dropped
    assert cands["p.md::q.md"].state == "suppressed" # veto memory kept
    assert cands["r.md::s.md"].state == "validated"  # discovery kept


def _with_budget(val):
    """Context-ish helper: set ASTHENOS_LINK_MAX_CANDIDATES, return prior value to restore."""
    prev = os.environ.get("ASTHENOS_LINK_MAX_CANDIDATES")
    os.environ["ASTHENOS_LINK_MAX_CANDIDATES"] = str(val)
    return prev


def _restore_budget(prev):
    if prev is None:
        os.environ.pop("ASTHENOS_LINK_MAX_CANDIDATES", None)
    else:
        os.environ["ASTHENOS_LINK_MAX_CANDIDATES"] = prev


def test_budget_evicts_weakest_candidate_never_blocks():
    """The budget is no longer a hard wall: at budget, propose evicts the WEAKEST active candidate
    to admit a new one (minting never wedges — the 2026-06-19 uncap)."""
    prev = _with_budget(3)
    try:
        cands = {}
        for nm, w in (("b.md", 0.06), ("c.md", 0.14), ("d.md", 0.15)):
            cands[L.candidate_key("a.md", nm)] = L.Candidate(state="candidate", weight=w)
        assert len(cands) == 3
        minted = L.propose(["a.md"], lambda n: [("z.md", 0.95)], set(), cands, occ=9)
        assert minted == 1 and len(cands) == 3            # budget held, new one admitted
        assert "a.md::z.md" in cands
        assert L.candidate_key("a.md", "b.md") not in cands  # weakest (0.06) evicted
    finally:
        _restore_budget(prev)


def test_budget_never_evicts_validated_or_suppressed():
    """At budget with ONLY validated/suppressed present, the budget is respected — signal is never
    dropped (no wedge, no corruption)."""
    prev = _with_budget(2)
    try:
        cands = {"a.md::v.md": L.Candidate(state="validated"),
                 "a.md::s.md": L.Candidate(state="suppressed")}
        minted = L.propose(["a.md"], lambda n: [("z.md", 0.95)], set(), cands, occ=9)
        assert minted == 0
        assert cands["a.md::v.md"].state == "validated"
        assert cands["a.md::s.md"].state == "suppressed"
    finally:
        _restore_budget(prev)


def test_unlimited_when_zero():
    """ASTHENOS_LINK_MAX_CANDIDATES=0 => unlimited: no eviction, store grows past the old hard cap."""
    prev = _with_budget(0)
    try:
        cands = {f"x{i}.md::y{i}.md": L.Candidate(state="candidate", weight=0.15) for i in range(10)}
        nf = lambda n: [(f"n{i}.md", 0.9) for i in range(5)]
        minted = L.propose(["a.md"], nf, set(), cands, occ=1)
        assert minted == 5 and len(cands) == 15
    finally:
        _restore_budget(prev)


def test_reconcile_genuine_reverts_not_latches():
    """Option A: 'genuine' is a pure REVERTING function of the live bar — validated->genuine at bar,
    genuine->validated when the edge decays below bar (fixes the validate() latch ghost problem)."""
    cands = {}
    L.propose(["a.md"], lambda n: [("z.md", 0.9)], set(), cands, occ=1)
    L.propose(["p.md"], lambda n: [("q.md", 0.9)], set(), cands, occ=1)
    L.validate(cands, genuine_edge_keys={"a.md::z.md", "p.md::q.md"}, occ=2)  # both validated
    assert cands["a.md::z.md"].state == "validated"
    # fold 1: a::z is at the live bar -> genuine; p::q is not -> stays validated
    r1 = L.reconcile_genuine(cands, promotable_keys={"a.md::z.md"}, occ=3)
    assert cands["a.md::z.md"].state == "genuine" and cands["a.md::z.md"].graduated_occ == 3
    assert cands["p.md::q.md"].state == "validated"
    assert r1["newly_genuine"] == 1 and r1["genuine_total"] == 1
    assert ("a.md::z.md", "validated", "genuine") in r1["transitions"]
    # fold 2: a::z's edge decays below bar -> REVERTS to validated (no sticky latch)
    r2 = L.reconcile_genuine(cands, promotable_keys=set(), occ=4)
    assert cands["a.md::z.md"].state == "validated"
    assert r2["reverted"] == 1 and r2["genuine_total"] == 0


def test_reconcile_genuine_only_validated_graduates():
    """A bare 'candidate' (never materialized) does NOT jump to genuine even if in promotable_keys;
    a 'suppressed' veto is never graduated."""
    cands = {}
    L.propose(["a.md"], lambda n: [("z.md", 0.9)], set(), cands, occ=1)   # candidate, not validated
    L.propose(["p.md"], lambda n: [("q.md", 0.9)], set(), cands, occ=1)
    L.reject(cands, "p.md::q.md", occ=1)                                   # suppressed
    r = L.reconcile_genuine(cands, promotable_keys={"a.md::z.md", "p.md::q.md"}, occ=2)
    assert cands["a.md::z.md"].state == "candidate"   # not validated -> not graduated
    assert cands["p.md::q.md"].state == "suppressed"  # veto honored
    assert r["newly_genuine"] == 0


# ---- integrated shadow flow (stubbed vector index) ----

def _store():
    tmp = Path(tempfile.mkdtemp())
    (tmp / "nodes").mkdir()
    (tmp / "biomimetic").mkdir()
    for n in ("a", "b", "c"):
        (tmp / "nodes" / f"{n}.md").write_text("---\nsalience_tag: true\naccess_count: 5\n---\nb\n")
    return tmp


def _archive(tmp, pairs_by_day):
    base = dt.datetime.now().replace(hour=9, minute=0, second=0, microsecond=0) - dt.timedelta(days=len(pairs_by_day))
    rows = []
    for d, pairs in enumerate(pairs_by_day):
        for (x, y) in pairs:
            for k in range(3):
                rows.append({"ts": (base + dt.timedelta(days=d, minutes=k * 5)).isoformat(timespec="seconds"),
                             "nodes": [x, y], "source": "genuine"})
    (tmp / "biomimetic" / "epiphanies_coact_archive.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows))


def test_integrated_discovery_then_validation(monkeypatch=None):
    os.environ["ASTHENOS_EPI_ENABLED"] = "1"
    from samia.core import vector as _vi
    orig_q, orig_t = _vi.query, _vi._load_node_text
    # stub the index: every node's top neighbor is c.md (cos 0.9) — so the linker predicts links to c
    _vi.query = lambda md, text, top_k=8: [{"node": "c.md", "score": 0.9}, {"node": "a.md", "score": 1.0}]
    _vi._load_node_text = lambda p: ("t", "body")
    tmp = _store()
    try:
        # Phase 1: only a::b co-occur across 3 sittings. c never co-occurs -> linker mints a::c, b::c.
        _archive(tmp, [[("a.md", "b.md")], [("a.md", "b.md")], [("a.md", "b.md")]])
        E.consolidate(tmp, force=True)
        occ, cands = E._load_candidates(tmp)
        assert "a.md::c.md" in cands and cands["a.md::c.md"].state == "candidate", cands
        # the predicted link is NOT in the genuine/promotable store (anti-confab)
        edges = json.load(open(tmp / "biomimetic" / "epiphanies_edges.json"))
        assert "a.md::c.md" not in edges

        # Phase 2: a::c now ACTUALLY co-occurs — and ENOUGH (spaced, cross-day) to cross the GENUINE
        # promotion bar (S >= EPI_PROMOTE_S_WEAK and w >= HEBB_PROMOTION). H3 (2026-06-20): validate()
        # keys on the promotable set (promotion_tier != NONE), NOT bare materialization — so mere
        # co-presence no longer launders a candidate to 'validated'; it must genuinely reach the bar.
        # Once it does, validate() flips candidate->validated and reconcile_genuine graduates it to
        # 'genuine' the same fold (REVERT-not-latch). (3 days only reaches w~0.83 < 0.85 — not enough.)
        _archive(tmp, [[("a.md", "b.md")], [("a.md", "b.md")], [("a.md", "b.md")]]
                      + [[("a.md", "c.md")]] * 6)
        E.consolidate(tmp, force=True)
        edges = json.load(open(tmp / "biomimetic" / "epiphanies_edges.json"))
        assert "a.md::c.md" in edges and edges["a.md::c.md"]["promotable"], edges.get("a.md::c.md")
        occ, cands = E._load_candidates(tmp)
        assert cands["a.md::c.md"].state in ("validated", "genuine"), cands["a.md::c.md"]
    finally:
        _vi.query, _vi._load_node_text = orig_q, orig_t
        shutil.rmtree(tmp)


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))
