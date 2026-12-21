"""Tests for the Epiphanies shadow -> LIVE chain promotion (promote_qualified_to_live).

The capability is BUILT but DEFAULT OFF (the observational-first design defers the actual flip
until a measured heal is confirmed). These tests exercise it under a temporary store with the
flag forced on, and assert the default-off no-op contract:

  (a) flag OFF (default) -> promote_qualified_to_live is a no-op, writes NOTHING to chains, and
      consolidate() behaves byte-identically to shadow-only (no promote_to_live key in summary,
      identical chains.json bytes);
  (b) flag ON + a STRONG edge (S>=3.0 & w>=bar) -> promoted at FULL chain-weight with
      origin="epiphanies_v3"/tier="strong"; a sub-WEAK-bar edge (S<1.5) is NOT;
  (b2) OPTION 3 WEAK tier: an edge in [1.5, 3.0) promotes PROVISIONALLY at a REDUCED weight
      (w * EPI_WEAK_WEIGHT_FACTOR) with origin="epiphanies_v3_weak"/tier="weak";
  (b3) OPTION 3 UPGRADE: a ledgered weak edge that later reaches the strong bar is re-promoted at
      full weight (chain edge rewritten in place, ledger tier->strong), then idempotent at strong;
  (c) idempotent: a second call with the flag ON does NOT double-promote;
  (d) fail-soft: a malformed edges file -> no raise, no chain corruption.

CPU only (operator-tagged nodes give salience 0.95 via the tag path, no vector index needed; the
promotion path reads edges + chains only, never any model-training path).
"""
import os
import json
import sys
import tempfile
import shutil
import datetime as dt
from pathlib import Path

import pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
from samia.core.bio import epiphanies as E   # noqa: E402
from samia.core.bio import balancing as B    # noqa: E402


# ---------------------------------------------------------------------------
# fixtures
# ---------------------------------------------------------------------------

def _store():
    """A temp store with two operator-tagged nodes a/b that are BOTH members of one chain `c1`,
    so _addr_for_node resolves and a within-chain hebbian edge can be added."""
    tmp = Path(tempfile.mkdtemp())
    (tmp / "nodes").mkdir()
    (tmp / "biomimetic").mkdir()
    (tmp / "chains").mkdir()
    for n in ("a", "b"):
        (tmp / "nodes" / f"{n}.md").write_text(
            "---\nsalience_tag: true\naccess_count: 5\n---\nbody " + n + "\n")
    # one chain with a and b as members (addrs A / B map to the node files)
    (tmp / "chains" / "c1.json").write_text(json.dumps({
        "members": [
            {"addr": "A", "file": "a.md"},
            {"addr": "B", "file": "b.md"},
        ],
        "edges": [],
    }, indent=2))
    return tmp


def _write_edges(tmp, edges: dict):
    """Write a synthetic epiphanies_edges.json directly (skip the fold so the test is fast +
    deterministic — promotion reads this file, not the archive)."""
    (tmp / "biomimetic" / "epiphanies_edges.json").write_text(json.dumps(edges, indent=2))


def _chains_bytes(tmp):
    return (tmp / "chains" / "c1.json").read_bytes()


def _qualifying_edge(cg=4, S=4.0, w=0.9):
    """A persisted shadow edge that meets the FEAT-2026-06-18 promotion gate (S >= EPI_PROMOTE_S
    AND w >= HEBB_PROMOTION). S is now the load-bearing promotion axis (cg is the integer veto
    axis, kept for the suppression-override); a promote reconstruction that fails to read S back
    would default S=0.0 and silently never promote, so the tests pin S explicitly."""
    return {"cg": cg, "S": S, "tau_d": 8.0 * 86400.0, "w": w, "promotable": True,
            "repetition_only": False, "suppressed": False, "terms": {"surprise": 0.1}}


# ---------------------------------------------------------------------------
# (a) flag OFF (default) -> no-op, nothing written, consolidate unchanged
# ---------------------------------------------------------------------------

def test_promote_off_by_default_even_when_base_on():
    os.environ["ASTHENOS_EPI_ENABLED"] = "1"
    os.environ.pop("ASTHENOS_EPI_PROMOTE_TO_LIVE", None)
    tmp = _store()
    try:
        assert E.epi_enabled(tmp) and not E.promote_to_live_enabled(tmp)   # gate is separate
        _write_edges(tmp, {"a.md::b.md": _qualifying_edge()})
        before = _chains_bytes(tmp)
        out = E.promote_qualified_to_live(tmp)
        assert out == {"promoted": [], "reason": "disabled"}               # fast no-op
        assert _chains_bytes(tmp) == before                                # chains untouched
        assert not (tmp / "biomimetic" / "epiphanies_promoted_to_live.json").exists()
    finally:
        shutil.rmtree(tmp)


def test_consolidate_off_path_is_byte_identical():
    """Default-off consolidate() must leave behavior byte-identical: NO promote_to_live key in
    the summary and the chains file untouched, even with a qualifying shadow edge present."""
    os.environ["ASTHENOS_EPI_ENABLED"] = "1"
    os.environ.pop("ASTHENOS_EPI_PROMOTE_TO_LIVE", None)
    tmp = _store()
    try:
        _write_edges(tmp, {"a.md::b.md": _qualifying_edge()})
        before = _chains_bytes(tmp)
        summ = E.consolidate(tmp, force=True)
        assert "promote_to_live" not in summ                               # off-path summary
        assert _chains_bytes(tmp) == before                                # no chain write
    finally:
        shutil.rmtree(tmp)


# ---------------------------------------------------------------------------
# (b) flag ON -> qualifying edge promoted with provenance; sub-bar edge NOT
# ---------------------------------------------------------------------------

def test_promote_on_promotes_qualifying_edge_with_provenance():
    os.environ["ASTHENOS_EPI_ENABLED"] = "1"
    os.environ["ASTHENOS_EPI_PROMOTE_TO_LIVE"] = "1"
    tmp = _store()
    try:
        assert E.promote_to_live_enabled(tmp)
        # one STRONG edge (S=4>=3, w>=0.85) + one sub-WEAK-bar edge (S=1.0 < EPI_PROMOTE_S_WEAK 1.5)
        _write_edges(tmp, {
            "a.md::b.md": _qualifying_edge(cg=4, S=4.0, w=0.9),
            "c.md::d.md": {"cg": 2, "S": 1.0, "tau_d": 2.0 * 86400.0, "w": 0.9,
                           "promotable": False, "suppressed": False, "terms": {}},
        })
        out = E.promote_qualified_to_live(tmp)
        assert out["promoted"] == [["a.md", "b.md"]]
        assert out["promoted_count"] == 1 and out["candidates"] == 1       # sub-weak S not a candidate
        assert out["strong"] == 1 and out["weak"] == 0
        # the live chain now carries a hebbian edge A<->B stamped with shadow provenance (STRONG)
        chain = json.loads((tmp / "chains" / "c1.json").read_text())
        heb = [e for e in chain["edges"] if e.get("label") == "hebbian"
               and {e["from"], e["to"]} == {"A", "B"}]
        assert len(heb) == 1
        assert heb[0]["source"] == "epiphanies" and heb[0]["origin"] == "epiphanies_v3"
        assert heb[0]["tier"] == "strong"
        assert heb[0]["confidence"] == 0.9                                 # full chain-weight
        # ledger recorded the promotion + the tier (the idempotency memory)
        ledger = json.loads((tmp / "biomimetic" / "epiphanies_promoted_to_live.json").read_text())
        assert "a.md::b.md" in ledger and ledger["a.md::b.md"]["chain"] == "c1"
        assert ledger["a.md::b.md"]["tier"] == "strong"
    finally:
        os.environ.pop("ASTHENOS_EPI_PROMOTE_TO_LIVE", None)
        shutil.rmtree(tmp)


def test_weak_tier_promotes_at_reduced_weight_with_marker():
    """OPTION 3: a WEAK-tier edge (EPI_PROMOTE_S_WEAK <= S < EPI_PROMOTE_S) promotes PROVISIONALLY
    at a REDUCED chain-weight (w * EPI_WEAK_WEIGHT_FACTOR) with origin='epiphanies_v3_weak' +
    tier='weak', so downstream recall ranks it lower and it decays out faster if not reinforced."""
    os.environ["ASTHENOS_EPI_ENABLED"] = "1"
    os.environ["ASTHENOS_EPI_PROMOTE_TO_LIVE"] = "1"
    tmp = _store()
    try:
        # S=2.0 is in the weak band (1.5 <= 2.0 < 3.0); w high enough to clear the quality gate.
        _write_edges(tmp, {"a.md::b.md": {"cg": 6, "S": 2.0, "tau_d": 2.0 * 86400.0, "w": 0.9,
                                          "promotable": True, "suppressed": False, "terms": {}}})
        out = E.promote_qualified_to_live(tmp)
        assert out["promoted"] == [["a.md", "b.md"]]
        assert out["weak"] == 1 and out["strong"] == 0 and out["candidates"] == 1
        chain = json.loads((tmp / "chains" / "c1.json").read_text())
        heb = [e for e in chain["edges"] if e.get("label") == "hebbian"
               and {e["from"], e["to"]} == {"A", "B"}]
        assert len(heb) == 1
        assert heb[0]["tier"] == "weak" and heb[0]["origin"] == "epiphanies_v3_weak"
        # reduced weight: w(0.9) * EPI_WEAK_WEIGHT_FACTOR(0.5) = 0.45
        assert abs(heb[0]["confidence"] - 0.9 * E.EPI_WEAK_WEIGHT_FACTOR_DEFAULT) < 1e-9
        ledger = json.loads((tmp / "biomimetic" / "epiphanies_promoted_to_live.json").read_text())
        assert ledger["a.md::b.md"]["tier"] == "weak"
    finally:
        os.environ.pop("ASTHENOS_EPI_PROMOTE_TO_LIVE", None)
        shutil.rmtree(tmp)


def test_weak_edge_upgrades_to_strong_via_ledger():
    """OPTION 3: a weak edge already promoted (in the ledger at tier='weak') that LATER reaches the
    STRONG bar is RE-promoted at full weight — the chain edge's confidence/origin/tier are rewritten
    in place, the ledger entry becomes tier='strong', and it is reported under 'upgraded'. A second
    run at strong is then idempotent (no further write)."""
    os.environ["ASTHENOS_EPI_ENABLED"] = "1"
    os.environ["ASTHENOS_EPI_PROMOTE_TO_LIVE"] = "1"
    tmp = _store()
    try:
        # 1) first fold: weak promote
        _write_edges(tmp, {"a.md::b.md": {"cg": 6, "S": 2.0, "tau_d": 2.0 * 86400.0, "w": 0.9,
                                          "promotable": True, "suppressed": False, "terms": {}}})
        first = E.promote_qualified_to_live(tmp)
        assert first["weak"] == 1 and first["promoted"] == [["a.md", "b.md"]]
        # 2) the edge later reaches the strong bar (S grows past 3.0) -> next fold UPGRADES it
        _write_edges(tmp, {"a.md::b.md": {"cg": 9, "S": 3.5, "tau_d": 8.0 * 86400.0, "w": 0.92,
                                          "promotable": True, "suppressed": False, "terms": {}}})
        up = E.promote_qualified_to_live(tmp)
        assert up["upgraded"] == [["a.md", "b.md"]] and up["upgraded_count"] == 1
        assert up["promoted"] == [] and up["strong"] == 1
        chain = json.loads((tmp / "chains" / "c1.json").read_text())
        heb = [e for e in chain["edges"] if e.get("label") == "hebbian"
               and {e["from"], e["to"]} == {"A", "B"}]
        assert len(heb) == 1                                              # still ONE edge, rewritten
        assert heb[0]["tier"] == "strong" and heb[0]["origin"] == "epiphanies_v3"
        assert heb[0]["confidence"] == 0.92                               # full weight now
        ledger = json.loads((tmp / "biomimetic" / "epiphanies_promoted_to_live.json").read_text())
        assert ledger["a.md::b.md"]["tier"] == "strong"
        assert ledger["a.md::b.md"]["upgraded_from"] == "weak"
        # 3) idempotent at strong: a third fold does not re-write
        third = E.promote_qualified_to_live(tmp)
        assert third["promoted"] == [] and third["upgraded"] == []
        assert third["skipped_already"] == 1
    finally:
        os.environ.pop("ASTHENOS_EPI_PROMOTE_TO_LIVE", None)
        shutil.rmtree(tmp)


def test_uses_genuine_bar_not_the_promotable_flag():
    """The bar is the GENUINE promotion_tier(S/w) recomputed from S/w — a stale promotable=True on
    a sub-WEAK-bar edge must NOT promote (the bar is never lowered/trusted blindly). OPTION 3: a
    high w with a sub-weak-bar S (S=1.0 < EPI_PROMOTE_S_WEAK 1.5) must still be rejected at BOTH
    tiers (tier == NONE)."""
    os.environ["ASTHENOS_EPI_ENABLED"] = "1"
    os.environ["ASTHENOS_EPI_PROMOTE_TO_LIVE"] = "1"
    tmp = _store()
    try:
        # S below even the WEAK bar but with a lying promotable=True + high w -> tier NONE -> rejected
        _write_edges(tmp, {"a.md::b.md": {"cg": 5, "S": 1.0, "tau_d": 2.0 * 86400.0,
                                          "w": 0.99, "promotable": True,
                                          "suppressed": False, "terms": {}}})
        out = E.promote_qualified_to_live(tmp)
        assert out["promoted"] == [] and out["candidates"] == 0
        chain = json.loads((tmp / "chains" / "c1.json").read_text())
        assert not [e for e in chain["edges"] if e.get("label") == "hebbian"]
    finally:
        os.environ.pop("ASTHENOS_EPI_PROMOTE_TO_LIVE", None)
        shutil.rmtree(tmp)


def test_suppressed_edge_not_promoted():
    """A vetoed (suppressed) binding never promotes even if it meets the cg/w bar (Decision A)."""
    os.environ["ASTHENOS_EPI_ENABLED"] = "1"
    os.environ["ASTHENOS_EPI_PROMOTE_TO_LIVE"] = "1"
    tmp = _store()
    try:
        e = _qualifying_edge()
        e["suppressed"] = True
        _write_edges(tmp, {"a.md::b.md": e})
        out = E.promote_qualified_to_live(tmp)
        assert out["promoted"] == [] and out["candidates"] == 0
    finally:
        os.environ.pop("ASTHENOS_EPI_PROMOTE_TO_LIVE", None)
        shutil.rmtree(tmp)


# ---------------------------------------------------------------------------
# (c) idempotent: a second call does NOT double-promote
# ---------------------------------------------------------------------------

def test_idempotent_no_double_promote():
    os.environ["ASTHENOS_EPI_ENABLED"] = "1"
    os.environ["ASTHENOS_EPI_PROMOTE_TO_LIVE"] = "1"
    tmp = _store()
    try:
        _write_edges(tmp, {"a.md::b.md": _qualifying_edge()})
        first = E.promote_qualified_to_live(tmp)
        assert first["promoted_count"] == 1
        after_first = _chains_bytes(tmp)
        second = E.promote_qualified_to_live(tmp)
        assert second["promoted"] == [] and second["promoted_count"] == 0
        assert second["skipped_already"] == 1
        assert _chains_bytes(tmp) == after_first                           # no second write
        # still exactly ONE hebbian edge
        chain = json.loads((tmp / "chains" / "c1.json").read_text())
        heb = [e for e in chain["edges"] if e.get("label") == "hebbian"]
        assert len(heb) == 1
    finally:
        os.environ.pop("ASTHENOS_EPI_PROMOTE_TO_LIVE", None)
        shutil.rmtree(tmp)


# ---------------------------------------------------------------------------
# (d) fail-soft: malformed edges file -> no raise, no chain corruption
# ---------------------------------------------------------------------------

def test_fail_soft_malformed_edges_file():
    os.environ["ASTHENOS_EPI_ENABLED"] = "1"
    os.environ["ASTHENOS_EPI_PROMOTE_TO_LIVE"] = "1"
    tmp = _store()
    try:
        (tmp / "biomimetic" / "epiphanies_edges.json").write_text("{ this is not json ]")
        before = _chains_bytes(tmp)
        out = E.promote_qualified_to_live(tmp)            # must not raise
        assert out["promoted"] == []
        assert _chains_bytes(tmp) == before               # chains.json uncorrupted
    finally:
        os.environ.pop("ASTHENOS_EPI_PROMOTE_TO_LIVE", None)
        shutil.rmtree(tmp)


def test_fail_soft_missing_endpoint_skips_not_raises():
    """An edge whose endpoint is in NO chain is skipped (not added to the ledger), never raises,
    and leaves chains.json untouched."""
    os.environ["ASTHENOS_EPI_ENABLED"] = "1"
    os.environ["ASTHENOS_EPI_PROMOTE_TO_LIVE"] = "1"
    tmp = _store()
    try:
        _write_edges(tmp, {"a.md::ghost.md": _qualifying_edge()})   # ghost is in no chain
        before = _chains_bytes(tmp)
        out = E.promote_qualified_to_live(tmp)
        assert out["promoted"] == [] and out["promoted_count"] == 0
        assert _chains_bytes(tmp) == before
        assert not (tmp / "biomimetic" / "epiphanies_promoted_to_live.json").exists()
    finally:
        os.environ.pop("ASTHENOS_EPI_PROMOTE_TO_LIVE", None)
        shutil.rmtree(tmp)


# --------------------------------------------------------------------------
# [Asthenosphere] samia.core.bio.test_epiphanies_promote
# Author:     code_warrior (Epiphanies v3)
# Project:    Asthenosphere — STAM/TIDE — Epiphanies (episodic associative binding)
# Version:    0.2.0  (OPTION 3: TWO-TIER promotion tests — strong full-weight, weak reduced-weight
#             + tier markers, weak->strong ledger upgrade; 0.1.0: P7 shadow->live promotion tests)
# Phase:      build P7 + OPTION 3 — verify the BUILT-but-DEFAULT-OFF shadow->live promotion:
#             off-path no-op + byte-identical consolidate, genuine S>=bar & w>=bar TWO-TIER gate,
#             tier-stamped provenance, weak reduced chain-weight, weak->strong upgrade, idempotency,
#             and fail-soft (malformed file / missing endpoint).
# Layer:      core test (CPU only; operator-tagged nodes -> no vector index; no model-training path)
# Role:       the observational contract for promote_qualified_to_live / promote_to_live_enabled.
# Stability:  new.
# Depends:    samia.core.bio.epiphanies, samia.core.bio.balancing.
# --------------------------------------------------------------------------
