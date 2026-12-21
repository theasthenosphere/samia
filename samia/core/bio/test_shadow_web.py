"""Tests for shadow_web (Unit A): R1 (genuine-only, no transitive assertion) + R2 (strict
incidence, edge-list components, never all-pairs)."""

from samia.core.bio import shadow_web as sw


def _edge(S=1.6, w=0.9, cg=2, tau_d=100.0, reps=2, run_id=1, tier="weak"):
    return {"S": S, "w": w, "cg": cg, "tau_d": tau_d, "reps": reps, "run_id": run_id,
            "genuine_tier": tier, "promotable": True, "suppressed": False}


def test_only_genuine_admitted():
    # candidate + validated + genuine; only genuine enters the edge map / components.
    cands = {
        "a.md::b.md": {"state": "genuine"},
        "c.md::d.md": {"state": "validated"},
        "e.md::f.md": {"state": "candidate"},
        "g.md::h.md": {"state": "decayed"},
    }
    edges_out = {k: _edge() for k in cands}
    sc = sw.build_assoc_components(cands, edges_out)
    assert set(sc["edges"]) == {"a.md::b.md"}
    assert sc["observed_validated"] == ["c.md::d.md"]
    assert sc["stats"]["genuine_edges"] == 1


def test_strict_incidence_no_transitive_surface():
    # genuine A-B and B-C -> ONE component, but surfacing focus={A} returns EXACTLY {A-B}.
    cands = {"A.md::B.md": {"state": "genuine"}, "B.md::C.md": {"state": "genuine"}}
    edges_out = {k: _edge() for k in cands}
    sc = sw.build_assoc_components(cands, edges_out)
    # one connected component spanning A,B,C via two edges (NOT three — no A-C synthesized)
    assert sc["stats"]["components"] == 1
    comp = next(iter(sc["components"].values()))
    assert sorted(comp["edges"]) == ["A.md::B.md", "B.md::C.md"]
    assert comp["n_nodes"] == 3
    # R1: no A-C edge exists anywhere
    assert "A.md::C.md" not in sc["edges"]
    assert "C.md::A.md" not in sc["edges"]
    # R2: focus={A} surfaces only the incident edge A-B, never B-C, never A-C
    surf = sw.surface_for_recall(sc, {"A.md"})
    assert [s["key"] for s in surf] == ["A.md::B.md"]
    # focus={B} (the hub) surfaces both incident edges but still as separate pairwise records
    surf_b = sorted(s["key"] for s in sw.surface_for_recall(sc, {"B.md"}))
    assert surf_b == ["A.md::B.md", "B.md::C.md"]


def test_edgestate_copied_verbatim():
    cands = {"a.md::b.md": {"state": "genuine"}}
    rec = _edge(S=2.97, w=1.0, cg=6, tau_d=222.0, reps=3, run_id=7, tier="strong")
    sc = sw.build_assoc_components(cands, {"a.md::b.md": rec})
    e = sc["edges"]["a.md::b.md"]
    for f in sw.EDGE_FIELDS:
        assert e[f] == rec[f], f


def test_genuine_without_live_edge_skipped():
    # a 'genuine' candidate whose key is NOT in the live edge accounting is skipped (decayed out).
    cands = {"a.md::b.md": {"state": "genuine"}}
    sc = sw.build_assoc_components(cands, {})  # edges_out empty
    assert sc["edges"] == {}
    assert sc["stats"]["genuine_edges"] == 0


def test_diff_transitions_revert():
    prev = {"edges": {"a.md::b.md": {}, "x.md::y.md": {}}}
    new = {"edges": {"a.md::b.md": {}, "p.md::q.md": {}}}
    d = sw.diff_transitions(prev, new)
    assert {"key": "p.md::q.md", "change": "genuine_added"} in d
    assert {"key": "x.md::y.md", "change": "genuine_dropped"} in d  # reverted/decayed out
