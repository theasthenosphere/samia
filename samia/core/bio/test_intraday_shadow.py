"""FEAT-2026-06-20 intra-day dual-surface credit — shadow/apply units."""
import sys
import pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
from samia.core.bio import balancing as B   # noqa: E402
from samia.core.bio import epiphanies as E  # noqa: E402


def _rec(ts, nodes, src="genuine"):
    return {"ts": ts, "nodes": nodes, "source": src}


def test_substrate_is_genuine_only():
    # inject ride-along (a,c) must NOT enter the occasion-marginal substrate (the laundering fix).
    recs = [_rec("2026-06-10T10:00:00", ["a.md", "b.md"]),
            _rec("2026-06-10T10:02:00", ["a.md", "c.md"], "inject")]
    occm = E._build_occ_marginals(B.segment_sittings(recs))
    assert "a.md::b.md" in occm["C_pair"]
    assert "a.md::c.md" not in occm["C_pair"]   # inject excluded -> not laundered as genuine


def test_accrue_credit_raises_S_only_when_injected():
    # a genuine pair across 3 SAME-DAY occasions; an injected credit fn raises S vs the baseline.
    recs = [_rec("2026-06-10T10:00:00", ["a.md", "b.md"]),
            _rec("2026-06-10T12:00:00", ["a.md", "b.md"]),
            _rec("2026-06-10T15:00:00", ["a.md", "b.md"])]
    sal = lambda n, rb: (0.95, {"surprise": 0.6, "contradiction": 0.0, "repetition": 0.0})
    sits = B.segment_sittings(recs)
    base = B.accrue(sits, sal)
    cred = B.accrue(sits, sal, intraday_credit_of=lambda k: 0.3)
    k = "a.md::b.md"
    assert k in base and k in cred
    assert cred[k].S > base[k].S            # same-day credit applied -> higher S
    assert abs(base[k].w - cred[k].w) < 1e-12   # only S touched, not w


def test_floor_rejects_rare_node_coincidence():
    # two rare nodes (support 2 < min_support 3) co-occurring -> floored out (anti rare-node).
    occm = {"N_occ": 15, "C_occ": {"a.md": 2, "b.md": 2}, "C_pair": {"a.md::b.md": 2},
            "pair_days": {"a.md::b.md": [1, 2]}, "pair_nbhds": {}, "pair_reeng": {}}
    credits, comps = E._intraday_precompute_credits(occm, {})
    assert "a.md::b.md" not in credits


def test_floor_passes_selective_supported_pair():
    # well-supported, selective pair (high lift) passes the floor and earns credit.
    occm = {"N_occ": 15, "C_occ": {"a.md": 3, "b.md": 3}, "C_pair": {"a.md::b.md": 3},
            "pair_days": {"a.md::b.md": [1, 2, 3]},
            "pair_nbhds": {"a.md::b.md": [frozenset(["x.md"]), frozenset(["y.md"]), frozenset(["z.md"])]},
            "pair_reeng": {"a.md::b.md": 2}}
    # lift = 3*15/(3*3) = 5.0 >= 2.0 floor; support 3>=3, pair 3>=2
    credits, comps = E._intraday_precompute_credits(occm, {})
    assert "a.md::b.md" in credits
    assert credits["a.md::b.md"] > 0.0
    assert comps["a.md::b.md"]["lift"] == 5.0


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))
