"""samia.core.bio.test_recall_filter — A' veto-as-recall-filter + the INTRADAY-1 same-day clamp.

Covers the subsystem's FIRST live-store SUBTRACT (epiphanies._run_recall_filter): SHADOW must write
NOTHING to edge_weights, APPLY down-weights only the high-w vetoed junk, low-w edges are skipped. Plus
the INTRADAY-1 regression: a multi-occasion same-day burst must never cross the STRONG bar.
"""

import sys
import json
import pathlib
import tempfile

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))

from samia.core.bio import epiphanies as epi   # noqa: E402
from samia.core.bio import balancing as B      # noqa: E402


def _store(ew: dict) -> pathlib.Path:
    d = pathlib.Path(tempfile.mkdtemp())
    bio = d / "biomimetic"
    bio.mkdir()
    (bio / "edge_weights.json").write_text(json.dumps(ew), encoding="utf-8")
    (d / "nodes").mkdir()
    return d


def test_recall_filter_shadow_writes_nothing_live():
    d = _store({"a.md::b.md": {"w": 1.0, "count": 9}})
    ewp = d / "biomimetic" / "edge_weights.json"
    before = ewp.read_bytes()
    stats = epi._run_recall_filter(d, {"b.md::a.md"}, occ=1)   # no sentinels -> shadow
    assert stats["applied"] is False
    assert ewp.read_bytes() == before                          # edge_weights UNTOUCHED
    log = d / "biomimetic" / "epiphanies_recall_filter_shadow.jsonl"
    assert log.exists() and '"applied": false' in log.read_text()


def test_recall_filter_apply_downweights_high_w_only():
    d = _store({"a.md::b.md": {"w": 1.0, "count": 9}, "c.md::d.md": {"w": 0.3, "count": 1}})
    (d / "biomimetic" / ".epiphanies_enabled").touch()
    (d / "biomimetic" / ".epiphanies_recall_filter_apply").touch()
    stats = epi._run_recall_filter(d, {"a.md::b.md", "c.md::d.md"}, occ=2)
    assert stats["applied"] is True and stats["targets"] == 1
    ew = json.loads((d / "biomimetic" / "edge_weights.json").read_text())
    assert ew["a.md::b.md"]["w"] == 0.5 and ew["a.md::b.md"]["epiphanies_filtered"] is True  # halved
    assert ew["c.md::d.md"]["w"] == 0.3 and "epiphanies_filtered" not in ew["c.md::d.md"]     # low-w skipped


def test_recall_filter_empty_vetoed_is_noop():
    d = _store({"a.md::b.md": {"w": 1.0}})
    assert epi._run_recall_filter(d, set(), occ=1)["targets"] == 0


def test_intraday_same_day_burst_stays_below_strong():
    # INTRADAY-1 regression (the clamp the audit found broken): a long SAME-DAY burst (reps stays 1,
    # no >=24h reconfirm) must NOT cross the STRONG bar even at the max intra-day credit; WEAK is fine.
    def sal(n, r):
        return B.composite_salience(0.95, 0.0, 8, False, r)
    pair = ("x.md", "y.md")
    sits = [B.Sitting(day=0, events=[list(pair) for _ in range(3)], t=float(i * 3600)) for i in range(14)]
    e = B.accrue(sits, sal, query_day=0, intraday_credit_of=lambda k: B.EPI_INTRADAY_CAP)["x.md::y.md"]
    assert e.reps == 1 and e.S < B.EPI_PROMOTE_S and B.promotion_tier(e) != B.EPI_TIER_STRONG


def test_intraday_cross_session_can_reach_strong():
    # the contract's other half: a GENUINE cross-session run (reps>=2) is NOT clamped and may reach STRONG.
    def sal(n, r):
        return B.composite_salience(0.95, 0.0, 8, False, r)
    pair = ("x.md", "y.md")
    sits = [B.Sitting(day=dd, events=[list(pair) for _ in range(3)], t=float(dd * 86400)) for dd in range(5)]
    e = B.accrue(sits, sal, query_day=4)["x.md::y.md"]
    assert e.reps >= 2 and B.promotion_tier(e) == B.EPI_TIER_STRONG


# --------------------------------------------------------------------------
# [Asthenosphere] samia.core.bio.test_recall_filter
# Author:     code_warrior (Epiphanies v3 — A' recall-filter + INTRADAY-1 clamp regression)
# Project:    Asthenosphere — STAM/TIDE — Epiphanies
# Layer:      core test (CPU only; pure functions + temp dirs; no live store, no model backend)
# Role:       guard the FIRST live-store SUBTRACT (shadow writes nothing / apply down-weights only
#             high-w vetoed junk) + the same-day STRONG-clamp contract.
# --------------------------------------------------------------------------
