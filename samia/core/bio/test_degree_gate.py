"""test_degree_gate — the JSON recall-web degree gate (mega-hub fix, 2026-06-22).

The live _apply_coactivation folded ALL co-recalled pairs with NO degree cap, so a
perpetual auto-recall top-hit (full_aud_implementation hit degree 122) accrued an edge
to everything it ever co-recalled with — the >=120 shadow-watch hub. web_store (sqlite)
caps degree at 32 via eviction; edge_weights.json had no equivalent. These tests pin the
durable fix: a node at the genuine-degree cap mints NO new neighbor (any source), but its
EXISTING genuine edges still strengthen, and the gate is byte-for-byte inert when disabled
(cap<=0 or degmap is None) — parity with the legacy fold.
"""
from __future__ import annotations

import datetime as dt
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from samia.core.bio import hebbian as h


_TODAY = dt.date(2026, 6, 22)


def _edge(cg: int = 1, w: float = 0.5) -> dict:
    return {"w": w, "count": cg, "count_genuine": cg,
            "count_replay": 0, "last_seen": "2026-06-21"}


class TestGenuineDegreeMap(unittest.TestCase):
    def test_counts_genuine_neighbors_only(self):
        weights = {
            "A::H": _edge(2),
            "B::H": _edge(1),
            "C::H": _edge(0),      # replay-only (cg==0) -> NOT a genuine neighbor
            "A::B": _edge(5),
            "loose_key": _edge(9),  # no "::" -> ignored
        }
        deg = h._genuine_degree_map(weights)
        self.assertEqual(deg["H"], 2)      # A::H + B::H (C::H excluded, cg==0)
        self.assertEqual(deg["A"], 2)      # A::H + A::B
        self.assertEqual(deg["B"], 2)      # B::H + A::B
        self.assertNotIn("C", deg)         # only present in a cg==0 edge
        self.assertNotIn("loose_key", deg)


class TestDegreeCapEnv(unittest.TestCase):
    def test_default_when_unset(self):
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(h.HEBB_DEGREE_CAP_ENV, None)
            self.assertEqual(h._degree_cap(), h.HEBB_DEGREE_CAP_DEFAULT)

    def test_env_override(self):
        with mock.patch.dict(os.environ, {h.HEBB_DEGREE_CAP_ENV: "10"}):
            self.assertEqual(h._degree_cap(), 10)

    def test_zero_disables(self):
        with mock.patch.dict(os.environ, {h.HEBB_DEGREE_CAP_ENV: "0"}):
            self.assertEqual(h._degree_cap(), 0)

    def test_bad_value_falls_back(self):
        with mock.patch.dict(os.environ, {h.HEBB_DEGREE_CAP_ENV: "notanint"}):
            self.assertEqual(h._degree_cap(), h.HEBB_DEGREE_CAP_DEFAULT)


class TestDegreeGate(unittest.TestCase):
    def _make_hub(self, fill: int = 3):
        """A hub node H already holding `fill` genuine neighbors (A,B,C,...)."""
        weights = {f"{n}::H": _edge(1) for n in "ABCDEFG"[:fill]}
        return weights, h._genuine_degree_map(weights)

    def test_new_edge_blocked_when_endpoint_at_cap(self):
        weights, degmap = self._make_hub(fill=3)
        self.assertEqual(degmap["H"], 3)
        stats: dict = {}
        touched = h._apply_coactivation(
            weights, ["H", "D"], "genuine", _TODAY,
            degmap=degmap, degree_cap=3, stats=stats)
        self.assertNotIn("D::H", weights)        # the new neighbor was refused
        self.assertEqual(touched, set())
        self.assertEqual(stats["degree_gated"], 1)
        self.assertEqual(degmap["H"], 3)          # degree unchanged

    def test_existing_genuine_edge_still_strengthens_at_cap(self):
        weights, degmap = self._make_hub(fill=3)
        w0 = weights["A::H"]["w"]
        cg0 = weights["A::H"]["count_genuine"]
        touched = h._apply_coactivation(
            weights, ["A", "H"], "genuine", _TODAY,
            degmap=degmap, degree_cap=3, stats={})
        self.assertIn("A::H", touched)
        self.assertGreater(weights["A::H"]["w"], w0)            # genuine assoc kept + grows
        self.assertEqual(weights["A::H"]["count_genuine"], cg0 + 1)
        self.assertEqual(degmap["H"], 3)                        # existing edge -> no Δdegree

    def test_non_hub_pair_still_mints(self):
        weights, degmap = self._make_hub(fill=3)   # A,B at degree 1 (< cap 3)
        touched = h._apply_coactivation(
            weights, ["A", "B"], "genuine", _TODAY,
            degmap=degmap, degree_cap=3, stats={})
        self.assertIn("A::B", weights)
        self.assertIn("A::B", touched)
        self.assertEqual(degmap["A"], 2)           # A gained B
        self.assertEqual(degmap["B"], 2)           # B gained A

    def test_new_replay_edge_also_blocked_on_capped_node(self):
        weights, degmap = self._make_hub(fill=3)
        stats: dict = {}
        h._apply_coactivation(
            weights, ["H", "Z"], "replay", _TODAY,
            degmap=degmap, degree_cap=3, stats=stats)
        self.assertNotIn("H::Z", weights)          # a hub gets NO new neighbor, even via replay
        self.assertEqual(stats["degree_gated"], 1)

    def test_within_pass_bound_single_record(self):
        """A node minting many NEW edges in ONE record stops at the cap (degmap upkeep)."""
        weights: dict = {}
        degmap: dict = {}
        stats: dict = {}
        h._apply_coactivation(
            weights, ["X", "P", "Q", "R", "S"], "genuine", _TODAY,
            degmap=degmap, degree_cap=2, stats=stats)
        self.assertLessEqual(degmap.get("X", 0), 2)
        x_edges = [k for k in weights if "X" in k.split("::")]
        self.assertEqual(len(x_edges), 2)          # X kept only its first 2 partners
        self.assertGreater(stats["degree_gated"], 0)

    def test_inert_when_cap_zero(self):
        weights: dict = {}
        h._apply_coactivation(
            weights, ["X", "P", "Q", "R", "S"], "genuine", _TODAY,
            degmap={}, degree_cap=0, stats={})
        self.assertEqual(len([k for k in weights if "::" in k]), 10)  # C(5,2) — all mint

    def test_inert_when_degmap_none(self):
        weights: dict = {}
        h._apply_coactivation(
            weights, ["X", "P", "Q", "R", "S"], "genuine", _TODAY,
            degmap=None, degree_cap=2, stats={})
        self.assertEqual(len([k for k in weights if "::" in k]), 10)  # parity: all mint


class TestDegreeGateConsolidate(unittest.TestCase):
    """End-to-end through hebbian_consolidate. web_store.sync is mocked to a no-op so the
    test never writes the operator's live ~/.local/share edges.db (and no ghost-eviction
    runs, so synthetic node names need no backing files)."""

    def test_perpetual_top_hit_is_bounded(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch("samia.core.web_store.sync_from_consolidation", return_value={}), \
                mock.patch.dict(os.environ, {h.HEBB_DEGREE_CAP_ENV: "5"}):
            from samia.core import bio
            md = Path(tmp)
            # A perpetual top-hit co-recalled with a DISTINCT one-off partner every turn —
            # exactly the recall-selection-bias pattern that mega-hubbed full_aud.
            for i in range(20):
                bio.hebbian_record(md, ["hub.md", f"oneoff_{i}.md"], source="genuine")
            summary = bio.hebbian_consolidate(md, promote=False)
            weights = bio._load_edge_weights(md)
            deg = h._genuine_degree_map(weights)
            self.assertLessEqual(deg.get("hub.md", 0), 5,
                                 "degree gate must bound the perpetual top-hit at the cap")
            self.assertGreater(summary.get("degree_gated", 0), 0,
                               "consolidate summary should report the suppressed edges")
            self.assertEqual(summary.get("degree_cap"), 5)

    def test_default_cap_no_gating_on_small_store(self):
        """Parity: with the default cap and a tiny store nothing is gated (no false cap)."""
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch("samia.core.web_store.sync_from_consolidation", return_value={}), \
                mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop(h.HEBB_DEGREE_CAP_ENV, None)
            from samia.core import bio
            md = Path(tmp)
            for i in range(5):
                bio.hebbian_record(md, ["a.md", f"n_{i}.md"], source="genuine")
            summary = bio.hebbian_consolidate(md, promote=False)
            self.assertEqual(summary.get("degree_gated", 0), 0)
            self.assertEqual(summary.get("degree_cap"), h.HEBB_DEGREE_CAP_DEFAULT)


if __name__ == "__main__":
    unittest.main()
