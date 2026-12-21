"""samia.core.test_recall_coactivation — tests for samia.core.mcp_server._coactivation_neighbors (Tier-0 D4 read-back).

Layer 1 (Owns / Depends):
    Owns:    Unit tests for the conservative co-activation neighbor boost on recall.
    Depends: samia.core.mcp_server, samia.core.web_store, unittest, tempfile (stdlib).

Layer 2 (What / Why):
    What: Verifies a co-activation neighbor is surfaced but (1) never outranks the hit
          that surfaced it (the clamp), (2) is clamped to just-below a weak parent,
          (3) excludes nodes already in the result, (4) respects the max-neighbors cap,
          and (5) fails open when edges.db is absent.
    Why:  D4 opens the Hebbian web to recall; the "nudge, not hijack" invariant is what
          keeps that safe. A regression here would let a weak/noisy edge displace real
          cosine hits — the exact risk the operator flagged in Q1.
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from samia.core import mcp_server as mcp
from samia.core import web_store as ws


def _seed_edges(db_dir: str, edges: list[tuple[str, str, float]]) -> None:
    conn = ws.connect(db_dir=db_dir)
    try:
        for a, b, w in edges:
            ws.upsert_edge(conn, a, b, w)
        conn.commit()
    finally:
        conn.close()


class TestCoactivationNeighbors(unittest.TestCase):
    def test_neighbor_surfaced_and_below_parent(self):
        with tempfile.TemporaryDirectory() as tmp:
            _seed_edges(tmp, [("A", "B", 0.85)])
            out = mcp._coactivation_neighbors(
                [{"node": "A", "score": 0.8}], {"A"}, db_dir=tmp)
            # ClampInvariant — What: a neighbor B reached over a strong parent (0.8) takes
            #     the MIN of the just-below-parent ceiling (0.8*0.95) and the edge term
            #     (0.5*0.85), so its surfaced score is the edge-derived 0.425.
            self.assertEqual(len(out), 1)
            self.assertEqual(out[0]["node"], "B")
            self.assertEqual(out[0]["via"], "coactivation")
            # min(0.8*0.95, 0.5*0.85) = min(0.76, 0.425) = 0.425
            self.assertAlmostEqual(out[0]["score"], 0.425, places=3)
            self.assertLess(out[0]["score"], 0.8)   # never outranks its parent
            # ClampInvariant — Why: this is the nudge-not-hijack guarantee — a co-activated
            #     neighbor may surface but must score strictly under the cosine hit that
            #     pulled it in, so a weak/noisy edge can never displace a real recall hit.

    def test_clamped_just_below_weak_parent(self):
        with tempfile.TemporaryDirectory() as tmp:
            _seed_edges(tmp, [("A", "B", 0.85)])
            out = mcp._coactivation_neighbors(
                [{"node": "A", "score": 0.30}], {"A"}, db_dir=tmp)
            # ceiling 0.30*0.95=0.285 < lam*w 0.425 -> clamped to 0.285, below parent
            self.assertAlmostEqual(out[0]["score"], 0.285, places=3)
            self.assertLess(out[0]["score"], 0.30)

    def test_existing_nodes_excluded(self):
        with tempfile.TemporaryDirectory() as tmp:
            _seed_edges(tmp, [("A", "B", 0.85)])
            out = mcp._coactivation_neighbors(
                [{"node": "A", "score": 0.8}], {"A", "B"}, db_dir=tmp)
            self.assertEqual(out, [])

    def test_max_neighbors_cap(self):
        with tempfile.TemporaryDirectory() as tmp:
            # NeighborCap — What: seed 8 equally-weighted edges off the hit but cap the
            #     read-back at 3, and assert exactly 3 neighbors are surfaced.
            _seed_edges(tmp, [("A", f"N{i}", 0.85) for i in range(8)])
            out = mcp._coactivation_neighbors(
                [{"node": "A", "score": 0.8}], {"A"},
                db_dir=tmp, max_neighbors=3)
            self.assertEqual(len(out), 3)
            # NeighborCap — Why: an unbounded fan-out would flood recall with low-value
            #     edges, so the cap bounds how far the Hebbian web can widen a result set.

    def test_fail_open_no_db(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = mcp._coactivation_neighbors(
                [{"node": "A", "score": 0.8}], {"A"}, db_dir=tmp)  # empty dir, no db
            self.assertEqual(out, [])


class TestProvenanceGuard(unittest.TestCase):
    """FIX-2': a NON_RECALL-source edge is STORED but withheld from the live locus."""

    def test_candidate_edge_stored_but_excluded_from_recall(self):
        with tempfile.TemporaryDirectory() as tmp:
            conn = ws.connect(db_dir=tmp)
            try:
                ws.upsert_edge(conn, "A.md", "G.md", 0.85, source="genuine")
                ws.upsert_edge(conn, "A.md", "C.md", 0.85, source="candidate")   # linker hypothesis
                conn.commit()
                # both rows are stored (candidate kept for validation/decay bookkeeping)
                n = conn.execute("SELECT COUNT(*) FROM edges WHERE ref_kind='coactivation'").fetchone()[0]
                self.assertEqual(n, 2)
            finally:
                conn.close()
            # only the genuine neighbor reaches the live recall locus — the candidate is withheld
            # so it can never bias recall and thus never self-validate from its own surfacing.
            nbrs = ws.coactivation_neighbors("A.md", db_dir=tmp)
            self.assertIn("G.md", nbrs)
            self.assertNotIn("C.md", nbrs)

    def test_upgrade_candidate_to_genuine_makes_it_recallable(self):
        with tempfile.TemporaryDirectory() as tmp:
            conn = ws.connect(db_dir=tmp)
            try:
                ws.upsert_edge(conn, "A.md", "C.md", 0.85, source="candidate")
                conn.commit()
            finally:
                conn.close()
            self.assertNotIn("C.md", ws.coactivation_neighbors("A.md", db_dir=tmp))  # withheld
            conn = ws.connect(db_dir=tmp)
            try:
                ws.upsert_edge(conn, "A.md", "C.md", 0.85, source="genuine")  # a real co-recall upgrades it
                conn.commit()
            finally:
                conn.close()
            self.assertIn("C.md", ws.coactivation_neighbors("A.md", db_dir=tmp))   # now load-bearing

    def test_legacy_edges_default_genuine(self):
        # An edge written WITHOUT a source (the pre-FIX-2' call shape) defaults to genuine,
        # so existing stores behave exactly as before the migration.
        with tempfile.TemporaryDirectory() as tmp:
            conn = ws.connect(db_dir=tmp)
            try:
                ws.upsert_edge(conn, "A.md", "B.md", 0.85)   # no source kwarg
                conn.commit()
            finally:
                conn.close()
            self.assertIn("B.md", ws.coactivation_neighbors("A.md", db_dir=tmp))


if __name__ == "__main__":
    unittest.main()


# [Asthenosphere] samia.core.test_recall_coactivation
# Author:     code_warrior
# Project:    Asthenosphere — STAM/TIDE
# Version:    1.0.0
# Phase:      Tier-0 D4 — co-activation neighbor read-back boost on recall
# Layer:      test (pytest)
# Role:       tests for mcp_server._coactivation_neighbors — a surfaced neighbor never outranks the hit that surfaced it, is clamped just-below a weak parent, excludes nodes already in the result, respects the max-neighbors cap, and fails open when edges.db is absent (the nudge-not-hijack invariant)
# Stability:  stable (test)
# ErrorModel: pytest assertions; AssertionError on failure
# Depends:    unittest, tempfile + samia.core.mcp_server, samia.core.web_store
# Exposes:    — (test module)
# Lines:      98
# Updated:    2026-06-14
# Status:     active
# ------------------------------------------------------------------------------
