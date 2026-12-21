"""samia.core.test_search_fast_recall — tests for the embedder-free fast recall path.

Layer 1 (Owns / Depends):
    Owns:    Unit tests for memory_search(..., include_vector=False) — the fast,
             embedder-free term-only recall mode added for the auto-recall hook.
    Depends: samia.core.mcp_server (memory_search), samia.core.vector,
             samia.core.bio, samia.core.web_store, unittest, tempfile (stdlib).

Layer 2 (What / Why):
    What: Verifies that include_vector=False (1) NEVER calls vector.query (no embedder
          load / no EmbedModelMismatch) even if vector.query is rigged to raise,
          (2) STILL returns term-index hits, (3) STILL fires the genuine co-activation
          (bio.hebbian_record) on the surviving combined set, and (4) include_vector=True
          (the default) STILL calls vector.query — the default behavior is intact.
    Why:  the auto-recall UserPromptSubmit hook spawns a fresh subprocess per turn; the
          ~4s cold MiniLM load made it fail-safe at a sane budget AND risked the
          idle-pulse swap death-spiral. The embedder-free arm makes per-turn recall
          effective + swarm-safe while STILL healing the Hebbian web. These tests pin
          that contract on CPU, with no real embedder ever loaded.
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path

from samia.core import mcp_server as mcp
from samia.core import vector as _vi
from samia.core import bio as _bio
from samia.core import web_store as ws


def _write_node(nodes_dir: Path, name: str, term: str, title: str) -> None:
    """Write a minimal node carrying a frontmatter `term:` the term-index can match."""
    nodes_dir.mkdir(parents=True, exist_ok=True)
    (nodes_dir / name).write_text(
        f"---\nname: {title}\nterm: [{term}]\ntype: reference\n---\nbody for {title}\n",
        encoding="utf-8",
    )


def _seed_edges(db_dir: str, edges: list[tuple[str, str, float]]) -> None:
    conn = ws.connect(db_dir=db_dir)
    try:
        for a, b, w in edges:
            ws.upsert_edge(conn, a, b, w, source="genuine")
        conn.commit()
    finally:
        conn.close()


class TestFastRecallEmbedderFree(unittest.TestCase):
    """include_vector=False is a real, embedder-free term-only recall."""

    def setUp(self):
        self._td = tempfile.TemporaryDirectory()
        self.mem = Path(self._td.name)
        self.nodes = self.mem / "nodes"
        # Two acronym-term nodes so a single-token uppercase query hits the term index.
        _write_node(self.nodes, "geode_doc.md", "GEODE", "GEODE canonical docs")
        _write_node(self.nodes, "geode_alt.md", "GEODE", "GEODE acronym expansions")
        # Save the real seams so each test restores them in tearDown.
        self._orig_query = _vi.query
        self._orig_heb = _bio.hebbian_record

    def tearDown(self):
        _vi.query = self._orig_query
        _bio.hebbian_record = self._orig_heb
        self._td.cleanup()

    def test_include_vector_false_skips_embedder_and_returns_term_hits(self):
        # Rig vector.query to BLOW UP — if the fast path touched the embedder at all,
        # this would surface as an exception or a missing-index SystemExit.
        def _boom(*a, **k):
            raise RuntimeError("embedder must NOT be loaded on the fast path")

        _vi.query = _boom

        out = mcp.memory_search(
            self.mem, "GEODE", top_k=5,
            record_coactivation=True, include_vector=False,
            include_engram=False, include_ring=False,
        )
        self.assertIsInstance(out, list)
        nodes = {h.get("node") for h in out}
        # The term index found both GEODE nodes WITHOUT any cosine arm.
        self.assertIn("geode_doc.md", nodes)
        self.assertIn("geode_alt.md", nodes)

    def test_include_vector_false_still_fires_coactivation_heal(self):
        _vi.query = lambda *a, **k: (_ for _ in ()).throw(
            RuntimeError("embedder must NOT load"))

        recorded: dict = {}

        def _spy(memory_dir, nodes, query=None, **k):
            recorded["nodes"] = list(nodes)
            recorded["query"] = query

        _bio.hebbian_record = _spy

        out = mcp.memory_search(
            self.mem, "GEODE", top_k=5,
            record_coactivation=True, include_vector=False,
            include_engram=False, include_ring=False,
        )
        # >= 2 term hits -> the genuine co-activation heal fires on the combined set.
        self.assertGreaterEqual(len(out), 2)
        self.assertIn("nodes", recorded)
        self.assertGreaterEqual(len(recorded["nodes"]), 2)
        self.assertIn("geode_doc.md", recorded["nodes"])
        self.assertEqual(recorded["query"], "GEODE")

    def test_include_vector_false_keeps_coactivation_neighbor_arm(self):
        # The embed-free graph co-activation arm must STILL run on the fast path (it is
        # the second embed-free heal source). We spy on the search module's
        # _coactivation_neighbors (its only in-package caller is memory_search) and
        # return a synthetic neighbor, asserting it (1) was invoked over the term hits
        # and (2) folded into the result tagged via='coactivation'. No global edges.db
        # is touched — memory_search resolves the default db, so we stub the read here.
        _vi.query = lambda *a, **k: (_ for _ in ()).throw(RuntimeError("no embedder"))
        from samia.core.mcp_server import search as _search_mod

        orig_neigh = _search_mod._coactivation_neighbors
        spy = {"called": False, "parents": None}

        def _fake_neighbors(parent_hits, existing, *a, **k):
            spy["called"] = True
            spy["parents"] = [h.get("node") for h in parent_hits]
            return [{"node": "neighbor.md", "score": 0.4, "via": "coactivation"}]

        _search_mod._coactivation_neighbors = _fake_neighbors
        try:
            out = mcp.memory_search(
                self.mem, "GEODE", top_k=5,
                record_coactivation=True, include_vector=False,
                include_coactivation_neighbors=True,
                include_engram=False, include_ring=False,
            )
        finally:
            _search_mod._coactivation_neighbors = orig_neigh

        self.assertTrue(spy["called"])  # the embed-free neighbor arm ran on the fast path
        self.assertIn("geode_doc.md", spy["parents"])  # over the real term hits
        nodes = {h.get("node") for h in out}
        vias = {h.get("via") for h in out}
        self.assertIn("neighbor.md", nodes)
        self.assertIn("coactivation", vias)

    def test_include_vector_true_still_calls_vector_query(self):
        # The DEFAULT path must still hit the cosine arm — assert vector.query is called.
        called = {"n": 0}

        def _spy_query(memory_dir, text, top_k=8):
            called["n"] += 1
            return [{"score": 0.7, "node": "cosine_hit.md", "title": "Cosine hit"}]

        _vi.query = _spy_query
        # neutralize the heal so this test isolates the cosine-arm assertion
        _bio.hebbian_record = lambda *a, **k: None

        out = mcp.memory_search(
            self.mem, "free text query about memory tiers", top_k=5,
            record_coactivation=True, include_vector=True,
            include_engram=False, include_ring=False,
        )
        self.assertEqual(called["n"], 1)  # the embedder cosine arm ran
        self.assertIn("cosine_hit.md", {h.get("node") for h in out})


if __name__ == "__main__":
    unittest.main()


# [Asthenosphere] samia.core.test_search_fast_recall
# Author:     code_warrior (Claude Opus 4.8)
# Project:    Asthenosphere — STAM/TIDE
# Version:    1.0.0
# Phase:      embedder-free fast recall (auto-recall hook effectiveness + swarm-safety)
# Layer:      test (unittest/pytest)
# Role:       pin the memory_search(include_vector=False) contract — never calls the
#             cosine/engram/ring embedder arms, STILL returns term hits + folds
#             co-activation neighbors + fires the genuine co-activation heal; and that
#             include_vector=True (default) still calls vector.query (default intact)
# Stability:  stable (test) — CPU-only, no real embedder ever loaded (vector.query is
#             monkeypatched to raise / spy)
# ErrorModel: unittest assertions; AssertionError on failure
# Depends:    unittest, tempfile + samia.core.{mcp_server,vector,bio,web_store}
# Exposes:    — (test module)
# Updated:    2026-06-18
# Status:     active
# ------------------------------------------------------------------------------
