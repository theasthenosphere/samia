"""samia.core.test_supersession_p3a — tests for the P3a contradiction-supersession detector core, FEAT-2026-06-07 P3a.

Layer 1 (Owns / Depends):
    Owns:    Unit tests for the reversible negative-consolidation primitives:
             ia.forget_node(reason="contradiction") full-archive + cascade,
             ia.restore_node (byte-exact un-forget + vector un-tombstone),
             ia.detect_wrong_deletion (self-healing auto-restore),
             vector.untombstone_node (inverse of tombstone_node), and the
             contradiction.find_supersession_candidates scope + jaccard filter
             plus record_supersession_candidate. Includes the P0 no-regression
             check: a contradiction-purge still leaves ZERO dangling edges.
    Depends: samia.core.{ia, vector}, samia.runtime.contradiction, unittest,
             unittest.mock, tempfile, json.

Layer 2 (What / Why):
    What: Verifies the Q4-override reversibility chain end to end — a
          contradiction-purge archives the full node, the cascade still purges
          every store, restore re-creates the node byte-exact + un-tombstones
          its vector entry, and the self-healing watch auto-restores on
          re-assertion. The detector wrapper restricts to the online locus and
          drops low-jaccard hits.
    Why:  the override is acceptable ONLY because every auto-deletion is
          reversible; a regression here either re-opens the P0 ghost-edge
          corruption or makes a deletion permanent. All edges.db work is routed
          to a temp db_dir; the cosine finder is mocked so no model loads and
          the live ~/.local/share memory is never touched.
"""
from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from samia.core import ia, vector, web_store, chain, temporal
from samia.runtime import contradiction


def _mem(tmp: str) -> Path:
    """Build a temp memory tree: A (survivor), B (to-be-superseded), edges A-B + A-A."""
    md = Path(tmp)
    (md / "nodes").mkdir(parents=True, exist_ok=True)
    (md / "biomimetic").mkdir(parents=True, exist_ok=True)
    (md / "chains").mkdir(parents=True, exist_ok=True)
    (md / "nodes" / "A.md").write_text(
        "---\nname: A\naddress: A\n---\nbody A\n", encoding="utf-8")
    (md / "nodes" / "B.md").write_text(
        "---\nname: claim_subject\naddress: B\nvalid_to: null\n---\n"
        "B asserts the old fact\n", encoding="utf-8")
    (md / "biomimetic" / "edge_weights.json").write_text(json.dumps({
        "A.md::B.md": {"w": 0.9, "count": 3, "count_genuine": 3},
        "A.md::A.md": {"w": 0.4, "count": 1, "count_genuine": 0},
    }), encoding="utf-8")
    return md


class TestContradictionArchiveAndCascade(unittest.TestCase):
    def test_contradiction_full_archives_then_cascades_zero_dangling(self):
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as edb:
            md = _mem(tmp)
            b_raw = (md / "nodes" / "B.md").read_text(encoding="utf-8")
            # live edges.db (temp) with a B-touching edge
            conn = web_store.connect(db_dir=edb)
            web_store.upsert_edge(conn, "A.md", "B.md", 0.9)
            web_store.upsert_edge(conn, "A.md", "A.md", 0.4)
            conn.commit(); conn.close()
            # vector manifest with B
            vector._save_manifest(md, {"entries": {"A.md": {"row": 0}, "B.md": {"row": 1}}})

            stats = ia.forget_node(md, "B", reason="contradiction",
                                   db_dir=edb, superseded_by="new.md")

            # P3a: full archive written with the node's full frontmatter + body.
            arc_path = md / "archive" / "B.superseded.json"
            self.assertTrue(arc_path.exists())
            arc = json.loads(arc_path.read_text())
            self.assertEqual(arc["original_name"], "B")
            self.assertEqual(arc["reason"], "contradiction")
            self.assertEqual(arc["superseded_by"], "new.md")
            self.assertEqual(arc["frontmatter_at_halt"]["name"], "claim_subject")
            self.assertIn("B asserts the old fact", arc["body"])
            self.assertEqual(arc["original_text"], b_raw)
            self.assertEqual(stats["superseded_archive"], "archive/B.superseded.json")
            # the live file is gone (archived).
            self.assertFalse((md / "nodes" / "B.md").exists())

            # ZeroDanglingCascade — What: assert the contradiction-purge leaves NO dangling
            #     B reference anywhere — the JSON edge map keeps only the B-free A::A edge,
            #     the live edges.db has zero rows touching B, and the vector entry is
            #     tombstoned (recall-suppressed but row-preserved for un-tombstone).
            w = json.loads((md / "biomimetic" / "edge_weights.json").read_text())
            self.assertEqual(set(w), {"A.md::A.md"})  # B-touching edge dropped
            c2 = sqlite3.connect(web_store._db_path(edb))
            left = c2.execute(
                "SELECT count(*) FROM edges WHERE src_node='B.md' OR dst_node='B.md'"
            ).fetchone()[0]
            c2.close()
            self.assertEqual(left, 0)
            mani = vector._load_manifest(md)
            self.assertTrue(mani["entries"]["B.md"].get("tombstoned"))
            # ZeroDanglingCascade — Why: this is the P0 no-regression guard — a half-cascade
            #     that purges one store but not another re-opens the ghost-edge corruption the
            #     whole reversible-supersession design was built to avoid.

    def test_forget_node_dismisses_its_candidates(self):
        # DeathCascade — What: node death (the forget cascade) must dismiss the dying node's
        #     unresolved supersession candidates on EITHER side (old or new), or they become
        #     permanent ghosts — files present at record, archived later, invisible to every
        #     .exists() sweep guard. This is the B1 queen fix.
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as edb:
            md = _mem(tmp)
            # seed candidates referencing B on both sides + one clean pair.
            contradiction.record_supersession_candidate(
                md, "B", "new_a", cosine=0.8, mode="passive")
            contradiction.record_supersession_candidate(
                md, "old_b", "B", cosine=0.7, mode="read_conflict")
            contradiction.record_supersession_candidate(
                md, "x", "y", cosine=0.6, mode="passive")

            stats = ia.forget_node(md, "B", reason="contradiction",
                                   db_dir=edb, superseded_by="new.md")

            # the cascade reported a candidate-store pass.
            self.assertIn("supersession_candidates", stats)
            unresolved = contradiction.list_supersession_candidates(md)
            # B's own two rows dismissed; the clean pair survives.
            self.assertEqual([u["old_id"] for u in unresolved], ["x.md"])
            all_recs = contradiction.list_supersession_candidates(
                md, unresolved_only=False)
            by_pair = {(r["old_id"], r["new_id"]): r for r in all_recs}
            self.assertTrue(by_pair[("B.md", "new_a.md")]["dismissed"])
            self.assertTrue(by_pair[("old_b.md", "B.md")]["dismissed"])
            self.assertFalse(by_pair[("x.md", "y.md")]["dismissed"])
            # DeathCascade — Why: an operator who confirms a supersession (or the online
            #     auto-path) archives the old node; a candidate the store keeps unresolved
            #     forever re-surfaces in every list to operator review as a row whose file
            #     is already gone. Dismissing at death makes the store self-consistent.


class TestRestoreNode(unittest.TestCase):
    def test_restore_round_trips_byte_exact_and_untombstones(self):
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as edb:
            md = _mem(tmp)
            original = (md / "nodes" / "B.md").read_text(encoding="utf-8")
            vector._save_manifest(md, {"entries": {"A.md": {"row": 0}, "B.md": {"row": 1}}})
            conn = web_store.connect(db_dir=edb)
            web_store.upsert_edge(conn, "A.md", "B.md", 0.9)
            conn.commit(); conn.close()

            ia.forget_node(md, "B", reason="contradiction",
                           db_dir=edb, superseded_by="new.md")
            self.assertFalse((md / "nodes" / "B.md").exists())
            self.assertTrue(vector._load_manifest(md)["entries"]["B.md"].get("tombstoned"))

            res = ia.restore_node(md, "B")
            self.assertTrue(res["restored"])
            # byte-exact restoration.
            self.assertEqual((md / "nodes" / "B.md").read_text(encoding="utf-8"), original)
            # vector entry un-tombstoned -> recall re-admits it.
            self.assertNotIn(
                "tombstoned", vector._load_manifest(md)["entries"]["B.md"])
            # archived original graph edge restored.
            w = json.loads((md / "biomimetic" / "edge_weights.json").read_text())
            self.assertIn("A.md::B.md", w)
            c2 = sqlite3.connect(web_store._db_path(edb))
            restored_rows = c2.execute(
                "SELECT count(*) FROM edges WHERE src_node='A.md' AND dst_node='B.md'"
            ).fetchone()[0]
            c2.close()
            self.assertEqual(restored_rows, 1)
            # restore_ts stamped on the archive, restore event + log written.
            arc = json.loads((md / "archive" / "B.superseded.json").read_text())
            self.assertIsNotNone(arc["restore_ts"])
            events = (md / ".ia_events.jsonl").read_text().strip().splitlines()
            self.assertTrue(any(json.loads(e)["event"] == "restore" for e in events))
            fl = (md / "biomimetic" / "forgotten_log.jsonl").read_text().splitlines()
            self.assertTrue(any(json.loads(line)["reason"] == "restore" for line in fl))

    def test_restore_preserves_closed_validity_and_restores_chain_membership(self):
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as edb:
            md = _mem(tmp)
            original = (md / "nodes" / "B.md").read_text(encoding="utf-8")
            chain.save_chain(md / "chains", "c1", {
                "name": "c1",
                "members": [
                    {"file": "nodes/A.md", "addr": "A-1"},
                    {"file": "nodes/B.md", "addr": "B-1"},
                ],
                "edges": [{"from": "A-1", "to": "B-1", "label": "follows",
                           "valid_from": "2026-01-01", "valid_to": None,
                           "confidence": 1.0}],
            })
            temporal.set_valid(md, "B.md", None, "2026-03-01")
            ia.forget_node(md, "B", reason="supersede", db_dir=edb,
                           superseded_by="new.md", restore_text=original)
            arc = json.loads((md / "archive" / "B.superseded.json").read_text())
            self.assertEqual(arc["frontmatter_at_halt"]["valid_to"], "2026-03-01")
            self.assertTrue(ia.restore_node(md, "B", db_dir=edb)["restored"])
            # default restore preserves closed historical validity.
            self.assertEqual(temporal.show(md, "B.md")["valid_to"], "2026-03-01")
            cdata = chain.load_chain(md / "chains", "c1")
            self.assertTrue(any(m.get("addr") == "B-1"
                                for m in cdata.get("members", [])))
            self.assertTrue(any(e.get("to") == "B-1"
                                for e in cdata.get("edges", [])))

    def test_restore_explicit_rollback_date_opens_new_interval(self):
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as edb:
            md = _mem(tmp)
            original = (md / "nodes" / "B.md").read_text(encoding="utf-8")
            temporal.set_valid(md, "B.md", None, "2026-03-01")
            ia.forget_node(md, "B", reason="supersede", db_dir=edb,
                           superseded_by="new.md", restore_text=original)
            res = ia.restore_node(md, "B", db_dir=edb,
                                  rollback_date="2026-04-01")
            self.assertTrue(res["restored"])
            info = temporal.show(md, "B.md")
            self.assertEqual(info["valid_from"], "2026-04-01")
            self.assertEqual(info["valid_to"], "null")

    def test_restore_graph_revalidates_endpoints(self):
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as edb:
            md = _mem(tmp)
            original = (md / "nodes" / "B.md").read_text(encoding="utf-8")
            conn = web_store.connect(db_dir=edb)
            web_store.upsert_edge(conn, "A.md", "B.md", 0.9)
            conn.commit(); conn.close()
            chain.save_chain(md / "chains", "c1", {
                "name": "c1",
                "members": [
                    {"file": "nodes/A.md", "addr": "A-1"},
                    {"file": "nodes/B.md", "addr": "B-1"},
                ],
                "edges": [{"from": "A-1", "to": "B-1", "label": "follows",
                           "valid_from": "2026-01-01", "valid_to": None,
                           "confidence": 1.0}],
            })
            ia.forget_node(md, "B", reason="supersede", db_dir=edb,
                           superseded_by="new.md", restore_text=original)
            # Remove counterpart A + cascade its graph before restoring B.
            (md / "nodes" / "A.md").unlink()
            ia.forget_node(md, "A", reason="manual", db_dir=edb)
            res = ia.restore_node(md, "B", db_dir=edb)
            self.assertTrue(res["restored"])
            # No dangling A-B edge/weight/chain-edge recreated.
            w = json.loads((md / "biomimetic" / "edge_weights.json").read_text())
            self.assertNotIn("A.md::B.md", w)
            c2 = sqlite3.connect(web_store._db_path(edb))
            rows = c2.execute(
                "SELECT src_node,dst_node FROM edges WHERE src_node='A.md' "
                "OR dst_node='A.md' OR src_node='B.md' OR dst_node='B.md'"
            ).fetchall()
            c2.close()
            self.assertEqual(rows, [])
            cdata = chain.load_chain(md / "chains", "c1")
            self.assertFalse(any(e.get("from") == "A-1" and e.get("to") == "B-1"
                                 for e in cdata.get("edges", [])))
            self.assertTrue(res.get("skipped_graph"))

    def test_restore_idempotent_after_first(self):
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as edb:
            md = _mem(tmp)
            ia.forget_node(md, "B", reason="contradiction", db_dir=edb)
            self.assertTrue(ia.restore_node(md, "B")["restored"])
            again = ia.restore_node(md, "B")
            self.assertFalse(again["restored"])  # already restored

    def test_repeated_retirement_preserves_all_historical_intervals(self):
        import datetime as _dt
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as edb:
            md = Path(tmp) / "memory"
            (md / "nodes").mkdir(parents=True)
            (md / "archive").mkdir()
            (md / "chains").mkdir()
            (md / "biomimetic").mkdir()
            (md / "nodes" / "alpha.md").write_text(
                "---\nname: alpha\nvalid_from: 2026-09-01\nvalid_to: null\n"
                "confidence: 0.8\n---\nHost=A.\n", encoding="utf-8")
            temporal.set_valid(md, "alpha.md", None, "2026-10-01")
            ia.forget_node(md, "alpha", reason="supersede", db_dir=edb,
                           superseded_by="beta.md",
                           restore_text="---\nname: alpha\nvalid_from: 2026-09-01\n"
                                        "valid_to: null\nconfidence: 0.8\n---\nHost=A.\n")
            # Explicit rollback Oct15, then retire again Dec1.
            self.assertTrue(ia.restore_node(md, "alpha", db_dir=edb,
                                            rollback_date="2026-11-01")["restored"])
            original2 = (md / "nodes" / "alpha.md").read_text(encoding="utf-8")
            temporal.set_valid(md, "alpha.md", None, "2026-12-01")
            ia.forget_node(md, "alpha", reason="supersede", db_dir=edb,
                           superseded_by="gamma.md", restore_text=original2)
            names = sorted(p.name for p in (md / "archive").glob(
                "alpha*.superseded.json"))
            self.assertEqual(names, ["alpha.1.superseded.json",
                                     "alpha.superseded.json"])
            self.assertEqual(
                (md / "archive" / "alpha.1.superseded.json").exists(), True)
            # September history still answers from version 1; Nov from version 2.
            sep = temporal.query(md, at=_dt.date(2026, 9, 15), since=None,
                                 range_pair=None, semantic=None, top_k=10,
                                 include_superseded=True)
            sep_nodes = {h["node"] for h in sep if "node" in h}
            self.assertIn("alpha.md", sep_nodes)
            nov = temporal.query(md, at=_dt.date(2026, 11, 15), since=None,
                                 range_pair=None, semantic=None, top_k=10,
                                 include_superseded=True)
            nov_nodes = {h["node"] for h in nov if "node" in h}
            self.assertIn("alpha.md", nov_nodes)
            # Exact version restoration remains possible per version.
            older = json.loads(
                (md / "archive" / "alpha.1.superseded.json").read_text())
            self.assertEqual(older["archive_version"], 1)
            self.assertEqual(older["frontmatter_at_halt"]["valid_to"],
                             "2026-10-01")
            latest = json.loads(
                (md / "archive" / "alpha.superseded.json").read_text())
            self.assertEqual(latest["archive_version"], 2)
            self.assertEqual(latest["frontmatter_at_halt"]["valid_to"],
                             "2026-12-01")

    def test_restore_missing_archive_errors_soft(self):
        with tempfile.TemporaryDirectory() as tmp:
            md = _mem(tmp)
            res = ia.restore_node(md, "ZZZ")
            self.assertFalse(res["restored"])
            self.assertIn("error", res)


class TestSelfHealing(unittest.TestCase):
    def test_reassertion_auto_restores(self):
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as edb:
            md = _mem(tmp)
            ia.forget_node(md, "B", reason="contradiction",
                           db_dir=edb, superseded_by="new.md")
            self.assertFalse((md / "nodes" / "B.md").exists())
            # a fresh write re-asserts the same subject ("claim_subject").
            (md / "nodes" / "reassert.md").write_text(
                "---\nname: claim_subject\naddress: R\n---\nclaim re-asserted\n",
                encoding="utf-8")
            rep = ia.detect_wrong_deletion(md, "reassert")
            self.assertIn("B", rep["restored"])
            self.assertTrue((md / "nodes" / "B.md").exists())

    def test_same_subject_reaffirming_newer_claim_does_not_restore_old(self):
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as edb:
            md = _mem(tmp)
            (md / "nodes" / "new.md").write_text(
                "---\nname: claim_subject\naddress: N\n---\nnew correct fact\n",
                encoding="utf-8")
            ia.forget_node(md, "B", reason="contradiction",
                           db_dir=edb, superseded_by="new.md")
            # same subject as archived B, but this write reaffirms the newer claim.
            (md / "nodes" / "gamma.md").write_text(
                "---\nname: claim_subject\naddress: G\n---\nnew correct fact plus backup\n",
                encoding="utf-8")
            rep = ia.detect_wrong_deletion(md, "gamma")
            self.assertEqual(rep["restored"], [])
            self.assertFalse((md / "nodes" / "B.md").exists())

    def test_same_subject_reasserting_old_claim_restores(self):
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as edb:
            md = _mem(tmp)
            (md / "nodes" / "new.md").write_text(
                "---\nname: claim_subject\naddress: N\n---\nnew correct fact\n",
                encoding="utf-8")
            ia.forget_node(md, "B", reason="contradiction",
                           db_dir=edb, superseded_by="new.md")
            (md / "nodes" / "gamma.md").write_text(
                "---\nname: claim_subject\naddress: G\n---\nB asserts the old fact\n",
                encoding="utf-8")
            rep = ia.detect_wrong_deletion(md, "gamma")
            self.assertIn("B", rep["restored"])
            self.assertTrue((md / "nodes" / "B.md").exists())

    def test_superseder_gone_auto_restores(self):
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as edb:
            md = _mem(tmp)
            # superseded_by points at a node that does NOT exist -> deletion unjustified.
            ia.forget_node(md, "B", reason="contradiction",
                           db_dir=edb, superseded_by="never_written.md")
            rep = ia.detect_wrong_deletion(md, "A")  # unrelated subject
            self.assertIn("B", rep["restored"])
            self.assertTrue((md / "nodes" / "B.md").exists())

    def test_valid_deletion_not_restored(self):
        with tempfile.TemporaryDirectory() as tmp, tempfile.TemporaryDirectory() as edb:
            md = _mem(tmp)
            # the superseder exists and the new write is an unrelated subject ->
            # the deletion was correct, nothing should be restored.
            (md / "nodes" / "new.md").write_text(
                "---\nname: new_fact\naddress: N\n---\nnew correct fact\n",
                encoding="utf-8")
            ia.forget_node(md, "B", reason="contradiction",
                           db_dir=edb, superseded_by="new.md")
            rep = ia.detect_wrong_deletion(md, "new")
            self.assertEqual(rep["restored"], [])
            self.assertFalse((md / "nodes" / "B.md").exists())


class TestUntombstoneInverse(unittest.TestCase):
    def test_untombstone_is_exact_inverse(self):
        with tempfile.TemporaryDirectory() as tmp:
            md = Path(tmp)
            vector._save_manifest(md, {"entries": {"A.md": {"row": 0}, "B.md": {"row": 1}}})
            before = vector._load_manifest(md)
            vector.tombstone_node(md, "B")
            self.assertTrue(vector._load_manifest(md)["entries"]["B.md"].get("tombstoned"))
            r = vector.untombstone_node(md, "B")
            self.assertTrue(r["untombstoned"])
            # exact inverse: manifest matches the pre-tombstone state.
            self.assertEqual(vector._load_manifest(md), before)
            # idempotent / not-tombstoned + not-in-index.
            self.assertFalse(vector.untombstone_node(md, "B")["untombstoned"])
            self.assertFalse(vector.untombstone_node(md, "ZZZ")["untombstoned"])


class TestSupersessionCandidateFinder(unittest.TestCase):
    def test_scope_and_jaccard_filter(self):
        with tempfile.TemporaryDirectory() as tmp:
            md = Path(tmp)
            (md / "nodes").mkdir(parents=True)
            # neighbor with high lexical overlap with the incoming text.
            (md / "nodes" / "neighbor.md").write_text(
                "---\nname: neighbor\n---\nthe quick brown fox jumps over lazy dog\n",
                encoding="utf-8")
            # neighbor with NO lexical overlap (cosine hit but jaccard ~0).
            (md / "nodes" / "lowjac.md").write_text(
                "---\nname: lowjac\n---\ncompletely unrelated vocabulary terms here\n",
                encoding="utf-8")
            # a node OUTSIDE the online scope.
            (md / "nodes" / "outside.md").write_text(
                "---\nname: outside\n---\nthe quick brown fox jumps over lazy dog\n",
                encoding="utf-8")
            incoming = "the quick brown fox jumps over the lazy dog today"

            # Mock the cosine finder so no embedding model loads; it returns all three.
            fake = [
                {"node_id": "neighbor.md", "title": "neighbor", "score": 0.9},
                {"node_id": "lowjac.md", "title": "lowjac", "score": 0.88},
                {"node_id": "outside.md", "title": "outside", "score": 0.95},
            ]
            # ScopeJaccardFilter — What: feed the finder three cosine hits but restrict the
            #     online scope to two of them, so the survivor must pass BOTH gates — inside
            #     scope AND lexical jaccard ≥ the supersession floor — leaving only neighbor.
            with mock.patch.object(
                    contradiction, "find_contradiction_candidates", return_value=fake):
                out = contradiction.find_supersession_candidates(
                    incoming, scope_nodes=["neighbor.md", "lowjac.md"], memory_dir=md)

            ids = {c["node_id"] for c in out}
            # outside scope -> excluded; low-jaccard -> excluded; only neighbor survives.
            self.assertEqual(ids, {"neighbor.md"})
            self.assertGreaterEqual(out[0]["jaccard"], contradiction._SUPERSESSION_JACCARD)
            # ScopeJaccardFilter — Why: cosine alone over-fires (outside.md is a 0.95 hit on
            #     identical text); the scope gate confines supersession to the online locus and
            #     the jaccard floor drops topically-near-but-not-the-same-claim hits.

    def test_passive_scope_none_spans_all(self):
        with tempfile.TemporaryDirectory() as tmp:
            md = Path(tmp)
            (md / "nodes").mkdir(parents=True)
            (md / "nodes" / "n1.md").write_text(
                "---\nname: n1\n---\nshared overlapping words here today now\n",
                encoding="utf-8")
            fake = [{"node_id": "n1.md", "title": "n1", "score": 0.9}]
            with mock.patch.object(
                    contradiction, "find_contradiction_candidates", return_value=fake):
                out = contradiction.find_supersession_candidates(
                    "shared overlapping words here today now also",
                    scope_nodes=None, memory_dir=md)
            self.assertEqual([c["node_id"] for c in out], ["n1.md"])

    def test_ghost_candidate_file_missing_dropped(self):
        # GhostEmitGuard — What: the detector must refuse a cosine hit whose node FILE
        #     is gone (vector index outlives freeze/archive/supersede death) — otherwise
        #     the pair records a candidate naming a dead node: a ghost at birth.
        with tempfile.TemporaryDirectory() as tmp:
            md = Path(tmp)
            (md / "nodes").mkdir(parents=True)
            (md / "nodes" / "live.md").write_text(
                "---\nname: live\n---\nthe quick brown fox jumps over lazy dog\n",
                encoding="utf-8")
            # stale index-only id: cosine hit, NO nodes/live-ghost.md on disk.
            fake = [
                {"node_id": "live.md", "title": "live", "score": 0.9},
                {"node_id": "gone.md", "title": "gone", "score": 0.95},
            ]
            with mock.patch.object(
                    contradiction, "find_contradiction_candidates", return_value=fake):
                out = contradiction.find_supersession_candidates(
                    "the quick brown fox jumps over the lazy dog",
                    scope_nodes=None, memory_dir=md)
            ids = {c["node_id"] for c in out}
            self.assertIn("live.md", ids)
            self.assertNotIn("gone.md", ids)  # file absent -> refused

    def test_record_candidate_appends_jsonl(self):
        with tempfile.TemporaryDirectory() as tmp:
            md = Path(tmp)
            rec = contradiction.record_supersession_candidate(
                md, "old", "new", cosine=0.93, jaccard=0.4, mode="online")
            self.assertEqual(rec["old_id"], "old.md")
            self.assertEqual(rec["new_id"], "new.md")
            self.assertEqual(rec["mode"], "online")
            self.assertEqual(rec["status"], "candidate")
            line = (md / "biomimetic" / "supersession_candidates.jsonl").read_text().strip()
            self.assertEqual(json.loads(line)["cosine"], 0.93)


if __name__ == "__main__":
    unittest.main()


# [Asthenosphere] samia.core.test_supersession_p3a
# Author:     code_warrior
# Project:    Asthenosphere — STAM/TIDE
# Version:    1.0.0
# Phase:      FEAT-2026-06-07 P3a — contradiction-supersession detector core
# Role:       tests for the reversible negative-consolidation primitives — ia.forget_node(reason=contradiction) full-archive + cascade, byte-exact ia.restore_node + vector un-tombstone, ia.detect_wrong_deletion self-healing auto-restore, contradiction.find_supersession_candidates scope + jaccard filter, P0 zero-dangling-edge no-regression
# Layer:      test (pytest)
# Stability:  stable (test)
# ErrorModel: pytest assertions; AssertionError on failure
# Depends:    unittest + samia.core.{ia, vector, web_store}, samia.runtime.contradiction
# Exposes:    — (test module)
# Lines:      283
# Updated:    2026-06-14
# Status:     active
# ------------------------------------------------------------------------------
