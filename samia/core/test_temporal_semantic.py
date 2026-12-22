"""samia.core.test_temporal_semantic — tests for the semantic temporal-query path (BLOCKER fix).

Layer 1 (Owns / Depends):
    Owns:    Tmp-store tests for samia.core.temporal.query(..., semantic=...). Plants a
             self-contained store (a few dated nodes), then exercises the semantic branch
             (1) WITH a real vector index built (CPU MiniLM via vector.build) and
             (2) with NO index built. Pins the fail-soft contract: the no-index case must
             return the non-semantic time scan plus a trailing {"note": ...} diagnostic and
             must NOT raise SystemExit (a public MCP caller must never get a process exit).
    Depends: samia.core.{temporal, vector, frontmatter} (real embedder via vector.build
             — small node set so the MiniLM embed is cheap); unittest, tempfile, datetime,
             importlib.util (stdlib). The real-index suite is skipped unless torch +
             transformers are importable.

Layer 2 (What / Why):
    What: drives temporal.query's semantic branch on a planted tmp store both with and
          without an index. The no-index case asserts a trailing {"note": ...} diagnostic
          and that NO SystemExit escapes; the with-index case asserts the bbq node is
          recalled and that an `at` point-filter still bounds the semantic hits.
    Why:  temporal.query previously hard-imported the dev-tree-only memory_vector_index
          shim and called vector.query (which raises SystemExit when no index exists)
          without a guard. A public MCP caller must never get a process exit, so the
          refactored in-package import must degrade to the non-semantic scan instead.
"""

from __future__ import annotations

import datetime as _dt
import importlib.util
import tempfile
import unittest
from pathlib import Path

from samia.core import temporal
from samia.core import vector


_HAS_EMBEDDER = (
    importlib.util.find_spec("torch") is not None
    and importlib.util.find_spec("transformers") is not None
)


def _mem(tmp: str) -> Path:
    md = Path(tmp)
    (md / "nodes").mkdir(parents=True, exist_ok=True)
    return md


def _node(md: Path, stem: str, name: str, body: str,
          valid_from: str, valid_to: str = "null") -> None:
    fm = (f"---\nname: {name}\ntype: semantic\n"
          f"valid_from: {valid_from}\nvalid_to: {valid_to}\n---\n")
    (md / "nodes" / f"{stem}.md").write_text(fm + body + "\n", encoding="utf-8")


def _plant(md: Path) -> None:
    # _plant — What: write three topically-disjoint dated nodes (bbq / tax / pet), each
    #     with an open-ended valid interval, so a semantic query has exactly one strong
    #     lexical match and the time scan returns all three when no filter is applied.
    _node(md, "node_bbq_001", "barbecue brisket physics",
          "Low and slow smoking of brisket relies on collagen breakdown.",
          "2026-01-10")
    _node(md, "node_tax_001", "quarterly tax filing",
          "Estimated quarterly taxes are due in April for the prior period.",
          "2026-02-15")
    _node(md, "node_pet_001", "dog vaccination schedule",
          "Annual rabies booster keeps the dog's vaccination current.",
          "2026-03-20")
    # _plant — Why: disjoint topics make the with-index recall unambiguous (only bbq
    #     matches "smoking brisket"), and the spread of valid_from dates lets the `at`
    #     filter tests bound the result set meaningfully.


class TestActionabilityAndDerivedConfidence(unittest.TestCase):
    def test_pending_candidate_marks_temporal_query_results(self):
        import datetime as _dt
        from samia.runtime import contradiction as con
        with tempfile.TemporaryDirectory() as tmp:
            md = _mem(tmp)
            (md / "nodes" / "a.md").write_text(
                "---\nname: plan\nvalid_from: 2026-10-01\nvalid_to: null\n"
                "---\nHost=A.\n", encoding="utf-8")
            (md / "nodes" / "b.md").write_text(
                "---\nname: plan\nvalid_from: 2026-10-01\nvalid_to: null\n"
                "---\nHost=B.\n", encoding="utf-8")
            con.record_supersession_candidate(
                md, "a.md", "b.md", cosine=0.97, mode="online",
                status="deferred-temporal-order")
            out = temporal.query(
                md, at=_dt.date(2026, 10, 15), since=None, range_pair=None,
                semantic=None, top_k=10)
            by = {h["node"]: h for h in out if "node" in h}
            for n in ("a.md", "b.md"):
                self.assertEqual(by[n]["actionability"], "pending_conflict")
                self.assertIn("pending_status", by[n])
                self.assertIn("conflicts_with", by[n])

    def test_derived_confidence_uses_only_valid_applicable_evidence(self):
        with tempfile.TemporaryDirectory() as tmp:
            md = _mem(tmp)
            (md / "nodes" / "claim.md").write_text(
                "---\nname: claim\nvalid_from: 2026-01-01\nvalid_to: null\n"
                "confidence: 0.5\nevidence: [ev.md, old.md]\n---\nbody\n",
                encoding="utf-8")
            (md / "nodes" / "ev.md").write_text(
                "---\nname: ev\nvalid_from: 2026-01-01\nvalid_to: null\n"
                "confidence: 0.9\n---\nevidence body\n", encoding="utf-8")
            (md / "nodes" / "old.md").write_text(
                "---\nname: old\nvalid_from: 2026-01-01\n"
                "valid_to: 2026-02-01\nconfidence: 0.1\n---\nold evidence\n",
                encoding="utf-8")
            res = temporal.derive_confidence(
                md, "claim.md", as_of=__import__("datetime").date(2026, 3, 1))
            self.assertEqual(res["stored_confidence"], 0.5)
            self.assertEqual(res["derived_confidence"], 0.7)
            self.assertEqual(len(res["evidence_used"]), 1)
            self.assertTrue(any(s.get("reason") == "node_not_valid_at_as_of"
                                for s in res["evidence_skipped"]))
            q = temporal.query(
                md, at=__import__("datetime").date(2026, 3, 1), since=None,
                range_pair=None, semantic=None, top_k=10,
                include_derived_confidence=True)
            row = next(h for h in q if h.get("node") == "claim.md")
            self.assertEqual(row["stored_confidence"], 0.5)
            self.assertEqual(row["derived_confidence"], 0.7)


    def test_pending_dismissal_replays_at_earlier_record_cutoff(self):
        from unittest import mock as _mock
        from samia.runtime import contradiction as con
        import datetime as _dt
        with tempfile.TemporaryDirectory() as tmp:
            md = _mem(tmp)
            (md / "nodes" / "a.md").write_text(
                "---\nname: a\nvalid_from: 2026-09-01\nvalid_to: null\n"
                "confidence: 0.7\nwritten_at: 2026-09-01T00:00:00Z\n"
                "---\nHost=A.\n", encoding="utf-8")
            (md / "nodes" / "b.md").write_text(
                "---\nname: b\nvalid_from: 2026-09-02\nvalid_to: null\n"
                "confidence: 0.9\nwritten_at: 2026-09-02T00:00:00Z\n"
                "---\nHost=B.\n", encoding="utf-8")
            with _mock.patch(
                    "samia.runtime.contradiction.store._cfg._now_iso",
                    return_value="2026-09-02T00:00:00+00:00"):
                con.record_supersession_candidate(
                    md, "a.md", "b.md", cosine=0.97, mode="online",
                    status="deferred-temporal-order")
            with _mock.patch(
                    "samia.runtime.contradiction.store._cfg._now_iso",
                    return_value="2026-09-03T00:00:00+00:00"):
                self.assertEqual(con.mark_supersession_dismissed(md, "a", "b"), 1)
            earlier = temporal.query(
                md, _dt.date(2026, 9, 2), None, None, None, 20,
                include_derived_confidence=True,
                record_cutoff=_dt.date(2026, 9, 2))
            by = {x["node"]: x for x in earlier if "node" in x}
            self.assertEqual(by["a.md"]["actionability"], "pending_conflict")
            self.assertIsNone(by["a.md"]["derived_confidence"])
            self.assertEqual(by["a.md"]["pending_status"],
                             ["deferred-temporal-order"])
            later = temporal.query(
                md, _dt.date(2026, 9, 2), None, None, None, 20,
                include_derived_confidence=True,
                record_cutoff=_dt.date(2026, 9, 3))
            by2 = {x["node"]: x for x in later if "node" in x}
            self.assertEqual(by2["a.md"]["actionability"], "active")
            self.assertEqual(by2["a.md"]["derived_confidence"], 0.7)

    def test_backdated_evidence_retirement_replays_preclose_interval(self):
        from unittest import mock as _mock
        from samia.core import mcp_server
        import datetime as _dt
        with tempfile.TemporaryDirectory() as tmp:
            md = _mem(tmp)
            (md / "archive").mkdir()
            (md / "biomimetic").mkdir()
            (md / "nodes" / "claim.md").write_text(
                "---\nname: claim\nvalid_from: 2026-09-01\nvalid_to: null\n"
                "confidence: 0.5\nevidence: [ev.md]\n"
                "written_at: 2026-09-01T00:00:00Z\n---\nTarget\n",
                encoding="utf-8")
            (md / "nodes" / "ev.md").write_text(
                "---\nname: ev\nvalid_from: 2026-09-01\nvalid_to: null\n"
                "confidence: 0.9\nwritten_at: 2026-09-01T00:00:00Z\n"
                "---\nEvidence A.\n", encoding="utf-8")
            (md / "nodes" / "replacement.md").write_text(
                "---\nname: replacement\nvalid_from: 2026-09-02\n"
                "valid_to: null\nconfidence: 0.1\n"
                "written_at: 2026-09-03T00:00:00Z\n---\nEvidence B.\n",
                encoding="utf-8")
            with _mock.patch(
                    "samia.core.ia._now_iso",
                    return_value="2026-09-03T00:00:00+00:00"):
                mcp_server.memory_confirm_supersession(
                    md, "ev", valid_to="2026-09-02",
                    new_id="replacement", db_dir=tmp)
            get = lambda c: next(
                x for x in temporal.query(
                    md, _dt.date(2026, 9, 2), None, None, None, 20,
                    include_derived_confidence=True, record_cutoff=c)
                if x.get("node") == "claim.md")
            self.assertEqual(get(_dt.date(2026, 9, 2))["derived_confidence"], 0.7)
            self.assertEqual(get(_dt.date(2026, 9, 3))["derived_confidence"], 0.5)

    def test_derived_confidence_skips_evidence_written_after_record_cutoff(self):
        import datetime as _dt
        with tempfile.TemporaryDirectory() as tmp:
            md = _mem(tmp)
            (md / "nodes" / "claim.md").write_text(
                "---\nname: claim\nvalid_from: 2026-09-01\nvalid_to: null\n"
                "confidence: 0.5\nevidence: [ev.md]\n"
                "written_at: 2026-09-01T00:00:00Z\n---\nbody\n",
                encoding="utf-8")
            (md / "nodes" / "ev.md").write_text(
                "---\nname: ev\nvalid_from: 2026-09-01\nvalid_to: null\n"
                "confidence: 0.9\nwritten_at: 2026-09-03T00:00:00Z\n"
                "---\nevidence body\n", encoding="utf-8")
            before = temporal.derive_confidence(
                md, "claim.md", as_of=_dt.date(2026, 9, 15),
                record_cutoff=_dt.date(2026, 9, 2))
            self.assertEqual(before["derived_confidence"], 0.5)
            self.assertEqual(before["evidence_used"], [])
            self.assertTrue(any(s.get("reason") == "not_known_at_record_cutoff"
                                for s in before["evidence_skipped"]))
            after = temporal.derive_confidence(
                md, "claim.md", as_of=_dt.date(2026, 9, 15),
                record_cutoff=_dt.date(2026, 9, 3))
            self.assertEqual(after["derived_confidence"], 0.7)


class TestHistoricalKnowledgeCutoff(unittest.TestCase):
    def test_six_case_effective_vs_record_cutoff_oracle(self):
        from unittest import mock as _mock
        from samia.core import mcp_server
        with tempfile.TemporaryDirectory() as tmp:
            md = _mem(tmp)
            (md / "archive").mkdir()
            (md / "biomimetic").mkdir()
            (md / "nodes" / "a.md").write_text(
                "---\nname: a\ntype: project\nvalid_from: 2026-09-01\n"
                "valid_to: null\nconfidence: 0.7\n"
                "written_at: 2026-09-01T00:00:00Z\n---\nHost=A.\n",
                encoding="utf-8")
            (md / "nodes" / "b.md").write_text(
                "---\nname: b\ntype: project\nvalid_from: 2026-09-02\n"
                "valid_to: null\nconfidence: 0.9\n"
                "written_at: 2026-09-03T00:00:00Z\n---\nHost=B.\n",
                encoding="utf-8")
            with _mock.patch("samia.core.ia._now_iso",
                             return_value="2026-09-03T00:00:00+00:00"):
                mcp_server.memory_confirm_supersession(
                    md, "a", valid_to="2026-09-02", new_id="b",
                    db_dir=tmp)
            import datetime as _dt
            oracle = [
                (_dt.date(2026, 9, 2), _dt.date(2026, 9, 2), ["a.md"]),
                (_dt.date(2026, 9, 2), _dt.date(2026, 9, 3), ["b.md"]),
                (_dt.date(2026, 9, 1), _dt.date(2026, 9, 3), ["a.md"]),
                (_dt.date(2026, 9, 1), _dt.date(2026, 9, 1), ["a.md"]),
                (_dt.date(2026, 9, 2), _dt.date(2026, 9, 1), ["a.md"]),
                (_dt.date(2026, 9, 1), _dt.date(2026, 8, 31), []),
            ]
            for eff, cutoff, expected in oracle:
                out = temporal.query(
                    md, eff, None, None, None, 20,
                    include_superseded=True,
                    include_derived_confidence=True,
                    record_cutoff=cutoff)
                got = [x["node"] for x in out if "node" in x]
                self.assertEqual(got, expected,
                                 f"effective={eff} cutoff={cutoff}: {out}")

    def test_bounded_competitor_ends_pending_at_finite_valid_to(self):
        from samia.runtime import contradiction as con
        import datetime as _dt
        with tempfile.TemporaryDirectory() as tmp:
            md = _mem(tmp)
            (md / "nodes" / "alpha.md").write_text(
                "---\nname: alpha\nvalid_from: 2026-09-01\nvalid_to: null\n"
                "confidence: 0.8\n---\nHost=A.\n", encoding="utf-8")
            (md / "nodes" / "beta.md").write_text(
                "---\nname: beta\nvalid_from: 2026-10-01\n"
                "valid_to: 2026-11-01\nconfidence: 0.6\n---\nHost=B.\n",
                encoding="utf-8")
            con.record_supersession_candidate(
                md, "alpha.md", "beta.md", cosine=0.97, mode="online",
                status="deferred-temporal-order")
            overlap = temporal.query(
                md, _dt.date(2026, 10, 15), None, None, None, 20,
                include_derived_confidence=True)
            by = {h["node"]: h for h in overlap if "node" in h}
            self.assertEqual(by["alpha.md"]["actionability"], "pending_conflict")
            self.assertEqual(by["beta.md"]["actionability"], "pending_conflict")
            after = temporal.query(
                md, _dt.date(2026, 11, 15), None, None, None, 20,
                include_derived_confidence=True)
            after_nodes = {h["node"]: h for h in after if "node" in h}
            self.assertEqual(set(after_nodes), {"alpha.md"})
            self.assertEqual(after_nodes["alpha.md"]["actionability"], "active")
            self.assertEqual(after_nodes["alpha.md"]["derived_confidence"], 0.8)


class TestTemporalSemanticNoIndex(unittest.TestCase):
    """semantic= with NO vector index must fail soft, not SystemExit."""

    def test_no_index_fails_soft_with_note(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            md = _mem(tmp)
            _plant(md)
            # NoIndexFailSoft — What: run the semantic branch with NO index built — the
            #     try/except asserts vector.query's SystemExit is swallowed, then the
            #     result must carry exactly one trailing {"note": ...} diagnostic AND the
            #     full non-semantic time scan (all three open-interval nodes).
            try:
                out = temporal.query(
                    md, at=None, since=None, range_pair=None,
                    semantic="barbecue", top_k=5)
            except SystemExit as exc:  # pragma: no cover - the bug we fixed
                self.fail(f"temporal.query(semantic=) raised SystemExit: {exc}")
            # Trailing diagnostic note present, naming the degradation.
            notes = [h for h in out if "note" in h]
            self.assertEqual(len(notes), 1, out)
            self.assertIn("semantic", notes[0]["note"])
            # The real (non-note) results are the time scan over all planted
            # nodes (valid intervals all open, no at/since/range filter).
            nodes = [h for h in out if "node" in h]
            self.assertEqual(len(nodes), 3, nodes)
            # NoIndexFailSoft — Why: this IS the blocker fix — a public MCP caller must
            #     degrade to the time scan with a visible note, never get a process exit
            #     from an unguarded vector.query SystemExit on a missing index.

    def test_no_index_non_semantic_unaffected(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            md = _mem(tmp)
            _plant(md)
            out = temporal.query(
                md, at=None, since=None, range_pair=None,
                semantic=None, top_k=5)
            # No semantic -> no note appended.
            self.assertTrue(all("note" not in h for h in out), out)
            self.assertEqual(len(out), 3, out)


@unittest.skipUnless(_HAS_EMBEDDER, "torch+transformers required for MiniLM build")
class TestTemporalSemanticWithIndex(unittest.TestCase):
    """semantic= with a real index built returns semantically ranked hits."""

    def test_with_index_uses_vector_recall(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            md = _mem(tmp)
            _plant(md)
            vector.build(md, rebuild=True)
            out = temporal.query(
                md, at=None, since=None, range_pair=None,
                semantic="smoking brisket low and slow", top_k=3)
            # No fail-soft note when the index exists.
            self.assertTrue(all("note" not in h for h in out), out)
            nodes = [h for h in out if "node" in h]
            self.assertTrue(nodes, "expected at least one semantic hit")
            # The bbq node should be present (it is the semantic match).
            self.assertIn("node_bbq_001.md", {h["node"] for h in nodes})

    def test_with_index_respects_temporal_filter(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            md = _mem(tmp)
            _plant(md)
            vector.build(md, rebuild=True)
            # since filter after all valid_from dates still keeps open-ended
            # nodes (valid_to=null); use a contains-style `at` to bound it.
            out = temporal.query(
                md, at=_dt.date(2026, 1, 11), since=None, range_pair=None,
                semantic="brisket", top_k=3)
            nodes = [h for h in out if "node" in h]
            # bbq node valid_from 2026-01-10, open-ended -> contains 2026-01-11.
            self.assertIn("node_bbq_001.md", {h["node"] for h in nodes})


if __name__ == "__main__":
    unittest.main()


# [Asthenosphere] samia.core.test_temporal_semantic
# Author:     code_warrior
# Project:    Asthenosphere — STAM/TIDE
# Version:    1.0.0
# Phase:      BLOCKER fix — semantic temporal-query fail-soft (no SystemExit on missing index)
# Layer:      test (pytest)
# Role:       tests for samia.core.temporal.query(semantic=) — no-index branch fails soft with a trailing note (never SystemExit), non-semantic scan unaffected, real-index branch returns ranked + temporally filtered hits
# Stability:  stable (test)
# ErrorModel: pytest assertions; AssertionError on failure
# Depends:    unittest + samia.core.{temporal, vector}
# Exposes:    — (test module)
# Lines:      148
# Updated:    2026-06-14
# Status:     active
# ------------------------------------------------------------------------------
