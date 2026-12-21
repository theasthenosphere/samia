"""Tests for FEAT-2026-06-11-memory-salience-coverage — salience stamping coverage.

Layer 1 (Owns / Depends):
    Owns:    Unit tests for (P1) the forward write paths stamping salience
             (fact_extractor.write_atoms_as_nodes + session_offload.offload), incl.
             fail-soft when the index is cold; (P2) bio._salience_surprise's optional
             leave-one-out (exclude_node) giving a NON-degenerate surprise vs the
             self-matched default; and (P3) the backfill_salience_2026_06_11 runtime
             script: idempotent re-run, resumable cursor, REM-gated runner.
    Depends: samia.core.{bio, fact_extractor, session_offload, frontmatter, vector},
             samia.runtime.{backfill_salience_2026_06_11, rem_cycle},
             unittest, tempfile, json, numpy (stdlib + deps).

Layer 2 (What / Why):
    What: verifies coverage was restored on the dominant write paths + the legacy
          backfill, with REAL surprise (surprise-before-index on the write paths;
          leave-one-out on the backfill), while every contract stays additive/fail-soft
          and the default surprise behavior is byte-identical (exclude_node=None).
    Why:  the probe found 0/8,772 live nodes carry salience. These tests pin the three
          fixes and the hard contracts (no write blocks on salience; leave-one-out is
          opt-in). ALL tests use tempfile dirs and NEVER touch the live memory tree.
"""
from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from samia.core import bio
from samia.core import fact_extractor as fx
from samia.core import frontmatter as fm
from samia.core import session_offload as so
from samia.core import vector as _vi
from samia.runtime import backfill_salience_2026_06_11 as bf
from samia.runtime import rem_cycle as rem


# A tiny deterministic embedder over a controllable vocab (cosine is predictable).
_VOCAB = ["alpha", "beta", "gamma", "delta", "novel", "zeta", "session", "atom"]


def _stub_embed(texts):
    out = []
    for t in texts:
        toks = t.lower().split()
        v = np.zeros(len(_VOCAB), dtype=np.float32)
        for i, w in enumerate(_VOCAB):
            v[i] = float(sum(1 for tok in toks if w in tok))
        n = np.linalg.norm(v)
        v = v / n if n > 0 else np.ones(len(_VOCAB), dtype=np.float32) / (
            len(_VOCAB) ** 0.5)
        out.append(v)
    return np.vstack(out).astype(np.float32)


def _build_index(md: Path, node_texts: dict[str, str]) -> None:
    """Write embeddings.npy + a manifest with per-node rows (for leave-one-out)."""
    idx = md / "vector_index"
    idx.mkdir(parents=True, exist_ok=True)
    names = sorted(node_texts)
    vecs = _stub_embed([node_texts[n] for n in names])
    np.save(idx / "embeddings.npy", vecs)
    entries = {}
    for row, name in enumerate(names):
        fname = name if name.endswith(".md") else f"{name}.md"
        entries[fname] = {"row": row, "title": name}
    import json as _json
    (idx / "manifest.json").write_text(
        _json.dumps({"entries": entries}), encoding="utf-8")


def _write_node(md: Path, name: str, title: str, body: str,
                salience: float | None = None) -> str:
    nodes = md / "nodes"
    nodes.mkdir(parents=True, exist_ok=True)
    fname = name if name.endswith(".md") else f"{name}.md"
    lines = ["---", f"name: {title}", f"description: {title}", "type: project",
             "chains: []", "last_access: 2026-06-11", "access_count: 0",
             "relevance: 0.5", "tier: warm"]
    if salience is not None:
        lines.append(f"salience: {salience}")
    lines += ["---", body, ""]
    (nodes / fname).write_text("\n".join(lines), encoding="utf-8")
    return fname


# ───────────────────────────── P2: leave-one-out surprise ─────────────────────


class TestLeaveOneOutSurprise(unittest.TestCase):
    def test_default_is_byte_identical_self_match_degenerate(self):
        # An already-indexed node, scored WITHOUT leave-one-out, self-matches (cos≈1)
        # so its surprise collapses to ~0 — exactly today's degenerate behavior.
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(_vi, "_embed_batch", _stub_embed):
            md = Path(tmp)
            texts = {"n1": "novel novel novel", "n2": "beta beta gamma"}
            _build_index(md, texts)
            # Default (exclude_node=None): n1's content matches n1's own row -> surprise≈0.
            s_default = bio._salience_surprise(md, texts["n1"])
            self.assertLess(s_default, 0.05)

    def test_leave_one_out_recovers_real_surprise(self):
        # SAME node, SAME index, but exclude its own row -> surprise reflects novelty
        # vs the REST of the corpus, which is non-degenerate (well above the self-match).
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(_vi, "_embed_batch", _stub_embed):
            md = Path(tmp)
            texts = {"n1": "novel novel novel", "n2": "beta beta gamma"}
            _build_index(md, texts)
            s_default = bio._salience_surprise(md, texts["n1"])
            s_loo = bio._salience_surprise(md, texts["n1"], exclude_node="n1")
            self.assertGreater(s_loo, s_default + 0.5)  # non-degenerate gap
            self.assertGreater(s_loo, 0.5)

    def test_compute_salience_opt_in_default_unchanged(self):
        # compute_salience(exclude_self_from_surprise=...) must change ONLY when opted in.
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(_vi, "_embed_batch", _stub_embed):
            md = Path(tmp)
            texts = {"n1": "novel novel novel", "n2": "beta beta gamma"}
            _build_index(md, texts)
            _write_node(md, "n1", "Novel", "novel novel novel")
            default = bio.compute_salience(md, "n1", content=texts["n1"], write=False)
            loo = bio.compute_salience(md, "n1", content=texts["n1"], write=False,
                                       exclude_self_from_surprise=True)
            # Default self-matches (low); leave-one-out recovers surprise (higher).
            self.assertGreater(loo, default)

    def test_loo_missing_row_fail_soft_to_legacy(self):
        # exclude_node naming a node NOT in the manifest must not crash; it degrades to
        # the legacy (no-exclusion) value rather than erroring.
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(_vi, "_embed_batch", _stub_embed):
            md = Path(tmp)
            texts = {"n1": "novel novel", "n2": "beta beta"}
            _build_index(md, texts)
            legacy = bio._salience_surprise(md, "alpha alpha")
            unknown = bio._salience_surprise(md, "alpha alpha", exclude_node="ghost")
            self.assertEqual(legacy, unknown)


# ───────────────────────────── P1: write-path coverage ───────────────────────


class TestFactExtractorStampsSalience(unittest.TestCase):
    def test_atoms_carry_salience_with_real_surprise(self):
        # write_atoms_as_nodes stamps salience per atom; because atoms are NOT yet in
        # the index at write time (surprise-before-index), the surprise term is REAL.
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(_vi, "_embed_batch", _stub_embed):
            md = Path(tmp)
            # Pre-existing index of UNRELATED content -> a novel atom scores high surprise.
            _build_index(md, {"existing": "beta beta gamma"})
            atoms = [{"title": "Novel fact", "description": "novel",
                      "body": "novel novel novel atom"}]
            names = fx.write_atoms_as_nodes(md, atoms, prefix="atom")
            self.assertEqual(len(names), 1)
            parsed, _o, _b = fm.read_node(md / "nodes" / names[0])
            self.assertIn("salience", parsed)
            # Novel content vs an unrelated index -> surprise > 0 -> salience > 0.
            self.assertGreater(float(parsed["salience"]), 0.0)

    def test_fail_soft_on_cold_index_still_writes_node(self):
        # No index at all (cold) -> surprise fail-softs to 0, but the node is STILL
        # written and STILL gets a salience field (the contradiction+repetition partial,
        # here 0.0). The write must never be blocked.
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(_vi, "_embed_batch", _stub_embed):
            md = Path(tmp)
            atoms = [{"title": "Bare", "description": "x", "body": "alpha"}]
            names = fx.write_atoms_as_nodes(md, atoms, prefix="atom")
            self.assertTrue((md / "nodes" / names[0]).exists())
            parsed, _o, _b = fm.read_node(md / "nodes" / names[0])
            self.assertIn("salience", parsed)
            self.assertEqual(float(parsed["salience"]), 0.0)

    def test_salience_error_never_blocks_write(self):
        # If compute_salience raises, the atom node must still be on disk (additive).
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(bio, "compute_salience",
                                  side_effect=RuntimeError("boom")):
            md = Path(tmp)
            atoms = [{"title": "Boom", "description": "x", "body": "alpha"}]
            names = fx.write_atoms_as_nodes(md, atoms, prefix="atom")
            self.assertEqual(len(names), 1)
            self.assertTrue((md / "nodes" / names[0]).exists())


class TestSessionOffloadStampsSalience(unittest.TestCase):
    def _make_transcript(self, tmp: Path) -> Path:
        # Build a transcript large enough to cross the offload thresholds.
        import json
        tpath = tmp / "transcript.jsonl"
        rows = []
        filler = "novel session atom " * 40
        for i in range(120):
            rows.append(json.dumps({
                "type": "user",
                "message": {"role": "user",
                            "content": f"msg {i} {filler}"}}))
        tpath.write_text("\n".join(rows) + "\n", encoding="utf-8")
        return tpath

    def test_offload_node_carries_salience(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(_vi, "_embed_batch", _stub_embed):
            md = Path(tmp)
            _build_index(md, {"existing": "beta beta gamma"})
            tpath = self._make_transcript(md)
            res = so.offload(md, tpath, session_id="testsess123456")
            self.assertIsNotNone(res.get("wrote"), msg=f"offload skipped: {res}")
            parsed, _o, _b = fm.read_node(md / "nodes" / res["wrote"])
            self.assertIn("salience", parsed)

    def test_offload_salience_error_never_blocks(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(bio, "compute_salience",
                                  side_effect=RuntimeError("boom")):
            md = Path(tmp)
            tpath = self._make_transcript(md)
            res = so.offload(md, tpath, session_id="testsess123456")
            self.assertIsNotNone(res.get("wrote"))
            self.assertTrue((md / "nodes" / res["wrote"]).exists())


# ───────────────────────────── P3: backfill ──────────────────────────────────


class TestBackfill(unittest.TestCase):
    def _seed(self, md: Path) -> None:
        # Three legacy nodes, none carrying salience; build an index with their rows.
        texts = {
            "leg_a": "novel novel novel",
            "leg_b": "beta gamma delta",
            "leg_c": "alpha alpha zeta",
        }
        for n, t in texts.items():
            _write_node(md, n, n, t)
        _build_index(md, texts)

    def test_backfill_stamps_all_legacy_nodes(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(_vi, "_embed_batch", _stub_embed):
            md = Path(tmp)
            self._seed(md)
            self.assertEqual(bf.remaining_count(md), 3)
            res = bf.backfill_salience(md, use_cursor=False)
            self.assertEqual(res["stamped"], 3)
            self.assertTrue(res["done"])
            for n in ("leg_a", "leg_b", "leg_c"):
                parsed, _o, _b = fm.read_node(md / "nodes" / f"{n}.md")
                self.assertIn("salience", parsed)
            self.assertEqual(bf.remaining_count(md), 0)

    def test_backfill_leave_one_out_non_degenerate(self):
        # The backfilled surprise must NOT collapse to self-match. leg_a is novel; with
        # leave-one-out its salience exceeds what the self-matched (default) value yields.
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(_vi, "_embed_batch", _stub_embed):
            md = Path(tmp)
            self._seed(md)
            bf.backfill_salience(md, use_cursor=False)
            parsed, _o, _b = fm.read_node(md / "nodes" / "leg_a.md")
            sal_loo = float(parsed["salience"])
            # The self-matched (default) salience for the same node:
            self_matched = bio.compute_salience(
                md, "leg_a", content="novel novel novel", write=False)
            self.assertGreater(sal_loo, self_matched)
            self.assertGreater(sal_loo, 0.0)

    def test_backfill_idempotent_on_rerun(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(_vi, "_embed_batch", _stub_embed):
            md = Path(tmp)
            self._seed(md)
            first = bf.backfill_salience(md, use_cursor=False)
            self.assertEqual(first["stamped"], 3)
            # Capture the stamped values, then re-run: nothing should change.
            before = {n: float(fm.read_node(md / "nodes" / f"{n}.md")[0]["salience"])
                      for n in ("leg_a", "leg_b", "leg_c")}
            second = bf.backfill_salience(md, use_cursor=False)
            self.assertEqual(second["stamped"], 0)
            self.assertEqual(second["skipped"], 3)
            after = {n: float(fm.read_node(md / "nodes" / f"{n}.md")[0]["salience"])
                     for n in ("leg_a", "leg_b", "leg_c")}
            self.assertEqual(before, after)

    def test_backfill_resumable_via_cursor(self):
        # Process one node, checkpoint, then resume — the second call must continue from
        # the cursor (not restart) and finish the remaining two.
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(_vi, "_embed_batch", _stub_embed):
            md = Path(tmp)
            self._seed(md)
            r1 = bf.backfill_salience(md, limit=1, use_cursor=True)
            self.assertEqual(r1["stamped"], 1)
            self.assertFalse(r1["done"])
            cur = rem.read_cursor(md, bf.CURSOR_KEY)
            self.assertEqual(cur.get("last_node"), "leg_a.md")
            self.assertTrue(cur.get("remaining"))
            # Resume: must stamp the remaining two and mark done.
            r2 = bf.backfill_salience(md, use_cursor=True)
            self.assertEqual(r2["stamped"], 2)
            self.assertTrue(r2["done"])
            cur2 = rem.read_cursor(md, bf.CURSOR_KEY)
            self.assertFalse(cur2.get("remaining"))
            self.assertEqual(bf.remaining_count(md), 0)

    def test_registered_runner_refuses_outside_rem(self):
        # The REM-gated runner must refuse when the system is NOT in REM (and stamp
        # nothing), but run when it IS in REM.
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(_vi, "_embed_batch", _stub_embed):
            md = Path(tmp)
            self._seed(md)
            # WAKE by default -> refusal, no stamping.
            refused = bf.run_one_batch(md)
            self.assertFalse(refused.get("fired"))
            self.assertEqual(refused.get("refused"), "not_in_rem")
            self.assertEqual(bf.remaining_count(md), 3)
            # Enter REM -> the batch runs.
            rem.enter_rem(md, reason="test")
            ran = bf.run_one_batch(md)
            self.assertTrue(ran.get("fired"))
            self.assertEqual(bf.remaining_count(md), 0)

    def test_register_is_produce_only(self):
        # register() wires the op into rem_cycle but runs nothing by itself.
        bf.register()
        self.assertIn(bf.CURSOR_KEY, rem.registered_offline_ops())


if __name__ == "__main__":
    unittest.main()
