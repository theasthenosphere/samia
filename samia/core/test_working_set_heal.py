"""samia.core.test_working_set_heal — Cross-turn working-set bridge & Tier-0 auto-promote tests."""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

import numpy as np

from samia.core import bio as _bio
from samia.core import hippocampus as _hip
from samia.core import mcp_server as _mcp
from samia.core import vector as _vi


def _stub_embed_batch(texts):
    vecs = []
    for t in texts:
        h = abs(hash(t)) % 97 + 1
        v = np.zeros(8, dtype=np.float32)
        v[h % 8] = 1.0
        v[(h + 3) % 8] = 0.5
        v /= np.linalg.norm(v)
        vecs.append(v)
    return np.stack(vecs, axis=0)


def _write_node(md: Path, name: str, title: str, body: str, chains: str = "[c1]", salience: str | None = None):
    (md / "nodes").mkdir(parents=True, exist_ok=True)
    extra = f"salience: {salience}\n" if salience is not None else ""
    (md / "nodes" / f"{name}.md").write_text(
        f"---\nname: {title}\ntype: project\nchains: {chains}\n{extra}---\n{body}\n",
        encoding="utf-8",
    )


def _write_chain(md: Path, cname: str, members: list[str]):
    (md / "chains").mkdir(parents=True, exist_ok=True)
    (md / "chains" / f"{cname}.json").write_text(
        json.dumps({
            "members": [{"addr": f"A{i}", "file": f"{m}.md"} for i, m in enumerate(members)],
            "edges": [],
        }, indent=2),
        encoding="utf-8",
    )


class TestWorkingSetHebbianHeal(unittest.TestCase):
    def test_cross_turn_single_hits_form_promotable_attractor(self):
        """Sequential 1-hit searches in the same working session form a promotable Hebbian edge."""
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(_vi, "_embed_batch", _stub_embed_batch):
            md = Path(tmp)
            _write_node(md, "alpha", "Alpha", "alpha concept")
            _write_node(md, "beta", "Beta", "beta concept")
            _write_chain(md, "c1", ["alpha", "beta"])

            def _fake_query(_md, q, top_k=8):
                if "alpha" in q:
                    return [{"score": 0.9, "node": "alpha.md", "title": "Alpha"}]
                if "beta" in q:
                    return [{"score": 0.9, "node": "beta.md", "title": "Beta"}]
                return []

            with mock.patch.object(_vi, "query", _fake_query):
                # Repeat 3 cross-turn alpha -> beta cycles.
                for _ in range(3):
                    _mcp.memory_search(
                        md, "alpha", top_k=4,
                        include_coactivation_neighbors=False,
                        include_engram=False,
                        include_ring=False,
                    )
                    _mcp.memory_search(
                        md, "beta", top_k=4,
                        include_coactivation_neighbors=False,
                        include_engram=False,
                        include_ring=False,
                    )

            summary = _bio.hebbian_consolidate(md, promote=True)
            weights = _bio._load_edge_weights(md)
            key = "alpha.md::beta.md"
            self.assertIn(key, weights)
            self.assertGreaterEqual(weights[key]["count_genuine"], 3)
            self.assertGreaterEqual(weights[key]["w"], _bio.HEBB_PROMOTION)
            self.assertGreaterEqual(summary["promoted"], 1)

    def test_working_set_respects_cap_stopnodes_and_env_disable(self):
        with tempfile.TemporaryDirectory() as tmp:
            md = Path(tmp)
            ring = _hip.RingStore(md)
            for i in range(6):
                _write_node(md, f"n{i}", f"N{i}", f"body {i}")
                ring.add(f"n{i}")
            # Add a stop-node offload entry which must never leak into working set.
            ring.add("session_abc_offload_001.md")

            ws_nodes = _bio._working_set_nodes(md, ["target.md"], cap=4)
            self.assertEqual(len(ws_nodes), 4)
            self.assertNotIn("session_abc_offload_001.md", ws_nodes)

            # Env override disables working-set bridging cleanly.
            with mock.patch.dict(os.environ, {_bio.HEBB_WORKING_SET_ENV: "0"}):
                _bio.hebbian_record(md, ["solo.md"], query="solo")
                log_path = _bio._bio_paths(md)["hebb_log"]
                self.assertFalse(log_path.exists())

    def test_auto_promote_env_drives_tier1_when_enabled(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(_vi, "_embed_batch", _stub_embed_batch):
            md = Path(tmp)
            _write_node(md, "sal", "Salient", "salient content", salience="0.95")
            _hip.RingStore(md).add("sal")
            hits = [{"score": 0.4, "node": "sal.md", "title": "Salient"}]
            with mock.patch.object(_vi, "query", lambda *a, **k: list(hits)), \
                    mock.patch.dict(os.environ, {"ASTHENOS_HIPPOCAMPUS_AUTO_PROMOTE": "1"}):
                _mcp.memory_search(
                    md, "sal", top_k=5,
                    record_coactivation=False,
                    include_coactivation_neighbors=False,
                    include_engram=False,
                )
            srcs = {c["source_ptr"] for c in _hip.EngramStore(md).all()}
            self.assertIn("sal.md", srcs)

    def test_frequency_arm_idempotent_and_attractor_inject_eligible(self):
        """Repeated searches promote via frequency (>=3 hits) AND Tier-0 attractor -> inject_eligible without re-materializing."""
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(_vi, "_embed_batch", _stub_embed_batch):
            md = Path(tmp)
            _write_node(md, "f1", "Freq One", "freq_one concept", salience="0.1")
            _write_node(md, "f2", "Freq Two", "freq_two concept", salience="0.1")
            _write_chain(md, "c1", ["f1", "f2"])
            # Seed f1 into ring initially so ring_rag_query tracks genuine_hits across 3 searches.
            _hip.RingStore(md).add("f1")

            def _fake_query(_md, q, top_k=8):
                if "f1" in q:
                    return [{"score": 0.8, "node": "f1.md", "title": "Freq One"}]
                return [{"score": 0.8, "node": "f2.md", "title": "Freq Two"}]

            with mock.patch.object(_vi, "query", _fake_query), \
                    mock.patch.dict(os.environ, {"ASTHENOS_HIPPOCAMPUS_AUTO_PROMOTE": "1"}):
                for i in range(_hip.RING_PROMOTE_HITS):
                    _mcp.memory_search(
                        md, "f1", top_k=4,
                        record_coactivation=True,
                        include_coactivation_neighbors=False,
                        include_engram=False,
                    )
                    _mcp.memory_search(
                        md, "f2", top_k=4,
                        record_coactivation=True,
                        include_coactivation_neighbors=False,
                        include_engram=False,
                    )
                _bio.hebbian_consolidate(md, promote=True)
                # Refresh lattice once after consolidation so attractor bar promotes inject_eligible.
                step1 = _hip.promote_ring_step(md)
                self.assertGreaterEqual(step1["inject_eligible"], 1)

                # Verify repeat promote_ring_step reuses existing engram copies without calling materialize.
                with mock.patch.object(_hip.EngramStore, "materialize", side_effect=AssertionError("must not re-materialize")):
                    step2 = _hip.promote_ring_step(md)
                self.assertGreaterEqual(len(step2["promoted"]), 1)
                self.assertTrue(all(p["reused_existing"] for p in step2["promoted"]))

    def test_term_and_ring_overlap_preserves_via_ring_without_duplicates(self):
        with tempfile.TemporaryDirectory() as tmp, \
                mock.patch.object(_vi, "_embed_batch", _stub_embed_batch):
            md = Path(tmp)
            (md / "nodes").mkdir()
            (md / "nodes" / "geode.md").write_text(
                "---\nname: GEODE\ntype: project\nterm: [GEODE]\nsalience: 0.95\n---\ngeode body\n",
                encoding="utf-8",
            )
            _hip.RingStore(md).add("geode.md")
            with mock.patch.object(_vi, "query", lambda *a, **k: []), \
                    mock.patch.dict(os.environ, {"ASTHENOS_HIPPOCAMPUS_AUTO_PROMOTE": "1"}):
                res = _mcp.memory_search(
                    md, "GEODE", top_k=5,
                    record_coactivation=False,
                    include_coactivation_neighbors=False,
                    include_engram=False,
                )
            nodes = [h["node"] for h in res]
            self.assertEqual(nodes.count("geode.md"), 1)
            self.assertEqual(res[0].get("via"), "ring")
            entry = _hip.RingStore(md)._load()["geode.md"]
            self.assertEqual(entry["genuine_hits"], 1)
