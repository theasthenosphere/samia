"""Tests for the temporal-lookup TRIM in chainogram_retrieve — FEAT-2026-06-21.

Layer 1 (Owns / Depends):
    Owns:    Unit tests for the gated query-aware trim in
             context_extension/retrieval.py:
             (1) the detector _looks_temporal_lookup fires on precise "when / what-year"
                 lookups and abstains on non-temporal queries;
             (2) FLAG-OFF byte-identity — with ASTHENOS_TEMPORAL_TRIM unset the result is
                 identical to today (the load-bearing contract: default OFF == no-op);
             (3) FLAG-ON + temporal-lookup query — best-node-first + per-chain cap drops the
                 within-chain distractor nodes while KEEPING the chain's representative
                 (gold) node (the dilution fix), and the rationale records the trim;
             (4) FLAG-ON + NON-temporal query — the detector gates the trim OFF, so the
                 result is identical to flag-off (no over-trigger);
             (5) the chain-count cut (ASTHENOS_TEMPORAL_TRIM_MAXCHAINS) reduces the
                 selected chains.
    Depends: samia.core.context_extension (chainogram_retrieve driven via a torch-free
             _FakeVI stand-in). All tests use tempfile dirs and NEVER touch the live tree;
             each env-armed test restores os.environ in a finally so process flag state is
             unchanged after (mirrors test_temporal_scaffold's hard contract).

Layer 2 (What / Why):
    What: proves the trim is INERT by default, fires only on detected temporal-lookup
          queries, and when fired packs best-node-first with a per-chain cap (fewer
          distractor dates, gold survives).
    Why:  chainogram_retrieve is the LIVE recall path; the trim is a benchmark-tuning
          lever that MUST stay default-safe (flag-off == byte-identical) and recall-safe
          (the gold representative node is never dropped by the cap).
"""
from __future__ import annotations

import json
import os
import tempfile
import unittest
from pathlib import Path

from samia.core import context_extension as ce
from samia.core.context_extension.retrieval import _looks_temporal_lookup


# ── deterministic vector stand-in (mirrors test_temporal_scaffold._FakeVI) ──────────
class _FakeVI:
    def __init__(self, memory_dir: Path, hits: list[dict]):
        self._md = memory_dir
        self._hits = hits

    def _manifest_path(self, memory_dir: Path) -> Path:
        p = Path(memory_dir) / "index" / "manifest.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        if not p.exists():
            p.write_text("{}", encoding="utf-8")
        return p

    def _embed_path(self, memory_dir: Path) -> Path:
        return Path(memory_dir) / "index" / "embeddings.npy"

    def query(self, memory_dir, text, top_k=8):
        return list(self._hits)


def _node_lines(nm: str) -> str:
    return "\n".join([
        "---", f"name: {nm}", "description: corpus node", "type: project",
        "valid_from: 2026-06-11", "valid_to: null", "last_access: 2026-06-11",
        "access_count: 0", "relevance: 0.5", "tier: warm",
        "written_at: 1781827200.0", "episode_seq: 1", "---", f"body of {nm}", "",
    ])


def _build_corpus(md: Path) -> None:
    """Two chains. c_gold holds a high-cosine GOLD node + two low-cosine distractors;
    c_other is a single distinct chain. So best_node(c_gold)=gold, and full packing pulls
    all three c_gold members (the dilution); the trim should pack only gold from c_gold."""
    nodes = md / "nodes"
    chains = md / "chains"
    nodes.mkdir(parents=True, exist_ok=True)
    chains.mkdir(parents=True, exist_ok=True)
    for nm in ("gold", "distractor_a", "distractor_b", "other"):
        (nodes / f"{nm}.md").write_text(_node_lines(nm), encoding="utf-8")
    (chains / "c_gold.json").write_text(json.dumps({
        "name": "c_gold",
        "members": [
            {"file": "distractor_a.md", "addr": "c_gold.0"},
            {"file": "gold.md", "addr": "c_gold.1"},
            {"file": "distractor_b.md", "addr": "c_gold.2"},
        ],
        "edges": [],
    }), encoding="utf-8")
    (chains / "c_other.json").write_text(json.dumps({
        "name": "c_other",
        "members": [{"file": "other.md", "addr": "c_other.0"}],
        "edges": [],
    }), encoding="utf-8")


# gold is the highest-cosine hit in c_gold -> best_node(c_gold) = gold.
_HITS = [
    {"node": "gold", "score": 0.90},
    {"node": "distractor_a", "score": 0.30},
    {"node": "distractor_b", "score": 0.20},
    {"node": "other", "score": 0.55},
]

_TEMPORAL_Q = "When did the event happen?"
_PLAIN_Q = "What is the favorite food?"


def _loaded_names(out: dict) -> set:
    return {n["node"] for n in out.get("loaded_nodes") or []}


class TestDetector(unittest.TestCase):
    def test_fires_and_abstains(self):
        self.assertTrue(_looks_temporal_lookup("When did Evan get married?"))
        self.assertTrue(_looks_temporal_lookup("What year was it?"))
        self.assertTrue(_looks_temporal_lookup("how long ago did they meet"))
        self.assertFalse(_looks_temporal_lookup("Where does Evan live?"))
        self.assertFalse(_looks_temporal_lookup("Who attended?"))
        self.assertFalse(_looks_temporal_lookup(""))


class TestTrim(unittest.TestCase):
    def setUp(self):
        self._saved = {k: os.environ.get(k) for k in (
            "ASTHENOS_TEMPORAL_TRIM", "ASTHENOS_TEMPORAL_TRIM_MAXCHAINS",
            "ASTHENOS_TEMPORAL_TRIM_NPC")}
        for k in self._saved:
            os.environ.pop(k, None)

    def tearDown(self):
        for k, v in self._saved.items():
            if v is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = v

    def _run(self, md, query):
        return ce.chainogram_retrieve(md, query, _vi_module=_FakeVI(md, _HITS))

    def test_flag_off_loads_all_members(self):
        with tempfile.TemporaryDirectory() as d:
            md = Path(d)
            _build_corpus(md)
            out = self._run(md, _TEMPORAL_Q)
            names = _loaded_names(out)
            # flag-off: full packing — every c_gold member + other present.
            self.assertEqual(names, {"gold.md", "distractor_a.md", "distractor_b.md", "other.md"})
            self.assertNotIn("temporal-lookup trim", out["rationale"])

    def test_flag_on_temporal_keeps_gold_drops_distractors(self):
        os.environ["ASTHENOS_TEMPORAL_TRIM"] = "1"  # NPC defaults to 1
        with tempfile.TemporaryDirectory() as d:
            md = Path(d)
            _build_corpus(md)
            out = self._run(md, _TEMPORAL_Q)
            names = _loaded_names(out)
            # cap=1 per chain: gold (best of c_gold) survives, distractors dropped, other kept.
            self.assertIn("gold.md", names)
            self.assertNotIn("distractor_a.md", names)
            self.assertNotIn("distractor_b.md", names)
            self.assertIn("other.md", names)
            self.assertIn("temporal-lookup trim", out["rationale"])

    def test_flag_on_nontemporal_is_inert(self):
        os.environ["ASTHENOS_TEMPORAL_TRIM"] = "1"
        with tempfile.TemporaryDirectory() as d:
            md = Path(d)
            _build_corpus(md)
            on = self._run(md, _PLAIN_Q)            # detector says NOT temporal -> no trim
            self.assertEqual(
                _loaded_names(on),
                {"gold.md", "distractor_a.md", "distractor_b.md", "other.md"})
            self.assertNotIn("temporal-lookup trim", on["rationale"])

    def test_maxchains_cut(self):
        os.environ["ASTHENOS_TEMPORAL_TRIM"] = "1"
        os.environ["ASTHENOS_TEMPORAL_TRIM_MAXCHAINS"] = "1"
        os.environ["ASTHENOS_TEMPORAL_TRIM_NPC"] = "0"  # 0 -> uncapped members
        with tempfile.TemporaryDirectory() as d:
            md = Path(d)
            _build_corpus(md)
            out = self._run(md, _TEMPORAL_Q)
            # only the single top chain selected. c_gold scores 0.90+0.30+0.20=1.40 > c_other 0.55,
            # so c_gold wins; uncapped members -> all three c_gold nodes, but NOT other.
            self.assertEqual(set(out.get("loaded_chains") or []), {"c_gold"})
            self.assertNotIn("other.md", _loaded_names(out))


if __name__ == "__main__":
    unittest.main()
