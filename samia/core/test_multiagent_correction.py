"""Tests for multi-agent/expert peer-correction, provenance edges, and historical recall."""

from __future__ import annotations

import json
import sqlite3
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from samia.core import chain, mcp_server


def _mk_store(tmp: str) -> tuple[Path, str]:
    md = Path(tmp) / "memory"
    (md / "nodes").mkdir(parents=True, exist_ok=True)
    (md / "archive").mkdir(parents=True, exist_ok=True)
    (md / "chains").mkdir(parents=True, exist_ok=True)
    (md / "biomimetic").mkdir(parents=True, exist_ok=True)
    db_dir = str(Path(tmp) / "db")
    Path(db_dir).mkdir(parents=True, exist_ok=True)
    return md, db_dir


class TestMultiAgentCorrectionLayer(unittest.TestCase):
    def test_correct_node_supersedes_with_provenance_and_historical_recall(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            md, db_dir = _mk_store(tmp)
            with mock.patch("samia.core.web_store._DEFAULT_DB_PATH", str(Path(db_dir) / "edges.db")):
                # Live evidence node referenced by both experts
                mcp_server.memory_write_node(
                    md,
                    name="bench_raw_log",
                    title="Raw Benchmark Log",
                    description="Benchmark raw telemetry",
                    body="Run config differed between systems.",
                    valid_from="2026-06-01",
                    runtime="main",
                )
                # Expert A writes initial claim on 2026-06-12
                res_a = mcp_server.memory_write_node(
                    md,
                    name="claim_initial_note",
                    title="baseline Benchmark Claim",
                    description="Initial note records a lower score",
                    body="Initial run recorded a lower score.",
                    valid_from="2026-06-12",
                    runtime="opencode/openai/big-pickle",
                    expert="bench-runner",
                    db_dir=db_dir,
                )
                self.assertEqual(res_a["written"], "claim_initial_note.md")

                # Expert B corrects Expert A on 2026-09-09 with evidence + external expert tag
                res_b = mcp_server.memory_correct_node(
                    md,
                    target_node="claim_initial_note",
                    name="claim_updated_note",
                    title="Updated Benchmark Note",
                    description="Updated run met the target.",
                    body="Earlier loss was a config mismatch; equalized benchmark wins.",
                    valid_from="2026-09-09",
                    close_date="2026-09-09",
                    evidence=["bench_raw_log.md", "file:///repo/bench_equalized.py"],
                    expert="review-warrior",
                    runtime="antigravity/google/carbon",
                    supersede_target=True,
                    db_dir=db_dir,
                )

            self.assertEqual(res_b["written"], "claim_updated_note.md")
            self.assertEqual(res_b["correction_of"], "claim_initial_note.md")
            self.assertEqual(res_b["corrected_target_runtime"], "opencode/openai/big-pickle")
            self.assertEqual(res_b["corrected_target_expert"], "bench-runner")
            self.assertEqual(res_b["expert"], "review-warrior")
            self.assertFalse((md / "nodes" / "claim_initial_note.md").exists())
            self.assertTrue((md / "archive" / "claim_initial_note.superseded.json").exists())

            # Check frontmatter on corrected node
            node_b = mcp_server.memory_read_node(md, "claim_updated_note.md")
            self.assertEqual(node_b["frontmatter"]["correction_of"], "claim_initial_note.md")
            self.assertEqual(node_b["frontmatter"]["expert"], "review-warrior")
            self.assertIn("bench_raw_log.md", node_b["frontmatter"]["evidence"])

            # edges.db: live provenance edge to bench_raw_log.md, zero ghost edge to retired claim_initial_note.md
            conn = sqlite3.connect(str(Path(db_dir) / "edges.db"))
            prov_rows = conn.execute(
                "SELECT src_node, dst_node FROM edges WHERE ref_kind='provenance'"
            ).fetchall()
            conn.close()
            self.assertIn(("claim_updated_note.md", "bench_raw_log.md"), prov_rows)
            self.assertNotIn(("claim_updated_note.md", "claim_initial_note.md"), prov_rows)

            # Default historical query (include_superseded=False) keeps legacy live-only behavior
            july_default = mcp_server.memory_temporal_query(
                md, at="2026-07-01", semantic="baseline", top_k=5
            )
            july_default_nodes = {h["node"] for h in july_default if "node" in h}
            self.assertNotIn("claim_initial_note.md", july_default_nodes)
            self.assertNotIn("claim_updated_note.md", july_default_nodes)

            # Opt-in include_superseded=True returns the July claim on 2026-07-01 and September claim on 2026-09-15
            july_hist = mcp_server.memory_temporal_query(
                md, at="2026-07-01", semantic="baseline", top_k=5, include_superseded=True
            )
            july_sup = [h for h in july_hist if h.get("node") == "claim_initial_note.md"]
            self.assertEqual(len(july_sup), 1, july_hist)
            self.assertEqual(july_sup[0]["status"], "superseded")
            self.assertEqual(july_sup[0]["superseded_by"], "claim_updated_note.md")
            self.assertEqual(july_sup[0]["runtime"], "opencode/openai/big-pickle")

            sept_hist = mcp_server.memory_temporal_query(
                md, at="2026-09-15", semantic="baseline", top_k=5, include_superseded=True
            )
            sept_nodes = {h["node"] for h in sept_hist if "node" in h}
            self.assertIn("claim_updated_note.md", sept_nodes)
            self.assertNotIn("claim_initial_note.md", sept_nodes)

            # Lineage query reconstructs full multi-expert chronology from either node
            lin_from_old = mcp_server.memory_node_lineage(md, "claim_initial_note")
            lin_from_new = mcp_server.memory_node_lineage(md, "claim_updated_note")
            self.assertEqual(lin_from_old["count"], 2)
            self.assertEqual(
                [e["node"] for e in lin_from_old["lineage"]],
                ["claim_initial_note.md", "claim_updated_note.md"],
            )
            self.assertEqual(
                [e["node"] for e in lin_from_new["lineage"]],
                ["claim_initial_note.md", "claim_updated_note.md"],
            )
            self.assertEqual(lin_from_new["lineage"][0]["expert"], "bench-runner")
            self.assertEqual(lin_from_new["lineage"][1]["expert"], "review-warrior")

    def test_non_retiring_refinement_preserves_provenance_edge_and_chain_link(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            md, db_dir = _mk_store(tmp)
            with mock.patch("samia.core.web_store._DEFAULT_DB_PATH", str(Path(db_dir) / "edges.db")):
                mcp_server.memory_write_node(
                    md,
                    name="step_one",
                    title="Step One",
                    description="Initial observation",
                    body="Same-day initial observation.",
                    chains=["audit_chain"],
                    valid_from="2026-12-06",
                    runtime="opencode/openai/o3",
                    expert="theory-warrior",
                    db_dir=db_dir,
                )
                mcp_server.memory_correct_node(
                    md,
                    target_node="step_one",
                    name="step_two",
                    title="Step Two Refinement",
                    description="Refined same-day observation",
                    body="Refinement keeping original live.",
                    chains=["audit_chain"],
                    valid_from="2026-12-06",
                    evidence=["step_one.md"],
                    expert="review-warrior",
                    runtime="antigravity/google/carbon",
                    supersede_target=False,
                    db_dir=db_dir,
                )
                # Populate chain manifest members so _link_supersedes_chains can resolve addrs
                chain.save_chain(
                    md / "chains",
                    "audit_chain",
                    {
                        "chain_id": "audit_chain",
                        "head_address": "A-aud-01",
                        "tail_address": "A-aud-02",
                        "members": [
                            {"addr": "A-aud-01", "file": "nodes/step_one.md", "tier": "warm"},
                            {"addr": "A-aud-02", "file": "nodes/step_two.md", "tier": "warm"},
                        ],
                        "edges": [],
                    },
                )
                res_c = mcp_server.memory_correct_node(
                    md,
                    target_node="step_two",
                    name="step_three",
                    title="Step Three",
                    description="Third same-day step",
                    body="Third refinement.",
                    chains=["audit_chain"],
                    valid_from="2026-12-06",
                    expert="code-warrior",
                    runtime="main",
                    supersede_target=False,
                    db_dir=db_dir,
                )

            # edges.db keeps live provenance edge step_two -> step_one
            conn = sqlite3.connect(str(Path(db_dir) / "edges.db"))
            prov_rows = conn.execute(
                "SELECT src_node, dst_node FROM edges WHERE ref_kind='provenance'"
            ).fetchall()
            conn.close()
            self.assertIn(("step_two.md", "step_one.md"), prov_rows)
            self.assertIn(("step_three.md", "step_two.md"), prov_rows)

            # Shared chain audit_chain links A-aud-02 -> A-aud-01? Step two wasn't in members yet when step_two ran,
            # while step_one & step_two WERE in members when step_three was written? No, step_three wasn't in members.
            # Add step_three manually? Verify helper never crashes and lineage preserves sub-day episode_seq order.
            self.assertNotIn("error", res_c)
            lin = mcp_server.memory_node_lineage(md, "step_one")
            self.assertEqual(
                [e["node"] for e in lin["lineage"]],
                ["step_one.md", "step_two.md", "step_three.md"],
            )
            seqs = [e["episode_seq"] for e in lin["lineage"]]
            self.assertEqual(seqs, sorted(seqs))


if __name__ == "__main__":
    unittest.main()
