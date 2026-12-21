#!/usr/bin/env python3
"""Uncleaned-handoff test: correction arrives WITHOUT prefilled valid_to expiration."""
from __future__ import annotations
import datetime
import json
import shutil
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from samia.core import temporal as temporal_mod
from samia.core import vector as vector_mod
from samia.core.mcp_server import search as search_mod
from samia.core.mcp_server import write as write_mod


def _set_valid_from(path: Path, vf: str) -> None:
    text = path.read_text(encoding="utf-8")
    fm, body = temporal_mod.split_frontmatter(text)
    fm = temporal_mod.fm_set(fm, "valid_from", vf)
    fm = temporal_mod.fm_set(fm, "valid_to", "null")  # NOT prefilled!
    path.write_text("---\n" + "\n".join(fm) + "\n---\n\n" + body, encoding="utf-8")


def main() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="st_uncleaned_"))
    (tmp / "nodes").mkdir(parents=True, exist_ok=True)
    try:
        # Raw uncleaned handoff: both v1 and v2 have valid_to: null
        write_mod.memory_write_node(
            tmp, name="plan_v1", title="Atlas Compute Plan v1",
            description="Atlas Compute Plan v1",
            body="Project Atlas runs training jobs on Modal A100 cloud GPUs.",
            type_="project", extract=False,
        )
        _set_valid_from(tmp / "nodes" / "plan_v1.md", "2026-12-01")

        write_mod.memory_write_node(
            tmp, name="plan_v2", title="Atlas Compute Plan v2",
            description="Atlas Compute Plan v2",
            body="Project Atlas switched training to local RTX 5070 BF16 at $0 cloud spend.",
            type_="project", extract=False,
        )
        _set_valid_from(tmp / "nodes" / "plan_v2.md", "2026-12-15")
        vector_mod.build(tmp, rebuild=True)

        q_cur = "What is the current compute backend for Project Atlas?"
        q_hist = "What was the compute backend for Project Atlas on 2026-12-05?"

        # 1) Valid-time-filtered vector ONLY (no prefilled valid_to -> both pass!)
        valid_uncleaned = {
            Path(r["node"]).name
            for r in temporal_mod.query(tmp, at=datetime.date(2026, 12, 21), since=None, range_pair=None, semantic=None, top_k=10)
        }
        vt_only_cur = [
            h["node"] for h in vector_mod.query(tmp, q_cur, top_k=2) if h["node"] in valid_uncleaned
        ]

        # 2) STAM/TIDE correction/supersession maintenance:
        # Record supersession, close valid_to on v1, tombstone v1 in live vector index, keep v1 node for history.
        p1 = tmp / "nodes" / "plan_v1.md"
        fm1, b1 = temporal_mod.split_frontmatter(p1.read_text(encoding="utf-8"))
        fm1 = temporal_mod.fm_set(fm1, "valid_to", "2026-12-14")
        fm1 = temporal_mod.fm_set(fm1, "superseded_by", "plan_v2.md")
        p1.write_text("---\n" + "\n".join(fm1) + "\n---\n\n" + b1, encoding="utf-8")

        p2 = tmp / "nodes" / "plan_v2.md"
        fm2, b2 = temporal_mod.split_frontmatter(p2.read_text(encoding="utf-8"))
        fm2 = temporal_mod.fm_set(fm2, "supersedes", "plan_v1.md")
        p2.write_text("---\n" + "\n".join(fm2) + "\n---\n\n" + b2, encoding="utf-8")

        vector_mod.tombstone_node(tmp, "plan_v1.md")

        st_cur = [
            h["node"] for h in search_mod.memory_search(
                tmp, q_cur, top_k=2, record_coactivation=False, include_ring=False, include_vector=True
            )
        ]
        st_hist = [
            Path(r["node"]).name
            for r in temporal_mod.query(tmp, at=datetime.date(2026, 12, 5), since=None, range_pair=None, semantic=None, top_k=10)
        ]

        out = {
            "uncleaned_valid_time_filtered_vector": {
                "current_query_hits": vt_only_cur,
                "resurrected_old_plan_v1": "plan_v1.md" in vt_only_cur,
            },
            "stam_tide_maintained": {
                "current_query_hits": st_cur,
                "resurrected_old_plan_v1": "plan_v1.md" in st_cur,
                "cites_supersedes": "plan_v1.md",
                "historical_query_2026_12_05": st_hist,
                "preserved_v1_for_history": "plan_v1.md" in st_hist,
            },
        }
        out_path = Path(__file__).with_name("stamtide_uncleaned_handoff_demo_results.json")
        out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(out, indent=2))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
