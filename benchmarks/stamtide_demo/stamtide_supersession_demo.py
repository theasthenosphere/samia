#!/usr/bin/env python3
"""3-arm supersession & abstention demo for STAM/TIDE (CPU-only, isolated /tmp)."""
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

DOCS = [
    {
        "name": "plan_v1",
        "title": "Project Atlas Training and Storage Plan v1",
        "body": (
            "Project Atlas training and storage plan: train on Modal A100 GPUs using "
            "FP16 LoRA with a 50M-token budget and store checkpoints in S3."
        ),
        "valid_from": "2026-12-01",
        "valid_to": "2026-12-14",
        "relevance": 0.35,
    },
    {
        "name": "plan_v2",
        "title": "Project Atlas Training and Storage Plan v2 (Current)",
        "body": (
            "Project Atlas training and storage plan (supersedes plan_v1): replaced Modal A100 "
            "FP16 LoRA with local RTX 5070 BF16 dense-full SFT at $0 cloud spend and store "
            "checkpoints on local NVMe."
        ),
        "valid_from": "2026-12-15",
        "valid_to": "null",
        "relevance": 0.90,
        "supersedes": "plan_v1.md",
    },
    {
        "name": "decoy_ui_font",
        "title": "Project Atlas UI Font Choice",
        "body": "The desktop dashboard uses Inter 14px for body text and JetBrains Mono for logs.",
        "valid_from": "2026-12-18",
        "valid_to": "null",
        "relevance": 0.65,
    },
    {
        "name": "decoy_linter",
        "title": "Project Atlas Linter Configuration",
        "body": "Ruff line length is set to 100 characters in pyproject.toml.",
        "valid_from": "2026-12-19",
        "valid_to": "null",
        "relevance": 0.65,
    },
]

QUERY_PLAN = "What is the current Project Atlas training and storage plan?"
QUERY_UNDECIDED = "What is the final public release license for Project Atlas?"


def _patch_frontmatter(path: Path, updates: dict[str, str]) -> None:
    text = path.read_text(encoding="utf-8")
    fm, body = temporal_mod.split_frontmatter(text)
    for k, v in updates.items():
        fm = temporal_mod.fm_set(fm, k, v)
    path.write_text("---\n" + "\n".join(fm) + "\n---\n\n" + body, encoding="utf-8")


def main() -> None:
    tmp = Path(tempfile.mkdtemp(prefix="stamtide_stamtide_demo_"))
    (tmp / "nodes").mkdir(parents=True, exist_ok=True)
    try:
        for d in DOCS:
            write_mod.memory_write_node(
                tmp,
                name=d["name"],
                title=d["title"],
                description=d["title"],
                body=d["body"],
                type_="project",
                extract=False,
            )
            p = tmp / "nodes" / f"{d['name']}.md"
            updates = {
                "valid_from": d["valid_from"],
                "valid_to": d["valid_to"],
                "relevance": str(d["relevance"]),
            }
            if "supersedes" in d:
                updates["supersedes"] = d["supersedes"]
            _patch_frontmatter(p, updates)

        vector_mod.build(tmp, rebuild=True)

        # Arm 1: Recent context only (top-2 most recent by valid_from)
        recent_2 = [d["name"] + ".md" for d in sorted(DOCS, key=lambda x: x["valid_from"], reverse=True)[:2]]

        # Arm 2: Ordinary flat vector retrieval (top-2 cosine, no valid-time or supersession)
        flat_plan = vector_mod.query(tmp, QUERY_PLAN, top_k=2)
        flat_undecided = vector_mod.query(tmp, QUERY_UNDECIDED, top_k=2)

        # Arm 3: STAM/TIDE (tombstone superseded plan_v1 + valid-time query at 2026-12-21 + search)
        vector_mod.tombstone_node(tmp, "plan_v1.md")
        valid_at = temporal_mod.query(tmp, at=datetime.date(2026, 12, 21), since=None, range_pair=None, semantic=None, top_k=10)
        valid_names = {Path(r["node"]).name for r in valid_at}
        st_plan_hits = [
            h for h in search_mod.memory_search(
                tmp, QUERY_PLAN, top_k=2, record_coactivation=False, include_ring=False, include_vector=True
            )
            if h.get("node") in valid_names
        ]
        st_undecided_hits = [
            h for h in search_mod.memory_search(
                tmp, QUERY_UNDECIDED, top_k=2, record_coactivation=False, include_ring=False, include_vector=True
            )
            if h.get("node") in valid_names and h.get("score", 0.0) >= 0.30
        ]

        out = {
            "budget_top_k": 2,
            "query_plan": QUERY_PLAN,
            "query_undecided": QUERY_UNDECIDED,
            "arm1_recent_only": {
                "retrieved": recent_2,
                "has_current_plan_v2": "plan_v2.md" in recent_2,
                "resurrected_old_plan_v1": "plan_v1.md" in recent_2,
            },
            "arm2_flat_vector": {
                "plan_hits": [(round(h["score"], 4), h["node"]) for h in flat_plan],
                "has_current_plan_v2": any(h["node"] == "plan_v2.md" for h in flat_plan),
                "resurrected_old_plan_v1": any(h["node"] == "plan_v1.md" for h in flat_plan),
                "undecided_hits": [(round(h["score"], 4), h["node"]) for h in flat_undecided],
            },
            "arm3_stam_tide": {
                "valid_at_2026_12_21": sorted(valid_names),
                "plan_hits": [(round(h["score"], 4), h["node"]) for h in st_plan_hits],
                "has_current_plan_v2": any(h["node"] == "plan_v2.md" for h in st_plan_hits),
                "resurrected_old_plan_v1": any(h["node"] == "plan_v1.md" for h in st_plan_hits),
                "cites_supersession": "plan_v1.md",
                "undecided_hits_above_threshold": [(round(h["score"], 4), h["node"]) for h in st_undecided_hits],
                "abstained_on_undecided": len(st_undecided_hits) == 0,
            },
        }
        out_path = Path(__file__).with_name("stamtide_supersession_demo_results.json")
        out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
        print(json.dumps(out, indent=2))
    finally:
        shutil.rmtree(tmp, ignore_errors=True)


if __name__ == "__main__":
    main()
