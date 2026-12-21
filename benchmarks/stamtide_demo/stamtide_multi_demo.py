#!/usr/bin/env python3
"""Multi-scenario, difficulty-ranged STAM/TIDE vs Flat Vector vs Recent-Only benchmark."""
from __future__ import annotations
import datetime
import json
import math
import re
import shutil
import sys
import tempfile
from collections import Counter
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from samia.core import temporal as temporal_mod
from samia.core import vector as vector_mod
from samia.core.mcp_server import search as search_mod
from samia.core.mcp_server import write as write_mod

SCENARIOS = [
    # ── EASY: single supersession, distinct wording, 2 recent decoys ──
    {
        "id": "easy_1_compute",
        "difficulty": "easy",
        "query": "What is the current compute backend for Project Atlas?",
        "current": "plan_v2.md",
        "superseded": ["plan_v1.md"],
        "docs": [
            {"name": "plan_v1", "title": "Atlas Compute v1", "body": "Project Atlas runs training jobs on Modal A100 cloud GPUs.", "vf": "2026-12-01", "vt": "2026-12-10"},
            {"name": "plan_v2", "title": "Atlas Compute v2", "body": "Project Atlas compute backend switched to local RTX 5070 BF16 (replaces Modal A100).", "vf": "2026-12-11", "vt": "null", "supersedes": "plan_v1.md"},
            {"name": "decoy_1", "title": "Atlas Font", "body": "Dashboard uses Inter 14px.", "vf": "2026-12-15", "vt": "null"},
            {"name": "decoy_2", "title": "Atlas Linter", "body": "Ruff line length is 100.", "vf": "2026-12-16", "vt": "null"},
        ],
    },
    {
        "id": "easy_2_storage",
        "difficulty": "easy",
        "query": "Where are Project Beacon checkpoints stored?",
        "current": "store_v2.md",
        "superseded": ["store_v1.md"],
        "docs": [
            {"name": "store_v1", "title": "Beacon Storage v1", "body": "Project Beacon checkpoints are uploaded to AWS S3.", "vf": "2026-12-02", "vt": "2026-12-12"},
            {"name": "store_v2", "title": "Beacon Storage v2", "body": "Project Beacon checkpoints are stored on local NVMe (replaces S3).", "vf": "2026-12-13", "vt": "null", "supersedes": "store_v1.md"},
            {"name": "decoy_1", "title": "Beacon CI", "body": "GitHub Actions runs pytest on Ubuntu.", "vf": "2026-12-17", "vt": "null"},
            {"name": "decoy_2", "title": "Beacon Docs", "body": "API docs are built with MkDocs.", "vf": "2026-12-18", "vt": "null"},
        ],
    },
    # ── MEDIUM: near-identical phrasing between v1 and v2, 3 recent decoys ──
    {
        "id": "medium_1_quant",
        "difficulty": "medium",
        "query": "What is the current quantization and optimizer configuration for Helios?",
        "current": "helios_v2.md",
        "superseded": ["helios_v1.md"],
        "docs": [
            {"name": "helios_v1", "title": "Helios Quantization and Optimizer v1", "body": "Helios quantization and optimizer configuration: FP16 LoRA rank 16 with AdamW lr 2e-4.", "vf": "2026-12-01", "vt": "2026-12-13"},
            {"name": "helios_v2", "title": "Helios Quantization and Optimizer v2", "body": "Helios quantization and optimizer configuration: BF16 dense-full SFT with Stage6BAdam lr 5e-5 (supersedes helios_v1).", "vf": "2026-12-14", "vt": "null", "supersedes": "helios_v1.md"},
            {"name": "decoy_1", "title": "Helios Logging", "body": "Logs flush every 50 steps.", "vf": "2026-12-17", "vt": "null"},
            {"name": "decoy_2", "title": "Helios Seed", "body": "Default RNG seed is 20261221.", "vf": "2026-12-18", "vt": "null"},
            {"name": "decoy_3", "title": "Helios Format", "body": "Reports are exported as Markdown.", "vf": "2026-12-19", "vt": "null"},
        ],
    },
    {
        "id": "medium_2_eval",
        "difficulty": "medium",
        "query": "Which evaluation set is used for Helios validation?",
        "current": "eval_v2.md",
        "superseded": ["eval_v1.md"],
        "docs": [
            {"name": "eval_v1", "title": "Helios Validation Set v1", "body": "Helios validation evaluation set uses the 200-prompt synthetic draft split.", "vf": "2026-12-03", "vt": "2026-12-14"},
            {"name": "eval_v2", "title": "Helios Validation Set v2", "body": "Helios validation evaluation set uses the 100-prompt battery/ifeval_validation.jsonl split (supersedes eval_v1).", "vf": "2026-12-15", "vt": "null", "supersedes": "eval_v1.md"},
            {"name": "decoy_1", "title": "Helios Timeout", "body": "External timeout is 1650s.", "vf": "2026-12-18", "vt": "null"},
            {"name": "decoy_2", "title": "Helios Lock", "body": "IPC lock TTL is 75 minutes.", "vf": "2026-12-19", "vt": "null"},
            {"name": "decoy_3", "title": "Helios Port", "body": "Local dashboard listens on port 8080.", "vf": "2026-12-20", "vt": "null"},
        ],
    },
    # ── HARD: 3-step chain (v1 -> v2 -> v3) + close decoy + 3 recent decoys ──
    {
        "id": "hard_1_chain_sandbox",
        "difficulty": "hard",
        "query": "What is the current HumanEval execution sandbox for Orion?",
        "current": "orion_v3.md",
        "superseded": ["orion_v1.md", "orion_v2.md"],
        "docs": [
            {"name": "orion_v1", "title": "Orion Sandbox v1", "body": "Orion HumanEval execution sandbox uses host Python subprocess.", "vf": "2026-12-01", "vt": "2026-12-05"},
            {"name": "orion_v2", "title": "Orion Sandbox v2", "body": "Orion HumanEval execution sandbox uses bwrap --unshare-all container (supersedes orion_v1).", "vf": "2026-12-06", "vt": "2026-12-14", "supersedes": "orion_v1.md"},
            {"name": "orion_v3", "title": "Orion Sandbox v3", "body": "Orion HumanEval execution sandbox uses offline QEMU/KVM Alpine VM with -net none (supersedes orion_v2).", "vf": "2026-12-15", "vt": "null", "supersedes": "orion_v2.md"},
            {"name": "decoy_1", "title": "Orion Host OS", "body": "Orion host runs Ubuntu Linux.", "vf": "2026-12-18", "vt": "null"},
            {"name": "decoy_2", "title": "Orion Disk", "body": "Orion rootfs image is 64 MiB ext4.", "vf": "2026-12-19", "vt": "null"},
            {"name": "decoy_3", "title": "Orion Owner", "body": "Orion repository is maintained locally.", "vf": "2026-12-20", "vt": "null"},
        ],
    },
    {
        "id": "hard_2_chain_budget",
        "difficulty": "hard",
        "query": "What is the current cloud spend cap and hardware target for Vega?",
        "current": "vega_v3.md",
        "superseded": ["vega_v1.md", "vega_v2.md"],
        "docs": [
            {"name": "vega_v1", "title": "Vega Budget v1", "body": "Vega cloud spend cap is $100/month on RunPod A100.", "vf": "2026-12-01", "vt": "2026-12-07"},
            {"name": "vega_v2", "title": "Vega Budget v2", "body": "Vega cloud spend cap is $25/month on Modal T4 (supersedes vega_v1).", "vf": "2026-12-08", "vt": "2026-12-15", "supersedes": "vega_v1.md"},
            {"name": "vega_v3", "title": "Vega Budget v3", "body": "Vega cloud spend cap is $0/month on local RTX 5070 only (supersedes vega_v2).", "vf": "2026-12-16", "vt": "null", "supersedes": "vega_v2.md"},
            {"name": "decoy_1", "title": "Vega Cooling", "body": "GPU fan curve targets 70C.", "vf": "2026-12-18", "vt": "null"},
            {"name": "decoy_2", "title": "Vega PSU", "body": "Workstation uses 850W PSU.", "vf": "2026-12-19", "vt": "null"},
            {"name": "decoy_3", "title": "Vega RAM", "body": "System has 32 GB DDR5.", "vf": "2026-12-20", "vt": "null"},
        ],
    },
]


def _patch_fm(path: Path, d: dict) -> None:
    text = path.read_text(encoding="utf-8")
    fm, body = temporal_mod.split_frontmatter(text)
    fm = temporal_mod.fm_set(fm, "valid_from", d["vf"])
    fm = temporal_mod.fm_set(fm, "valid_to", d["vt"])
    if "supersedes" in d:
        fm = temporal_mod.fm_set(fm, "supersedes", d["supersedes"])
    path.write_text("---\n" + "\n".join(fm) + "\n---\n\n" + body, encoding="utf-8")


def _score(retrieved: list[str], current: str, superseded: list[str]) -> dict:
    rec = int(current in retrieved)
    no_res = int(not any(s in retrieved for s in superseded))
    return {"retrieved": retrieved, "recovered_current": rec, "no_resurrection": no_res, "clean_pass": int(rec and no_res)}


def _bm25_top2(docs: list[dict], query: str) -> list[str]:
    tok = lambda s: re.findall(r"[a-z0-9]+", s.lower())
    q_toks = tok(query)
    doc_toks = [tok(f"{d['title']} {d['body']}") for d in docs]
    N = len(docs)
    avgdl = sum(len(dt) for dt in doc_toks) / max(1, N)
    df = Counter(t for dt in doc_toks for t in set(dt))
    k1, b = 1.5, 0.75
    scored = []
    for d, dt in zip(docs, doc_toks):
        tf = Counter(dt)
        s = 0.0
        for t in q_toks:
            if t not in tf:
                continue
            idf = math.log((N - df[t] + 0.5) / (df[t] + 0.5) + 1.0)
            s += idf * (tf[t] * (k1 + 1.0)) / (tf[t] + k1 * (1.0 - b + b * len(dt) / avgdl))
        scored.append((s, d["name"] + ".md"))
    scored.sort(reverse=True)
    return [name for _, name in scored[:2]]


def main() -> None:
    results = []
    for sc in SCENARIOS:
        tmp = Path(tempfile.mkdtemp(prefix=f"st_multi_{sc['id']}_"))
        (tmp / "nodes").mkdir(parents=True, exist_ok=True)
        try:
            for d in sc["docs"]:
                write_mod.memory_write_node(
                    tmp, name=d["name"], title=d["title"], description=d["title"],
                    body=d["body"], type_="project", extract=False,
                )
                _patch_fm(tmp / "nodes" / f"{d['name']}.md", d)
            vector_mod.build(tmp, rebuild=True)

            recent_2 = [d["name"] + ".md" for d in sorted(sc["docs"], key=lambda x: x["vf"], reverse=True)[:2]]
            bm25_2 = _bm25_top2(sc["docs"], sc["query"])
            flat_all = vector_mod.query(tmp, sc["query"], top_k=len(sc["docs"]))
            flat_2 = [h["node"] for h in flat_all[:2]]

            # Recency-weighted vector (recency-biased ranking without tombstones)
            vf_map = {d["name"] + ".md": datetime.date.fromisoformat(d["vf"]).toordinal() for d in sc["docs"]}
            vf_min, vf_max = min(vf_map.values()), max(vf_map.values())
            rec_vec = sorted(
                flat_all,
                key=lambda h: h["score"] + 0.15 * ((vf_map[h["node"]] - vf_min) / max(1, vf_max - vf_min)),
                reverse=True,
            )
            rec_vec_2 = [h["node"] for h in rec_vec[:2]]

            # Valid-time filtered vector (valid-time interval filter without tombstones)
            valid_at = temporal_mod.query(tmp, at=datetime.date(2026, 12, 21), since=None, range_pair=None, semantic=None, top_k=20)
            valid_names = {Path(r["node"]).name for r in valid_at}
            vt_vec_2 = [h["node"] for h in flat_all if h["node"] in valid_names][:2]

            # STAM/TIDE (explicit supersession tombstoning + valid-time + memory_search)
            for s in sc["superseded"]:
                vector_mod.tombstone_node(tmp, s)
            st_2 = [
                h["node"] for h in search_mod.memory_search(
                    tmp, sc["query"], top_k=2, record_coactivation=False, include_ring=False, include_vector=True
                )
                if h.get("node") in valid_names
            ]

            results.append({
                "id": sc["id"],
                "difficulty": sc["difficulty"],
                "recent_only": _score(recent_2, sc["current"], sc["superseded"]),
                "bm25": _score(bm25_2, sc["current"], sc["superseded"]),
                "flat_vector": _score(flat_2, sc["current"], sc["superseded"]),
                "recency_vector": _score(rec_vec_2, sc["current"], sc["superseded"]),
                "valid_time_vector": _score(vt_vec_2, sc["current"], sc["superseded"]),
                "stam_tide": _score(st_2, sc["current"], sc["superseded"]),
            })
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    summary = {"total_scenarios": len(results), "by_arm": {}, "by_difficulty": {}}
    arms = ("recent_only", "bm25", "flat_vector", "recency_vector", "valid_time_vector", "stam_tide")
    for arm in arms:
        summary["by_arm"][arm] = {
            "recovered_current": sum(r[arm]["recovered_current"] for r in results),
            "no_resurrection": sum(r[arm]["no_resurrection"] for r in results),
            "clean_pass": sum(r[arm]["clean_pass"] for r in results),
        }
    for diff in ("easy", "medium", "hard"):
        sub = [r for r in results if r["difficulty"] == diff]
        summary["by_difficulty"][diff] = {
            arm: f"{sum(r[arm]['clean_pass'] for r in sub)}/{len(sub)}"
            for arm in arms
        }

    out = {"summary": summary, "scenarios": results}
    out_path = Path(__file__).with_name("stamtide_multi_demo_results.json")
    out_path.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
