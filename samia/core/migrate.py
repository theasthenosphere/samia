"""samia.core.migrate — flat-→-SAM-layout migration.

Carved from memory_migrate.py. The library plane carries all logic so
the CLI is a thin wrapper.

Reads memory/*.md (flat layout), classifies each into a chain by
filename pattern, writes a staging tree at memory/.staging/. Operator
reviews diff, then re-runs with --apply to swap into place.

Public API (parameterized on memory_dir):
  migrate(memory_dir, schema_src=None) → dict
      {"nodes": int, "chains": list[str], "singletons": int,
       "staging": Path}
  apply_staging(memory_dir) → Path     # returns backup path

Acceptance: byte-identical to pre-refactor memory_migrate.py CLI
behavior on the same memory tree.
"""

from __future__ import annotations

import json
import re
import shutil
import sys
from dataclasses import dataclass, field
from datetime import date
from pathlib import Path

CHAIN_RULES: list[tuple[str, re.Pattern[str]]] = [
    ("npu_stack", re.compile(r"^npu_")),
    ("qwen3_pipeline", re.compile(r"^qwen(3|_)")),
    ("carousel", re.compile(r"^carousel")),
    ("gpu_offload", re.compile(r"^gpu_")),
    ("moe", re.compile(r"^(mi)?moe_")),
    ("physics", re.compile(r"^physics_")),
    ("trbe", re.compile(r"^trbe_")),
    ("hadamard", re.compile(r"^hadamard_")),
    ("down_proj", re.compile(r"^down_proj")),
    ("feedback", re.compile(r"^feedback_")),
    ("xrt", re.compile(r"^xrt_")),
    ("inference", re.compile(r"^inference_")),
    ("moho", re.compile(r"^moho_")),
    ("licensing", re.compile(r"^licensing_")),
    ("testing", re.compile(r"^testing_")),
    ("code_warrior", re.compile(r"^(code|operator_ooda|loer_)")),
    ("raw_weights", re.compile(r"^raw_")),
    ("imaginary", re.compile(r"^imaginary_")),
    ("codebase", re.compile(r"^codebase_")),
    ("agentic", re.compile(r"^agentic_")),
    ("local_ai", re.compile(r"^local_ai_")),
    ("sh_rounding", re.compile(r"^sh_rounding")),
    ("blackwell", re.compile(r"^blackwell_")),
    ("model_carousel", re.compile(r"^model_carousel")),
]


@dataclass
class Node:
    src: Path
    name: str
    frontmatter: dict = field(default_factory=dict)
    body: str = ""
    chain: str = "singleton"
    ordinal: int = 0
    address: str = ""


def _staging(memory_dir: Path) -> Path:
    return memory_dir / ".staging"


def parse_frontmatter(text: str) -> tuple[dict, str]:
    if not text.startswith("---"):
        return {}, text
    end = text.find("\n---", 4)
    if end < 0:
        return {}, text
    header = text[4:end]
    body = text[end + 4:].lstrip("\n")
    fm: dict = {}
    for line in header.splitlines():
        if ":" not in line:
            continue
        k, _, v = line.partition(":")
        fm[k.strip()] = v.strip()
    return fm, body


def classify_chain(stem: str) -> str:
    for chain, rule in CHAIN_RULES:
        if rule.search(stem):
            return chain
    return "singleton"


def load_nodes(memory_dir: Path) -> list[Node]:
    nodes: list[Node] = []
    for md in sorted(memory_dir.glob("*.md")):
        if md.name in ("MEMORY.md", "SCHEMA.md"):
            continue
        text = md.read_text(encoding="utf-8")
        fm, body = parse_frontmatter(text)
        nodes.append(
            Node(
                src=md,
                name=md.stem,
                frontmatter=fm,
                body=body,
                chain=classify_chain(md.stem),
            )
        )
    per_chain: dict[str, int] = {}
    for n in sorted(nodes, key=lambda x: (x.chain, x.name)):
        per_chain[n.chain] = per_chain.get(n.chain, 0) + 1
        n.ordinal = per_chain[n.chain]
        n.address = f"A-{n.chain}-{n.ordinal:02d}"
    return nodes


def _fmt(v) -> str:
    if isinstance(v, list):
        return "[" + ", ".join(str(x) for x in v) + "]"
    return str(v)


def emit_node(n: Node, out_root: Path) -> None:
    out = out_root / "nodes" / f"{n.name}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    fm = dict(n.frontmatter)
    fm["address"] = n.address
    fm["chains"] = [n.chain] if n.chain != "singleton" else []
    fm.setdefault("last_access", date.today().isoformat())
    fm.setdefault("access_count", 0)
    fm.setdefault("relevance", 0.65)
    fm.setdefault("tier", "warm")

    key_order = [
        "name", "description", "type", "address", "chains",
        "last_access", "access_count", "relevance", "tier",
    ]
    lines = ["---"]
    seen = set()
    for k in key_order:
        if k in fm:
            lines.append(f"{k}: {_fmt(fm[k])}")
            seen.add(k)
    for k, v in fm.items():
        if k in seen:
            continue
        lines.append(f"{k}: {_fmt(v)}")
    lines.append("---")
    lines.append("")
    lines.append(n.body.rstrip() + "\n")
    out.write_text("\n".join(lines), encoding="utf-8")


def emit_chains(nodes: list[Node],
                out_root: Path) -> dict[str, list[Node]]:
    chains: dict[str, list[Node]] = {}
    for n in nodes:
        chains.setdefault(n.chain, []).append(n)

    chain_dir = out_root / "chains"
    chain_dir.mkdir(parents=True, exist_ok=True)
    for name, members in chains.items():
        if name == "singleton":
            continue
        payload = {
            "chain_id": name,
            "head_address": members[0].address,
            "tail_address": members[-1].address,
            "members": [
                {
                    "addr": m.address,
                    "file": f"nodes/{m.name}.md",
                    "tier": m.frontmatter.get("tier", "warm"),
                }
                for m in members
            ],
            "total_relevance": round(
                sum(float(m.frontmatter.get("relevance", 0.65))
                    for m in members), 3),
            "last_traversal": date.today().isoformat(),
            "compressed": False,
        }
        (chain_dir / f"{name}.json").write_text(
            json.dumps(payload, indent=2) + "\n", encoding="utf-8"
        )
    return chains


def emit_memory_md(chains: dict[str, list[Node]],
                   out_root: Path) -> None:
    lines = ["# Memory — Side Manifest (session entry)", ""]
    lines.append("## Active Chains")
    for name, members in sorted(chains.items(),
                                key=lambda kv: (-len(kv[1]), kv[0])):
        if name == "singleton":
            continue
        tier_sample = members[0].frontmatter.get("tier", "warm")
        lines.append(
            f"- [{name.replace('_', ' ').title()}](chains/{name}.json) "
            f"— {len(members)} nodes, {tier_sample}"
        )
    lines.append("")

    singletons = chains.get("singleton", [])
    if singletons:
        lines.append("## Hot Singletons (no chain)")
        for n in sorted(singletons, key=lambda x: x.name):
            desc = n.frontmatter.get("description", "")
            short = (desc[:80].rsplit(" ", 1)[0]
                     if len(desc) > 80 else desc)
            lines.append(f"- [{n.name}](nodes/{n.name}.md) — {short}")
        lines.append("")

    lines.append("## Quick-Read Chain Heads")
    for name, members in sorted(chains.items(), key=lambda kv: kv[0]):
        if name == "singleton" or not members:
            continue
        head = members[0]
        lines.append(f"- {name}: `nodes/{head.name}.md`")
    lines.append("")
    lines.append("---")
    lines.append(
        f"_Migrated from flat layout on {date.today().isoformat()} "
        f"by memory_migrate.py._"
    )
    (out_root / "MEMORY.md").write_text("\n".join(lines), encoding="utf-8")


def copy_schema(out_root: Path, schema_src: Path | None) -> None:
    if schema_src and schema_src.exists():
        shutil.copyfile(schema_src, out_root / "SCHEMA.md")


def migrate(memory_dir: Path,
            schema_src: Path | None = None) -> dict:
    staging = _staging(memory_dir)
    if staging.exists():
        shutil.rmtree(staging)
    staging.mkdir(parents=True)
    nodes = load_nodes(memory_dir)
    for n in nodes:
        emit_node(n, staging)
    chains = emit_chains(nodes, staging)
    emit_memory_md(chains, staging)
    copy_schema(staging, schema_src)

    (staging / "manifests").mkdir(parents=True, exist_ok=True)

    return {
        "nodes": len(nodes),
        "chains": sorted(c for c in chains if c != "singleton"),
        "singletons": len(chains.get("singleton", [])),
        "staging": staging,
    }


def apply_staging(memory_dir: Path) -> Path:
    staging = _staging(memory_dir)
    if not staging.exists():
        sys.exit("no staging tree — run without --apply first")
    backup = memory_dir.parent / "memory.flat.bak"
    if backup.exists():
        sys.exit(f"backup already exists at {backup} — "
                 f"remove it manually first")

    backup.mkdir()
    for md in memory_dir.glob("*.md"):
        shutil.move(str(md), backup / md.name)
    for item in staging.iterdir():
        shutil.move(str(item), memory_dir / item.name)
    staging.rmdir()
    return backup
