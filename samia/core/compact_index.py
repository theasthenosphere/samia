"""samia.core.compact_index — regenerate MEMORY.md from live state.

Carved from memory_index_compact.py. Per design doc §1.3, the daemon's
`memory_md_regen` job runs this debounced 60s after any node/chain write.

MEMORY.md is the only memory file auto-loaded into every session's context,
so it is the agent's single point of awareness about persisted state. If it
drifts from the actual filesystem, the agent "forgets" things — proposes
rebuilding what already exists, cites nonexistent nodes, duplicates work.

Public API:
  build_index(memory_dir)              → str  (the full MEMORY.md content)
  regenerate(memory_dir, dry=False)    → tuple[str, Path]  (content, path written)

Determinism: same input produces same output. Safe to invoke from SessionStart
hook and PostToolUse hook on memory-file writes.

Output invariant: ≤MAX_LINES (200) — context budget guard.

Acceptance: byte-identical to pre-refactor memory_index_compact output on the
same memory tree.
"""

from __future__ import annotations
import json
import re
from pathlib import Path

from . import frontmatter as _fm

MAX_LINES = 200
_TIER_ORDER = {"hot": 0, "warm": 1, "cold": 2, "frozen": 3, "": 4, "unknown": 4}


def _parse_fm_dict(text: str) -> dict:
    parsed, _ = _fm.parse(text)
    if parsed is None:
        return {}
    return parsed[0]


def _tool_first_line(py_path: Path) -> str:
    try:
        text = py_path.read_text()
    except Exception:
        return ""
    m = re.search(r'"""(.+?)"""', text, re.DOTALL)
    if not m:
        return ""
    return m.group(1).strip().split("\n", 1)[0].strip()


def _chain_heat(manifest: dict) -> str:
    """Classify chain tier by its member tiers."""
    tiers = [m.get("tier", "warm") for m in manifest.get("members", [])]
    if any(t == "hot" for t in tiers):
        return "hot"
    if all(t in ("frozen", "cold") for t in tiers):
        return "cold"
    return "warm"


def _build_chains_section(chains_dir: Path) -> list[str]:
    if not chains_dir.exists():
        return ["## Active Chains", "_(no chains/ directory)_", ""]
    rows: list[tuple[str, str, int, str]] = []
    for cj in sorted(chains_dir.glob("*.json")):
        try:
            manifest = json.loads(cj.read_text())
        except Exception:
            continue
        name = manifest.get("chain_id", cj.stem)
        heat = _chain_heat(manifest)
        count = len(manifest.get("members", []))
        pretty = name.replace("_", " ").title()
        rows.append((pretty, cj.name, count, heat))
    rows.sort(key=lambda r: (_TIER_ORDER.get(r[3], 9), r[0]))
    out = [f"## Active Chains ({len(rows)})"]
    for pretty, fn, count, heat in rows:
        out.append(f"- [{pretty}](chains/{fn}) — {count} nodes, {heat}")
    out.append("")
    return out


def _build_quickread_section(chains_dir: Path, nodes_dir: Path) -> list[str]:
    """Hot + highest-relevance nodes per chain, as quick-jump entries."""
    if not chains_dir.exists() or not nodes_dir.exists():
        return ["## Quick-Read Chain Heads", "_(chains or nodes missing)_", ""]
    head_per_chain: dict[str, list[str]] = {}
    for cj in sorted(chains_dir.glob("*.json")):
        try:
            manifest = json.loads(cj.read_text())
        except Exception:
            continue
        chain_id = manifest.get("chain_id", cj.stem)
        members = manifest.get("members", [])
        members_ranked = sorted(
            members,
            key=lambda m: _TIER_ORDER.get(m.get("tier", "warm"), 9),
        )[:2]
        entries = []
        for m in members_ranked:
            fn = m.get("file", "").split("/")[-1]
            if fn:
                entries.append(fn)
        if entries:
            head_per_chain[chain_id] = entries

    out = ["## Quick-Read Chain Heads"]
    for chain_id in sorted(head_per_chain):
        files = head_per_chain[chain_id]
        files_fmt = ", ".join(f"`nodes/{f}`" for f in files)
        out.append(f"- {chain_id}: {files_fmt}")
    out.append("")

    chain_members: set[str] = set()
    for cj in chains_dir.glob("*.json"):
        try:
            manifest = json.loads(cj.read_text())
        except Exception:
            continue
        for m in manifest.get("members", []):
            chain_members.add(m.get("file", "").split("/")[-1])
    singletons: list[tuple[str, str]] = []
    for md in nodes_dir.glob("*.md"):
        if md.name in chain_members:
            continue
        fm = _parse_fm_dict(md.read_text())
        tier = fm.get("tier", "")
        name = fm.get("name", md.stem.replace("_", " ").title())
        ftype = fm.get("type", "")
        if tier == "hot":
            singletons.append((name, md.name))
        elif tier in ("", "warm") and ftype in ("user", "feedback", "project", "reference"):
            singletons.append((name, md.name))
    if singletons:
        out.append("## Hot Singletons")
        for name, fn in sorted(singletons):
            out.append(f"- [{name}](nodes/{fn})")
        out.append("")
    return out


def _build_candidates_section(nodes_dir: Path, candidates_path: Path) -> list[str]:
    """Surface merge candidates and perception digests at the TOP of MEMORY.md
    so the agent sees pending maintenance at session start.
    """
    out: list[str] = []

    if candidates_path.exists():
        try:
            payload = json.loads(candidates_path.read_text())
            cands = payload.get("candidates", [])
        except Exception:
            cands = []
        if cands:
            out.append("## Consolidation Candidates")
            out.append(
                "_Surfaced by `memory_consolidation_detector.py`. "
                "Review and run `memory_ia.py merge <a> <b>` if duplicative._"
            )
            for c in cands[:5]:
                a_name = c["a_file"].split("/")[-1].replace(".md", "")
                b_name = c["b_file"].split("/")[-1].replace(".md", "")
                out.append(
                    f"- chain=**{c['chain']}** sim={c['similarity']:.2f} — "
                    f"`{a_name}` ↔ `{b_name}`"
                )
            out.append("")

    if nodes_dir.exists():
        digests = sorted(nodes_dir.glob("perception_digest_*.md"), reverse=True)
        if digests:
            out.append("## Recent Perception Digests")
            for p in digests[:3]:
                fm = _parse_fm_dict(p.read_text())
                desc = fm.get("description", "")
                out.append(f"- [{p.stem}](nodes/{p.name}) — {desc[:100]}")
            out.append("")

    return out


def _build_runtime_section(tools_dir: Path) -> list[str]:
    """The anti-forgetfulness surface: every time the agent loads MEMORY.md,
    it sees the runtime tools that exist and what each does."""
    if not tools_dir.exists():
        return []
    tools: list[tuple[str, str]] = []
    for py in sorted(tools_dir.glob("*.py")):
        if py.name.startswith("_"):
            continue
        tools.append((py.name, _tool_first_line(py) or "(no docstring)"))
    if not tools:
        return []
    out = ["## Memory Runtime (tools/)"]
    out.append("_The runtime exists. Use these before proposing to rebuild them._")
    for name, doc in tools:
        clean = doc.replace(f"{name} —", "").replace(f"{name}:", "").strip()
        out.append(f"- **`tools/{name}`** — {clean[:110]}")
    out.append("")
    return out


def build_index(memory_dir: Path) -> str:
    """Render full MEMORY.md content from current state of memory_dir.

    memory_dir layout:
      memory_dir/nodes/*.md
      memory_dir/chains/*.json
      memory_dir/tools/*.py
      memory_dir/.consolidation_candidates.json (optional)
    """
    nodes = memory_dir / "nodes"
    chains = memory_dir / "chains"
    tools = memory_dir / "tools"
    candidates = memory_dir / ".consolidation_candidates.json"

    lines = [
        "# Memory — Side Manifest (session entry)",
        "",
        "_Auto-generated by `tools/memory_index_compact.py`. Edit the source "
        "(chain manifests, node frontmatter, tool docstrings) to change content here._",
        "",
    ]
    lines += _build_candidates_section(nodes, candidates)
    lines += _build_runtime_section(tools)
    lines += _build_chains_section(chains)
    lines += _build_quickread_section(chains, nodes)
    if len(lines) > MAX_LINES:
        lines = lines[: MAX_LINES - 2] + [
            "",
            "_(truncated — grow fewer chains or prune cold nodes to restore full view)_",
        ]
    return "\n".join(lines) + "\n"


def regenerate(memory_dir: Path, dry: bool = False) -> tuple[str, Path]:
    """Rebuild MEMORY.md and (unless dry) write it to memory_dir/MEMORY.md.

    Returns (content, target_path).
    """
    content = build_index(memory_dir)
    target = memory_dir / "MEMORY.md"
    if not dry:
        target.write_text(content, encoding="utf-8")
    return content, target
