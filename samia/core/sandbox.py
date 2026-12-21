"""samia.core.sandbox — capture big stdout to a memory node.

Carved from cc_sandbox.py. The library plane carries all logic so the
daemon can call summarize(memory_dir, output, command) directly without
spawning a subprocess.

Behavior:
  - Output ≤ threshold bytes: pass through (caller prints stdout).
  - Output > threshold: write full text to nodes/sandbox_<ts>_<hash>.md
    (chain: tool_outputs); return either head/tail summary or top-k
    BM25-lite ranked lines if intent given. Caller prints summary.

Public API (parameterized on memory_dir):
  summarize(memory_dir, full_output, command, *, intent=None,
            threshold=5000, head=20, tail=10, top_k=30,
            name=None, returncode=0) → dict
      {"sandboxed": bool, "node_path": Path | None, "name": str | None,
       "n_bytes": int, "n_lines": int, "summary_text": str,
       "header_lines": list[str]}
  write_node(memory_dir, name, full_output, command, intent) → Path

Helpers (re-exported):
  tokens(s) → list[str]
  bm25_lite_rank(intent, lines, top_k=30) → list[tuple]
  render_summary(lines, n_head, n_tail) → str

Acceptance: byte-identical to pre-refactor cc_sandbox.py CLI behavior
on the same input (modulo timestamp+hash in the node name).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import math
import re
from pathlib import Path

from . import frontmatter as _fm

STOPWORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "to", "of", "in", "on",
    "at", "for", "with", "by", "from", "as", "and", "or", "but", "if", "this",
    "that", "it", "its", "i", "you", "we", "they", "he", "she", "do", "does",
    "did", "have", "has", "had", "will", "would", "should", "could", "can",
    "may", "might", "not", "no", "yes", "what", "when", "where", "which",
    "who", "how", "why", "there", "here", "all", "any", "some", "one", "two",
}

TOKEN_RE = re.compile(r"[A-Za-z0-9_]+")


def _nodes_dir(memory_dir: Path) -> Path:
    return memory_dir / "nodes"


def tokens(s: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(s)
            if len(t) > 1 and t.lower() not in STOPWORDS]


def bm25_lite_rank(intent: str, lines: list[str],
                   top_k: int = 30) -> list[tuple[int, str, float]]:
    q = tokens(intent)
    if not q:
        return []
    n = len(lines)
    df: dict[str, int] = {}
    line_toks: list[set[str]] = []
    for ln in lines:
        ts = set(tokens(ln))
        line_toks.append(ts)
        for t in ts & set(q):
            df[t] = df.get(t, 0) + 1
    scored: list[tuple[int, str, float]] = []
    for i, ts in enumerate(line_toks):
        score = 0.0
        for t in q:
            if t in ts:
                idf = math.log((n + 1) / (df.get(t, 0) + 1)) + 1.0
                score += idf
        if score > 0:
            scored.append((i, lines[i], score))
    scored.sort(key=lambda x: x[2], reverse=True)
    return scored[:top_k]


def render_summary(lines: list[str], n_head: int, n_tail: int) -> str:
    if len(lines) <= n_head + n_tail:
        return "\n".join(lines)
    head = "\n".join(lines[:n_head])
    tail = "\n".join(lines[-n_tail:])
    return (f"{head}\n... ({len(lines) - n_head - n_tail} lines elided) "
            f"...\n{tail}")


def _sanitize_description(command: str, intent: str | None) -> str:
    """Single-line FM-safe description. Collapses any whitespace
    (including newlines from multi-line commands) into single spaces so
    the description never bleeds across frontmatter lines."""
    cmd_oneline = " ".join(command.split())
    bits = [f"command: {cmd_oneline[:80]}"]
    if intent:
        intent_oneline = " ".join(intent.split())
        bits.append(f"intent: {intent_oneline[:80]}")
    return " | ".join(bits)


def write_node(memory_dir: Path, name: str, full_output: str,
               command: str, intent: str | None,
               runtime: str | None = None) -> Path:
    from .runtime_tag import resolve_runtime_tag
    runtime = resolve_runtime_tag(runtime)
    today = dt.date.today().isoformat()
    description = _sanitize_description(command, intent)

    body = (
        f"# Sandboxed tool output\n\n"
        f"**Command:** `{command}`\n\n"
        f"**Captured:** {dt.datetime.now(dt.timezone.utc).isoformat()}\n\n"
        f"**Size:** {len(full_output):,} bytes, "
        f"{full_output.count(chr(10)) + 1:,} lines\n\n"
        f"**Intent:** {intent or '(none)'}\n\n"
        f"---\n\n"
        f"```\n{full_output}\n```\n"
    )
    fm = {
        "name": name,
        "description": description,
        "type": "project",
        "chains": ["tool_outputs"],
        "valid_from": today,
        "runtime": runtime,
    }
    order = ["name", "description", "type", "chains", "valid_from", "runtime"]
    nd = _nodes_dir(memory_dir)
    nd.mkdir(parents=True, exist_ok=True)
    path = nd / f"{name}.md"
    _fm.write_node(path, fm, order, body)
    return path


def summarize(memory_dir: Path, full_output: str, command: str, *,
              intent: str | None = None, threshold: int = 5000,
              head: int = 20, tail: int = 10, top_k: int = 30,
              name: str | None = None,
              runtime: str = "main") -> dict:
    n_bytes = len(full_output.encode("utf-8"))
    if n_bytes <= threshold:
        return {
            "sandboxed": False, "node_path": None, "name": None,
            "n_bytes": n_bytes, "n_lines": full_output.count("\n"),
            "summary_text": full_output, "header_lines": [],
        }

    ts = dt.datetime.now(dt.timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    h = hashlib.sha1(full_output.encode("utf-8", "replace")).hexdigest()[:8]
    node_name = name or f"sandbox_{ts}_{h}"
    node_path = write_node(memory_dir, node_name, full_output, command, intent,
                           runtime=runtime)

    lines = full_output.splitlines()
    header_lines = [
        f"[cc_sandbox] full output ({n_bytes:,} bytes, "
        f"{len(lines):,} lines) → {node_path}",
        f"[cc_sandbox] node id: {node_name}    chain: tool_outputs",
        f"[cc_sandbox] read full via Read or memory_read_node('{node_name}')",
    ]

    if intent:
        ranked = bm25_lite_rank(intent, lines, top_k=top_k)
        if not ranked:
            body = (
                f"[cc_sandbox] intent={intent!r} matched 0 lines; "
                f"showing head/tail\n"
                + render_summary(lines, head, tail)
            )
        else:
            ranked_lines = [
                f"[cc_sandbox] top {len(ranked)} lines matching "
                f"intent={intent!r}:"
            ]
            for idx, line, score in ranked:
                ranked_lines.append(f"  L{idx + 1}  ({score:.2f})  {line}")
            body = "\n".join(ranked_lines)
    else:
        body = render_summary(lines, head, tail)

    return {
        "sandboxed": True, "node_path": node_path, "name": node_name,
        "n_bytes": n_bytes, "n_lines": len(lines),
        "summary_text": body, "header_lines": header_lines,
    }
