"""samia.core.compact_snapshot — PreCompact snapshot builder.

Carved from build_compact_snapshot.py. The library plane carries all
logic so the daemon can call write_snapshot(memory_dir, ...) directly
without going through the stdin/stdout PreCompact hook protocol.

Reads a transcript JSONL and writes a ≤4KB priority-tiered markdown
snapshot. Captures (in priority order):
    1. Last 3 user messages
    2. Last 5 tool calls
    3. Files touched (Edit/Write paths, dedup, recency-ordered)
    4. Active plan content (last ExitPlanMode)
    5. Last error (most recent failed tool result)

Public API (parameterized on memory_dir where applicable):
  build_snapshot(transcript_path, session_id) → str
  write_snapshot(memory_dir, transcript_path, session_id) → Path
  update_memory_index_pointer(memory_dir) → None

Helpers (re-exported for backward compat):
  read_transcript, extract_user_messages, extract_tool_calls,
  extract_files_touched, extract_last_plan, extract_last_error,
  truncate

Acceptance: byte-identical to pre-refactor build_compact_snapshot.py
CLI behavior on the same transcript (modulo the timestamp line).
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

MAX_BYTES = 4096
USER_MSG_LIMIT = 3
TOOL_CALL_LIMIT = 5
FILES_LIMIT = 12


def _resume_path(memory_dir: Path, session_id: str | None = None) -> Path:
    # Session-keyed so concurrent Claude sessions don't clobber / cross-read
    # each other's resume snapshot. Before 2026-06-02 this was a single shared
    # file (COMPACT_RESUME.md): a parallel session's SessionStart would surface
    # whatever the LAST session to compact had written — the cross-session
    # "task bleed" the operator observed. The genuinely-shared memory layer
    # (MEMORY.md, offload nodes) is unaffected; only the per-session recovery
    # snapshot is isolated. Legacy shared name kept as a fallback when no
    # session_id is available (should not happen via the hook protocol).
    if session_id:
        return memory_dir / f"COMPACT_RESUME_{session_id[:8]}.md"
    return memory_dir / "COMPACT_RESUME.md"


def _index_path(memory_dir: Path) -> Path:
    return memory_dir / "MEMORY.md"


def read_transcript(path: Path) -> list[dict]:
    out = []
    if not path.exists():
        return out
    with path.open() as f:
        for line in f:
            line = line.strip()
            if not line:
                continue
            try:
                out.append(json.loads(line))
            except Exception:
                continue
    return out


def extract_user_messages(rows: list[dict], n: int) -> list[str]:
    msgs = []
    for r in rows:
        if r.get("type") != "user":
            continue
        msg = r.get("message", {})
        if msg.get("role") != "user":
            continue
        c = msg.get("content")
        if isinstance(c, str):
            text = c
        elif isinstance(c, list):
            parts = []
            for blk in c:
                if isinstance(blk, dict) and blk.get("type") == "text":
                    parts.append(blk.get("text", ""))
                elif isinstance(blk, dict) and blk.get("type") == "tool_result":
                    continue
            text = "\n".join(parts).strip()
        else:
            text = ""
        if not text or text.startswith("<"):
            continue
        msgs.append(text)
    return msgs[-n:]


def extract_tool_calls(rows: list[dict]) -> list[tuple[str, str]]:
    out = []
    for r in rows:
        if r.get("type") != "assistant":
            continue
        msg = r.get("message", {})
        c = msg.get("content")
        if not isinstance(c, list):
            continue
        for blk in c:
            if isinstance(blk, dict) and blk.get("type") == "tool_use":
                tname = blk.get("name", "?")
                inp = blk.get("input", {}) or {}
                summary = ""
                for key in ("file_path", "command", "pattern", "url",
                            "description", "prompt"):
                    if key in inp and isinstance(inp[key], str):
                        summary = inp[key][:100]
                        break
                out.append((tname, summary))
    return out


def extract_files_touched(rows: list[dict]) -> list[str]:
    seen: dict[str, int] = {}
    order = 0
    for r in rows:
        if r.get("type") != "assistant":
            continue
        msg = r.get("message", {})
        c = msg.get("content")
        if not isinstance(c, list):
            continue
        for blk in c:
            if not isinstance(blk, dict):
                continue
            if blk.get("type") != "tool_use":
                continue
            if blk.get("name") not in ("Edit", "Write", "NotebookEdit"):
                continue
            fp = (blk.get("input") or {}).get("file_path")
            if isinstance(fp, str):
                seen[fp] = order
                order += 1
    paths = sorted(seen.keys(), key=lambda p: -seen[p])
    return paths


def extract_last_plan(rows: list[dict]) -> str | None:
    last = None
    for r in rows:
        if r.get("type") != "assistant":
            continue
        msg = r.get("message", {})
        c = msg.get("content")
        if not isinstance(c, list):
            continue
        for blk in c:
            if isinstance(blk, dict) and blk.get("type") == "tool_use" \
                    and blk.get("name") == "ExitPlanMode":
                inp = blk.get("input") or {}
                p = inp.get("plan")
                if isinstance(p, str):
                    last = p
    return last


def extract_last_error(rows: list[dict]) -> str | None:
    for r in reversed(rows):
        if r.get("type") != "user":
            continue
        msg = r.get("message", {})
        c = msg.get("content")
        if not isinstance(c, list):
            continue
        for blk in c:
            if isinstance(blk, dict) and blk.get("type") == "tool_result" \
                    and blk.get("is_error"):
                content = blk.get("content")
                if isinstance(content, str):
                    return content[:300]
                if isinstance(content, list):
                    for cb in content:
                        if isinstance(cb, dict) and cb.get("type") == "text":
                            return cb.get("text", "")[:300]
    return None


def truncate(s: str, n: int) -> str:
    if len(s) <= n:
        return s
    return s[: n - 3] + "..."


def build_snapshot(transcript_path: Path, session_id: str) -> str:
    # Coerce a null/empty session_id (fix 2026-06-02): the hook protocol can
    # deliver {"session_id": null} -> None, which crashed `session_id[:8]` below
    # with TypeError and, via _resume_path, fell back to the SHARED file
    # (reintroducing the cross-session bleed). 'unknown' keeps it session-keyed.
    session_id = session_id or "unknown"
    rows = read_transcript(transcript_path)
    user_msgs = extract_user_messages(rows, USER_MSG_LIMIT)
    tool_calls = extract_tool_calls(rows)[-TOOL_CALL_LIMIT:]
    files = extract_files_touched(rows)[:FILES_LIMIT]
    plan = extract_last_plan(rows)
    err = extract_last_error(rows)

    out = [
        f"# COMPACT_RESUME — session {session_id[:8]}",
        f"_Written by PreCompact hook at "
        f"{dt.datetime.now(dt.timezone.utc).isoformat()}._",
        "",
        "## Last user messages (most recent last)",
    ]
    if user_msgs:
        for i, m in enumerate(user_msgs):
            out.append(f"{i + 1}. {truncate(m.replace(chr(10), ' '), 280)}")
    else:
        out.append("_(none)_")
    out.append("")

    out.append("## Recent tool trajectory")
    if tool_calls:
        for tname, summary in tool_calls:
            out.append(f"- **{tname}**: {truncate(summary, 100)}")
    else:
        out.append("_(none)_")
    out.append("")

    out.append("## Files touched this session")
    if files:
        for fp in files:
            out.append(f"- `{fp}`")
    else:
        out.append("_(none)_")
    out.append("")

    if plan:
        out.append("## Active plan (last ExitPlanMode)")
        out.append(truncate(plan, 600))
        out.append("")

    if err:
        out.append("## Last tool error")
        out.append(f"```\n{truncate(err, 280)}\n```")
        out.append("")

    text = "\n".join(out)
    if len(text.encode()) > MAX_BYTES:
        text = text[: MAX_BYTES - 50] + "\n\n_[truncated]_\n"
    return text


def update_memory_index_pointer(memory_dir: Path) -> None:
    mpath = _index_path(memory_dir)
    if not mpath.exists():
        return
    text = mpath.read_text()
    pointer = ("\n## Compact Recovery\n"
               "_Auto-written by PreCompact hook; auto-surfaced by SessionStart._\n"
               "- This session's resume snapshot is session-keyed: "
               "`COMPACT_RESUME_<session_id[:8]>.md` (last user msgs, active "
               "tool trajectory, files touched, in-progress plan/error). The "
               "SessionStart hook cats THIS session's file only — concurrent "
               "sessions no longer cross-read each other's resume state.\n")
    if "## Compact Recovery" in text:
        return
    mpath.write_text(text.rstrip() + "\n" + pointer)


def write_snapshot(memory_dir: Path, transcript_path: Path,
                   session_id: str) -> Path:
    session_id = session_id or "unknown"  # null/empty -> session-keyed 'unknown', never the shared file (fix 2026-06-02)
    snap = build_snapshot(transcript_path, session_id)
    rp = _resume_path(memory_dir, session_id)
    rp.write_text(snap)
    update_memory_index_pointer(memory_dir)
    return rp
