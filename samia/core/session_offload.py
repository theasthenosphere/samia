"""samia.core.session_offload — proactive sliding-window context offload.

Carved from memory_session_offload.py. The library plane carries all
logic so the PostToolUse hook (currently invoked via subprocess) can
become a direct in-process call once the daemon is running.

Reads the live transcript and, if the conversation has crossed a size
threshold since the last offload, distills the OLDEST portion of
so-far-not-offloaded turns into a dated memory node, then advances the
offload pointer. The native compaction still happens, but by that time
the early portion of context has already been externalized to memory
and is recoverable via memory_search.

State: per-session marker file at
    <memory_dir>/.session_offload/<session_id>.json
    {
      "last_offload_byte": <int>,        # transcript byte offset
      "blocks_written": <int>,
      "last_offload_at": <iso-ts>
    }

Offload trigger:
    transcript_bytes >= MIN_BYTES_FOR_OFFLOAD       (50 KB)
    AND transcript_bytes - last_offload_byte >= BLOCK_BYTES   (30 KB)

Public API (parameterized on memory_dir):
  offload(memory_dir, transcript_path, session_id) → dict
      {"wrote": str|None, "block_n": int, "transcript_bytes": int,
       "skipped": str|None}

Acceptance: byte-identical to pre-refactor memory_session_offload CLI
behavior on the same memory tree (design doc §8.1).
"""

from __future__ import annotations

import datetime as dt
import json
from pathlib import Path

MIN_BYTES_FOR_OFFLOAD = 50_000      # don't bother for short sessions
BLOCK_BYTES = 30_000                # offload every ~30KB of new transcript
USER_MSG_TRUNC = 320
TOOL_LINE_TRUNC = 100
MAX_USER_MSGS = 6
MAX_TOOL_LINES = 25
MAX_FILES = 20


def _nodes(memory_dir: Path) -> Path:
    return memory_dir / "nodes"


def _state_dir(memory_dir: Path) -> Path:
    return memory_dir / ".session_offload"


def _log_path(memory_dir: Path) -> Path:
    return memory_dir / ".hooks.log"


def _ts() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def _log(memory_dir: Path, msg: str) -> None:
    try:
        with _log_path(memory_dir).open("a") as f:
            f.write(f"[{_ts()}] offload: {msg}\n")
    except Exception:
        pass


def _read_state(memory_dir: Path, session_id: str) -> dict:
    p = _state_dir(memory_dir) / f"{session_id}.json"
    if not p.exists():
        return {"last_offload_byte": 0, "blocks_written": 0,
                "last_offload_at": None}
    try:
        return json.loads(p.read_text())
    except Exception:
        return {"last_offload_byte": 0, "blocks_written": 0,
                "last_offload_at": None}


def _write_state(memory_dir: Path, session_id: str, state: dict) -> None:
    sd = _state_dir(memory_dir)
    sd.mkdir(parents=True, exist_ok=True)
    (sd / f"{session_id}.json").write_text(json.dumps(state, indent=2))


def _read_transcript_lines(path: Path, start: int = 0,
                           end: int | None = None) -> list[dict]:
    """Parse rows in [start, end]. Skip malformed. Tolerates seek into a
    line-mid: the first partial line after seek() is dropped."""
    out: list[dict] = []
    if not path.exists():
        return out
    with path.open("rb") as f:
        if start > 0:
            f.seek(start)
            f.readline()  # drop partial first line
        pos = f.tell()
        for raw in f:
            pos += len(raw)
            if end is not None and pos > end:
                break
            try:
                row = json.loads(raw.decode("utf-8", errors="replace"))
            except Exception:
                continue
            out.append(row)
    return out


def _truncate(s: str, n: int) -> str:
    if len(s) <= n:
        return s
    return s[: n - 3] + "..."


def _extract_user_text(row: dict) -> str:
    if row.get("type") != "user":
        return ""
    msg = row.get("message", {})
    if msg.get("role") != "user":
        return ""
    c = msg.get("content")
    if isinstance(c, str):
        return c
    if isinstance(c, list):
        parts = []
        for blk in c:
            if isinstance(blk, dict) and blk.get("type") == "text":
                parts.append(blk.get("text", ""))
        return "\n".join(parts).strip()
    return ""


def _extract_assistant_calls(row: dict) -> list[tuple[str, str]]:
    if row.get("type") != "assistant":
        return []
    msg = row.get("message", {})
    c = msg.get("content")
    if not isinstance(c, list):
        return []
    out = []
    for blk in c:
        if isinstance(blk, dict) and blk.get("type") == "tool_use":
            tname = blk.get("name", "?")
            inp = blk.get("input", {}) or {}
            summary = ""
            for key in ("file_path", "command", "pattern", "url",
                        "description", "prompt"):
                if key in inp and isinstance(inp[key], str):
                    summary = inp[key]
                    break
            out.append((tname, summary))
    return out


def _extract_files(row: dict) -> list[str]:
    if row.get("type") != "assistant":
        return []
    msg = row.get("message", {})
    c = msg.get("content")
    if not isinstance(c, list):
        return []
    files = []
    for blk in c:
        if not isinstance(blk, dict) or blk.get("type") != "tool_use":
            continue
        if blk.get("name") not in ("Edit", "Write", "NotebookEdit"):
            continue
        fp = (blk.get("input") or {}).get("file_path")
        if isinstance(fp, str):
            files.append(fp)
    return files


def _extract_errors(row: dict) -> list[str]:
    if row.get("type") != "user":
        return []
    msg = row.get("message", {})
    c = msg.get("content")
    if not isinstance(c, list):
        return []
    errs = []
    for blk in c:
        if (isinstance(blk, dict) and blk.get("type") == "tool_result"
                and blk.get("is_error")):
            content = blk.get("content")
            if isinstance(content, str):
                errs.append(content[:240])
            elif isinstance(content, list):
                for cb in content:
                    if isinstance(cb, dict) and cb.get("type") == "text":
                        errs.append(cb.get("text", "")[:240])
    return errs


def _build_block(rows: list[dict], session_id: str, block_n: int,
                 byte_start: int, byte_end: int,
                 runtime: str = "main",
                 written_at: float | None = None,
                 episode_seq: int | None = None) -> str:
    user_msgs: list[str] = []
    tool_lines: list[tuple[str, str]] = []
    files_touched: list[str] = []
    errors: list[str] = []

    for row in rows:
        u = _extract_user_text(row)
        if u and not u.startswith("<"):
            user_msgs.append(u)
        tool_lines.extend(_extract_assistant_calls(row))
        files_touched.extend(_extract_files(row))
        errors.extend(_extract_errors(row))

    seen = set()
    deduped = []
    for fp in reversed(files_touched):
        if fp not in seen:
            seen.add(fp)
            deduped.append(fp)
    files_touched = list(reversed(deduped))

    user_msgs = user_msgs[-MAX_USER_MSGS:]
    tool_lines = tool_lines[-MAX_TOOL_LINES:]
    files_touched = files_touched[-MAX_FILES:]
    errors = errors[-3:]

    short_id = session_id[:8]
    name = f"Session {short_id} offload block {block_n}"
    desc = (f"Distilled session-{short_id} context "
            f"bytes {byte_start}–{byte_end} (block {block_n}). "
            f"{len(user_msgs)} user msgs, {len(tool_lines)} tool calls, "
            f"{len(files_touched)} files touched, {len(errors)} errors.")
    fm = (
        "---\n"
        f"name: {name}\n"
        f"description: {desc}\n"
        "type: session_offload\n"
        "tier: warm\n"
        f"runtime: {runtime}\n"
        "chains: [session_offload]\n"
        f"valid_from: {dt.date.today().isoformat()}\n"
        "valid_to: null\n"
        f"originSessionId: {session_id}\n"
    )
    # FEAT-2026-06-11 temporal-recall substrate-completion — stamp written_at +
    # episode_seq on the DOMINANT live write path (session-offload is ~2,819 of the
    # corpus's nodes; P0 wired only memory_write_node + the dormant fact_extractor,
    # so 0% of offload nodes carried the substrate). Minted by the caller via
    # temporal_substrate.write_time_fields and threaded in here so the two fields land
    # in this node's frontmatter. ADDITIVE / FAIL-SOFT: when the caller passes None
    # (a substrate hiccup), the two lines are simply omitted — the block is otherwise
    # byte-identical to the pre-substrate output, so flag-off recall is unaffected.
    if written_at is not None:
        fm += f"written_at: {written_at!r}\n"
    if episode_seq is not None:
        fm += f"episode_seq: {episode_seq}\n"
    fm += "---\n\n"

    body = [
        f"# Session {short_id} offload block {block_n}",
        f"_Window: byte {byte_start}–{byte_end}. Written {_ts()}._",
        "",
        "## User messages in this window",
    ]
    if user_msgs:
        for i, m in enumerate(user_msgs, 1):
            body.append(
                f"{i}. {_truncate(m.replace(chr(10), ' '), USER_MSG_TRUNC)}")
    else:
        body.append("_(none in this window)_")
    body.append("")

    body.append("## Tool trajectory")
    if tool_lines:
        for tname, summary in tool_lines:
            body.append(
                f"- **{tname}** — {_truncate(summary, TOOL_LINE_TRUNC)}")
    else:
        body.append("_(none)_")
    body.append("")

    body.append("## Files touched")
    if files_touched:
        for fp in files_touched:
            body.append(f"- `{fp}`")
    else:
        body.append("_(none)_")
    body.append("")

    if errors:
        body.append("## Errors in this window")
        for e in errors:
            body.append(f"- `{_truncate(e, 200)}`")
        body.append("")

    body.append("## How to apply")
    body.append(
        "If a question asks about something that happened earlier in this "
        "long-running session and recent context doesn't have it, search "
        "for `Session " + short_id + " offload` to find prior blocks."
    )
    return fm + "\n".join(body) + "\n"


def offload(memory_dir: Path, transcript_path: Path,
            session_id: str, runtime: str = "main") -> dict:
    """Run the offload pass for one PostToolUse tick.

    Returns dict with:
        wrote: filename written, or None
        block_n: block number (after this call)
        transcript_bytes: current size
        skipped: reason string, or None
    """
    result = {"wrote": None, "block_n": 0,
              "transcript_bytes": 0, "skipped": None}

    if not transcript_path or not transcript_path.exists():
        result["skipped"] = "no-transcript"
        return result

    try:
        cur_bytes = transcript_path.stat().st_size
    except Exception:
        result["skipped"] = "stat-failed"
        return result

    result["transcript_bytes"] = cur_bytes

    if cur_bytes < MIN_BYTES_FOR_OFFLOAD:
        result["skipped"] = "below-min-bytes"
        return result

    state = _read_state(memory_dir, session_id)
    last = int(state.get("last_offload_byte", 0))
    if cur_bytes - last < BLOCK_BYTES:
        result["skipped"] = "below-block-bytes"
        return result

    block_rows = _read_transcript_lines(transcript_path, start=last,
                                        end=cur_bytes)
    if not block_rows:
        result["skipped"] = "no-rows"
        return result

    block_n = int(state.get("blocks_written", 0)) + 1
    # FEAT-2026-06-11 temporal-recall substrate-completion — mint the write-time
    # substrate (written_at float anchor + ONE fresh corpus-global monotone
    # episode_seq) for this offload node and thread it into the block's frontmatter.
    # This is the DOMINANT write path P0 missed (probe: 0% of offload nodes had the
    # fields). Reuses temporal_substrate.write_time_fields — the same helper the two
    # P0 sites use — so the counter is bumped exactly once per offload node.
    # FAIL-SOFT / ADDITIVE: a substrate hiccup yields None for both, the block omits
    # the two lines, and the offload write proceeds unchanged (never a write block).
    try:
        from . import temporal_substrate as _tsub
        _sub = _tsub.write_time_fields(memory_dir)
        _written_at, _episode_seq = _sub["written_at"], _sub["episode_seq"]
    except Exception:
        _written_at, _episode_seq = None, None
    md = _build_block(block_rows, session_id, block_n, last, cur_bytes,
                      runtime=runtime,
                      written_at=_written_at, episode_seq=_episode_seq)
    nodes_dir = _nodes(memory_dir)
    nodes_dir.mkdir(parents=True, exist_ok=True)
    short_id = session_id[:8]
    out_name = f"session_{short_id}_offload_{block_n:03d}.md"
    (nodes_dir / out_name).write_text(md)

    # FEAT-2026-06-11 memory-salience-coverage P1 (Q1a/Q4a) — stamp salience on the
    # offloaded node (the probe found ~2,840 offload nodes with NO salience field
    # because this path never called the salience hook).
    # What: compute + persist the [0,1] salience composite on the just-written offload
    #   block, reusing the distilled `md` text the write already built (Q4: one cosine
    #   pass, not a re-embed) so the surprise term is REAL.
    # Why (surprise-before-index): offload nodes enter the vector index ONLY via the
    #   batch vector.build() consolidation pass — NOT here — so at this point the node
    #   is NOT yet in embeddings.npy and cannot self-match; the at-write surprise is
    #   genuine. A cold/empty index fail-softs surprise to 0 (contradiction+repetition
    #   PARTIAL), with a fuller value on the next backfill/consolidation pass.
    # FAIL-SOFT / ADDITIVE: a salience error must NEVER block the offload — the node is
    #   already on disk; this is a swallowed best-effort add.
    try:
        from . import bio as _bio
        _bio.compute_salience(memory_dir, out_name, content=md, write=True)
    except Exception:
        pass  # salience is additive; never let it break the offload write

    state["last_offload_byte"] = cur_bytes
    state["blocks_written"] = block_n
    state["last_offload_at"] = _ts()
    _write_state(memory_dir, session_id, state)
    _log(memory_dir, f"wrote {out_name} ({len(md)} bytes, "
                     f"transcript={cur_bytes})")

    result["wrote"] = out_name
    result["block_n"] = block_n
    return result
