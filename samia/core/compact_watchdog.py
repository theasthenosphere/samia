"""samia.core.compact_watchdog — Path B custom autocompact trigger.

Carved from compact_watchdog.py. The library plane carries all logic so
the daemon can call decide(memory_dir, transcript_path, session_id)
directly without going through the stdin/stdout hook protocol.

Reads the precise input_tokens from the most recent assistant turn's
usage block. If context usage crosses THRESHOLD_FRAC of CONTEXT_LIMIT,
emits a hook reminder that NEVER induces a stop: the agent cannot invoke
/compact itself, so the reminder tells it to keep working and states who
will actually compact (native autocompact if autoCompactEnabled, else an
external actor — operator / octopus). Cooldown, post-compact suppression,
and unattended-user backoff are all handled.

Public API (parameterized on memory_dir):
  decide(memory_dir, transcript_path, session_id, now=None) → dict
      {"action": "fire"|"below_threshold"|"post_compact_suppress"|
                 "cooldown"|"unattended_suppress"|"no_tokens",
       "tokens": int, "reason": str, "state": dict}
  read_state(memory_dir, session_id) → dict
  write_state(memory_dir, session_id, state) → None
  latest_input_tokens(transcript_path) → int | None
  latest_user_text(transcript_path) → str
  latest_user_msg_epoch(transcript_path) → float
  detect_post_compact(tokens, prev_tokens, transcript_path) → str | None
  emit_decision_payload(reason, tokens) → dict   # the hook JSON object
  log(memory_dir, msg) → None

Acceptance: byte-identical to pre-refactor compact_watchdog.py CLI
behavior on the same hook input.
"""

from __future__ import annotations

import datetime as dt
import json
import time
from pathlib import Path

CONTEXT_LIMIT = 1_000_000  # Opus 4.7 1M context window
THRESHOLD_FRAC = 0.75      # fires at 750k tokens
COOLDOWN_S = 60
TAIL_BYTES = 256 * 1024

COMPACT_DROP_RATIO = 0.5
COMPACT_SUPPRESS_S = 300
COMPACT_MARKERS = (
    "This session is being continued from a previous conversation",
    "Continue the conversation from where it left off",
)

USER_ACK_WINDOW_S = 300
UNATTENDED_SUPPRESS_S = 6 * 3600

# WHY: the reminder must state the TRUTH about who performs compaction, which
# depends on whether native autocompact is on. The agent can never do it itself.
SETTINGS_PATH = Path.home() / ".claude" / "settings.json"

_DEFAULT_STATE = {
    "last_fire_ts": 0,
    "last_fire_tokens": 0,
    "last_seen_tokens": 0,
    "last_seen_ts": 0,
    "compact_suppress_until": 0,
}


def _state_dir(memory_dir: Path) -> Path:
    return memory_dir / ".compact_watchdog"


def _log_path(memory_dir: Path) -> Path:
    return memory_dir / ".hooks.log"


def _ts() -> str:
    return dt.datetime.now(dt.timezone.utc).isoformat()


def log(memory_dir: Path, msg: str) -> None:
    try:
        p = _log_path(memory_dir)
        p.parent.mkdir(parents=True, exist_ok=True)
        with p.open("a") as f:
            f.write(f"[{_ts()}] watchdog: {msg}\n")
    except Exception:
        pass


def read_state(memory_dir: Path, session_id: str) -> dict:
    p = _state_dir(memory_dir) / f"{session_id}.json"
    if not p.exists():
        return dict(_DEFAULT_STATE)
    try:
        s = json.loads(p.read_text())
        return {**_DEFAULT_STATE, **s}
    except Exception:
        return dict(_DEFAULT_STATE)


def write_state(memory_dir: Path, session_id: str, state: dict) -> None:
    sd = _state_dir(memory_dir)
    sd.mkdir(parents=True, exist_ok=True)
    (sd / f"{session_id}.json").write_text(json.dumps(state))


def latest_input_tokens(transcript_path: Path) -> int | None:
    if not transcript_path.exists():
        return None
    try:
        size = transcript_path.stat().st_size
        start = max(0, size - TAIL_BYTES)
        with transcript_path.open("rb") as f:
            f.seek(start)
            if start > 0:
                f.readline()
            lines = f.readlines()
    except Exception:
        return None

    for raw in reversed(lines):
        try:
            row = json.loads(raw.decode("utf-8", errors="replace"))
        except Exception:
            continue
        if row.get("type") != "assistant":
            continue
        msg = row.get("message", {}) or {}
        usage = msg.get("usage") or {}
        if not usage:
            continue
        total = (
            int(usage.get("input_tokens") or 0)
            + int(usage.get("cache_read_input_tokens") or 0)
            + int(usage.get("cache_creation_input_tokens") or 0)
        )
        if total > 0:
            return total
    return None


def latest_user_text(transcript_path: Path) -> str:
    try:
        size = transcript_path.stat().st_size
        start = max(0, size - TAIL_BYTES)
        with transcript_path.open("rb") as f:
            f.seek(start)
            if start > 0:
                f.readline()
            lines = f.readlines()
    except Exception:
        return ""
    for raw in reversed(lines):
        try:
            row = json.loads(raw.decode("utf-8", errors="replace"))
        except Exception:
            continue
        if row.get("type") != "user":
            continue
        msg = row.get("message", {}) or {}
        content = msg.get("content")
        if isinstance(content, str):
            return content
        if isinstance(content, list):
            parts = []
            for c in content:
                if isinstance(c, dict) and c.get("type") == "text":
                    parts.append(str(c.get("text") or ""))
                elif isinstance(c, str):
                    parts.append(c)
            return "\n".join(parts)
        return ""
    return ""


def latest_user_msg_epoch(transcript_path: Path) -> float:
    try:
        size = transcript_path.stat().st_size
        start = max(0, size - TAIL_BYTES)
        with transcript_path.open("rb") as f:
            f.seek(start)
            if start > 0:
                f.readline()
            lines = f.readlines()
    except Exception:
        return 0.0
    for raw in reversed(lines):
        try:
            row = json.loads(raw.decode("utf-8", errors="replace"))
        except Exception:
            continue
        if row.get("type") != "user":
            continue
        msg = row.get("message", {}) or {}
        content = msg.get("content")
        is_text = False
        if isinstance(content, str) and content.strip():
            is_text = True
        elif isinstance(content, list):
            for c in content:
                if isinstance(c, dict) and c.get("type") == "text":
                    is_text = True
                    break
        if not is_text:
            continue
        ts_str = row.get("timestamp") or ""
        if not ts_str:
            continue
        try:
            if ts_str.endswith("Z"):
                ts_str = ts_str[:-1] + "+00:00"
            return dt.datetime.fromisoformat(ts_str).timestamp()
        except Exception:
            return 0.0
    return 0.0


def detect_post_compact(tokens: int, prev_tokens: int,
                        transcript_path: Path) -> str | None:
    if prev_tokens > 0 and tokens < int(prev_tokens * COMPACT_DROP_RATIO):
        return f"token-drop {prev_tokens}→{tokens}"
    text = latest_user_text(transcript_path)
    for marker in COMPACT_MARKERS:
        if marker in text:
            return f"handoff-marker {marker[:32]!r}"
    return None


def autocompact_enabled() -> bool:
    """WHAT: read autoCompactEnabled from the user settings.
    WHY: the reminder must tell the truth about who will compact — native
    autocompact (on) vs an external actor: operator / octopus (off). Default
    True: it is Claude Code's default and the safe assumption if unreadable."""
    try:
        data = json.loads(SETTINGS_PATH.read_text())
        return bool(data.get("autoCompactEnabled", True))
    except Exception:
        return True


def emit_decision_payload(reason: str, tokens: int) -> dict:
    # WHAT: tell the agent the truth about how compaction actually happens.
    # WHY: the agent CANNOT invoke /compact (built-in CLI command, not a tool).
    # The original message commanded "Invoke /compact NOW" — a vestige of the
    # autocompact-OFF design where the watchdog meant to drive compaction
    # itself. The agent's only possible response is to stop and wait, which the
    # Stop-hook re-drive then retries until its budget is exhausted and the
    # session halts BELOW the native-autocompact trigger. The fix: never induce
    # a stop, and state correctly who compacts based on the live setting.
    pct = 100.0 * tokens / CONTEXT_LIMIT
    head = (
        f"[CONTEXT WATCHDOG] context at {tokens:,} / {CONTEXT_LIMIT:,} "
        f"tokens ({pct:.0f}%) — at or above {int(THRESHOLD_FRAC * 100)}% "
        f"threshold. "
    )
    if autocompact_enabled():
        body = (
            "Automatic compaction is ENABLED and will compact this conversation "
            "on its own as it nears the limit; COMPACT_RESUME.md and "
            "session_*_offload_*.md nodes preserve state across it. Do NOT stop "
            "and do NOT wait for a manual /compact — you cannot invoke it and it "
            "is not needed. Continue the current task without interruption. "
            "(An interactive operator may optionally run /compact to compact early.)"
        )
    else:
        body = (
            "Automatic compaction is DISABLED, and you cannot invoke /compact "
            "yourself (built-in command, not a tool). Compaction must be "
            "triggered externally — the operator, or the octopus actuator. Do "
            "NOT stop and do NOT retry waiting for a compact; keep working, and "
            "an external trigger will compact when needed. COMPACT_RESUME.md and "
            "session_*_offload_*.md nodes preserve state across it."
        )
    return {
        "hookSpecificOutput": {
            "hookEventName": "PostToolUse",
            "additionalContext": head + body,
        }
    }


def decide(memory_dir: Path, transcript_path: Path,
           session_id: str, now: float | None = None) -> dict:
    """Pure decision function. Returns:
      {"action": str, "tokens": int, "reason": str, "state": dict,
       "payload": dict | None}

    Caller is responsible for writing state and printing payload (if
    not None). Daemon use: ignore payload, act on action directly.
    """
    if now is None:
        now = time.time()

    tokens = latest_input_tokens(transcript_path)
    if tokens is None:
        return {"action": "no_tokens", "tokens": 0, "reason": "",
                "state": read_state(memory_dir, session_id),
                "payload": None}

    state = read_state(memory_dir, session_id)
    prev_tokens = int(state.get("last_seen_tokens") or 0)

    compact_reason = detect_post_compact(tokens, prev_tokens, transcript_path)
    if compact_reason:
        state["compact_suppress_until"] = now + COMPACT_SUPPRESS_S
        log(memory_dir, f"post-compact detected ({compact_reason}); "
            f"suppress for {COMPACT_SUPPRESS_S}s")

    state["last_seen_tokens"] = tokens
    state["last_seen_ts"] = now

    threshold = int(CONTEXT_LIMIT * THRESHOLD_FRAC)
    if tokens < threshold:
        return {"action": "below_threshold", "tokens": tokens,
                "reason": "", "state": state, "payload": None}

    if now < float(state.get("compact_suppress_until", 0)):
        log(memory_dir, f"suppressed at {tokens} tokens (post-compact window)")
        return {"action": "post_compact_suppress", "tokens": tokens,
                "reason": compact_reason or "active suppression",
                "state": state, "payload": None}

    last_fire = float(state.get("last_fire_ts", 0))

    if last_fire > 0 and now - last_fire >= USER_ACK_WINDOW_S:
        last_user_ts = latest_user_msg_epoch(transcript_path)
        if last_user_ts <= last_fire:
            state["compact_suppress_until"] = now + UNATTENDED_SUPPRESS_S
            log(memory_dir,
                f"unattended after {int(now - last_fire)}s — "
                f"suppress {UNATTENDED_SUPPRESS_S}s; let autocompact handle")
            return {"action": "unattended_suppress", "tokens": tokens,
                    "reason": f"no user ack in {int(now - last_fire)}s",
                    "state": state, "payload": None}

    if now - last_fire < COOLDOWN_S:
        return {"action": "cooldown", "tokens": tokens,
                "reason": f"{int(now - last_fire)}s since last fire",
                "state": state, "payload": None}

    payload = emit_decision_payload("context near limit", tokens)
    state["last_fire_ts"] = now
    state["last_fire_tokens"] = tokens
    log(memory_dir,
        f"fired at {tokens} tokens ({100.0*tokens/CONTEXT_LIMIT:.1f}%)")
    return {"action": "fire", "tokens": tokens,
            "reason": "context near limit",
            "state": state, "payload": payload}
