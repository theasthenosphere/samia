"""skill_router.py -- Skill-profile routing for LoER warriors (Slice 1).

Reads declarative {capabilities} blocks from .loer filaments, scores them
against a task description, and picks the best warrior. Telemetry from past
routing decisions feeds back via exponential-decay weighting (same pattern
as opencode_resume._score_models).

v1: keyword/substring scoring.
v2 upgrade: replace keyword scoring with vector-embedding cosine similarity.
"""
from __future__ import annotations

import json
import os
import re
import time
from pathlib import Path
from typing import Optional

TELEMETRY_DIR = Path.home() / ".local/share/asthenos/handoff"
TELEMETRY_FILE = TELEMETRY_DIR / "skill_routing.jsonl"
TELEMETRY_HALF_LIFE_S = 24 * 3600  # 1-day half-life for exponential decay
TELEMETRY_MAX_LOOKBACK = 100
CAPABILITY_BLEND = 0.70  # 70% capability match, 30% telemetry history


def parse_capabilities(filament_path: Path) -> list[str]:
    """Read the {capabilities} block from a .loer file.

    Returns lowercased capability tags. Skips comments and blanks.
    Returns [] if block is absent or file is unreadable.
    """
    try:
        text = filament_path.read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return []
    match = re.search(
        r"\{capabilities\}\s*\n(.*?)\{/capabilities\}", text, re.DOTALL,
    )
    if not match:
        return []
    caps: list[str] = []
    for line in match.group(1).splitlines():
        line = re.sub(r"#.*", "", line).strip()
        if line:
            caps.append(line.lower())
    return caps


def score_match(task_description: str, capabilities: list[str]) -> float:
    """Score how well capabilities match a task description (0.0 to 1.0).

    v1: lowercased substring + word-overlap matching. Fraction of capabilities
    that match. v2 upgrade: vector-embedding cosine similarity.
    """
    if not capabilities:
        return 0.0
    task_lower = task_description.lower()
    task_words = set(re.findall(r"[a-z_]+", task_lower))
    hits = 0
    for cap in capabilities:
        cap_lower = cap.lower()
        if cap_lower in task_lower:
            hits += 1
            continue
        spaced = cap_lower.replace("_", " ")
        if spaced in task_lower:
            hits += 1
            continue
        # Word-overlap: any word in the capability tag appears in the task
        cap_words = set(cap_lower.split("_"))
        if cap_words & task_words:
            hits += 1
            continue
    return hits / len(capabilities)


def _read_routing_telemetry(max_events: int = TELEMETRY_MAX_LOOKBACK) -> list[dict]:
    """Read recent skill-routing telemetry events."""
    if not TELEMETRY_FILE.exists():
        return []
    try:
        lines = TELEMETRY_FILE.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return []
    events: list[dict] = []
    for line in reversed(lines):
        line = line.strip()
        if not line:
            continue
        try:
            events.append(json.loads(line))
        except (json.JSONDecodeError, ValueError):
            continue
        if len(events) >= max_events:
            break
    return events


def _telemetry_score_for_warrior(
    warrior_path: Path, task_description: str,
    events: list[dict], now: float,
) -> float:
    """Exponential-decay weighted success rate for a warrior.

    outcome "success" -> 1.0, "failure" -> 0.0. Returns 0.5 (neutral)
    if no relevant telemetry exists.
    """
    warrior_name = warrior_path.stem
    wsum_n = 0.0
    wsum_d = 0.0
    for ev in events:
        picked = ev.get("picked_warrior", "")
        if not picked or Path(picked).stem != warrior_name:
            continue
        outcome = ev.get("outcome", "")
        if outcome == "success":
            value = 1.0
        elif outcome == "failure":
            value = 0.0
        else:
            continue
        ts = ev.get("ts", 0)
        if not isinstance(ts, (int, float)) or ts <= 0:
            continue
        age = max(0.0, now - ts)
        weight = 0.5 ** (age / TELEMETRY_HALF_LIFE_S)
        wsum_n += value * weight
        wsum_d += weight
    if wsum_d <= 0:
        return 0.5
    return wsum_n / wsum_d


def rank_warriors(
    task_description: str, warrior_paths: list[Path],
) -> list[tuple[Path, float, dict]]:
    """Rank warriors by blended capability + telemetry score.

    Returns [(path, blended_score, debug_info)] sorted descending.
    Blend: CAPABILITY_BLEND * cap_score + (1 - CAPABILITY_BLEND) * telem_score.
    """
    if not warrior_paths:
        return []
    now = time.time()
    events = _read_routing_telemetry()
    results: list[tuple[int, Path, float, dict]] = []
    for idx, wpath in enumerate(warrior_paths):
        caps = parse_capabilities(wpath)
        cap_score = score_match(task_description, caps) if caps else 0.0
        telem_score = _telemetry_score_for_warrior(wpath, task_description, events, now)
        blended = CAPABILITY_BLEND * cap_score + (1 - CAPABILITY_BLEND) * telem_score
        debug = {
            "capabilities": caps,
            "cap_score": round(cap_score, 4),
            "telem_score": round(telem_score, 4),
            "blended": round(blended, 4),
            "telem_events_used": len(events),
        }
        results.append((idx, wpath, blended, debug))
    results.sort(key=lambda t: (-t[2], t[0]))
    return [(path, score, debug) for _, path, score, debug in results]


def route(
    task_description: str, warrior_paths: list[Path],
    min_score: float = 0.1,
) -> Optional[Path]:
    """Pick the top-ranked warrior, or None if below min_score.

    Emits telemetry to skill_routing.jsonl for future scoring feedback.
    """
    ranked = rank_warriors(task_description, warrior_paths)
    if not ranked:
        _emit_telemetry(task_description, None, [], {})
        return None
    top_path, top_score, top_debug = ranked[0]
    all_scores = {str(p.stem): round(s, 4) for p, s, _ in ranked}
    if top_score < min_score:
        _emit_telemetry(task_description, None, ranked, {
            "reason": "below_min_score", "min_score": min_score,
            "top_score": top_score,
        })
        return None
    _emit_telemetry(task_description, top_path, ranked, {
        "reason": "top_ranked", "score": top_score,
        "all_scores": all_scores,
    })
    return top_path


def _caller_session() -> str:
    """Derive a caller session identifier from the environment.

    CallerSession -- What: returns CLAUDE_SESSION_ID, ASTHENOS_SESSION_ID,
        or a USER-PID fallback.
    CallerSession -- Why: AUD52 caller-context enrichment. The detector needs
        to group events by originating session to distinguish smoke-test
        bursts from real demand. Daemon-internal calls get "daemon-internal".
    """
    for env_key in ("CLAUDE_SESSION_ID", "ASTHENOS_SESSION_ID"):
        val = os.environ.get(env_key)
        if val:
            return val
    user = os.environ.get("USER", "unknown")
    return f"{user}-{os.getpid()}"


def _emit_telemetry(
    task_description: str, picked: Optional[Path],
    ranked: list[tuple[Path, float, dict]], debug_info: dict,
) -> None:
    """Append routing decision to skill_routing.jsonl.

    AUD52: emits caller_session, caller_tool_call_id, caller_project_dir
    alongside the existing fields so the capability-gap detector can filter
    smoke-test bursts.
    """
    event = {
        "ts": time.time(),
        "ts_iso": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "task_description": task_description[:500],
        "picked_warrior": str(picked) if picked else None,
        "scores": {str(p.stem): round(s, 4) for p, s, _ in ranked},
        "debug_info": debug_info,
        # AUD52 caller-context fields
        "caller_session": _caller_session(),
        "caller_tool_call_id": os.environ.get("CLAUDE_TOOL_CALL_ID", ""),
        "caller_project_dir": os.getcwd(),
    }
    try:
        TELEMETRY_DIR.mkdir(parents=True, exist_ok=True)
        with TELEMETRY_FILE.open("a", encoding="utf-8") as f:
            f.write(json.dumps(event, sort_keys=True) + "\n")
    except OSError:
        pass  # best-effort telemetry
