"""samia.core.perception_drain — drain .perception_events.jsonl → digest node.

Carved from memory_perception_digest.py. The library plane carries all
logic so the daemon (per design doc §1.4) can call drain() and rollup()
directly on a schedule without spawning a subprocess.

Drain policy:
  - Only fires when the event log has ≥ MIN_EVENTS_TO_DIGEST events
    (overridable via force=True).
  - State kept in <memory_dir>/.perception_drain_state.json — tracks last
    drained timestamp so we don't re-ingest the same events across runs.
  - Rotated log files (.perception_events.jsonl.1) are drained too; the
    bridge rotates when the live log crosses 2 MB.
  - After successful drain, the live log is truncated (rotated file
    deleted).

Digest node format:
  - One file per calendar day: nodes/perception_digest_YYYY-MM-DD.md
  - Frontmatter: type=reference, tier=warm, chain=perception_stream
  - Body groups events by scene:X prefix when present; lists top-N
    apps/refs.
  - Re-draining the same day appends new events to the existing node.

Public API (parameterized on memory_dir):
  drain(memory_dir, force=False, dry=False)   → int  (exit code semantics)
  rollup(memory_dir, dry=False)               → int  (exit code semantics)

Acceptance: byte-identical to pre-refactor memory_perception_digest CLI
output on the same memory tree (design doc §8.1).
"""

from __future__ import annotations

import json
import re
import sys
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

MIN_EVENTS_TO_DIGEST = 25
TOP_N_APPS = 6
TOP_N_REFS = 10
ROLLUP_MIN_DAYS = 7  # below this, rollup is a no-op

_SCENE_RE = re.compile(r"scene:([A-Za-z0-9_]+)@")
_ADD_REF_RE = re.compile(r"(elt|win)#\d+=([A-Za-z ]+?)#\"([^\"]+)\"")
_PULL_RE = re.compile(r"pull_for_detail")


def _nodes(memory_dir: Path) -> Path:
    return memory_dir / "nodes"


def _live_log(memory_dir: Path) -> Path:
    return memory_dir / ".perception_events.jsonl"


def _rotated(memory_dir: Path) -> Path:
    return memory_dir / ".perception_events.jsonl.1"


def _state_path(memory_dir: Path) -> Path:
    return memory_dir / ".perception_drain_state.json"


def load_state(memory_dir: Path) -> dict:
    p = _state_path(memory_dir)
    if not p.exists():
        return {"last_drain_ts": 0.0, "last_digest_date": None}
    try:
        return json.loads(p.read_text())
    except Exception:
        return {"last_drain_ts": 0.0, "last_digest_date": None}


def save_state(memory_dir: Path, state: dict) -> None:
    _state_path(memory_dir).write_text(json.dumps(state, indent=2))


def read_events(memory_dir: Path, since_ts: float) -> list[dict]:
    events: list[dict] = []
    for path in (_rotated(memory_dir), _live_log(memory_dir)):
        if not path.exists():
            continue
        for line in path.read_text().splitlines():
            if not line.strip():
                continue
            try:
                rec = json.loads(line)
            except Exception:
                continue
            if rec.get("ts", 0) > since_ts:
                events.append(rec)
    events.sort(key=lambda r: r.get("ts", 0))
    return events


def summarize(events: list[dict]) -> dict:
    scenes: Counter = Counter()
    apps: Counter = Counter()
    role_labels: Counter = Counter()
    pull_count = 0

    for rec in events:
        delta = rec.get("delta", "")
        for m in _SCENE_RE.finditer(delta):
            scenes[m.group(1)] += 1
        for m in _ADD_REF_RE.finditer(delta):
            kind, role, label = m.groups()
            if kind == "win":
                apps[label] += 1
            else:
                role_labels[f"{role}:{label[:28]}"] += 1
        if _PULL_RE.search(delta):
            pull_count += 1

    return {
        "n_events": len(events),
        "t_start": events[0]["ts"] if events else None,
        "t_end": events[-1]["ts"] if events else None,
        "scenes": scenes.most_common(8),
        "apps": apps.most_common(TOP_N_APPS),
        "refs": role_labels.most_common(TOP_N_REFS),
        "pull_for_detail": pull_count,
    }


def render_node_body(summary: dict, day: str) -> str:
    ts_s = datetime.fromtimestamp(summary["t_start"], tz=timezone.utc) \
        .strftime("%Y-%m-%d %H:%M UTC") if summary["t_start"] else "—"
    ts_e = datetime.fromtimestamp(summary["t_end"], tz=timezone.utc) \
        .strftime("%H:%M UTC") if summary["t_end"] else "—"

    lines = [
        f"Auto-ingested perception events for {day} "
        f"({summary['n_events']} Δ frames, {ts_s} → {ts_e}).",
        "",
        "**Why:** Closes the perception→memory loop. The agent at session "
        "start sees what the perception pipeline observed since last drain, "
        "without having to read the raw Δ log.",
        "",
        "**How to apply:** Consult when a prior session's UI context is "
        "relevant (what app the operator was in, what changed). SAM may "
        "consolidate multiple daily digests into a weekly node.",
        "",
    ]

    if summary["scenes"]:
        lines.append("**Scenes observed:**")
        for name, count in summary["scenes"]:
            lines.append(f"- `{name}` ×{count}")
        lines.append("")
    if summary["apps"]:
        lines.append("**Active app windows:**")
        for name, count in summary["apps"]:
            lines.append(f"- {name} ×{count}")
        lines.append("")
    if summary["refs"]:
        lines.append("**Frequent UI refs:**")
        for label, count in summary["refs"]:
            lines.append(f"- {label} ×{count}")
        lines.append("")
    if summary["pull_for_detail"]:
        lines.append(
            f"**Over-budget pulls:** {summary['pull_for_detail']} frames "
            f"tripped the pull_for_detail sentinel — worth reviewing if a "
            f"stuck state recurs."
        )
    return "\n".join(lines).rstrip() + "\n"


def write_digest(memory_dir: Path, day: str, body: str,
                 n_events: int) -> Path:
    nodes = _nodes(memory_dir)
    nodes.mkdir(parents=True, exist_ok=True)
    path = nodes / f"perception_digest_{day}.md"
    frontmatter = (
        "---\n"
        f"name: Perception digest — {day}\n"
        f"description: Auto-ingested perception events ({n_events} Δ frames) "
        "summarized by scene/app/ref\n"
        "type: reference\n"
        f"address: perception.digest_{day.replace('-', '')}\n"
        "chains: [perception_stream]\n"
        f"last_access: {day}\n"
        "access_count: 0\n"
        "relevance: 0.55\n"
        "tier: warm\n"
        "originSessionId: perception_bridge\n"
        "---\n"
    )
    if path.exists():
        existing = path.read_text()
        # Preserve frontmatter; append a delta section.
        parts = existing.split("---\n", 2)
        if len(parts) >= 3:
            now_hm = datetime.now(timezone.utc).strftime("%H:%M UTC")
            sep = (f"\n\n---\n**Additional drain** ({now_hm}, "
                   f"+{n_events} events):\n\n")
            path.write_text(parts[0] + "---\n" + parts[1] + "---\n"
                            + parts[2].rstrip() + sep + body)
            return path
    path.write_text(frontmatter + body)
    return path


def truncate_logs(memory_dir: Path) -> None:
    try:
        rot = _rotated(memory_dir)
        live = _live_log(memory_dir)
        if rot.exists():
            rot.unlink()
        if live.exists():
            live.write_text("")
    except Exception:
        pass


def _collect_daily_digests(memory_dir: Path) -> list[Path]:
    nodes = _nodes(memory_dir)
    if not nodes.exists():
        return []
    paths = sorted(nodes.glob("perception_digest_[0-9]*-[0-9]*-[0-9]*.md"))
    return paths


def _read_digest_body(path: Path) -> str:
    text = path.read_text()
    parts = text.split("---\n", 2)
    if len(parts) >= 3:
        return parts[2]
    return text


def rollup(memory_dir: Path, dry: bool = False) -> int:
    """Fold all but the most-recent ROLLUP_MIN_DAYS daily digest nodes
    into a single weekly node, then delete the originals."""
    daily = _collect_daily_digests(memory_dir)
    if len(daily) < ROLLUP_MIN_DAYS:
        print(f"[rollup] {len(daily)} daily digest(s) < "
              f"{ROLLUP_MIN_DAYS} threshold — skipping")
        return 0

    keep_recent = 3
    to_fold = daily[:-keep_recent] if len(daily) > keep_recent else []
    if len(to_fold) < ROLLUP_MIN_DAYS:
        print(f"[rollup] only {len(to_fold)} candidate(s) after keep-recent "
              f"trim — skipping")
        return 0

    first = re.search(r"(\d{4}-\d{2}-\d{2})", to_fold[0].name).group(1)
    last = re.search(r"(\d{4}-\d{2}-\d{2})", to_fold[-1].name).group(1)

    sections: list[str] = []
    total_events = 0
    for p in to_fold:
        day = re.search(r"(\d{4}-\d{2}-\d{2})", p.name).group(1)
        body = _read_digest_body(p).strip()
        sections.append(f"## {day}\n\n{body}")
        fm = {}
        try:
            head = p.read_text().split("---\n", 2)[1]
            for line in head.splitlines():
                if ":" in line:
                    k, _, v = line.partition(":")
                    fm[k.strip()] = v.strip()
        except Exception:
            pass
        m = re.search(r"(\d+)\s+Δ", fm.get("description", ""))
        if m:
            total_events += int(m.group(1))

    combined = (
        f"Weekly rollup of {len(to_fold)} daily perception digests, "
        f"{first} → {last} "
        f"(~{total_events} Δ events total).\n\n"
        "**Why:** Daily digests grow linearly; weekly rollups keep the "
        "nodes/ directory bounded without losing long-horizon UI-context.\n\n"
        "**How to apply:** Use for period-over-period operator behavior; "
        "consult the most-recent live daily digests for fine-grained detail.\n\n"
        + "\n\n---\n\n".join(sections)
        + "\n"
    )

    out_name = f"perception_digest_rollup_{first}__to__{last}.md"
    out_path = _nodes(memory_dir) / out_name
    frontmatter = (
        "---\n"
        f"name: Perception rollup — {first} → {last}\n"
        f"description: Weekly rollup of {len(to_fold)} daily perception "
        f"digests (~{total_events} Δ events)\n"
        "type: reference\n"
        f"address: perception.rollup_{first.replace('-', '')}_"
        f"{last.replace('-', '')}\n"
        "chains: [perception_stream]\n"
        f"last_access: {last}\n"
        "access_count: 0\n"
        "relevance: 0.45\n"
        "tier: warm\n"
        "originSessionId: perception_bridge\n"
        "---\n"
    )

    if dry:
        print(f"[rollup] DRY: would write {out_name} "
              f"from {len(to_fold)} daily digest(s), "
              f"{first} → {last}")
        for p in to_fold:
            print(f"  would retire: {p.name}")
        return 0

    out_path.write_text(frontmatter + combined)
    for p in to_fold:
        try:
            p.unlink()
        except Exception as e:
            print(f"[rollup] couldn't unlink {p.name}: {e}")
    print(f"[rollup] wrote {out_name}, retired {len(to_fold)} daily digest(s)")
    return 0


def drain(memory_dir: Path, force: bool = False, dry: bool = False) -> int:
    state = load_state(memory_dir)
    events = read_events(memory_dir, state.get("last_drain_ts", 0.0))

    if not events:
        print("[digest] no new perception events to drain")
        return 0
    if len(events) < MIN_EVENTS_TO_DIGEST and not force:
        print(f"[digest] {len(events)} new events "
              f"(< {MIN_EVENTS_TO_DIGEST} threshold) — skipping. "
              f"Use --force to drain anyway.")
        return 0

    summary = summarize(events)
    day = datetime.fromtimestamp(
        summary["t_end"], tz=timezone.utc
    ).strftime("%Y-%m-%d")
    body = render_node_body(summary, day)

    if dry:
        print(f"[digest] WOULD write nodes/perception_digest_{day}.md "
              f"({summary['n_events']} events)")
        sys.stdout.write(body)
        return 0

    path = write_digest(memory_dir, day, body, summary["n_events"])
    truncate_logs(memory_dir)
    state["last_drain_ts"] = summary["t_end"]
    state["last_digest_date"] = day
    save_state(memory_dir, state)
    print(f"[digest] wrote {path.relative_to(memory_dir)} "
          f"({summary['n_events']} events drained)")
    return 0
