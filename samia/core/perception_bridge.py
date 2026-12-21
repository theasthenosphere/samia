"""samia.core.perception_bridge — perception → memory surface.

Carved from perception_memory_bridge.py. Appends a compact, filtered
stream of perception Δ frames into a memory-adjacent JSONL log. SAM can
later consolidate this into chain nodes (scene changes, focus streams)
without the memory runtime having to subscribe to the raw perception
socket.

Filter rules:
  - Heartbeats ("·") are dropped. They're the common case and contain
    no information worth persisting cross-session.
  - Frames tagged `pull_for_detail` are kept — they mark moments where
    the agent wanted more context than the budget allowed.
  - Frames with `scene:`, `add:`, `rm:`, or `chg:` are kept. These are
    the structural events worth summarising.

The log rotates at a soft size cap so it doesn't grow forever.

Public API (parameterized on memory_dir):
    on_delta(memory_dir, delta) → None    fire-and-forget hook
"""
from __future__ import annotations

import json
import os
import time
from pathlib import Path

ROTATE_BYTES = 2_000_000   # ~2 MB → rotate to .1 and start fresh

_INTERESTING = ("scene:", "add:", "rm:", "chg:", "pull_for_detail")


def _log_path(memory_dir: Path) -> Path:
    return memory_dir / ".perception_events.jsonl"


def on_delta(memory_dir: Path, delta: str) -> None:
    """Fire-and-forget hook called from perception_diff.emit_delta.

    Swallows all errors — perception must never be blocked by memory.
    """
    try:
        if not delta or delta == "·":
            return
        if not any(tag in delta for tag in _INTERESTING):
            return
        log = _log_path(memory_dir)
        _rotate_if_large(log)
        rec = {"ts": time.time(), "delta": delta}
        with log.open("a") as f:
            f.write(json.dumps(rec) + "\n")
    except Exception:
        pass


def _rotate_if_large(log: Path) -> None:
    try:
        if log.exists() and log.stat().st_size >= ROTATE_BYTES:
            backup = log.with_suffix(".jsonl.1")
            if backup.exists():
                backup.unlink()
            os.rename(log, backup)
    except Exception:
        pass
