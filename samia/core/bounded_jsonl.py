"""bounded_jsonl.py — bounds-growth append helpers for write-only JSONL substrate logs.

What:  several biomimetic stores (epiphanies_intraday_shadow.jsonl,
       integrity_reconsolidation_log.jsonl) are written APPEND-ONLY and are NEVER
       read back (pure diagnostic/audit trail). With no bound they grew unbounded
       — the intraday shadow reached 2.4 GB by 2026-09-12. These helpers append a
       line and, when the file exceeds a byte cap, truncate the OLDEST head and keep
       the most recent tail (the calibration window).
Why:   dropping the OLDEST rows of a write-only log is lossless in every operational
       sense (nothing consumes them); the recent tail is what a human/calibration
       re-read wants. Bounding at write time is cheaper and louder than any later
       sweep, and it is fail-soft so a disk hiccup can never break the hot path
       (the log is best-effort).
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Iterable

DEFAULT_MAX_BYTES = 100 * 1024 * 1024   # 100 MiB default cap for a diagnostic log


def bound_jsonl(path: Path, max_bytes: int = DEFAULT_MAX_BYTES,
                keep_frac: float = 0.5) -> int:
    """If path exceeds max_bytes, keep only the most recent ~keep_frac tail.

    Returns the number of rows dropped (0 if under cap or absent). Fail-soft (never
    raises — a log bound must not break the writer).
    """
    try:
        if not path.exists():
            return 0
        if path.stat().st_size <= max_bytes:
            return 0
        with path.open("r", encoding="utf-8") as f:
            lines = f.readlines()
        keep_target = max(1, int(max_bytes * keep_frac))
        kept: list[str] = []
        acc = 0
        for line in reversed(lines):
            acc += len(line.encode("utf-8"))
            kept.append(line)
            if acc >= keep_target:
                break
        kept.reverse()
        tmp = path.with_name(path.name + ".tmp")
        with tmp.open("w", encoding="utf-8") as f:
            f.writelines(kept)
        os.replace(tmp, path)
        return len(lines) - len(kept)
    except Exception:
        return 0


def append_lines(path: Path, lines: Iterable[str],
                 max_bytes: int = DEFAULT_MAX_BYTES) -> int:
    """Append lines, ensure the parent dir, then bound growth. Returns rows dropped."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        f.write("".join(lines))
    return bound_jsonl(path, max_bytes)


from contextlib import contextmanager  # noqa: E402


@contextmanager
def bounded_append(path: Path, max_bytes: int = DEFAULT_MAX_BYTES):
    """Context manager: a drop-in for `with open(path, "a") as f` that bounds on close.

    The call site keeps its existing loop; the append handle is handed back as-is and
    the growth bound fires after the block closes (so a single multi-line write triggers
    one bound check, not one per line).
    """
    path.parent.mkdir(parents=True, exist_ok=True)
    f = path.open("a", encoding="utf-8")
    try:
        yield f
    finally:
        f.close()
        bound_jsonl(path, max_bytes)