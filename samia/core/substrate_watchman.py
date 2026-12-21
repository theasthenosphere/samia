#!/usr/bin/env python3
"""samia.core.substrate_watchman — fail-fast health check for the temporal substrate.

Layer 1 (Owns / Depends):
    Owns:    SubstrateStall, check(), main() — a read-only watchdog over the
             low-level biomimetic substrate stores. No library callers yet; it is
             meant to be wired into the daemon/cron (or run by the operator) so a
             silently-stalled substrate can no longer rot.
    Depends: samia.core.paths.resolve_memory_root, stdlib (json, os, sys,
             datetime, pathlib).

Layer 2 (What / Why):
    What:  four fail-fast probes over the substrate, each returning ok:bool +
           detail:
             1. sith_bank.json   — last_update_unix older than SITH_STALE_MAX_S
                                    => the temporal recall/integration loop is dead.
             2. episode_transitions.json — file mtime older than EPISODE_STALE_MAX_S
                                    => the episode loop has stopped advancing.
             3. episode_seq.json  — parseable seq (sanity).
             4. append-only logs  — any watched log over its byte cap => unbounded
                                    growth (the 2.4 GB shadow / 656 MB reconsolidation
                                    class the 2026-09-12 audit found).
    Why:   the substrate is the self-healing floor; when it stalls SILENTLY the
           recall/integration layers keep serving stale context and no alarm fires
           (the "-loud-sink" discipline: convert a silent stall into a loud,
           enumerable alarm). Each probe is a banded threshold, not a halt-on-death —
           a banded failure is loud but leaves the live path untouched; the operator
           decides recovery (re-warm vs re-bank).

Usage: PYTHONPATH=./tools <venv>/bin/python -m samia.core.substrate_watchman
Returns: exit 0 all-ok; exit 1 if ANY probe failed (fail-fast).
"""

from __future__ import annotations

import json
import os
import sys
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from samia.core.paths import resolve_memory_root

# ── banded thresholds (env-tunable; defaults catch the diagnosed 2026-09 freeze) ──
SITH_STALE_MAX_S_ENV = "ASTHENOS_WATCH_SITH_STALE_S"
SITH_STALE_MAX_S = int(os.environ.get(SITH_STALE_MAX_S_ENV, 2 * 86400))   # 2 days

EPISODE_STALE_MAX_S_ENV = "ASTHENOS_WATCH_EPISODE_STALE_S"
EPISODE_STALE_MAX_S = int(os.environ.get(EPISODE_STALE_MAX_S_ENV, 2 * 86400))

LOG_CAP_BYTES_ENV = "ASTHENOS_WATCH_LOG_CAP_BYTES"
LOG_CAP_BYTES = int(os.environ.get(LOG_CAP_BYTES_ENV, 100 * 1024 * 1024))  # 100 MiB

# The master temporal gate. When OFF, the temporal substrate (sith_bank advance,
# episode_transitions producer, STC/SR consumers) is SUPPOSED to be dormant — the
# operator parked the feature (2026-09-12 calibration rejected). The watchman must not
# false-alarm on operator-chosen dormancy, so the temporal probes report "gated-off"
# (ok) instead of FAIL while the flag is unset.
TEMPORAL_WEIGHT_ENV = "ASTHENOS_TEMPORAL_WEIGHT"


def _temporal_on() -> bool:
    return os.environ.get(TEMPORAL_WEIGHT_ENV, "0") == "1"

# Write-only append logs that must stay bounded (the class the 2026-09 audit found).
WATCHED_LOGS = (
    "epiphanies_intraday_shadow.jsonl",
    "integrity_reconsolidation_log.jsonl",
    "epiphanies_shadow_surface.jsonl",
    "epiphanies_usefulness_ledger.jsonl",
)


class SubstrateStall(Exception):
    """Raised by check(fail_fast=True) when any substrate probe fails."""


@dataclass
class Probe:
    name: str
    ok: bool
    detail: str


def _sith_probe(bio: Path) -> Probe:
    p = bio / "sith_bank.json"
    if not p.exists():
        if not _temporal_on():
            return Probe("sith_bank", True, "gated-off (temporal flag unset); bank never seeded")
        return Probe("sith_bank", False, "missing sith_bank.json")
    if not _temporal_on():
        return Probe("sith_bank", True, "gated-off (ASTHENOS_TEMPORAL_WEIGHT unset)")
    try:
        st = json.loads(p.read_text())
        lu = st.get("last_update_unix")
    except Exception as e:
        return Probe("sith_bank", False, f"unreadable: {e}")
    if lu is None:
        return Probe("sith_bank", False, "last_update_unix is None (never advanced)")
    age = time.time() - float(lu)
    if age > SITH_STALE_MAX_S:
        from datetime import datetime as _dt
        seen = _dt.fromtimestamp(float(lu), tz=timezone.utc).isoformat(timespec="seconds")
        return Probe("sith_bank", False,
                     f"stale {age/86400:.1f}d (last_update={seen}, buf_count={st.get('buf_count')})")
    return Probe("sith_bank", True, f"fresh ({age/3600:.1f}h)")


def _episode_probe(bio: Path) -> Probe:
    p = bio / "episode_transitions.json"
    if not p.exists():
        if not _temporal_on():
            return Probe("episode_transitions", True, "gated-off (temporal flag unset)")
        return Probe("episode_transitions", False, "missing episode_transitions.json")
    if not _temporal_on():
        return Probe("episode_transitions", True, "gated-off (ASTHENOS_TEMPORAL_WEIGHT unset)")
    try:
        age = time.time() - p.stat().st_mtime
        n = 0
        with p.open() as f:
            n = json.load(f).__len__()
    except Exception as e:
        return Probe("episode_transitions", False, f"unreadable: {e}")
    if age > EPISODE_STALE_MAX_S:
        return Probe("episode_transitions", False, f"stale {age/86400:.1f}d ({n} entries)")
    return Probe("episode_transitions", True, f"advancing ({n} entries, {age/3600:.1f}h)")


def _episode_seq_probe(bio: Path) -> Probe:
    p = bio / "episode_seq.json"
    if not p.exists():
        return Probe("episode_seq", True, "absent (not yet used)")
    try:
        seq = json.loads(p.read_text()).get("seq")
    except Exception as e:
        return Probe("episode_seq", False, f"unreadable: {e}")
    return Probe("episode_seq", True, f"seq={seq}")


def _log_probe(bio: Path, name: str) -> Probe:
    p = bio / name
    if not p.exists():
        return Probe(name, True, "absent")
    try:
        sz = p.stat().st_size
    except Exception as e:
        return Probe(name, False, f"unreadable: {e}")
    if sz > LOG_CAP_BYTES:
        return Probe(name, False, f"{sz/1e6:.0f} MB > {LOG_CAP_BYTES/1e6:.0f} MB cap")
    return Probe(name, True, f"{sz/1e6:.1f} MB")


def check(memory_dir: Path | None = None, fail_fast: bool = False) -> dict[str, Any]:
    """Run every probe. Returns {ok, probes:[...]}. Raises SubstrateStall iff fail_fast."""
    root = memory_dir or resolve_memory_root(create=False)
    bio = root / "biomimetic"
    probes = [
        _sith_probe(bio),
        _episode_probe(bio),
        _episode_seq_probe(bio),
    ]
    probes += [_log_probe(bio, name) for name in WATCHED_LOGS]
    okay = all(p.ok for p in probes)
    report: dict[str, Any] = {"ok": okay, "probes": [p.__dict__ for p in probes]}
    if not okay and fail_fast:
        failed = ", ".join(p.name for p in probes if not p.ok)
        raise SubstrateStall(f"substrate stalled: {failed}")
    return report


def main(argv: list[str] | None = None) -> int:
    import argparse
    ap = argparse.ArgumentParser(description="fail-fast substrate watchman")
    ap.add_argument("--memory-dir", type=Path, default=None)
    ap.add_argument("--no-fail-fast", action="store_true",
                    help="report only (exit 0 regardless of health)")
    args = ap.parse_args(argv)

    report = check(args.memory_dir, fail_fast=not args.no_fail_fast)
    for p in report["probes"]:
        mark = "OK " if p["ok"] else "FAIL"
        print(f"[{mark}] {p['name']:24s} {p['detail']}")
    print("SUBSTRATE:", "OK" if report["ok"] else "STALLED")
    return 0 if report["ok"] else 1


if __name__ == "__main__":
    sys.exit(main())