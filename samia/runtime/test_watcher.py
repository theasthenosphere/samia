#!/usr/bin/env python3
"""Acceptance test for samia.runtime.watcher.

Run from the tools/ directory:
  python3 -m samia.runtime.test_watcher

Tests:
  1. start() spawns threads with polling backend
  2. Touching a node file is detected and logged within 5s
  3. Action queue contains vector_index_incremental and memory_md_regen
  4. Test file cleanup
  5. stop() joins threads cleanly
  6. Unit checks: _classify, suppress_self, _schedule
"""

from __future__ import annotations

import shutil
import tempfile
import time
from pathlib import Path

from samia.runtime.watcher import (
    _action_queue,
    _classify,
    _is_suppressed,
    _queue_lock,
    _schedule,
    _BACKEND,
    start,
    stop,
    suppress_self,
)


def _run() -> None:
    failures: list[str] = []

    # ---- Unit checks (no threads) ----

    # _schedule
    _schedule("test_action", 10.0)
    with _queue_lock:
        if "test_action" not in _action_queue:
            failures.append("_schedule did not enqueue action")
        _action_queue.clear()
    print("  unit: _schedule OK")

    # suppress_self
    with suppress_self("/tmp/_suppress_test"):
        if not _is_suppressed("/tmp/_suppress_test"):
            failures.append("suppress_self not active inside context")
    print("  unit: suppress_self OK")

    # _classify: nodes/*.md -> two actions
    logged: list[str] = []
    def mock_log(msg, *args):
        logged.append(msg % args if args else msg)

    fake = Path("/tmp/_fake_mem")
    _classify(fake / "nodes" / "foo.md", fake, mock_log)
    with _queue_lock:
        if "vector_index_incremental" not in _action_queue:
            failures.append("classify nodes/*.md missing vector action")
        if "memory_md_regen" not in _action_queue:
            failures.append("classify nodes/*.md missing regen action")
        _action_queue.clear()
    if not any("node changed" in m for m in logged):
        failures.append("classify nodes/*.md did not log")
    print("  unit: _classify nodes OK")

    # _classify: chains/*.json -> regen only
    logged.clear()
    _classify(fake / "chains" / "c.json", fake, mock_log)
    with _queue_lock:
        if "vector_index_incremental" in _action_queue:
            failures.append("classify chains should not schedule vector")
        if "memory_md_regen" not in _action_queue:
            failures.append("classify chains missing regen")
        _action_queue.clear()
    print("  unit: _classify chains OK")

    # _classify: MEMORY.md -> ignored
    logged.clear()
    _classify(fake / "MEMORY.md", fake, mock_log)
    with _queue_lock:
        if _action_queue:
            failures.append("classify MEMORY.md should not schedule anything")
    if logged:
        failures.append("classify MEMORY.md should not log")
    print("  unit: _classify MEMORY.md ignored OK")

    # _classify: pool/* -> log only
    logged.clear()
    _classify(fake / "pool" / "pool.json", fake, mock_log)
    with _queue_lock:
        if _action_queue:
            failures.append("classify pool should not schedule anything")
        _action_queue.clear()
    if not any("pool changed" in m for m in logged):
        failures.append("classify pool did not log")
    print("  unit: _classify pool OK")

    # ---- Integration: start/stop with real temp dir ----

    tmpdir = Path(tempfile.mkdtemp(prefix="samia_watcher_test_"))
    (tmpdir / "nodes").mkdir()
    (tmpdir / "chains").mkdir()
    (tmpdir / "pool").mkdir()

    int_log: list[str] = []
    def int_log_fn(msg, *args):
        int_log.append(msg % args if args else msg)

    print(f"  integration: backend={_BACKEND}")
    start(tmpdir, int_log_fn)
    print("  integration: start OK")

    # Let polling do initial scan
    time.sleep(3)

    # Write test node
    test_file = tmpdir / "nodes" / "_watcher_test.md"
    test_file.write_text("---\nname: t\n---\nbody", encoding="utf-8")
    print(f"  integration: wrote {test_file.name}")

    # Wait for detection (poll interval 2s + margin)
    time.sleep(5)

    node_logged = any("_watcher_test.md" in m for m in int_log)
    if not node_logged:
        failures.append(f"integration: node event not logged; log={int_log}")
    else:
        print("  integration: node event logged OK")

    with _queue_lock:
        has_vector = "vector_index_incremental" in _action_queue
        has_regen = "memory_md_regen" in _action_queue
    if not has_vector:
        failures.append("integration: vector_index_incremental not in queue")
    if not has_regen:
        failures.append("integration: memory_md_regen not in queue")
    print(f"  integration: queue OK (vector={has_vector}, regen={has_regen})")

    # Cleanup
    test_file.unlink(missing_ok=True)
    stop()
    print("  integration: stop OK")

    from samia.runtime import watcher as _w
    if _w._watcher_thread is not None:
        failures.append("watcher thread not None after stop")
    if _w._worker_thread is not None:
        failures.append("worker thread not None after stop")
    print("  integration: threads joined OK")

    shutil.rmtree(tmpdir)

    # ---- Report ----
    print()
    if failures:
        for f in failures:
            print(f"FAIL: {f}")
        raise SystemExit(1)
    else:
        print("=== ALL ACCEPTANCE TESTS PASSED ===")


if __name__ == "__main__":
    _run()
