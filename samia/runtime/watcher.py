"""samia.runtime.watcher — filesystem watcher for the STAM/TIDE memory runtime.

Layer 1 (Owns / Depends):
    Owns:    start, stop — the public API samia.runtime.daemon drives: spawn the
                 watcher + worker thread pair, then signal/join and drain them.
             suppress_self — context manager that ignores events on a path for
                 5s so the daemon's own writes don't loop back as work.
    Depends: stdlib only (contextlib, threading, time, pathlib, typing). All
             dispatch backends are imported LAZILY and are optional: the inotify
             backends (inotify_simple, pyinotify) are probed once at import via
             _detect_backend and fall back to mtime polling when absent;
             samia.core.compact_index.regenerate (MEMORY.md) and
             samia.core.vector.build (vector index) are resolved/imported only
             when their actions fire, and are deliberately absent in the public
             carve.
Layer 2 (What / Why):
    What: watches nodes/, chains/, pool/, and MEMORY.md for external writes; a
          changed file is classified and one or more named actions are scheduled
          with a debounce delay onto an internal queue. A worker thread fires
          each action once its timestamp matures (vector_index_incremental,
          memory_md_regen), reusing the latest event's timer per action.
    Why:  external edits to the memory tree must trigger maintenance (reindex,
          MEMORY.md regen) without the daemon re-triggering itself. Debouncing
          collapses a burst of writes into one job; suppress_self plus ignoring
          MEMORY.md events breaks the regen→write→regen loop; resolving the
          optional backends once keeps a deliberately-absent feature a quiet skip
          rather than a per-event ImportError.
Layer 3 (Changelog):
    Backends tried in order: inotify_simple (best latency) → pyinotify →
    polling (universal mtime fallback, 2s scan). Design doc:
    plans/sam_ia_runtime_design.md, sections 1.2, 4.3, 6.1.
"""

from __future__ import annotations

import contextlib
import threading
import time
from pathlib import Path
from typing import Callable

# ---------------------------------------------------------------------------
# Action queue -- debounced job scheduler
# ---------------------------------------------------------------------------

# Each entry: {action_name: fire_after_timestamp}
# Newer events overwrite older ones (the debounce).
_action_queue: dict[str, float] = {}
_queue_lock = threading.Lock()


def _schedule(action: str, delay_s: float) -> None:
    """Enqueue an action to fire after *delay_s* seconds from now."""
    fire_at = time.monotonic() + delay_s
    with _queue_lock:
        _action_queue[action] = fire_at


# ---------------------------------------------------------------------------
# Self-write suppression (loop prevention)
# ---------------------------------------------------------------------------

_suppress_set: dict[str, float] = {}
_suppress_lock = threading.Lock()
_SUPPRESS_TTL = 5.0


@contextlib.contextmanager
def suppress_self(path: str | Path):
    """Context manager: events on *path* are ignored for 5 seconds."""
    key = str(Path(path).resolve())
    with _suppress_lock:
        _suppress_set[key] = time.monotonic() + _SUPPRESS_TTL
    try:
        yield
    finally:
        pass  # entry expires naturally via TTL


def _is_suppressed(path: str | Path) -> bool:
    key = str(Path(path).resolve())
    with _suppress_lock:
        expires = _suppress_set.get(key)
        if expires is None:
            return False
        if time.monotonic() < expires:
            return True
        del _suppress_set[key]
        return False


def _gc_suppress() -> None:
    """Remove expired entries from the suppression set."""
    now = time.monotonic()
    with _suppress_lock:
        expired = [k for k, v in _suppress_set.items() if now >= v]
        for k in expired:
            del _suppress_set[k]


# ---------------------------------------------------------------------------
# Event classification
# ---------------------------------------------------------------------------

# _classify — What: route a changed path to the action(s) its location implies.
def _classify(path: Path, memory_dir: Path, log_fn: Callable) -> None:
    """Classify a changed file and schedule the appropriate action(s)."""
    if _is_suppressed(path):
        return

    rel = path.relative_to(memory_dir)
    parts = rel.parts

    # MEMORY.md -- ignore (we generate it; loop prevention)
    if rel.name == "MEMORY.md" and len(parts) == 1:
        return

    # nodes/*.md
    if len(parts) == 2 and parts[0] == "nodes" and rel.suffix == ".md":
        log_fn("watcher: node changed: %s", rel)
        _schedule("vector_index_incremental", 30.0)
        _schedule("memory_md_regen", 60.0)
        return

    # chains/*.json
    if len(parts) == 2 and parts[0] == "chains" and rel.suffix == ".json":
        log_fn("watcher: chain changed: %s", rel)
        _schedule("memory_md_regen", 60.0)
        return

    # pool/*
    if len(parts) >= 2 and parts[0] == "pool":
        log_fn("watcher: pool changed: %s", rel)
        return
# _classify — Why: the directory/suffix shape of a path is the only signal needed
#     to decide which maintenance jobs a write implies, so dispatch is a flat match
#     here; MEMORY.md is dropped because the daemon generates it (loop prevention).


# ---------------------------------------------------------------------------
# Optional dispatch backends -- resolved once, may be absent in the release
# ---------------------------------------------------------------------------

# What: resolve compact_index.regenerate (the MEMORY.md regenerator) once at
#       import, mirroring scheduler's _resolve_* Optional-callable pattern.
# Why:  core/compact_index.py is a DEV-ONLY module excluded from the public
#       MEMORY-CORE carve (it is not in port_samia.sh's manifest). Importing it
#       lazily inside the dispatch loop meant every node change fired an
#       ImportError that was caught and logged as a per-action "failed" line --
#       noisy and misleading (a deliberately-absent optional feature is not a
#       failure). Resolving once lets the dispatcher SKIP the action with a
#       single debug log when the module does not ship, and stay fail-soft.

def _resolve_compact_regenerate() -> Callable | None:
    """Import compact_index.regenerate, or None when it does not ship."""
    try:
        from samia.core.compact_index import regenerate
        return regenerate
    except Exception:
        return None


_COMPACT_REGENERATE_FN = _resolve_compact_regenerate()
_compact_skip_logged = False  # one-time debug-log latch for the absent case


# ---------------------------------------------------------------------------
# Action dispatcher -- fires matured actions
# ---------------------------------------------------------------------------

# _dispatch_actions — What: drain matured queue entries and run each named job.
def _dispatch_actions(memory_dir: Path, log_fn: Callable) -> None:
    """Fire all actions whose timestamps have passed."""
    global _compact_skip_logged
    now = time.monotonic()
    ready: list[str] = []
    # CollectReady — What: snapshot matured actions and remove them under the lock
    #     before firing, so the slow job bodies run outside the critical section.
    with _queue_lock:
        for action, fire_at in list(_action_queue.items()):
            if now >= fire_at:
                ready.append(action)
                del _action_queue[action]

    for action in ready:
        try:
            if action == "vector_index_incremental":
                log_fn("watcher: firing vector_index_incremental")
                from samia.core.vector import build
                build(memory_dir, rebuild=False)
            elif action == "memory_md_regen":
                # What: skip (not fail) when compact_index does not ship.
                # Why: in the public release the MEMORY.md regenerator is absent
                #      by design; a debounced regen request for an unavailable
                #      backend is a no-op, logged once at debug, never a per-fire
                #      ERROR line.
                if _COMPACT_REGENERATE_FN is None:
                    if not _compact_skip_logged:
                        log_fn("watcher: memory_md_regen unavailable "
                               "(compact_index not in this build) — skipping")
                        _compact_skip_logged = True
                    continue
                log_fn("watcher: firing memory_md_regen")
                with suppress_self(memory_dir / "MEMORY.md"):
                    _COMPACT_REGENERATE_FN(memory_dir)
            else:
                log_fn("watcher: unknown action %s — skipped", action)
        except Exception as exc:
            log_fn("watcher: action %s failed: %s", action, exc)
# _dispatch_actions — Why: each job is wrapped so one failing action logs and the
#     rest still fire; the per-action try/except keeps a transient reindex error
#     from stalling the worker loop or losing the other matured jobs.


# ---------------------------------------------------------------------------
# Backend detection
# ---------------------------------------------------------------------------

_BACKEND: str = "none"


def _detect_backend() -> str:
    """Return the best available backend name."""
    try:
        import inotify_simple  # noqa: F401
        return "inotify_simple"
    except ImportError:
        pass
    try:
        import pyinotify  # noqa: F401
        return "pyinotify"
    except ImportError:
        pass
    return "polling"


_BACKEND = _detect_backend()


# ---------------------------------------------------------------------------
# Backend: inotify_simple
# ---------------------------------------------------------------------------

# _watch_inotify_simple — What: add an inotify watch on each memory subdir and
#     classify every CLOSE_WRITE / MOVED_TO event until stop_event is set.
def _watch_inotify_simple(memory_dir: Path, log_fn: Callable,
                          stop_event: threading.Event) -> None:
    """Watch using inotify_simple (lowest overhead)."""
    import inotify_simple  # type: ignore[import-untyped]

    inotify = inotify_simple.INotify()
    flags = inotify_simple.flags.CLOSE_WRITE | inotify_simple.flags.MOVED_TO

    wd_map: dict[int, Path] = {}
    nodes_dir = memory_dir / "nodes"
    chains_dir = memory_dir / "chains"
    pool_dir = memory_dir / "pool"

    for d in (nodes_dir, chains_dir, pool_dir):
        if d.is_dir():
            wd = inotify.add_watch(str(d), flags)
            wd_map[wd] = d
    # MEMORY.md lives in memory_dir itself
    if memory_dir.is_dir():
        wd = inotify.add_watch(str(memory_dir), flags)
        wd_map[wd] = memory_dir

    while not stop_event.is_set():
        events = inotify.read(timeout=1000)
        for ev in events:
            parent = wd_map.get(ev.wd)
            if parent is None or not ev.name:
                continue
            full = parent / ev.name
            _classify(full, memory_dir, log_fn)

    inotify.close()
# _watch_inotify_simple — Why: CLOSE_WRITE/MOVED_TO (not raw MODIFY) fire once per
#     completed write, avoiding mid-write partial reads; the 1s read timeout makes
#     the loop poll stop_event promptly so stop() joins without a long block.


# ---------------------------------------------------------------------------
# Backend: pyinotify
# ---------------------------------------------------------------------------

def _watch_pyinotify(memory_dir: Path, log_fn: Callable,
                     stop_event: threading.Event) -> None:
    """Watch using pyinotify."""
    import pyinotify  # type: ignore[import-untyped]

    wm = pyinotify.WatchManager()
    mask = pyinotify.IN_CLOSE_WRITE | pyinotify.IN_MOVED_TO

    class Handler(pyinotify.ProcessEvent):
        def process_default(self, event):
            if event.pathname:
                _classify(Path(event.pathname), memory_dir, log_fn)

    handler = Handler()
    notifier = pyinotify.Notifier(wm, handler, timeout=1000)

    for d in (memory_dir / "nodes", memory_dir / "chains",
              memory_dir / "pool", memory_dir):
        if d.is_dir():
            wm.add_watch(str(d), mask, rec=False)

    while not stop_event.is_set():
        if notifier.check_events(timeout=1000):
            notifier.read_events()
            notifier.process_events()

    notifier.stop()


# ---------------------------------------------------------------------------
# Backend: polling (universal fallback)
# ---------------------------------------------------------------------------

# _watch_polling — What: snapshot every watched file's mtime each tick and
#     classify any path that is new or whose mtime advanced since last scan.
def _watch_polling(memory_dir: Path, log_fn: Callable,
                   stop_event: threading.Event) -> None:
    """Poll mtime every 2 seconds. No external deps required."""
    POLL_INTERVAL = 2.0

    def _scan_targets() -> dict[str, float]:
        """Build {path_str: mtime} for all watched files."""
        state: dict[str, float] = {}
        nodes_dir = memory_dir / "nodes"
        if nodes_dir.is_dir():
            for p in nodes_dir.glob("*.md"):
                try:
                    state[str(p)] = p.stat().st_mtime
                except OSError:
                    pass
        chains_dir = memory_dir / "chains"
        if chains_dir.is_dir():
            for p in chains_dir.glob("*.json"):
                try:
                    state[str(p)] = p.stat().st_mtime
                except OSError:
                    pass
        pool_dir = memory_dir / "pool"
        if pool_dir.is_dir():
            for p in pool_dir.iterdir():
                try:
                    state[str(p)] = p.stat().st_mtime
                except OSError:
                    pass
        mem_md = memory_dir / "MEMORY.md"
        if mem_md.exists():
            try:
                state[str(mem_md)] = mem_md.stat().st_mtime
            except OSError:
                pass
        return state

    prev = _scan_targets()

    while not stop_event.is_set():
        stop_event.wait(POLL_INTERVAL)
        if stop_event.is_set():
            break
        curr = _scan_targets()
        # Detect new or modified files
        for path_str, mtime in curr.items():
            old_mtime = prev.get(path_str)
            if old_mtime is None or mtime > old_mtime:
                _classify(Path(path_str), memory_dir, log_fn)
        prev = curr
# _watch_polling — Why: the universal fallback when no inotify backend ships; it
#     waits ON stop_event (not time.sleep) so a stop request wakes it mid-interval,
#     and per-file stat errors are swallowed so one missing file never aborts a scan.


# ---------------------------------------------------------------------------
# Worker thread -- scans action queue every 5s
# ---------------------------------------------------------------------------

def _worker_loop(memory_dir: Path, log_fn: Callable,
                 stop_event: threading.Event) -> None:
    """Periodically dispatch matured actions."""
    SCAN_INTERVAL = 5.0
    while not stop_event.is_set():
        stop_event.wait(SCAN_INTERVAL)
        if stop_event.is_set():
            break
        _gc_suppress()
        _dispatch_actions(memory_dir, log_fn)


# ---------------------------------------------------------------------------
# Module state
# ---------------------------------------------------------------------------

_stop_event: threading.Event | None = None
_watcher_thread: threading.Thread | None = None
_worker_thread: threading.Thread | None = None


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

def start(memory_dir: str | Path, log_fn: Callable) -> None:
    """Spawn watcher and worker threads.

    Parameters
    ----------
    memory_dir : path to the memory root directory
    log_fn     : callable(msg, *args) for structured logging
    """
    global _stop_event, _watcher_thread, _worker_thread

    memory_dir = Path(memory_dir)
    _stop_event = threading.Event()

    log_fn("watcher: backend=%s", _BACKEND)

    # ChooseBackend — What: pick the watch loop matching the backend probed at import.
    if _BACKEND == "inotify_simple":
        target = _watch_inotify_simple
    elif _BACKEND == "pyinotify":
        target = _watch_pyinotify
    else:
        target = _watch_polling

    # SpawnThreads — What: run the watch loop and the queue-draining worker as two
    #     daemon threads, so an unjoined watcher never blocks interpreter exit.
    _watcher_thread = threading.Thread(
        target=target,
        args=(memory_dir, log_fn, _stop_event),
        name="samia-watcher",
        daemon=True,
    )
    _worker_thread = threading.Thread(
        target=_worker_loop,
        args=(memory_dir, log_fn, _stop_event),
        name="samia-watcher-worker",
        daemon=True,
    )
    _watcher_thread.start()
    _worker_thread.start()
# SpawnThreads — Why: the watcher and worker are split so event capture (latency-
#     sensitive) is never delayed by a slow maintenance job firing — the worker owns
#     the debounce timing and the watcher only enqueues.


def stop() -> None:
    """Signal threads to stop, join them, clear module state."""
    global _stop_event, _watcher_thread, _worker_thread

    if _stop_event is None:
        return

    _stop_event.set()

    if _watcher_thread is not None:
        _watcher_thread.join(timeout=5.0)
        _watcher_thread = None

    if _worker_thread is not None:
        _worker_thread.join(timeout=5.0)
        _worker_thread = None

    _stop_event = None

    # Drain queues
    with _queue_lock:
        _action_queue.clear()
    with _suppress_lock:
        _suppress_set.clear()
# stop — Why: the bounded join (5s) tolerates a thread parked in a backend read,
#     and clearing both module-global queues leaves no stale debounce/suppress entry
#     to fire on the next start() — stop/start is a clean restart, not a resume.


# --------------------------------------------------------------------------
# [Asthenosphere] samia.runtime.watcher
# Author:     code_warrior
# Project:    Asthenosphere — STAM/TIDE
# Version:    1.0.0
# Phase:      Runtime layer of the STAM/TIDE memory daemon (samia.runtime.daemon).
# Layer:      runtime
# Role:       filesystem watcher for the STAM/TIDE memory runtime
# Stability:  evolving -- backend probe order and debounce delays may shift.
# ErrorModel: fails SOFT throughout — optional backends/actions that do not ship
#             are skipped (one-time debug log), each dispatched action is wrapped
#             so one failure logs and the rest still fire, and per-file stat errors
#             during polling are swallowed. No public call raises for an absent
#             feature; stop() is a no-op when never started.
# Depends:    contextlib, threading, time, pathlib, typing (stdlib).
#             inotify_simple / pyinotify (optional, probed at import; mtime polling
#             fallback). samia.core.compact_index.regenerate and
#             samia.core.vector.build (optional, imported when their actions fire).
# Exposes:    start, stop, suppress_self.
# Lines:      ~495
# Updated:    2026-06-14
# Status:     active
# --------------------------------------------------------------------------
