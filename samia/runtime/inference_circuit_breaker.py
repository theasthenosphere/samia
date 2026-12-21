"""samia.runtime.inference_circuit_breaker -- GPU inference circuit-breaker (AUD82).

Layer 1 (Owns / Depends):
    Owns:    CircuitBreaker class, toast event emission, audit JSONL logging
    Depends: stdlib (time, json, os, datetime, logging, pathlib)

Layer 2 (What / Why):
    What: In-process circuit-breaker state machine for GPU inference backends.
          Tracks consecutive failure count within a sliding 5-minute window.
          After 2+ failures within the window, marks GPU inference as disabled
          so callers skip the GPU path and fall through to CPU-only or fallback
          backends. Persists audit events to inference_circuit_breaker.jsonl.
          Emits toast events (high severity) to the Atoms AUD68 toast channel
          when the breaker trips.
    Why:  AUD82 root cause: llama-cpp-python's ggml-cuda.cu:97 CUDA fault
          crashes the Python process even when n_gpu_layers=0. A single
          inference fault should never take down 30+ unrelated IPC ops.
          The circuit-breaker pattern converts a hard crash into a graceful
          degradation to CPU-only inference. In-process state (resets on
          daemon restart per D2) avoids disk persistence complexity. The
          5-minute window and 2-failure threshold balance sensitivity against
          transient blips.

Layer 3 (Changelog):
    2026-05-07  AUD82 Phase 2  Initial implementation.
"""
from __future__ import annotations

import datetime
import json
import logging
import os
import time
from pathlib import Path
from typing import Any

_log = logging.getLogger("samia.runtime.inference_circuit_breaker")

# ---------------------------------------------------------------------------
# Constants
# ---------------------------------------------------------------------------

# What: sliding window for consecutive failures.
# Why: 5 minutes balances sensitivity (catches repeated CUDA faults in a
#     single session) against transient blips (one-off OOM during heavy load).
FAILURE_WINDOW_S = 300.0

# What: number of failures within the window that trips the breaker.
# Why: 2 failures is the minimum that distinguishes a pattern from a blip.
FAILURE_THRESHOLD = 2

# What: audit log path for circuit-breaker events.
# Why: persistent audit trail for operator forensics; same asthenos audit dir
#     used by other subsystems.
_AUDIT_DIR = Path.home() / ".local" / "share" / "asthenos" / "audit"
_AUDIT_FILE = _AUDIT_DIR / "inference_circuit_breaker.jsonl"

# What: toast event file path for Atoms AUD68 toast subscriber.
# Why: Atoms polls this file for high-severity events to display as toasts.
#     If the file or directory does not exist, we create it on first write.
_TOAST_DIR = Path.home() / ".local" / "share" / "asthenos" / "atoms"
_TOAST_FILE = _TOAST_DIR / "toast_events.jsonl"


# ---------------------------------------------------------------------------
# CircuitBreaker
# ---------------------------------------------------------------------------


class CircuitBreaker:
    """In-process circuit-breaker for GPU inference backends.

    State is held in memory only -- resets on daemon restart per D2.
    Thread-safe for the single-writer daemon model (no concurrent mutations).
    """

    def __init__(self) -> None:
        self._disabled: bool = False
        self._failure_count: int = 0
        self._first_failure_ts: float = 0.0
        self._last_failure_ts: float = 0.0
        self._trip_ts: float = 0.0

    # -- Query -----------------------------------------------------------

    def is_disabled(self) -> bool:
        """Return True if the breaker has tripped and GPU inference is disabled."""
        return self._disabled

    def state(self) -> dict[str, Any]:
        """Return a serializable snapshot of the breaker state.

        What: exports all internal counters for observability.
        Why: used by inference_reset_cuda IPC op and inference_status to
             surface breaker state to the operator.
        """
        return {
            "disabled": self._disabled,
            "failure_count": self._failure_count,
            "first_failure_ts": self._first_failure_ts,
            "last_failure_ts": self._last_failure_ts,
            "trip_ts": self._trip_ts,
        }

    # -- Mutation --------------------------------------------------------

    def record_failure(
        self,
        backend: str,
        error_class: str,
        error_msg: str,
        fallback_attempted: bool = False,
    ) -> bool:
        """Record an inference failure. Returns True if breaker just tripped.

        What: increments the failure counter; resets the window if the first
              failure is older than FAILURE_WINDOW_S. If counter reaches
              FAILURE_THRESHOLD, trips the breaker and emits audit + toast.
        Why: this is the core state transition. The sliding window prevents
             stale failures from influencing the current decision.
        """
        now = time.monotonic()

        # What: reset window if first failure is stale.
        # Why: failures outside the window are not relevant to the current pattern.
        if self._failure_count > 0 and (now - self._first_failure_ts) > FAILURE_WINDOW_S:
            self._failure_count = 0
            self._first_failure_ts = 0.0

        if self._failure_count == 0:
            self._first_failure_ts = now

        self._failure_count += 1
        self._last_failure_ts = now

        # What: emit audit log entry for every failure.
        # Why: operator forensics -- every failure is recorded regardless of
        #     whether the breaker trips.
        _emit_audit({
            "ts": _utc_iso(),
            "event": "failure_recorded",
            "backend": backend,
            "error_class": error_class,
            "error_msg": error_msg[:500],
            "fallback_attempted": fallback_attempted,
            "failure_count": self._failure_count,
            "window_s": FAILURE_WINDOW_S,
            "threshold": FAILURE_THRESHOLD,
            "disabled": self._disabled,
        })

        tripped = False
        if not self._disabled and self._failure_count >= FAILURE_THRESHOLD:
            self._disabled = True
            self._trip_ts = now
            tripped = True
            _log.warning(
                "circuit-breaker TRIPPED: %d failures in %.0fs window for backend=%s",
                self._failure_count, now - self._first_failure_ts, backend,
            )
            _emit_audit({
                "ts": _utc_iso(),
                "event": "breaker_tripped",
                "backend": backend,
                "failure_count": self._failure_count,
            })
            _emit_toast(
                "GPU inference disabled -- using CPU fallback",
                level="high",
                category="circuit_breaker",
            )
            # AUD84-Phase2-HookB — What: emit a bug node on circuit-breaker trip.
            # AUD84-Phase2-HookB — Why: AUD84 D4 source (d) -- circuit-breaker
            #     trips flow into the bug-discovery pipeline. Dedup prevents
            #     repeated trips from flooding the bug queue (D7).
            _emit_bug_node_on_trip(backend, error_class, error_msg)

        return tripped

    def reset(self) -> dict[str, Any]:
        """Operator-driven reset of the circuit breaker.

        What: clears all failure state and re-enables GPU inference.
        Why: after the operator fixes the underlying CUDA issue, they invoke
             inference_reset_cuda to re-enable GPU paths without restarting
             the daemon. Returns prior state for observability.
        """
        prior = self.state()
        self._disabled = False
        self._failure_count = 0
        self._first_failure_ts = 0.0
        self._last_failure_ts = 0.0
        self._trip_ts = 0.0

        _emit_audit({
            "ts": _utc_iso(),
            "event": "breaker_reset",
            "prior_state": prior,
        })
        _log.info("circuit-breaker RESET by operator (prior: %s)", prior)
        return prior


# ---------------------------------------------------------------------------
# AUD84 Phase 2 -- Bug node emission on trip
# ---------------------------------------------------------------------------


def _emit_bug_node_on_trip(backend: str, error_class: str, error_msg: str) -> None:
    """Emit a bug node when the circuit-breaker trips.

    What: calls bug_records.emit_bug_node with source='circuit_breaker',
          surface set to the backend name, severity='high', and evidence
          pointing to the circuit-breaker audit log.
    Why:  AUD84 source hook (b) -- circuit-breaker trips enter the
          bug-discovery pipeline for operator triage in the Bugs tab.
    """
    try:
        from samia.runtime.bug_records import emit_bug_node
        emit_bug_node(
            source="circuit_breaker",
            surface=f"samia.runtime.{backend}" if "." not in backend else backend,
            severity="high",
            title=f"Circuit-breaker tripped: {error_class}",
            description=(
                f"GPU inference circuit-breaker tripped for backend={backend}.\n"
                f"Error class: {error_class}\n"
                f"Error message: {error_msg[:300]}\n"
                f"The breaker disables GPU inference and falls back to CPU-only."
            ),
            evidence_path=str(_AUDIT_FILE),
            extra_frontmatter={"error_class": error_class},
        )
    except Exception:
        _log.debug("circuit_breaker: bug node emission failed", exc_info=True)


# ---------------------------------------------------------------------------
# Module-level singleton
# ---------------------------------------------------------------------------

# What: single process-wide breaker instance.
# Why: all inference callers share one breaker state. Avoids passing the
#     instance through every call chain.
_breaker = CircuitBreaker()


def get_breaker() -> CircuitBreaker:
    """Return the module-level CircuitBreaker singleton."""
    return _breaker


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------


def _utc_iso() -> str:
    """Return current UTC timestamp in ISO format."""
    return datetime.datetime.now(datetime.timezone.utc).strftime(
        "%Y-%m-%dT%H:%M:%S.%fZ"
    )


def _emit_audit(event: dict) -> None:
    """Append an audit event to the circuit-breaker JSONL log.

    What: writes one JSON line to inference_circuit_breaker.jsonl.
    Why: persistent audit trail for operator forensics. Errors are caught
         and logged so audit emission never crashes the caller.
    """
    try:
        _AUDIT_DIR.mkdir(parents=True, exist_ok=True)
        line = json.dumps(event, separators=(",", ":"), default=str) + "\n"
        fd = os.open(str(_AUDIT_FILE), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            os.write(fd, line.encode("utf-8"))
        finally:
            os.close(fd)
    except Exception:
        _log.debug("audit emit failed", exc_info=True)


def _emit_toast(text: str, *, level: str = "info", category: str = "system") -> None:
    """Emit a toast event to the Atoms AUD68 toast channel.

    What: appends one JSON line to toast_events.jsonl.
    Why: Atoms' toast subscriber polls this file for events to display.
         If the file/directory does not exist yet, we create it. Errors
         are caught so toast emission never crashes the caller.
    """
    event = {
        "ts": _utc_iso(),
        "category": category,
        "level": level,
        "text": text,
    }
    try:
        _TOAST_DIR.mkdir(parents=True, exist_ok=True)
        line = json.dumps(event, separators=(",", ":"), default=str) + "\n"
        fd = os.open(str(_TOAST_FILE), os.O_WRONLY | os.O_CREAT | os.O_APPEND, 0o644)
        try:
            os.write(fd, line.encode("utf-8"))
        finally:
            os.close(fd)
    except Exception:
        _log.debug("toast emit failed", exc_info=True)


# --------------------------------------------------------------------------
# [Asthenosphere] samia.runtime.inference_circuit_breaker
# Author:     code_warrior
# Project:    Asthenosphere — STAM/TIDE
# Updated: 2026-05-07  AUD82 Phase 2 + AUD84 Phase 2 hook (b)
# Lines:   ~240
# Version: 0.1.1
# phase:   AUD82 (GPU inference circuit-breaker)
#           AUD84 Phase 2 hook (b): emit bug node on breaker trip
# layer:   runtime (in-process state machine, audit emitter)
# Stability: alpha
# Status:     active
# --------------------------------------------------------------------------
