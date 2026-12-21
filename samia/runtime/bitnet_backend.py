"""samia.runtime.bitnet_backend — BitNet 1.58-bit subprocess backend for daemon.

Layer 1 (Owns / Depends):
    Owns:    BitNetBackend, register()
    Depends: stdlib only (subprocess, os, time, logging, pathlib).

Layer 2 (What / Why):
    What: Implements the InferenceBackend Protocol via subprocess to the
          bitnet.cpp llama-cli binary at
          ~/Asthenosphere/src/bitnet/build/bin/llama-cli. Loads BitNet 1.58-bit
          GGUF models. Same complete()/compare()/is_loaded()/reset() surface
          as LlamaCppBackend so the daemon's _resolve_backend() can route
          requests with `backend=bitnet`.
    Why:  AUD29.2 — adds 1.58-bit ternary inference path for cost/perf tradeoffs
          (smaller memory footprint, CPU-only, useful when GPU is busy).
          Subprocess (not Python bindings) for v0.1 — keeps the daemon python
          venv clean. Bindings can come as a later optimization.

Public API:
    BitNetBackend(model_path, binary_path=None, n_ctx=2048, n_threads=-1)
    register(daemon_inference_module) — call from inference.register_ops()

Env vars (read at construction time):
    ASTHENOS_BITNET_MODEL  — path to BitNet GGUF (required for actual use)
    ASTHENOS_BITNET_BIN    — override binary path (default: built-in)
    ASTHENOS_BITNET_THREADS — override thread count (default: cpu_count // 2)

Telemetry:
    Inherits the daemon's existing TelemetryEmitter via _resolve_backend()
    routing. Events are tagged backend="BitNetBackend" automatically.
"""
from __future__ import annotations

import logging
import os
import subprocess
import time
from pathlib import Path
from typing import Any, Optional

_log = logging.getLogger(__name__)

DEFAULT_BINARY = Path.home() / "Asthenosphere" / "src" / "bitnet" / "build" / "bin" / "llama-cli"
DEFAULT_N_CTX = 2048
DEFAULT_N_PREDICT = 256
DEFAULT_TEMPERATURE = 0.0


class BitNetBackend:
    """Subprocess-based BitNet 1.58-bit inference backend.

    Lazy: validates binary + model paths on construction; deferred subprocess
    invocation on first complete()/compare(). On subprocess error, caches
    the error in self._load_error with a 60s TTL (matches LlamaCppBackend
    AUD28.7 V1 resilience pattern).
    """

    _LOAD_ERROR_TTL_S = 60.0

    def __init__(
        self,
        model_path: Optional[str] = None,
        *,
        binary_path: Optional[str] = None,
        n_ctx: int = DEFAULT_N_CTX,
        n_threads: int = -1,
    ) -> None:
        self._model_path = model_path or os.environ.get("ASTHENOS_BITNET_MODEL", "")
        self._binary_path = Path(
            binary_path or os.environ.get("ASTHENOS_BITNET_BIN") or DEFAULT_BINARY
        )
        self._n_ctx = int(n_ctx)
        if n_threads < 0:
            n_threads_env = os.environ.get("ASTHENOS_BITNET_THREADS")
            if n_threads_env:
                n_threads = int(n_threads_env)
            else:
                # Default to half the cores — leaves headroom for daemon + GPU jobs.
                n_threads = max(1, (os.cpu_count() or 2) // 2)
        self._n_threads = int(n_threads)
        self._loaded_once = False
        self._load_error: Optional[str] = None
        self._load_error_ts: float = 0.0

    # ----- InferenceBackend Protocol surface -----

    def is_loaded(self) -> bool:
        """True if binary + model exist and we've completed at least one call."""
        return self._loaded_once and self._load_error is None

    def reset(self) -> dict[str, Any]:
        """Clear cached load error (matches LlamaCppBackend.reset())."""
        had_error = self._load_error is not None
        self._load_error = None
        self._load_error_ts = 0.0
        return {"cleared_error": had_error, "loaded": self._loaded_once}

    def complete(
        self,
        prompt: str,
        *,
        max_tokens: int = DEFAULT_N_PREDICT,
        temperature: float = DEFAULT_TEMPERATURE,
        stop: list[str] | None = None,
    ) -> str:
        self._raise_if_unhealthy()
        cmd = self._build_cmd(prompt, max_tokens=max_tokens,
                               temperature=temperature, stop=stop or [])
        t0 = time.monotonic()
        try:
            proc = subprocess.run(
                cmd, capture_output=True, text=True,
                timeout=max(60, max_tokens * 2),  # rough TPS-aware ceiling
            )
        except subprocess.TimeoutExpired as exc:
            self._record_error(f"bitnet subprocess timeout after {exc.timeout}s")
            raise RuntimeError(self._load_error) from exc
        except OSError as exc:
            self._record_error(f"bitnet subprocess exec failed: {exc}")
            raise RuntimeError(self._load_error) from exc

        elapsed = time.monotonic() - t0
        if proc.returncode != 0:
            self._record_error(
                f"bitnet exit={proc.returncode}: {(proc.stderr or '')[:300]}"
            )
            raise RuntimeError(self._load_error)
        text = (proc.stdout or "").strip()
        if not self._loaded_once:
            _log.info("bitnet first completion: %d chars in %.2fs", len(text), elapsed)
            self._loaded_once = True
        return text

    def compare(self, fact_a: str, fact_b: str) -> tuple[bool, str, float]:
        """Structured contradiction judge — same prompt template as LlamaCppBackend."""
        prompt = (
            "You are a fact-comparison judge. Given two facts, decide if they "
            "contradict each other. Reply ONLY with JSON of this exact shape:\n"
            '{"contradicts": true|false, "rationale": "<short>", "confidence": 0.0-1.0}\n\n'
            f"FACT A: {fact_a}\nFACT B: {fact_b}\n\nJSON:"
        )
        raw = self.complete(prompt, max_tokens=200, temperature=0.0)
        # Reuse LlamaCppBackend's heuristic by inlining a minimal version.
        import json as _json
        import re as _re
        try:
            j = _json.loads(raw)
            return (
                bool(j.get("contradicts", False)),
                str(j.get("rationale", ""))[:200],
                max(0.0, min(1.0, float(j.get("confidence", 0.7)))),
            )
        except (ValueError, TypeError):
            cm = _re.search(r"\bcontradicts?[\"'\s:]+(true|false)\b", raw or "", _re.IGNORECASE)
            contradicts = bool(cm and cm.group(1).lower() == "true")
            rm = _re.search(r'rationale[\"\'\s:]+\"?([^\"\n}]+)', raw or "", _re.IGNORECASE)
            rationale = (rm.group(1).strip() if rm else (raw or "")[:200])[:200]
            return contradicts, rationale, 0.5

    # ----- internals -----

    def _raise_if_unhealthy(self) -> None:
        # AUD28.7 V1 TTL pattern.
        if self._load_error is not None:
            err_age = time.monotonic() - self._load_error_ts
            if err_age < self._LOAD_ERROR_TTL_S:
                raise RuntimeError(self._load_error)
            _log.info("clearing cached bitnet error after %.1fs", err_age)
            self._load_error = None
        if not self._binary_path.exists():
            self._record_error(f"binary not found: {self._binary_path}")
            raise FileNotFoundError(self._load_error)
        if not self._model_path:
            self._record_error("ASTHENOS_BITNET_MODEL not set; no model to load")
            raise RuntimeError(self._load_error)
        if not Path(self._model_path).exists():
            self._record_error(f"model file not found: {self._model_path}")
            raise FileNotFoundError(self._load_error)

    def _record_error(self, msg: str) -> None:
        self._load_error = msg
        self._load_error_ts = time.monotonic()
        _log.warning("bitnet: %s", msg)

    def _build_cmd(
        self, prompt: str, *, max_tokens: int, temperature: float, stop: list[str],
    ) -> list[str]:
        # Non-interactive completion is the default for this llama-cli build;
        # we just don't pass -cnv. --simple-io keeps subprocess pipes clean.
        cmd: list[str] = [
            str(self._binary_path),
            "-m", self._model_path,
            "-p", prompt,
            "-n", str(max_tokens),
            "--temp", f"{temperature}",
            "-c", str(self._n_ctx),
            "-t", str(self._n_threads),
            "--no-display-prompt",
            "--simple-io",
        ]
        for s in stop[:4]:  # llama-cli accepts multiple -r; cap at 4 for sanity
            cmd.extend(["-r", s])
        return cmd


def register(inference_module: Any) -> Optional[BitNetBackend]:
    """Module-load entry: instantiate BitNetBackend and register with daemon.

    Called from samia.runtime.inference.register_ops() AFTER the LlamaCpp
    backend is registered. Idempotent. Returns the backend instance or None
    if neither model env var nor default binary path exists.
    """
    model = os.environ.get("ASTHENOS_BITNET_MODEL", "")
    binary = Path(os.environ.get("ASTHENOS_BITNET_BIN") or DEFAULT_BINARY)
    if not binary.exists():
        _log.info("bitnet: binary not at %s; backend not registered", binary)
        return None
    backend = BitNetBackend(model_path=model)
    inference_module.register_backend("bitnet", backend)
    if not model:
        _log.info("bitnet: registered (binary present, model not yet configured)")
    else:
        _log.info("bitnet: registered with model=%s", model)
    return backend


# --------------------------------------------------------------------------
# [Asthenosphere] samia.runtime.bitnet_backend
# Author:     code_warrior
# Project:    Asthenosphere — STAM/TIDE
# Updated: 2026-05-06  AUD29.2
# Lines:   ~190
# Version: 0.1.0
# phase:   AUD29.2 (BitNet subprocess backend)
# layer:   runtime backend (subprocess-based, plugs into _resolve_backend)
# Stability: alpha (no model installed yet; binary verified at construction)
# Status:     active
# --------------------------------------------------------------------------
