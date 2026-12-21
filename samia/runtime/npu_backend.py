"""samia.runtime.npu_backend — NPU inference backend (AMD XDNA via BBQ engine).

Layer 1 (Owns / Depends):
    Owns:    NpuBackend, register()
    Depends: stdlib (sys, os, time, logging, pathlib, threading) + lazy
             optional imports of a BBQ engine bridge and tokenizer when present.

Layer 2 (What / Why):
    What: Implements InferenceBackend Protocol via a local BBQ C inference
          engine (libbbq.so + amdxdna NPU). Lazy-loads library +
          model + tokenizer on first call, then complete()/compare() route
          through the daemon's _resolve_backend("npu") path.
    Why:  AUD29.1 — adds AMD XDNA NPU dispatch path. Plugs the BBQ engine
          into the daemon's unified inference surface so callers can request
          NPU-accelerated inference via backend="npu" without knowing about
          ctypes, libbbq.so, or BBQ's tokenizer plumbing.

Integration:
    Adds the configured BBQ source directory to sys.path on first use. Required
    deps: libbbq.so, tokenizer.json next to the GGUF, and the amdxdna driver
    loaded (/dev/accel/accel0 present).

Public API:
    NpuBackend(model_path) — InferenceBackend Protocol surface
    register(daemon_inference_module) — module-load entry

Env vars:
    ASTHENOS_NPU_MODEL    — path to GGUF model file (required for actual use)
    ASTHENOS_BBQ_DEV_SRC  — override the BBQ source path (default:
                            ~/.local/share/asthenos/bbq/src)

Telemetry:
    Inherits the daemon's TelemetryEmitter via _resolve_backend() routing.
    Events tagged backend="NpuBackend".
"""
from __future__ import annotations

import logging
import os
import sys
import threading
import time
from pathlib import Path
from typing import Any, Optional

_log = logging.getLogger(__name__)

DEFAULT_BBQ_DEV_SRC = Path.home() / ".local" / "share" / "asthenos" / "bbq" / "src"
DEFAULT_MAX_TOKENS = 256
DEFAULT_TEMPERATURE = 0.0  # NPU path: top_k sampling; temperature unused in current bridge
DEFAULT_TOP_K = 10


class NpuBackend:
    """AMD XDNA NPU inference via BBQ engine ctypes bridge.

    Single-tenant: one InferenceEngine + tokenizer instance for the daemon's
    lifetime. Lazy: library + model load on first complete()/compare().
    Errors cache for 60s (matches AUD28.7 V1 pattern).
    """

    _LOAD_ERROR_TTL_S = 60.0

    def __init__(
        self,
        model_path: Optional[str] = None,
        *,
        bbq_dev_src: Optional[str] = None,
        top_k: int = DEFAULT_TOP_K,
    ) -> None:
        self._model_path = model_path or os.environ.get("ASTHENOS_NPU_MODEL", "")
        self._bbq_dev_src = Path(
            bbq_dev_src or os.environ.get("ASTHENOS_BBQ_DEV_SRC") or DEFAULT_BBQ_DEV_SRC
        )
        self._top_k = int(top_k)
        self._engine: Any = None
        self._tokenizer: Any = None
        self._load_error: Optional[str] = None
        self._load_error_ts: float = 0.0
        # Generation is single-tenant on the NPU; serialize concurrent calls.
        self._lock = threading.Lock()

    # ----- InferenceBackend Protocol surface -----

    def is_loaded(self) -> bool:
        return (
            self._engine is not None
            and getattr(self._engine, "ready", False)
            and self._tokenizer is not None
            and self._load_error is None
        )

    def reset(self) -> dict[str, Any]:
        had_error = self._load_error is not None
        self._load_error = None
        self._load_error_ts = 0.0
        return {"cleared_error": had_error, "loaded": self.is_loaded()}

    def complete(
        self,
        prompt: str,
        *,
        max_tokens: int = DEFAULT_MAX_TOKENS,
        temperature: float = DEFAULT_TEMPERATURE,
        stop: list[str] | None = None,
    ) -> str:
        with self._lock:
            self._ensure_loaded()
            t0 = time.monotonic()
            token_ids = self._tokenizer.encode(prompt)
            try:
                results = self._engine.generate_native(
                    token_ids, max_tokens=max_tokens, top_k=self._top_k,
                )
            except Exception as exc:
                self._record_error(f"generate_native raised: {exc}")
                raise RuntimeError(self._load_error) from exc
            out_ids = [tok for (tok, _tps) in results] if results else []
            text = self._tokenizer.decode(out_ids) if out_ids else ""
            # Apply stop sequences post-hoc — bridge doesn't support stop natively.
            if stop:
                for s in stop:
                    idx = text.find(s)
                    if idx >= 0:
                        text = text[:idx]
                        break
            elapsed = time.monotonic() - t0
            _log.info(
                "npu generation: %d→%d tokens in %.2fs (%.1f tok/s)",
                len(token_ids), len(out_ids), elapsed,
                len(out_ids) / elapsed if elapsed > 0 else 0.0,
            )
            return text

    def compare(self, fact_a: str, fact_b: str) -> tuple[bool, str, float]:
        prompt = (
            "You are a fact-comparison judge. Given two facts, decide if they "
            "contradict each other. Reply ONLY with JSON of this exact shape:\n"
            '{"contradicts": true|false, "rationale": "<short>", "confidence": 0.0-1.0}\n\n'
            f"FACT A: {fact_a}\nFACT B: {fact_b}\n\nJSON:"
        )
        raw = self.complete(prompt, max_tokens=200)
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

    def _ensure_loaded(self) -> None:
        if self.is_loaded():
            return
        if self._load_error is not None:
            err_age = time.monotonic() - self._load_error_ts
            if err_age < self._LOAD_ERROR_TTL_S:
                raise RuntimeError(self._load_error)
            _log.info("clearing cached npu error after %.1fs", err_age)
            self._load_error = None

        if not self._model_path:
            self._record_error("ASTHENOS_NPU_MODEL not set; no model to load")
            raise RuntimeError(self._load_error)
        if not Path(self._model_path).exists():
            self._record_error(f"model file not found: {self._model_path}")
            raise FileNotFoundError(self._load_error)
        if not self._bbq_dev_src.exists():
            self._record_error(f"BBQ-Dev src dir not found: {self._bbq_dev_src}")
            raise FileNotFoundError(self._load_error)

        # Add BBQ-Dev/src to sys.path so engine_bridge + tokenizer import.
        bbq_src_str = str(self._bbq_dev_src)
        if bbq_src_str not in sys.path:
            sys.path.insert(0, bbq_src_str)
        try:
            from engine_bridge import InferenceEngine, npu_device_present
            from tokenizer import BBQTokenizer
        except ImportError as exc:
            self._record_error(f"BBQ-Dev import failed: {exc}")
            raise RuntimeError(self._load_error) from exc

        if not npu_device_present():
            self._record_error("NPU device not present (/dev/accel/accel0 missing or amdxdna driver not loaded)")
            raise RuntimeError(self._load_error)

        engine = InferenceEngine()
        if not engine.load_library():
            self._record_error("engine.load_library() returned False (libbbq.so not built or load failed)")
            raise RuntimeError(self._load_error)
        if not engine.load_model(self._model_path):
            self._record_error(f"engine.load_model({self._model_path}) returned False")
            raise RuntimeError(self._load_error)

        tokenizer = BBQTokenizer()
        if not tokenizer.load(self._model_path):
            self._record_error(f"BBQTokenizer.load({self._model_path}) returned False")
            raise RuntimeError(self._load_error)

        self._engine = engine
        self._tokenizer = tokenizer
        _log.info("npu: loaded %s (engine.ready=%s, tokenizer.loaded=%s)",
                  self._model_path, engine.ready, tokenizer.loaded)

    def _record_error(self, msg: str) -> None:
        self._load_error = msg
        self._load_error_ts = time.monotonic()
        _log.warning("npu: %s", msg)


NPU_ENABLE_VAR = "ASTHENOS_NPU_ENABLED"


def register(inference_module: Any) -> Optional[NpuBackend]:
    """Module-load entry: instantiate NpuBackend and register with daemon.

    Default-OFF: NPU registration is gated behind ASTHENOS_NPU_ENABLED=1
    because BBQ-Dev INT2 inference is still a prototype. When operator is
    ready to test, set the env var, install a compatible model via
    ASTHENOS_NPU_MODEL, and restart the daemon.

    Idempotent. Returns None if disabled or BBQ-Dev src not present.
    """
    if os.environ.get(NPU_ENABLE_VAR, "").strip() != "1":
        _log.info("npu: backend disabled (set %s=1 to enable)", NPU_ENABLE_VAR)
        return None
    bbq_src = Path(os.environ.get("ASTHENOS_BBQ_DEV_SRC") or DEFAULT_BBQ_DEV_SRC)
    if not bbq_src.exists():
        _log.info("npu: BBQ-Dev src not at %s; backend not registered", bbq_src)
        return None
    backend = NpuBackend()
    inference_module.register_backend("npu", backend)
    model = os.environ.get("ASTHENOS_NPU_MODEL", "")
    if not model:
        _log.info("npu: registered (BBQ-Dev present, model not yet configured)")
    else:
        _log.info("npu: registered with model=%s", model)
    return backend


# --------------------------------------------------------------------------
# [Asthenosphere] samia.runtime.npu_backend
# Author:     code_warrior
# Project:    Asthenosphere — STAM/TIDE
# Updated: 2026-05-06  AUD29.1
# Lines:   ~210
# Version: 0.1.0
# phase:   AUD29.1 (NPU backend via BBQ engine bridge)
# layer:   runtime backend (cross-project ctypes bridge)
# Stability: alpha (lazy load; cross-project sys.path injection on first use)
# Status:     active
# --------------------------------------------------------------------------
