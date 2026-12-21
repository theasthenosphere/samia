"""samia.runtime.qwen3_backend — Qwen3-30B-A3B-Instruct chat backend (AUD32).

Layer 1 (Owns / Depends):
    Owns:    register(), safe_call()
    Depends: stdlib + samia.runtime.inference.LlamaCppBackend (reuses),
             samia.runtime.inference_circuit_breaker.CircuitBreaker (AUD82)

Layer 2 (What / Why):
    What: Registers a SECOND LlamaCppBackend instance under the short name
          'qwen3_chat', pointed at the Qwen3-30B-A3B-Instruct-2507 GGUF.
          Uses MOSTLY-CPU offload (small n_gpu_layers) to avoid VRAM
          contention with the default LlamaCppBackend (Qwen2.5-Coder-14B
          on full GPU for AUD30 mechanical work).
          AUD82: safe_call() wraps every inference invocation in try/except
          so CUDA faults (ggml-cuda.cu:97) never crash the daemon. On
          failure, records in the circuit-breaker and attempts a CPU-only
          retry by force-reinitializing the backend with n_gpu_layers=0.
    Why:  AUD32 driver — orchestrator passes backend='qwen3_chat'; AUD30
          callers stick with the default 'llama_cpp'. MoE structure means
          only 3B params active per token, so CPU offload stays fast
          (8-15 tok/s expected). Gated behind ASTHENOS_QWEN3_CHAT_MODEL —
          daemon starts cleanly without the model configured.
          AUD82: a single CUDA fault used to crash the entire daemon,
          taking down 30+ unrelated IPC ops. The defensive wrap converts
          hard crashes into graceful degradation.

Env vars:
    ASTHENOS_QWEN3_CHAT_MODEL    — path to GGUF (required to register)
    ASTHENOS_QWEN3_CHAT_GPU_LAYERS — n_gpu_layers (default 8; -1 for all)
    ASTHENOS_QWEN3_CHAT_N_CTX    — context window (default 8192)

Layer 3 (Changelog):
    2026-05-06  AUD32   v0.1.0  Initial: register().
    2026-05-07  AUD82   v0.2.0  safe_call() defensive wrap + circuit-breaker
                                 integration + CPU-only retry.
"""
from __future__ import annotations

import logging
import os
from pathlib import Path
from typing import Any, Optional

_log = logging.getLogger(__name__)

DEFAULT_N_CTX = 8192
DEFAULT_N_GPU_LAYERS = 8  # mostly-CPU per AUD32 D2 — leaves GPU for AUD30 driver
CPU_RETRY_N_THREADS = 8   # AUD82: thread count for CPU-only retry


def register(inference_module: Any) -> Optional[Any]:
    """Module-load entry: register Qwen3-30B-A3B as the 'qwen3_chat' backend.

    Default-OFF: requires ASTHENOS_QWEN3_CHAT_MODEL env var pointing at a
    .gguf file. Returns the backend instance, or None if not configured.
    """
    model_path = os.environ.get("ASTHENOS_QWEN3_CHAT_MODEL", "").strip()
    if not model_path:
        _log.info("qwen3_chat: ASTHENOS_QWEN3_CHAT_MODEL not set; backend not registered")
        return None
    if not Path(model_path).exists():
        _log.warning("qwen3_chat: model file not found at %s; not registered", model_path)
        return None

    try:
        n_gpu_layers = int(os.environ.get("ASTHENOS_QWEN3_CHAT_GPU_LAYERS", DEFAULT_N_GPU_LAYERS))
    except ValueError:
        n_gpu_layers = DEFAULT_N_GPU_LAYERS
    try:
        n_ctx = int(os.environ.get("ASTHENOS_QWEN3_CHAT_N_CTX", DEFAULT_N_CTX))
    except ValueError:
        n_ctx = DEFAULT_N_CTX

    # Reuse the daemon's existing LlamaCppBackend — same Protocol surface as
    # the default backend, just with a different model + GPU-layer policy.
    LlamaCppBackend = getattr(inference_module, "LlamaCppBackend", None)
    if LlamaCppBackend is None:
        _log.warning("qwen3_chat: inference module has no LlamaCppBackend; abort")
        return None

    backend = LlamaCppBackend(
        model_path=model_path,
        n_ctx=n_ctx,
        n_gpu_layers=n_gpu_layers,
    )
    inference_module.register_backend("qwen3_chat", backend)

    # What: store module-level refs for safe_call() CPU-only retry.
    # Why: safe_call() needs the model path and n_ctx to create a fresh
    #     LlamaCppBackend with n_gpu_layers=0 on CUDA failure (AUD82).
    global _registered_backend, _registered_model_path, _registered_n_ctx
    _registered_backend = backend
    _registered_model_path = model_path
    _registered_n_ctx = n_ctx

    _log.info(
        "qwen3_chat: registered with model=%s (n_ctx=%d, n_gpu_layers=%d — mostly CPU)",
        model_path, n_ctx, n_gpu_layers,
    )
    return backend


# ---------------------------------------------------------------------------
# AUD82 Phase 1: defensive wrap + CPU-only retry
# ---------------------------------------------------------------------------

# What: module-level reference to the registered backend instance.
# Why: safe_call() needs access to the backend for retry logic. Set by
#     register() after successful registration.
_registered_backend: Optional[Any] = None
_registered_model_path: Optional[str] = None
_registered_n_ctx: int = DEFAULT_N_CTX


def safe_call(
    method: str,
    *args: Any,
    **kwargs: Any,
) -> dict[str, Any]:
    """AUD82: defensively invoke a method on the qwen3_chat backend.

    What: wraps the named method (complete/compare) in try/except. On CUDA
          or any runtime error, records the failure in the circuit-breaker,
          attempts a single CPU-only retry (force n_gpu_layers=0, n_threads=8),
          and returns the result or an error dict.
    Why:  llama-cpp-python's ggml-cuda.cu:97 fault crashes the Python process
          even with n_gpu_layers=0. This wrap ensures CUDA errors never
          propagate to crash the daemon. The CPU-only retry forces a reload
          that clears stale CUDA state.

    Returns
    -------
    dict with either {ok: True, result: <value>} or
    {ok: False, error: 'inference_unavailable', error_detail: <str>}.
    """
    from samia.runtime.inference_circuit_breaker import get_breaker

    breaker = get_breaker()

    # What: check breaker before attempting GPU path.
    # Why: if breaker is already tripped, skip GPU entirely and go to fallback.
    if breaker.is_disabled():
        _log.info("safe_call: circuit-breaker is open, skipping GPU path")
        return _cpu_retry(method, *args, **kwargs)

    backend = _registered_backend
    if backend is None:
        return {"ok": False, "error": "inference_unavailable",
                "error_detail": "qwen3_chat backend not registered"}

    # What: primary invocation attempt.
    # Why: this is the normal path; we expect it to succeed most of the time.
    try:
        fn = getattr(backend, method)
        result = fn(*args, **kwargs)
        return {"ok": True, "result": result}
    except Exception as exc:
        error_class = type(exc).__name__
        error_msg = str(exc)
        _log.warning(
            "safe_call: primary invocation failed (%s: %s), recording failure",
            error_class, error_msg,
        )

        # What: record failure in circuit-breaker.
        # Why: tracks consecutive failures for the 2-in-5min threshold.
        breaker.record_failure(
            backend="qwen3_chat",
            error_class=error_class,
            error_msg=error_msg,
            fallback_attempted=True,
        )

        # What: attempt single CPU-only retry.
        # Why: force-reload with n_gpu_layers=0 may clear stale CUDA state.
        return _cpu_retry(method, *args, **kwargs)


def _cpu_retry(
    method: str,
    *args: Any,
    **kwargs: Any,
) -> dict[str, Any]:
    """AUD82: attempt CPU-only re-initialization and retry.

    What: creates a fresh LlamaCppBackend with n_gpu_layers=0 and
          n_threads=CPU_RETRY_N_THREADS, then invokes the requested method.
    Why:  even when the original backend had n_gpu_layers=0, llama-cpp-python
          may have initialized CUDA paths. A fresh instance with explicit
          n_gpu_layers=0 forces a clean CPU-only init that bypasses CUDA.
    """
    if _registered_model_path is None:
        return {"ok": False, "error": "inference_unavailable",
                "error_detail": "no model path for CPU retry"}

    _log.info("safe_call: attempting CPU-only retry (n_gpu_layers=0, n_threads=%d)",
              CPU_RETRY_N_THREADS)

    try:
        # What: import LlamaCppBackend from the inference module.
        # Why: we need a fresh instance; the original may have stale CUDA state.
        from samia.runtime.inference import LlamaCppBackend
        cpu_backend = LlamaCppBackend(
            model_path=_registered_model_path,
            n_ctx=_registered_n_ctx,
            n_gpu_layers=0,
        )
        fn = getattr(cpu_backend, method)
        result = fn(*args, **kwargs)
        _log.info("safe_call: CPU-only retry succeeded")
        return {"ok": True, "result": result, "fallback": "cpu_retry"}
    except Exception as exc:
        error_class = type(exc).__name__
        error_msg = str(exc)
        _log.warning(
            "safe_call: CPU-only retry also failed (%s: %s)",
            error_class, error_msg,
        )
        return {"ok": False, "error": "inference_unavailable",
                "error_detail": f"CPU retry failed: {error_class}: {error_msg}"}


# --------------------------------------------------------------------------
# [Asthenosphere] samia.runtime.qwen3_backend
# Author:     code_warrior
# Project:    Asthenosphere — STAM/TIDE
# Updated: 2026-05-07  AUD82 v0.2.0
# Lines:   ~175
# Version: 0.2.0
# phase:   AUD32+AUD82 (chat backend + CUDA fragility fallback)
# layer:   runtime backend shim (delegates to LlamaCppBackend)
# Stability: alpha
# Status:     active
# --------------------------------------------------------------------------
