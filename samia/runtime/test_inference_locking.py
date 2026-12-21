"""Stage 0/0.5 regression tests — backend serialization, cache race, instrumentation.

Runs entirely against a fake llama_cpp module; never loads a real model.
"""
from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import types

import pytest

from samia.runtime import inference as inf


class FakeLlama:
    init_count = 0
    active = 0
    max_active = 0
    lock = threading.Lock()

    def __init__(self, **kwargs):
        with self.lock:
            type(self).init_count += 1
        self.kwargs = kwargs
        self.closed = False

    def _enter(self):
        with self.lock:
            type(self).active += 1
            if type(self).active > type(self).max_active:
                type(self).max_active = type(self).active

    def _leave(self):
        with self.lock:
            type(self).active -= 1

    def create_completion(self, prompt, **kwargs):
        self._enter()
        time.sleep(0.05)
        self._leave()
        return {"choices": [{"text": "ok"}]}

    def create_chat_completion(self, messages, **kwargs):
        self._enter()
        time.sleep(0.05)
        self._leave()
        return {"choices": [{"message": {"content": json.dumps(
            {"contradicts": False, "rationale": "ok", "confidence": 0.9})}}]}

    def close(self):
        self.closed = True


@pytest.fixture()
def fake_llama(monkeypatch):
    mod = types.SimpleNamespace(Llama=FakeLlama)
    monkeypatch.setitem(sys.modules, "llama_cpp", mod)
    FakeLlama.init_count = 0
    FakeLlama.active = 0
    FakeLlama.max_active = 0
    inf._model_backend_cache.clear()
    yield FakeLlama
    inf._model_backend_cache.clear()


def _gguf():
    f = tempfile.NamedTemporaryFile(suffix=".gguf", delete=False)
    f.close()
    return f.name


def _run(nthreads, fn):
    barrier = threading.Barrier(nthreads)
    errors = []

    def worker():
        try:
            barrier.wait()
            fn()
        except Exception as exc:  # pragma: no cover - surfaced below
            errors.append(exc)

    ts = [threading.Thread(target=worker) for _ in range(nthreads)]
    for t in ts:
        t.start()
    for t in ts:
        t.join(timeout=10)
    assert not any(t.is_alive() for t in ts), "deadlock: worker still alive"
    assert not errors, errors


def test_complete_is_serialized(fake_llama):
    path = _gguf()
    try:
        b = inf.LlamaCppBackend(path, n_ctx=128)
        _run(2, lambda: [b.complete("x") for _ in range(5)])
        assert fake_llama.max_active == 1, fake_llama.max_active
        st = b.stats()
        assert st["calls"] == 10
        assert st["load_count"] == 1
        assert st["in_flight"] == 0
    finally:
        os.unlink(path)


def test_chat_reentrancy_does_not_deadlock(fake_llama):
    path = _gguf()
    try:
        b = inf.LlamaCppBackend(path, n_ctx=128)
        _run(2, lambda: [b.chat("s", "u") for _ in range(3)])
        assert fake_llama.max_active == 1
        assert b.stats()["calls"] == 6
    finally:
        os.unlink(path)


def test_compare_is_serialized(fake_llama):
    path = _gguf()
    try:
        b = inf.LlamaCppBackend(path, n_ctx=128)
        _run(2, lambda: [b.compare("a", "b") for _ in range(3)])
        assert fake_llama.max_active == 1
        out = b.compare("a", "b")
        assert out[0] is False and out[2] == 0.9
    finally:
        os.unlink(path)


def test_get_backend_for_model_returns_one_wrapper_and_one_load(fake_llama):
    path = _gguf()
    try:
        results = []
        lock = threading.Lock()

        def grab():
            b = inf.get_backend_for_model(path, n_ctx=128)
            with lock:
                results.append(b)
            b.complete("x")

        _run(8, grab)
        assert len({id(b) for b in results}) == 1, "cache returned multiple wrappers"
        assert fake_llama.init_count == 1, fake_llama.init_count
    finally:
        os.unlink(path)


def test_call_counts_and_pool_status(fake_llama):
    path = _gguf()
    try:
        before = inf.call_counts()
        b = inf.get_backend_for_model(path, n_ctx=128)
        b.complete("x")
        inf.note_call("judge")
        inf.note_call("judge")
        inf.note_call("fact_extract")
        after = inf.call_counts()
        assert after.get("judge", 0) - before.get("judge", 0) == 2
        st = inf._op_inference_pool_status({})
        assert st["count"] == 1
        assert st["backends"][0]["calls"] == 1
        assert st["call_counts"].get("fact_extract", 0) - before.get("fact_extract", 0) == 1
    finally:
        os.unlink(path)
