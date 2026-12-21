"""Regression: rem_cycle must be serviced before the heavy decay/idle_replay ticks.

Why: the idle-pulse loop is single-threaded.  A first 6h decay pass (or a long
idle_replay) used to run ahead of rem_cycle and starve REM entirely — the Qwen
judge never loaded and the contradiction backlog never drained.  Insertion order
is the service order, so this asserts the priority contract directly.
"""
from __future__ import annotations

from samia.runtime import idle_pulse


def test_rem_cycle_precedes_heavy_subscribers():
    idle_pulse._seed_default_subscribers()
    names = list(idle_pulse._subscribers)
    assert "rem_cycle" in names
    assert names.index("rem_cycle") < names.index("idle_replay")
    assert names.index("rem_cycle") < names.index("decay")
