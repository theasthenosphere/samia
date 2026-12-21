"""test_entity_bridge_fast_recall — the embed-free entity-bridge fast-recall path.

Covers the 2026-06-18 recall-starvation fix: query_bridges loose_match (substring +
rarity-bounded) surfaces the rich underscored entity a plain prompt names, default
exact-match is unchanged, and the include_vector=False path excludes session-offload
hub dumps. These guard the heal-driver (auto_recall hook) against regression.
"""
from __future__ import annotations

import json
from pathlib import Path

from samia.core import entity_index as ei
from samia.core.mcp_server import search as S


def _node(nodes_dir: Path, name: str, body: str) -> None:
    (nodes_dir / name).write_text(f"---\nname: {name}\n---\n{body}\n", encoding="utf-8")


def _store(tmp_path: Path) -> Path:
    nodes = tmp_path / "nodes"
    nodes.mkdir(parents=True, exist_ok=True)
    # A concept node naming the rich underscored entity, plus a sibling that shares it.
    _node(nodes, "concept_a.md", "The `epiphanies_v3` balancing model qualifies an edge.")
    _node(nodes, "concept_b.md", "We tuned `epiphanies_v3` constants under the calibration harness.")
    # A session-offload hub dump that ALSO mentions the entity (should be excluded from the fast path).
    _node(nodes, "session_deadbeef_offload_42.md", "dump mentioning `epiphanies_v3` and everything else.")
    ei.build_index(tmp_path)
    return tmp_path


def test_loose_match_surfaces_substring_entity(tmp_path):
    store = _store(tmp_path)
    q = "how do we fix the epiphanies shadow"  # 'epiphanies' is NOT exactly 'epiphanies_v3'
    default = ei.query_bridges(store, q)
    loose = ei.query_bridges(store, q, loose_match=True)
    assert "epiphanies_v3" not in default.get("matched_entities", [])   # exact-only misses it
    assert "epiphanies_v3" in loose.get("matched_entities", [])          # substring recovers it


def test_default_query_bridges_unchanged(tmp_path):
    """The 3 existing callers pass no loose_match -> exact-match behavior preserved."""
    store = _store(tmp_path)
    # exact token present -> matched both with and without loose
    r = ei.query_bridges(store, "epiphanies_v3 status")
    assert "epiphanies_v3" in r.get("matched_entities", [])


def test_fast_path_excludes_session_offload(tmp_path):
    store = _store(tmp_path)
    nodes_dir = store / "nodes"
    hits = S._entity_bridge_hits(store, "how do we fix the epiphanies shadow", nodes_dir)
    names = {h["node"] for h in hits}
    assert not any(n.startswith("session_") and "_offload_" in n for n in names)  # offload excluded
    assert any(n in ("concept_a.md", "concept_b.md") for n in names)              # concept node kept
    assert all(h["via"] == "entity_bridge" for h in hits)


def test_fast_path_failsoft_no_index(tmp_path):
    nodes = tmp_path / "nodes"; nodes.mkdir()
    _node(nodes, "x.md", "no index built here")
    # no build_index -> query_bridges returns {"error":...}; _entity_bridge_hits must not raise
    assert S._entity_bridge_hits(tmp_path, "anything substantive here", nodes) == []
