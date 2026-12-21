"""test_shadow_web_surface — Unit B Phase 5 (recall surfacing in SHADOW), FEAT-2026-06-22.

Pins: (1) log_shadow_surface uses R2 STRICT INCIDENCE (only edges with an endpoint in the focus set,
never a component's all-pairs closure); (2) it is a pure measurement log — gated default-OFF, no-op +
byte-identical when off; (3) the hebbian_record recall hook fires it fail-soft. It must NEVER mutate
recall/chains/edge_weights (R3) — these tests only ever read the sidecar + write the surface log.
"""
from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from samia.core.bio import epiphanies as e


def _enable(md: Path, *sentinels: str):
    bio = md / "biomimetic"
    bio.mkdir(parents=True, exist_ok=True)
    for s in sentinels:
        (bio / s).write_text("", encoding="utf-8")
    return bio


def _write_web(bio: Path, edges: dict):
    # mirror _write_shadow_web's edges sidecar: {key: {"state":"genuine","component":cid,...}}
    (bio / "epiphanies_shadow_edges.json").write_text(json.dumps(edges), encoding="utf-8")


def _surface_log(bio: Path):
    p = bio / "epiphanies_shadow_surface.jsonl"
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


# a tiny genuine web:  A-B  and  B-C  (one component rooted at A)
WEB = {
    "A.md::B.md": {"state": "genuine", "component": "A.md", "S": 3.1, "w": 0.99, "cg": 5},
    "B.md::C.md": {"state": "genuine", "component": "A.md", "S": 3.0, "w": 0.98, "cg": 4},
}


class TestShadowSurface(unittest.TestCase):
    def test_strict_incidence_surfacing(self):
        with tempfile.TemporaryDirectory() as tmp:
            md = Path(tmp)
            bio = _enable(md, ".epiphanies_enabled", ".epiphanies_shadow_web",
                          ".epiphanies_shadow_web_surface")
            _write_web(bio, WEB)
            self.assertTrue(e.shadow_web_surface_shadow_enabled(md))
            # focus {A}: strict incidence -> ONLY A-B (NOT B-C, NOT the closure A-C)
            n = e.log_shadow_surface(md, ["A.md"])
            self.assertEqual(n, 1)
            log = _surface_log(bio)
            self.assertEqual(len(log), 1)
            keys = [s["key"] for s in log[0]["surfaced"]]
            self.assertEqual(keys, ["A.md::B.md"])
            self.assertNotIn("A.md::C.md", keys)   # never synthesize a transitive edge (R1)

    def test_focus_on_hub_surfaces_both_incident(self):
        with tempfile.TemporaryDirectory() as tmp:
            md = Path(tmp)
            bio = _enable(md, ".epiphanies_enabled", ".epiphanies_shadow_web",
                          ".epiphanies_shadow_web_surface")
            _write_web(bio, WEB)
            n = e.log_shadow_surface(md, ["B.md"])   # B is incident to BOTH edges
            self.assertEqual(n, 2)

    def test_gated_off_is_noop(self):
        with tempfile.TemporaryDirectory() as tmp:
            md = Path(tmp)
            # shadow_web on, but surface gate OFF -> no-op, no log written
            bio = _enable(md, ".epiphanies_enabled", ".epiphanies_shadow_web")
            _write_web(bio, WEB)
            self.assertFalse(e.shadow_web_surface_shadow_enabled(md))
            self.assertEqual(e.log_shadow_surface(md, ["A.md"]), 0)
            self.assertEqual(_surface_log(bio), [])

    def test_empty_web_surfaces_nothing(self):
        with tempfile.TemporaryDirectory() as tmp:
            md = Path(tmp)
            bio = _enable(md, ".epiphanies_enabled", ".epiphanies_shadow_web",
                          ".epiphanies_shadow_web_surface")
            _write_web(bio, {})   # the current live reality: empty web
            self.assertEqual(e.log_shadow_surface(md, ["A.md"]), 0)

    def test_requires_shadow_web_enabled(self):
        with tempfile.TemporaryDirectory() as tmp:
            md = Path(tmp)
            # surface sentinel present but shadow_web NOT enabled -> layered gate stays off
            bio = _enable(md, ".epiphanies_enabled", ".epiphanies_shadow_web_surface")
            _write_web(bio, WEB)
            self.assertFalse(e.shadow_web_surface_shadow_enabled(md))
            self.assertEqual(e.log_shadow_surface(md, ["A.md"]), 0)

    def test_hebbian_record_hook_fires_surfacing(self):
        with tempfile.TemporaryDirectory() as tmp:
            md = Path(tmp)
            bio = _enable(md, ".epiphanies_enabled", ".epiphanies_shadow_web",
                          ".epiphanies_shadow_web_surface")
            _write_web(bio, WEB)
            from samia.core.bio import hebbian as h
            # a genuine recall of A+B: the hook computes what the web would surface for {A,B}
            h.hebbian_record(md, ["A.md", "B.md"], query="q", source="genuine")
            log = _surface_log(bio)
            self.assertTrue(log, "recall hook should have logged a shadow surfacing")
            keys = {s["key"] for s in log[-1]["surfaced"]}
            self.assertEqual(keys, {"A.md::B.md", "B.md::C.md"})  # both incident to {A,B}


if __name__ == "__main__":
    unittest.main()
