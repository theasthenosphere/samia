"""samia.core.test_bounded_jsonl — tests for the bounds-growth JSONL append helpers."""

from __future__ import annotations

import json
import tempfile
import unittest
from pathlib import Path

from samia.core import bounded_jsonl as bj


class TestBoundJsonl(unittest.TestCase):
    def test_append_then_bound_keeps_recent_tail(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "log.jsonl"
            # append 1000 lines, cap at ~100 bytes -> bound keeps only the tail.
            for i in range(1000):
                bj.append_lines(p, [json.dumps({"i": i, "pad": "x" * 20}) + "\n"],
                                max_bytes=200)
            self.assertTrue(p.exists())
            self.assertLessEqual(p.stat().st_size, 200)
            lines = p.read_text().splitlines()
            data = [json.loads(l)["i"] for l in lines]
            # the most recent lines survive; the oldest are dropped.
            self.assertIn(999, data)
            self.assertNotIn(0, data)
            self.assertEqual(data, sorted(data))  # order preserved (recent tail)

    def test_under_cap_is_untouched(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "log.jsonl"
            bj.append_lines(p, [json.dumps({"a": 1}) + "\n"], max_bytes=10_000_000)
            before = p.read_text()
            dropped = bj.bound_jsonl(p, max_bytes=10_000_000)
            self.assertEqual(dropped, 0)
            self.assertEqual(p.read_text(), before)

    def test_absent_path_returns_zero(self):
        with tempfile.TemporaryDirectory() as tmp:
            dropped = bj.bound_jsonl(Path(tmp) / "nope.jsonl")
            self.assertEqual(dropped, 0)

    def test_idempotent_second_bound(self):
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "log.jsonl"
            for i in range(500):
                bj.append_lines(p, [json.dumps({"i": i, "pad": "y" * 10}) + "\n"],
                                max_bytes=150)
            d1 = bj.bound_jsonl(p, max_bytes=150)
            d2 = bj.bound_jsonl(p, max_bytes=150)
            self.assertEqual(d2, 0)  # already under cap, no-op


if __name__ == "__main__":
    unittest.main()