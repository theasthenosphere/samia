"""samia.core.test_substrate_watchman — tests for the fail-fast substrate watchdog."""

from __future__ import annotations

import json
import os
import tempfile
import time
import unittest
from pathlib import Path
from unittest import mock

from samia.core import substrate_watchman as sw


def _mk(tmp):
    md = Path(tmp)
    bio = md / "biomimetic"
    bio.mkdir(parents=True)
    return md, bio


class TestSubstrateWatchman(unittest.TestCase):
    def test_all_healthy_reports_ok(self):
        with tempfile.TemporaryDirectory() as tmp:
            md, bio = _mk(tmp)
            (bio / "sith_bank.json").write_text(
                json.dumps({"k": 6, "dim": 384, "buf_count": 0,
                            "last_update_unix": time.time()}))
            (bio / "episode_transitions.json").write_text("{}")
            (bio / "episode_seq.json").write_text(json.dumps({"seq": 1}))
            rep = sw.check(md)
            self.assertTrue(rep["ok"])
            names = {p["name"] for p in rep["probes"]}
            self.assertIn("sith_bank", names)

    def test_stale_sith_banks_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            md, bio = _mk(tmp)
            (bio / "sith_bank.json").write_text(
                json.dumps({"k": 6, "dim": 384, "buf_count": 0,
                            "last_update_unix": time.time() - 10 * 86400}))
            with mock.patch.object(sw, "_temporal_on", return_value=True), \
                 mock.patch.object(sw, "SITH_STALE_MAX_S", 2 * 86400):
                rep = sw.check(md)
                self.assertFalse(rep["ok"])
                sith = next(p for p in rep["probes"] if p["name"] == "sith_bank")
                self.assertFalse(sith["ok"])
                self.assertIn("stale", sith["detail"])

    def test_temporal_flag_off_gates_dormancy(self):
        # FlagOff — What: with ASTHENOS_TEMPORAL_WEIGHT unset, a long-dormant bank is
        #     INTENTIONAL (operator parked the feature), so the probe must report ok
        #     "gated-off" rather than false-alarm a stall.
        with tempfile.TemporaryDirectory() as tmp:
            md, bio = _mk(tmp)
            (bio / "sith_bank.json").write_text(
                json.dumps({"last_update_unix": time.time() - 10 * 86400}))
            with mock.patch.object(sw, "_temporal_on", return_value=False):
                rep = sw.check(md)
                sith = next(p for p in rep["probes"] if p["name"] == "sith_bank")
                self.assertTrue(sith["ok"])
                self.assertIn("gated-off", sith["detail"])

    def test_fail_fast_raises_substrate_stall(self):
        with tempfile.TemporaryDirectory() as tmp:
            md, bio = _mk(tmp)
            (bio / "sith_bank.json").write_text(
                json.dumps({"last_update_unix": time.time() - 10 * 86400}))
            with mock.patch.object(sw, "_temporal_on", return_value=True), \
                 mock.patch.object(sw, "SITH_STALE_MAX_S", 2 * 86400):
                with self.assertRaises(sw.SubstrateStall):
                    sw.check(md, fail_fast=True)

    def test_oversized_log_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            md, bio = _mk(tmp)
            p = bio / "epiphanies_intraday_shadow.jsonl"
            p.write_text("x" * 5000)
            with mock.patch.object(sw, "LOG_CAP_BYTES", 1000):
                rep = sw.check(md)
                self.assertFalse(rep["ok"])
                log = next(x for x in rep["probes"]
                           if x["name"] == "epiphanies_intraday_shadow.jsonl")
                self.assertFalse(log["ok"])
                self.assertIn("cap", log["detail"])

    def test_missing_sith_bank_fails(self):
        with tempfile.TemporaryDirectory() as tmp:
            md, bio = _mk(tmp)
            with mock.patch.object(sw, "_temporal_on", return_value=True):
                rep = sw.check(md)
                self.assertFalse(rep["ok"])
                sith = next(x for x in rep["probes"] if x["name"] == "sith_bank")
                self.assertFalse(sith["ok"])


if __name__ == "__main__":
    unittest.main()