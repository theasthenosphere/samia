"""test_programmatic_verifier — the STAM/TIDE-native AUTO-reward producer (FEAT-2026-06-22).

(a) mint_success_anchor: writes an un-gameable success anchor ONLY from green, auditable evidence; the
name round-trips to the issue and the frontmatter satisfies the AUTO predicate. (b) verify_and_reward:
runs a check and mints on green only. Plus the end-to-end loop: mint -> outcome.success_issues finds it
-> build_outcome_credit emits AUTO for the tagged work.
"""
import pathlib
import tempfile
import unittest

from samia.core.bio import programmatic_verifier as PV
from samia.core.bio import outcome as OC
from samia.core.context_extension import readseam as RS
from samia.core import frontmatter as FM


def _md():
    d = pathlib.Path(tempfile.mkdtemp())
    (d / "nodes").mkdir(parents=True)
    return d


_GREEN = {"command": "pytest samia/core/bio/", "passed": 12, "failed": 0}


class TestMinter(unittest.TestCase):
    def test_green_mints_auditable_anchor(self):
        md = _md()
        res = PV.mint_success_anchor(md, "FEAT-2026-06-22-x", _GREEN)
        self.assertTrue(res["minted"], res)
        node = md / "nodes" / res["node"]
        self.assertTrue(node.exists())
        meta = (FM.parse(node.read_text())[0][0]) or {}
        self.assertTrue(RS._is_test_verified_success(meta))         # satisfies the AUTO predicate
        self.assertEqual(meta.get("verified_command"), "pytest samia/core/bio/")  # auditable
        self.assertEqual(OC._issue_of(res["node"]), "FEAT-2026-06-22-x")          # name round-trips

    def test_not_green_refuses(self):
        md = _md()
        res = PV.mint_success_anchor(md, "iss", {"command": "x", "passed": 5, "failed": 2})
        self.assertFalse(res["minted"])
        self.assertEqual(list((md / "nodes").glob("*.md")), [])

    def test_unauditable_evidence_refused(self):
        md = _md()
        res = PV.mint_success_anchor(md, "iss", {"passed": 9, "failed": 0})  # no command/suite
        self.assertFalse(res["minted"])
        self.assertIn("auditable", res["reason"])

    def test_shadow_does_not_write(self):
        md = _md()
        res = PV.mint_success_anchor(md, "iss", _GREEN, shadow=True)
        self.assertFalse(res["minted"])
        self.assertTrue(res["shadow"])
        self.assertEqual(list((md / "nodes").glob("*.md")), [])

    def test_no_issue_refused(self):
        self.assertFalse(PV.mint_success_anchor(_md(), "", _GREEN)["minted"])

    def test_bounty_style_issue_round_trips(self):
        md = _md()
        res = PV.mint_success_anchor(md, "plugn_236", _GREEN)   # trailing-digits issue
        self.assertTrue(res["minted"])
        self.assertEqual(OC._issue_of(res["node"]), "plugn_236")


class TestEndToEndAutoLoop(unittest.TestCase):
    def test_mint_then_success_issues_then_credit(self):
        md = _md()
        PV.mint_success_anchor(md, "ISS-1", _GREEN)
        # the AUTO anchor is now discoverable
        self.assertIn("ISS-1", OC.success_issues(md))
        # a co-activation row tagged with that issue -> AUTO credit
        rows = [{"ts": "2026-06-20T00:00:00", "nodes": ["a.md", "b.md"],
                 "source": "genuine", "issue_id": "ISS-1"}]
        m = OC.build_outcome_credit(md, rows, now_t=0.0, human=set())
        self.assertEqual(m["a.md::b.md"][2], "AUTO")


class TestVerifyAndReward(unittest.TestCase):
    def test_green_command_mints(self):
        md = _md()
        res = PV.verify_and_reward(md, "ISS-G", ["python3", "-c", "print('3 passed')"])
        self.assertTrue(res["minted"], res)
        self.assertEqual(res["passed"], 3)
        self.assertIn("ISS-G", OC.success_issues(md))

    def test_failing_command_no_mint(self):
        md = _md()
        res = PV.verify_and_reward(
            md, "ISS-F", ["python3", "-c", "import sys; print('1 failed, 2 passed'); sys.exit(1)"])
        self.assertFalse(res["minted"])
        self.assertEqual(list((md / "nodes").glob("*.md")), [])

    def test_shadow_runs_but_no_write(self):
        md = _md()
        res = PV.verify_and_reward(md, "ISS-S", ["python3", "-c", "print('5 passed')"], shadow=True)
        self.assertFalse(res["minted"])
        self.assertTrue(res.get("shadow"))
        self.assertEqual(res["passed"], 5)             # the run still happened (measurable)
        self.assertEqual(list((md / "nodes").glob("*.md")), [])


if __name__ == "__main__":
    unittest.main()
