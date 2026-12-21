"""test_issue_capture — the issue-id CAPTURE side of the outcome-reward join (FEAT-2026-06-22).

The outcome reward (AUTO success + HUMAN keep-signal) credits co-activations of the WORK on an anchored
issue, joined by issue_id on the archive row. The join was INERT because nothing tagged recalls (0 of
74,848 rows). These tests pin the capture: active_issue_id (env / .active_issue sentinel / None) and the
hebbian_record fallback that threads it onto the archive row — parity (no tag) when nothing is set.
"""
import json
import os
import tempfile
import unittest
from pathlib import Path
from unittest import mock

from samia.core.bio import epiphanies as e


def _md(*sentinels):
    md = Path(tempfile.mkdtemp())
    bio = md / "biomimetic"
    bio.mkdir(parents=True)
    for s in sentinels:
        (bio / s).write_text("", encoding="utf-8")
    return md, bio


def _archive_rows(bio):
    p = bio / "epiphanies_coact_archive.jsonl"
    if not p.exists():
        return []
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def _isolated_sewe():
    """Redirect ~ to a clean tmp so active_issue_id's 3rd source (the sewe active_capture.json at the
    real ~/.local/share path) is ABSENT — keeps the default-none / parity tests independent of any real
    capture file on the box (which test_keep_signal's real apply_review_decision can write)."""
    fake = tempfile.mkdtemp()
    return mock.patch.object(os.path, "expanduser", lambda p: p.replace("~", fake))


class TestActiveIssueId(unittest.TestCase):
    def test_env_wins(self):
        md, bio = _md()
        (bio / ".active_issue").write_text("FROM-SENTINEL", encoding="utf-8")
        with mock.patch.dict(os.environ, {"ASTHENOS_ACTIVE_ISSUE": "FROM-ENV"}):
            self.assertEqual(e.active_issue_id(md), "FROM-ENV")

    def test_sentinel_when_no_env(self):
        md, bio = _md()
        (bio / ".active_issue").write_text("PROP-123\n", encoding="utf-8")
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ASTHENOS_ACTIVE_ISSUE", None)
            self.assertEqual(e.active_issue_id(md), "PROP-123")

    def test_default_none(self):
        md, _ = _md()
        with mock.patch.dict(os.environ, {}, clear=False), _isolated_sewe():
            os.environ.pop("ASTHENOS_ACTIVE_ISSUE", None)
            self.assertIsNone(e.active_issue_id(md))


class TestHebbianRecordCapture(unittest.TestCase):
    def test_recall_tagged_when_active_issue_set(self):
        md, bio = _md(".epiphanies_enabled")
        (bio / ".active_issue").write_text("FEAT-keep-1", encoding="utf-8")
        from samia.core.bio import hebbian as h
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ASTHENOS_ACTIVE_ISSUE", None)
            h.hebbian_record(md, ["a.md", "b.md"], query="q", source="genuine")
        rows = _archive_rows(bio)
        self.assertTrue(rows, "archive should have a row")
        self.assertEqual(rows[-1].get("issue_id"), "FEAT-keep-1")  # the join key is now populated

    def test_recall_untagged_when_nothing_set_parity(self):
        md, bio = _md(".epiphanies_enabled")
        from samia.core.bio import hebbian as h
        with mock.patch.dict(os.environ, {}, clear=False), _isolated_sewe():
            os.environ.pop("ASTHENOS_ACTIVE_ISSUE", None)
            h.hebbian_record(md, ["a.md", "b.md"], query="q", source="genuine")
        rows = _archive_rows(bio)
        self.assertTrue(rows)
        self.assertNotIn("issue_id", rows[-1])   # parity: no ambient issue -> no tag (pre-capture behavior)

    def test_explicit_issue_id_wins_over_ambient(self):
        md, bio = _md(".epiphanies_enabled")
        (bio / ".active_issue").write_text("AMBIENT", encoding="utf-8")
        from samia.core.bio import hebbian as h
        with mock.patch.dict(os.environ, {}, clear=False):
            os.environ.pop("ASTHENOS_ACTIVE_ISSUE", None)
            h.hebbian_record(md, ["a.md", "b.md"], query="q", source="genuine", issue_id="EXPLICIT")
        rows = _archive_rows(bio)
        self.assertEqual(rows[-1].get("issue_id"), "EXPLICIT")  # caller-passed id is not overridden


if __name__ == "__main__":
    unittest.main()
