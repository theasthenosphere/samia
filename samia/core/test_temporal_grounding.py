"""Tests for temporal_grounding — FEAT-2026-06-21 relative-date resolver.

Layer 1 (Owns / Depends):
    Owns:    unit tests for context_extension/temporal_grounding: parse_anchor on a
             speaking timestamp; ground_relative_dates resolving relative expressions
             (yesterday=-1d, last week=week-before, N days/weeks/months ago,
             day-before-yesterday=-2d) against the anchor; fail-open (no anchor /
             no match -> unchanged, n=0); idempotency (re-run does not double-annotate).
    Depends: samia.core.context_extension.temporal_grounding (stdlib-only; no fixtures/IO).

Layer 2 (What / Why):
    What: pins the resolver against date-resolution cases.
    Why:  the date arithmetic is small and must be exact and fail-open; a bad anchor
          must not corrupt a turn.
"""
from __future__ import annotations

import datetime as dt
import unittest

from samia.core.context_extension.temporal_grounding import (
    parse_anchor, ground_relative_dates,
)


class TestParseAnchor(unittest.TestCase):
    def test_speaking_stamp_format(self):
        self.assertEqual(parse_anchor("1:32 pm on 6 January, 2024"), dt.date(2024, 1, 6))
        self.assertEqual(parse_anchor("10:37 am on 27 June, 2023"), dt.date(2023, 6, 27))
        self.assertEqual(parse_anchor("7:20 pm on 16 June, 2023"), dt.date(2023, 6, 16))

    def test_fail_open(self):
        self.assertIsNone(parse_anchor(""))
        self.assertIsNone(parse_anchor("not a date"))
        self.assertIsNone(parse_anchor("99 Smarch, 2024"))


class TestGrounding(unittest.TestCase):
    def _g(self, anchor_str, text):
        return ground_relative_dates(text, parse_anchor(anchor_str))

    def test_yesterday_off_by_one(self):
        # speaking date -1 = event date.
        g, n = self._g("1:32 pm on 6 January, 2024", "marriage yesterday special")
        self.assertIn("5 January 2024", g)
        self.assertEqual(n, 1)
        g, n = self._g("1:43 pm on 24 March, 2022", "had an audition yesterday for a gig")
        self.assertIn("23 March 2022", g)

    def test_last_week_keeps_relative_and_absolute(self):
        # relative phrase "last week" + absolute date.
        g, n = self._g("7:20 pm on 16 June, 2023", "I joined a gym last week!")
        self.assertIn("the week before 16 June 2023", g)
        self.assertIn("9 June 2023", g)   # also the absolute, for judges that want a date
        self.assertEqual(n, 1)

    def test_n_ago_arithmetic(self):
        self.assertIn("7 July 2023", self._g("10:00 am on 10 July, 2023", "met 3 days ago")[0])
        self.assertIn("26 June 2023", self._g("10:00 am on 10 July, 2023", "trip 2 weeks ago")[0])
        self.assertIn("15 January 2024", self._g("10:00 am on 15 March, 2024", "job 2 months ago")[0])

    def test_day_before_yesterday_minus_two(self):
        g, _ = self._g("10:00 am on 1 March, 2024", "the day before yesterday I flew in")
        self.assertIn("28 February 2024", g)   # 2024 leap year

    def test_month_clamp(self):
        # 31 Mar - 1 month must clamp to the last valid Feb day, not raise.
        g, _ = self._g("10:00 am on 31 March, 2024", "started last month")
        self.assertIn("29 February 2024", g)

    def test_fail_open_no_anchor(self):
        text = "marriage yesterday"
        self.assertEqual(ground_relative_dates(text, None), (text, 0))

    def test_inert_on_no_relative(self):
        text = "no relative date here at all"
        g, n = self._g("10:00 am on 5 May, 2023", text)
        self.assertEqual((g, n), (text, 0))

    def test_idempotent(self):
        a = "1:32 pm on 6 January, 2024"
        once, _ = self._g(a, "marriage yesterday")
        twice, n2 = ground_relative_dates(once, parse_anchor(a))
        self.assertEqual(once, twice)
        self.assertEqual(n2, 0)


if __name__ == "__main__":
    unittest.main()
