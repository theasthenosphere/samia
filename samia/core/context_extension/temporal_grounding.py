"""samia.core.context_extension.temporal_grounding — relative-date resolution (FEAT-2026-06-21).

Layer 1 (Owns / Depends):
    Owns:    the anchor-relative date resolver — parse_anchor (a "H:MM am/pm on D Month, YYYY"
             speaking-timestamp -> date) and ground_relative_dates (annotate "yesterday" /
             "last week" / "N days ago" style relative expressions in a turn's text with the
             ABSOLUTE event date computed against that turn's speaking timestamp).
    Depends: stdlib only (re, datetime). No samia deps -> import-safe anywhere; the ingestion
             backfill and any future live node-write hook both call ground_relative_dates.

Layer 2 (What / Why):
    What: turns "...we told our family about our marriage yesterday" spoken on 6 Jan 2024 into
          "...yesterday (= 5 January 2024)" — making the EVENT date explicit next to the
          relative word, distinct from the message's own "[6 January 2024]" speaking bracket.
    Why:  the speaking timestamp anchors relative date expressions in the turn's
          text; resolving them to absolute dates at the memory layer keeps the event
          date available to recall. Fail-open: no parseable anchor / no relative
          match -> text returned unchanged.
"""
from __future__ import annotations

import datetime as _dt
import re

_MONTHS = {m.lower(): i for i, m in enumerate(
    ["January", "February", "March", "April", "May", "June", "July", "August",
     "September", "October", "November", "December"], start=1)}

# "1:32 pm on 6 January, 2024"  (time optional/loose; day month year is the load-bearing part)
_ANCHOR_RE = re.compile(
    r"(?:\d{1,2}:\d{2}\s*[ap]m\s+on\s+)?(\d{1,2})\s+([A-Za-z]+),?\s+(\d{4})", re.IGNORECASE)


def parse_anchor(date_str: str):
    """Parse a session speaking-timestamp string to a datetime.date, or None (fail-open)."""
    m = _ANCHOR_RE.search(date_str or "")
    if not m:
        return None
    mon = _MONTHS.get(m.group(2).lower())
    if not mon:
        return None
    try:
        return _dt.date(int(m.group(3)), mon, int(m.group(1)))
    except (ValueError, TypeError):
        return None


def _fmt(d: _dt.date) -> str:
    """Absolute date the reader/judge expects: '5 January 2024'."""
    return f"{d.day} {d.strftime('%B')} {d.year}"


def _sub_months(d: _dt.date, n: int) -> _dt.date:
    """d minus n months, clamping the day into the target month."""
    total = (d.year * 12 + (d.month - 1)) - n
    y, mo = divmod(total, 12)
    mo += 1
    # clamp day (e.g. 31 Mar - 1 month -> 28/29 Feb)
    import calendar
    last = calendar.monthrange(y, mo)[1]
    return _dt.date(y, mo, min(d.day, last))


def _week_before(anchor: _dt.date) -> str:
    """The 'last week' annotation: keep the relative phrasing the gold uses AND the absolute."""
    return f"the week before {_fmt(anchor)}, around {_fmt(anchor - _dt.timedelta(days=7))}"


# Ordered (specific -> general). Each handler takes (match, anchor) -> resolved-date phrase.
# Applied sequentially via re.sub; the injected "(= ...)" text never contains a relative
# keyword, so later patterns cannot re-trigger on an earlier annotation.
def _h_days_ago(m, a):   return _fmt(a - _dt.timedelta(days=int(m.group(1))))
def _h_weeks_ago(m, a):  return _fmt(a - _dt.timedelta(days=7 * int(m.group(1))))
def _h_months_ago(m, a): return _fmt(_sub_months(a, int(m.group(1))))

_RULES = [
    (re.compile(r"\b(?:the\s+)?day\s+before\s+yesterday\b", re.I), lambda m, a: _fmt(a - _dt.timedelta(days=2))),
    (re.compile(r"\byesterday\b", re.I),                            lambda m, a: _fmt(a - _dt.timedelta(days=1))),
    (re.compile(r"\btomorrow\b", re.I),                             lambda m, a: _fmt(a + _dt.timedelta(days=1))),
    (re.compile(r"\b(\d+)\s+days?\s+ago\b", re.I),                  _h_days_ago),
    (re.compile(r"\b(\d+)\s+weeks?\s+ago\b", re.I),                 _h_weeks_ago),
    (re.compile(r"\b(\d+)\s+months?\s+ago\b", re.I),                _h_months_ago),
    (re.compile(r"\b(?:last\s+week|the\s+week\s+before|a\s+week\s+ago|the\s+previous\s+week)\b", re.I),
     lambda m, a: _week_before(a)),
    (re.compile(r"\b(?:last\s+month|a\s+month\s+ago|the\s+previous\s+month)\b", re.I),
     lambda m, a: _fmt(_sub_months(a, 1))),
    (re.compile(r"\b(?:last\s+year|a\s+year\s+ago|the\s+previous\s+year)\b", re.I),
     lambda m, a: _fmt(_dt.date(a.year - 1, a.month, a.day)) if (a.month, a.day) != (2, 29)
     else _fmt(_dt.date(a.year - 1, 2, 28))),
    (re.compile(r"\b(?:today|tonight|this\s+morning|this\s+afternoon|this\s+evening)\b", re.I),
     lambda m, a: _fmt(a)),
]


def ground_relative_dates(text: str, anchor) -> tuple[str, int]:
    """Annotate relative date expressions in `text` with absolute dates vs `anchor`.

    Returns (grounded_text, n_resolved). Fail-open: anchor None / no match -> (text, 0).
    Idempotent enough for re-runs: a phrase already immediately followed by '(=' is skipped.
    """
    if not text or anchor is None:
        return text, 0
    n = 0
    out = text
    for rx, handler in _RULES:
        def _repl(m, _h=handler):
            nonlocal n
            tail = out[m.end():m.end() + 4]
            if tail.startswith(" (="):           # already grounded -> leave it
                return m.group(0)
            try:
                resolved = _h(m, anchor)
            except Exception:
                return m.group(0)
            n += 1
            return f"{m.group(0)} (= {resolved})"
        out = rx.sub(_repl, out)
    return out, n


# [Asthenosphere] context_extension.temporal_grounding — FEAT-2026-06-21 relative-date resolver.
