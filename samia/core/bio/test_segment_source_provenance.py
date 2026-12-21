"""FEAT-2026-06-20 §5.1 — source-preserving segment_sittings.

Verifies the ADDITIVE provenance fix: segment_sittings carries per-event source on the Sitting
(event_sources, parallel to events) so a consumer can attribute a pair to genuine vs inject at the
PAIR level — WITHOUT changing accrue/S (byte-identical parity). This is the foundation that makes
"genuine != inject" true at the pair level (the adversary's laundering breach: inject rows fold
into a genuine sitting).
"""
import sys
import pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
from samia.core.bio import balancing as B  # noqa: E402


def _rec(ts_iso, nodes, source="genuine"):
    return {"ts": ts_iso, "nodes": nodes, "source": source}


def test_event_sources_parallel_and_genuine_default():
    # two genuine records within 30 min -> ONE occasion, TWO events; event_sources parallel.
    recs = [_rec("2026-06-20T10:00:00", ["a.md", "b.md"]),
            _rec("2026-06-20T10:05:00", ["a.md", "c.md"])]
    sits = B.segment_sittings(recs)
    assert len(sits) == 1
    s = sits[0]
    assert s.events == [["a.md", "b.md"], ["a.md", "c.md"]]   # events unchanged (parity)
    assert s.provenance == "genuine"                          # provenance unchanged (parity)
    assert s.event_sources == ["genuine", "genuine"]          # additive, parallel
    assert len(s.event_sources) == len(s.events)


def test_inject_not_laundered_as_genuine():
    # ONE occasion: a GENUINE event (a,b) + an INJECT ride-along event (a,c).
    recs = [_rec("2026-06-20T11:00:00", ["a.md", "b.md"], "genuine"),
            _rec("2026-06-20T11:03:00", ["a.md", "c.md"], "inject")]
    s = B.segment_sittings(recs)[0]
    assert s.event_sources == ["genuine", "inject"]
    assert ["a.md", "c.md"] in s.events     # inject IS still folded into events (accrue parity)
    gp = B.genuine_present_pairs(s)
    assert "a.md::b.md" in gp               # genuine pair attributed
    assert "a.md::c.md" not in gp           # inject ride-along is NOT genuine (the fix)


def test_genuine_present_pairs_fallback_when_sources_absent():
    # an older Sitting with no event_sources -> treat events as genuine (preserve today's behavior).
    s = B.Sitting(day=0, events=[["a.md", "b.md"]], provenance="genuine", t=0.0)
    assert s.event_sources == []
    assert B.genuine_present_pairs(s) == {"a.md::b.md"}


def test_operator_and_cohort_count_as_genuine():
    s = B.segment_sittings([_rec("2026-06-20T12:00:00", ["a.md", "b.md"], "operator")])[0]
    assert s.event_sources == ["operator"]
    assert "a.md::b.md" in B.genuine_present_pairs(s)


def test_accrue_is_byte_identical_regardless_of_event_sources():
    # accrue must NOT read event_sources -> stripping them leaves S/w identical (parity contract).
    recs = [_rec("2026-06-20T09:00:00", ["a.md", "b.md"]),
            _rec("2026-06-21T09:00:00", ["a.md", "b.md"])]   # cross-day -> a real run
    sal = lambda n, rb: (0.9, {"surprise": 0.5, "contradiction": 0.0, "repetition": 0.0})
    sits = B.segment_sittings(recs)
    e1 = B.accrue(sits, sal)
    for s in sits:                          # strip the new field
        s.event_sources = []
    e2 = B.accrue(sits, sal)
    assert set(e1) == set(e2)
    for k in e1:
        assert abs(e1[k].S - e2[k].S) < 1e-12
        assert abs(e1[k].w - e2[k].w) < 1e-12
        assert e1[k].cg == e2[k].cg


if __name__ == "__main__":
    import pytest
    sys.exit(pytest.main([__file__, "-q"]))
