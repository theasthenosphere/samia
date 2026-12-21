"""test_outcome_human — the OUTCOME reward HUMAN channel producer (FEAT-2026-06-22).

balancing.accrue already handles the HUMAN coefficient (base 0.5, may cross STRONG, buys reverence
rungs — see test_outcome_reward.py). These tests cover the NEW producer side: human_keep_issues (the
SEWE review keep-signal anchor) + build_outcome_credit emitting channel='HUMAN' (HUMAN dominates AUTO),
parity when there is no human signal, and the shadow-by-default apply gate so HUMAN cannot silently
cross STRONG until separately promoted.
"""
import json
import pathlib
import tempfile

from samia.core.bio import outcome as OC


def _write_log(lines):
    d = pathlib.Path(tempfile.mkdtemp())
    p = d / "completion_events.jsonl"
    p.write_text("\n".join(json.dumps(x) for x in lines) + "\n", encoding="utf-8")
    return p


def test_completed_proposals_only_verified():
    # the CANDIDATE pool (completed_proposals) — verified-complete only (not implemented/phase)
    log = _write_log([
        {"proposal_id": "FEAT-done-1", "event": "completed", "ts": "2026-06-20T00:00:00"},
        {"proposal_id": "FEAT-impl-1", "event": "implemented", "ts": "2026-06-20T00:00:00"},  # not yet completed
        {"proposal_id": "FEAT-phase-1", "event": "phase_completed", "ts": "2026-06-20T00:00:00"},  # a phase, not done
        {"proposal_id": "SEC-done-2", "new_stage": "completed", "ts": "2026-06-20T00:00:00"},  # new_stage form
    ])
    assert OC.completed_proposals(None, log) == {"FEAT-done-1", "SEC-done-2"}


def test_completed_proposals_revert_aware():
    # completed then REOPENED after -> not completed; reopened-then-recompleted -> completed
    log = _write_log([
        {"proposal_id": "P-reopened", "event": "completed", "ts": "2026-06-20T00:00:00"},
        {"proposal_id": "P-reopened", "event": "reopened", "ts": "2026-06-21T00:00:00"},   # undone
        {"proposal_id": "P-recompleted", "event": "completed", "ts": "2026-06-20T00:00:00"},
        {"proposal_id": "P-recompleted", "event": "reopened", "ts": "2026-06-21T00:00:00"},
        {"proposal_id": "P-recompleted", "event": "completed", "ts": "2026-06-22T00:00:00"},  # done again
    ])
    assert OC.completed_proposals(None, log) == {"P-recompleted"}


def test_human_keep_requires_completed_AND_approved():
    # the ANCHOR set now also requires operator approval (the curated last step)
    log = _write_log([{"proposal_id": "P-done", "event": "completed", "ts": "t"}])
    import tempfile, pathlib
    store = pathlib.Path(tempfile.mkdtemp()) / "appr.json"
    assert OC.human_keep_issues(None, log_path=log, store_path=store) == set()        # unapproved -> none
    store.write_text(json.dumps({"P-done": {"approved_at": "x"}}))
    assert OC.human_keep_issues(None, log_path=log, store_path=store) == {"P-done"}    # approved -> anchor


def test_human_keep_issues_missing_log_is_inert():
    assert OC.human_keep_issues(None, log_path="/nonexistent/path.jsonl") == set()


def test_build_outcome_credit_emits_human_channel():
    rows = [
        {"ts": "2026-06-20T00:00:00", "nodes": ["a.md", "b.md"], "source": "genuine",
         "issue_id": "P-keep"},                              # HUMAN-anchored
        {"ts": "2026-06-20T00:00:00", "nodes": ["c.md", "d.md"], "source": "genuine",
         "issue_id": "I-succ"},                              # AUTO-anchored
        {"ts": "2026-06-20T00:00:00", "nodes": ["e.md", "f.md"], "source": "genuine",
         "issue_id": "unanchored"},                          # neither -> no credit (honeypot)
    ]
    m = OC.build_outcome_credit(None, rows, now_t=0.0, succ={"I-succ"}, human={"P-keep"})
    assert m["a.md::b.md"][2] == "HUMAN"
    assert m["c.md::d.md"][2] == "AUTO"
    assert "e.md::f.md" not in m                             # honeypot: unanchored earns zero


def test_human_dominates_when_pair_in_both_channels():
    # the SAME pair co-active under a HUMAN-anchored row AND an AUTO-anchored row -> HUMAN wins
    rows = [
        {"ts": "2026-06-20T00:00:00", "nodes": ["a.md", "b.md"], "source": "genuine", "issue_id": "I-succ"},
        {"ts": "2026-06-21T00:00:00", "nodes": ["a.md", "b.md"], "source": "genuine", "issue_id": "P-keep"},
    ]
    m = OC.build_outcome_credit(None, rows, now_t=0.0, succ={"I-succ"}, human={"P-keep"})
    assert m["a.md::b.md"][2] == "HUMAN"
    assert m["a.md::b.md"][1] == 2                           # n_conf = 2 distinct work days


def test_parity_auto_only_when_no_human():
    # with no human signal the map is byte-identical to the pre-HUMAN AUTO-only behavior
    rows = [{"ts": "2026-06-20T00:00:00", "nodes": ["a.md", "b.md"], "source": "genuine",
             "issue_id": "I-succ"}]
    m = OC.build_outcome_credit(None, rows, now_t=0.0, succ={"I-succ"}, human=set())
    assert set(m) == {"a.md::b.md"}
    assert m["a.md::b.md"] == (1.0, 1, "AUTO", 0.0)


def test_human_apply_gate_is_default_off():
    # the safety default: HUMAN credit (which can cross STRONG) does NOT apply to live S until the
    # operator flips its own gate -> build-as-shadow-for-testing.
    from samia.core.bio import epiphanies as e
    md = pathlib.Path(tempfile.mkdtemp())
    (md / "biomimetic").mkdir(parents=True)
    (md / "biomimetic" / ".epiphanies_enabled").write_text("", encoding="utf-8")
    assert e.outcome_human_apply_enabled(md) is False


if __name__ == "__main__":
    import unittest
    unittest.main()
