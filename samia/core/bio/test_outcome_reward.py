"""Phase 2 tests — the a-posteriori OUTCOME reward channel (balancing.accrue outcome_credit_of).
Verifies R1-R5 dynamics + the dual HUMAN/AUTO coefficient + parity (None == inert)."""

import tempfile
import pathlib

from samia.core.bio import balancing as B
from samia.core.bio import outcome as OC


def test_success_issues_reads_disk_frontmatter():
    # OUT-1 regression (audit 2026-06-20): success_issues() must parse the node frontmatter DICT, not
    # the (dict, key_order) tuple frontmatter.parse() returns. The old parse()[0] handed a tuple to
    # _is_test_verified_success(fm: dict) -> AttributeError -> swallowed -> the AUTO causal anchor was
    # ALWAYS empty (silently dead). This exercises the on-disk path the lambda-injected tests skip.
    d = pathlib.Path(tempfile.mkdtemp())
    (d / "nodes").mkdir()
    (d / "nodes" / "bounty_outcome_issue_alpha_7.md").write_text(
        "---\nname: o\ntype: reference\nverified_by: test_execution\n"
        "outcome_polarity: success\ntarget_state: frozen\n---\nbody", encoding="utf-8")
    # a failure outcome for a different issue must NOT count
    (d / "nodes" / "bounty_outcome_issue_beta_2.md").write_text(
        "---\nname: o\ntype: reference\nverified_by: test_execution\n"
        "outcome_polarity: failure\ntarget_state: frozen\n---\nbody", encoding="utf-8")
    assert OC.success_issues(d) == {"issue_alpha"}


def test_issue_of_parses_legacy_attempt_form():
    # OUT-3 regression: legacy ..._attempt_<n>.md must parse to the same issue id as ..._<n>.md.
    assert OC._issue_of("bounty_outcome_issue_alpha_attempt_7.md") == "issue_alpha"
    assert OC._issue_of("outcome_issue_alpha_7.md") == "issue_alpha"


def test_build_outcome_credit_honeypot_empty_when_no_success():
    # HONEYPOT: with no verified-success issue, the AUTO credit map is empty (inert) regardless of rows.
    d = pathlib.Path(tempfile.mkdtemp())
    (d / "nodes").mkdir()
    rows = [{"ts": "2026-06-20T00:00:00", "nodes": ["a.md", "b.md"], "source": "genuine",
             "issue_id": "ghost"}]
    assert OC.build_outcome_credit(d, rows, now_t=0.0, succ=set()) == {}


def _sal(node, recalls_before):
    # high, stable salience so the pair clears EPI_BAR / EPI_MAT_FLOOR
    return B.composite_salience(surprise=0.95, contradiction=0.0, access=8,
                                tagged=False, recalls_before=recalls_before)


def _sit(day, t, pair, reps=3):
    # pair repeated `reps` times in the occasion so D saturates and it qualifies
    return B.Sitting(day=day, events=[list(pair) for _ in range(reps)], t=float(t))


KEY = "a.md::b.md"
_PAIR = ("a.md", "b.md")
# a spaced 2-occasion run so a::b exists with a clear positive S
_SITTINGS = [_sit(0, 0.0, _PAIR), _sit(1, 86400.0, _PAIR)]


def _accrue(oc=None):
    return B.accrue(_SITTINGS, _sal, query_day=1, outcome_credit_of=oc)[KEY]


def test_none_and_always_none_are_inert():
    base = B.accrue(_SITTINGS, _sal, query_day=1)[KEY]
    none_fn = _accrue(oc=lambda k: None)
    assert base.S == none_fn.S and base.tau_d == none_fn.tau_d and none_fn.om == 0.0


def test_human_grows_S_and_durability():
    ctrl = _accrue()
    rew = _accrue(oc=lambda k: (1.0, 3, "HUMAN", 0.0) if k == KEY else None)
    assert rew.S > ctrl.S, (rew.S, ctrl.S)          # R2/R1: grew
    assert rew.om > 0.0                              # R4: momentum set
    assert rew.tau_d >= ctrl.tau_d                   # reverence: HUMAN advances the SM-2 ladder
    assert rew.S <= B.EPI_S_CAP                      # R5: hard ceiling


def test_auto_alone_cannot_reach_strong():
    rew = _accrue(oc=lambda k: (1.0, 4, "AUTO", 0.0) if k == KEY else None)
    assert rew.S < B.EPI_PROMOTE_S, rew.S           # dual coefficient: AUTO capped below STRONG
    # AUTO buys no durability rungs
    ctrl = _accrue()
    assert rew.tau_d == ctrl.tau_d


def test_sign_zero_is_noop():
    ctrl = _accrue()
    rew = _accrue(oc=lambda k: (0.0, 5, "HUMAN", 0.0))
    assert abs(rew.S - ctrl.S) < 1e-9 and rew.om == 0.0


def test_momentum_decays_with_recency():
    fresh = _accrue(oc=lambda k: (1.0, 4, "HUMAN", 0.0) if k == KEY else None)
    stale = _accrue(oc=lambda k: (1.0, 4, "HUMAN", 120 * 86400.0) if k == KEY else None)
    assert fresh.S > stale.S, (fresh.S, stale.S)    # R5: stale confirmations -> bled-off momentum -> less credit
    assert fresh.om > stale.om


def test_strength_modulation_floor():
    # a strong pre-existing edge gets a larger absolute HUMAN credit than a weak one (R3),
    # but a weak edge is NOT starved (the floor) — both grow.
    rew = _accrue(oc=lambda k: (1.0, 1, "HUMAN", 0.0) if k == KEY else None)
    ctrl = _accrue()
    assert rew.S > ctrl.S
