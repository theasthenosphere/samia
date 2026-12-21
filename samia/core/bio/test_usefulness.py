"""Phase 1 tests — the a-priori usefulness veto (bio/usefulness.py). Mock the model, no backend."""

import json
from samia.core.bio import usefulness as U


def _infer(verdict: dict):
    return lambda prompt: json.dumps(verdict)


def _score(verdict):
    return U.score_pair("a.md", "abody", "b.md", "bbody", "topo",
                        infer_fn=_infer(verdict), parse_fn=json.loads)


def test_good_pair_passes():
    v = _score({"topical": 0.9, "causal": 0.8, "expect_corecall": 0.9,
                "mechanical_bundle_artifact": False, "confidence": 0.9, "explanation": "x"})
    assert v is not None and v["raw_veto"] is False


def test_bundle_is_advisory_high_axis_passes():
    # Audit re-measure 2026-06-20: the bundle flag is ADVISORY (recorded, not an independent veto).
    # A pair the model rates genuinely related (high max-axis) PASSES even if it ALSO flags bundle —
    # this is the vision_distill false-veto fix (model false-flagged bundle while rating topical 0.3).
    v = _score({"topical": 0.9, "causal": 0.9, "expect_corecall": 0.9,
                "mechanical_bundle_artifact": True, "confidence": 0.95})
    assert v["mechanical_bundle_artifact"] is True and v["raw_veto"] is False


def test_low_axis_bundle_still_vetoes():
    # A real mechanical bundle has NO subject relation -> low max-axis -> vetoed by the threshold
    # (the bundle flag is along for the ride, but the relatedness floor is what acts).
    v = _score({"topical": 0.0, "causal": 0.0, "expect_corecall": 0.0,
                "mechanical_bundle_artifact": True, "confidence": 0.9})
    assert v["raw_veto"] is True


def test_low_rubric_vetoes():
    v = _score({"topical": 0.1, "causal": 0.1, "expect_corecall": 0.1,
                "mechanical_bundle_artifact": False, "confidence": 0.95})
    assert v["raw_veto"] is True


def test_low_confidence_fails_open():
    # UF-3 (audit 2026-06-20): the conf<USEFULNESS_CONF veto term was DROPPED — a low-confidence
    # verdict must NOT veto a statistically-genuine edge (fail-open contract). A high-axis, low-conf
    # pair now PASSES; conf is recorded but is not a hard veto term.
    v = _score({"topical": 0.9, "causal": 0.9, "expect_corecall": 0.9,
                "mechanical_bundle_artifact": False, "confidence": 0.3})
    assert v["raw_veto"] is False


def test_genuine_topical_floor_passes():
    # UF-1/UF-3: the live false-veto. A genuinely-related pair the 4B verifier scores conservatively
    # (max-axis ~0.3, the vision_distill::vision_distill case) must PASS under MIN_SCORE=0.25, while
    # an all-axes-~0 unrelated pair (max 0.0) still vetoes via test_low_rubric_vetoes.
    v = _score({"topical": 0.1, "causal": 0.2, "expect_corecall": 0.3,
                "mechanical_bundle_artifact": False, "confidence": 0.9})
    assert v["rubric_score"] == 0.3 and v["raw_veto"] is False


def test_abstain_on_model_failure():
    # None / empty completion / unparseable -> ABSTAIN (None), never a veto
    assert U.score_pair("a", "x", "b", "y", "t", infer_fn=lambda p: None, parse_fn=json.loads) is None
    assert U.score_pair("a", "x", "b", "y", "t", infer_fn=lambda p: "", parse_fn=json.loads) is None
    assert U.score_pair("a", "x", "b", "y", "t", infer_fn=lambda p: "not json",
                        parse_fn=lambda t: None) is None


def test_infer_exception_abstains():
    def boom(p):
        raise RuntimeError("backend down")
    assert U.score_pair("a", "x", "b", "y", "t", infer_fn=boom, parse_fn=json.loads) is None


def test_sticky_two_fold():
    streaks = {}
    acts1, n1 = U.apply_sticky(streaks, "k", True)
    assert acts1 is False and n1 == 1          # single fold -> fail open
    acts2, n2 = U.apply_sticky(streaks, "k", True)
    assert acts2 is True and n2 == 2           # second consecutive -> acts
    acts3, _ = U.apply_sticky(streaks, "k", False)
    assert acts3 is False and streaks["k"] == 0  # a non-veto fold resets the streak


def test_sticky_abstain_no_act():
    streaks = {"k": 1}
    acts, n = U.apply_sticky(streaks, "k", None)   # ABSTAIN
    assert acts is False and n == 1                # streak unchanged, no action
