"""test_recall_filter_recovery — promote-with-reinforcement + recovery (FEAT-2026-06-22 operator design).

Pins: (1) the one-line SAFETY — recall_filter targets only DEFINITIVE no-relation vetoes (rubric==0),
never weak-shared-subject ones; (2) REINFORCEMENT — an edge enters "vetoed status" only after
PROMOTE_REPEATS consecutive folds; (3) down-weight is ONCE (no compounding); (4) RECOVERY — flip
(veto stops) restores w, and PAROLE (sustained genuine use) restores a genuine-rare link — but the
marginal SOUNDNESS GUARD blocks parole for both-endpoints-top-hit recall-bias hubs.
"""
import json
import pathlib
import tempfile

from samia.core.bio import epiphanies as epi


def _store(ew, marg=None):
    d = pathlib.Path(tempfile.mkdtemp())
    bio = d / "biomimetic"; bio.mkdir(); (d / "nodes").mkdir()
    (bio / "edge_weights.json").write_text(json.dumps(ew), encoding="utf-8")
    if marg is not None:
        (bio / "coactivation_marginals.json").write_text(
            json.dumps({"N": 1000, "counts": marg}), encoding="utf-8")
    return d


def _apply(d):
    (d / "biomimetic" / ".epiphanies_enabled").touch()
    (d / "biomimetic" / ".epiphanies_recall_filter_apply").touch()


def _ew(d):
    return json.loads((d / "biomimetic" / "edge_weights.json").read_text())


def _set_cg(d, key, cg):
    ew = _ew(d); ew[key]["count_genuine"] = cg
    (d / "biomimetic" / "edge_weights.json").write_text(json.dumps(ew), encoding="utf-8")


def _nodes(d, *names):
    for n in names:
        (d / "nodes" / f"{n}.md").write_text(f"---\nname: {n}\n---\nbody", encoding="utf-8")


# ---- (1) safety + (2) reinforcement: the rf_candidates gate in _run_usefulness ----

def test_definitive_veto_targets_only_after_reinforcement():
    d = _store({}); _nodes(d, "a", "b")
    key = "a.md::b.md"; out = {key: {"S": 3.0}}
    def stub(*_a, **_k): return {"raw_veto": True, "rubric_score": 0.0, "topical": 0.0, "causal": 0.0}
    for i in range(1, epi.EPI_RECALL_FILTER_PROMOTE_REPEATS):       # folds below the bar
        _, st = epi._run_usefulness(d, {key}, out, [], occ=i, score_fn=stub)
        assert key not in st["rf_candidates"], i
    _, st = epi._run_usefulness(d, {key}, out, [], occ=epi.EPI_RECALL_FILTER_PROMOTE_REPEATS, score_fn=stub)
    assert key in st["rf_candidates"]                              # reinforced -> vetoed status

def test_weak_shared_subject_never_targets():
    d = _store({}); _nodes(d, "a", "b")
    key = "a.md::b.md"; out = {key: {"S": 3.0}}
    def stub(*_a, **_k): return {"raw_veto": True, "rubric_score": 0.4, "topical": 0.4, "causal": 0.0}
    st = None
    for i in range(1, epi.EPI_RECALL_FILTER_PROMOTE_REPEATS + 3):   # well past the bar
        _, st = epi._run_usefulness(d, {key}, out, [], occ=i, score_fn=stub)
    assert key not in st["rf_candidates"]      # rubric>0 -> the one-line safety excludes it


# ---- (3) down-weight once ----

def test_downweight_is_once_no_compound():
    d = _store({"a.md::b.md": {"w": 1.0, "count_genuine": 9}}, marg={"a.md": 200, "b.md": 200}); _apply(d)
    epi._run_recall_filter(d, {"a.md::b.md"}, occ=1)               # 1.0 -> 0.5
    epi._run_recall_filter(d, {"a.md::b.md"}, occ=2)               # in state -> NOT recompounded
    assert _ew(d)["a.md::b.md"]["w"] == 0.5                        # still 0.5, not 0.25


# ---- (4) recovery: flip + parole ----

def test_flip_recovery_restores_w():
    d = _store({"a.md::b.md": {"w": 1.0, "count_genuine": 9}}, marg={"a.md": 200, "b.md": 200}); _apply(d)
    epi._run_recall_filter(d, {"a.md::b.md"}, occ=1)
    assert _ew(d)["a.md::b.md"]["w"] == 0.5
    stats = epi._run_recall_filter(d, set(), occ=2)               # veto flipped (no longer a candidate)
    assert stats["recovered"] == 1
    e = _ew(d)["a.md::b.md"]
    assert e["w"] == 1.0 and "epiphanies_filtered" not in e       # restored to pre-down-weight w

def test_parole_recovers_genuine_rare_link():
    # a is NOT a top-hit (low marginal) -> the edge is parole-eligible
    d = _store({"a.md::b.md": {"w": 1.0, "count_genuine": 9}}, marg={"a.md": 5, "b.md": 200}); _apply(d)
    epi._run_recall_filter(d, {"a.md::b.md"}, occ=1)              # down-weight at cg=9
    _set_cg(d, "a.md::b.md", 9 + epi.EPI_RECALL_FILTER_RECOVER_CG)  # sustained genuine use
    stats = epi._run_recall_filter(d, {"a.md::b.md"}, occ=2)      # still vetoed, but earned use -> PAROLE
    assert stats["paroled"] == 1
    e = _ew(d)["a.md::b.md"]
    assert e["w"] == 1.0 and "epiphanies_filtered" not in e
    state = json.loads((d / "biomimetic" / "epiphanies_recall_filter_state.json").read_text())
    assert state["a.md::b.md"] == {"paroled": 1}                  # never re-suppressed
    # and it is NOT re-down-weighted on a later fold even while still a candidate
    epi._run_recall_filter(d, {"a.md::b.md"}, occ=3)
    assert _ew(d)["a.md::b.md"]["w"] == 1.0

def test_parole_guard_blocks_recall_bias_hub():
    # BOTH endpoints are top-hits -> the recall-bias signature -> parole must be REFUSED
    d = _store({"a.md::b.md": {"w": 1.0, "count_genuine": 9}}, marg={"a.md": 200, "b.md": 200}); _apply(d)
    epi._run_recall_filter(d, {"a.md::b.md"}, occ=1)
    _set_cg(d, "a.md::b.md", 9 + epi.EPI_RECALL_FILTER_RECOVER_CG)  # cg grew, but both are top-hits
    stats = epi._run_recall_filter(d, {"a.md::b.md"}, occ=2)
    assert stats["paroled"] == 0
    assert _ew(d)["a.md::b.md"]["w"] == 0.5                        # stays down-weighted (correctly)


if __name__ == "__main__":
    import unittest
    unittest.main()
