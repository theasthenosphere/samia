"""samia.core.context_extension.scheduling — the SM-2 arm + compaction skip filter.

Layer 1 (Owns / Depends):
    Owns:    the SM-2 spaced-repetition arm — sm2_review_update (one Wozniak SM-2 update),
             sm2_due_for_review (the due-node scan), sm2_sweep_tick (the dormant-loop
             driver: incremental seed + usage-derived review), _sm2_quality_from_usage
             (the relevance→quality map), and the SM2_SEED_*/SM2_SWEEP_* caps; PLUS the
             compaction-aware skip filter (compaction_skip_filter — the novelty gate).
    Depends: .config (the aliased _tq for frontmatter read/write + the aliased _bio for
             the pattern-separation decision, _nodes_dir, _read_full_fm, _dt).

Layer 2 (What / Why):
    What: drives the spaced-repetition schedule (the dormant-loop caller that was missing,
          so 0 of the corpus carried next_review) and the compaction novelty gate that
          decides which transcript chunks are already-in-memory (skip) vs novel
          (summarize).
    Why:  carved from the monolith by RESPONSIBILITY (the scheduling/maintenance arm,
          distinct from retrieval + replay). Self-contained on the config leaf, so the
          split is acyclic + ZERO-behavior-change. The Wozniak canonical constants live in
          sm2_review_update; the seed defaults only fill the same fallbacks.
"""

from __future__ import annotations

# Single-owned deps + helpers, reached THROUGH the config leaf.
from .config import (
    _bio,
    _dt,
    _nodes_dir,
    _read_full_fm,
    _tq,
)


def sm2_review_update(memory_dir, node_name: str,
                      recalled: bool = True, quality: int = 4) -> dict:
    nodes_dir = _nodes_dir(memory_dir)
    p = nodes_dir / node_name
    if not p.suffix:
        p = p.with_suffix(".md")
    if not p.exists():
        return {"error": f"node not found: {p.name}"}
    fm_lines, body = _read_full_fm(p)
    today = _dt.date.today()

    try:
        ef = float(_tq.fm_get(fm_lines, "easiness_factor") or "2.5")
    except Exception:
        ef = 2.5
    try:
        interval = int(_tq.fm_get(fm_lines, "review_interval_days") or "1")
    except Exception:
        interval = 1
    try:
        rc = int(_tq.fm_get(fm_lines, "review_count") or "0")
    except Exception:
        rc = 0

    # WozniakUpdate — What: the canonical SM-2 step — a lapse (not recalled or quality<3)
    #     resets the schedule to day-1; a pass grows the interval (1, 6, then ×ef) and
    #     nudges the easiness factor by the quality-graded SM-2 formula.
    if not recalled or quality < 3:
        rc = 0
        interval = 1
    else:
        rc += 1
        if rc == 1:
            interval = 1
        elif rc == 2:
            interval = 6
        else:
            interval = max(1, int(round(interval * ef)))
        ef = ef + (0.1 - (5 - quality) * (0.08 + (5 - quality) * 0.02))
        ef = max(1.3, ef)
    # WozniakUpdate — Why: spaced repetition stretches the recall interval for items that
    #     are remembered well and collapses it for lapses; ef is floored at 1.3 (the SM-2
    #     minimum) so a chronically-hard item never shrinks its interval below the floor.

    next_review = (today + _dt.timedelta(days=interval)).isoformat()
    fm_lines = _tq.fm_set(fm_lines, "easiness_factor", f"{ef:.3f}")
    fm_lines = _tq.fm_set(fm_lines, "review_interval_days", str(interval))
    fm_lines = _tq.fm_set(fm_lines, "review_count", str(rc))
    fm_lines = _tq.fm_set(fm_lines, "next_review", next_review)
    _tq.write_node(p, fm_lines, body)
    return {"node": p.name, "easiness_factor": round(ef, 3),
            "review_interval_days": interval, "review_count": rc,
            "next_review": next_review}


def sm2_due_for_review(memory_dir,
                       today=None) -> list[dict]:
    nodes_dir = _nodes_dir(memory_dir)
    today = today or _dt.date.today()
    out: list[dict] = []
    for p in nodes_dir.glob("*.md"):
        fm_lines, _ = _tq.read_node(p)
        nr = _tq.parse_date(_tq.fm_get(fm_lines, "next_review"))
        if not nr or nr > today:
            continue
        out.append({"node": p.name,
                    "next_review": nr.isoformat(),
                    "review_count": _tq.fm_get(fm_lines, "review_count") or "0"})
    return sorted(out, key=lambda r: r["next_review"])


# SM-2 frontmatter seed defaults. These mirror sm2_review_update's own
# fallbacks (ef 2.5 / interval 1 / count 0) so a freshly-seeded node behaves
# identically to one that had implicit defaults. Wozniak canonical constants
# (the rc==1/rc==2/ef-update math) live in sm2_review_update and are NOT
# duplicated here.
SM2_SEED_EASINESS = 2.5
SM2_SEED_INTERVAL_DAYS = 1
SM2_SEED_REVIEW_COUNT = 0
# Per-tick seed cap. The corpus is ~2.9k nodes; seeding all at once would
# rewrite every file in a single tick (mass churn + watcher storm). Cap the
# seed work so the corpus is brought under SM-2 over ~a few daily ticks.
SM2_SWEEP_SEED_CAP = 200
# Per-tick review cap. Once seeded, due nodes accrue gradually; bound the
# review work per tick for the same churn reason.
SM2_SWEEP_REVIEW_CAP = 200


def _sm2_quality_from_usage(fm_lines: list[str]) -> tuple[bool, int]:
    """Derive an SM-2 (recalled, quality) pair from an existing usage signal.

    Why: the spec forbids a hardcoded quality=4. The tier-decay subsystem
    already maintains a per-node ``relevance`` in [0,1] (samia.core.tier) as
    the canonical hotness signal — hot nodes are the ones recently recalled,
    cold/frozen ones have decayed from disuse. We reuse that rather than
    invent a parallel metric. Map relevance onto SM-2 quality via the same
    tier thresholds tier.tier_for uses (0.75 hot / 0.50 warm / 0.25 cold):

        relevance >= 0.75 (hot)   -> quality 5  (perfect recall)
        relevance >= 0.50 (warm)  -> quality 4  (good recall)
        relevance >= 0.25 (cold)  -> quality 3  (passing recall)
        relevance <  0.25 (frozen)-> quality 1, recalled=False (a lapse)

    Falls back to the categorical ``tier`` label when ``relevance`` is absent
    or malformed (the corpus carries one or the other on every node).
    """
    rel_raw = _tq.fm_get(fm_lines, "relevance")
    relevance: float | None
    try:
        relevance = float(rel_raw) if rel_raw is not None else None
    except (TypeError, ValueError):
        relevance = None
    if relevance is None:
        tier_to_rel = {"hot": 0.80, "warm": 0.60, "cold": 0.40, "frozen": 0.10}
        relevance = tier_to_rel.get(
            (_tq.fm_get(fm_lines, "tier") or "warm").strip().lower(), 0.60)
    if relevance >= 0.75:
        return True, 5
    if relevance >= 0.50:
        return True, 4
    if relevance >= 0.25:
        return True, 3
    return False, 1


def sm2_sweep_tick(memory_dir,
                   today=None,
                   seed_cap: int = SM2_SWEEP_SEED_CAP,
                   review_cap: int = SM2_SWEEP_REVIEW_CAP) -> dict:
    """Scheduled SM-2 spaced-repetition sweep (the dormant-loop driver).

    What: in one pass it (1) INCREMENTALLY seeds SM-2 frontmatter onto nodes
    that lack ``next_review`` — capped at ``seed_cap`` per tick so the ~2.9k
    corpus is migrated over several daily ticks instead of one mass rewrite —
    then (2) iterates ``sm2_due_for_review`` and applies ``sm2_review_update``
    to each due node (capped at ``review_cap``), deriving the review quality
    from the node's usage signal via ``_sm2_quality_from_usage``.

    Why: ``sm2_review_update``/``sm2_due_for_review`` are correct but had no
    scheduled caller, so 0 of the corpus carried ``next_review`` and the loop
    never advanced. The scheduler now calls this daily (see
    samia.runtime.scheduler job ``sm2_review_sweep``). Seeding and reviewing
    in the same tick is intentional: a node seeded with next_review=today is
    immediately due, so it gets its first usage-derived review in the same
    sweep, bootstrapping the schedule from real hotness rather than a default.
    Canonical Wozniak constants are untouched — the seed values only fill the
    same defaults sm2_review_update already assumes.
    """
    nodes_dir = _nodes_dir(memory_dir)
    today = today or _dt.date.today()
    today_iso = today.isoformat()

    # IncrementalSeed — What: stamp default SM-2 frontmatter (ef/interval/count + a
    #     next_review of today) onto up to seed_cap not-yet-seeded nodes per tick.
    seeded: list[str] = []
    for p in sorted(nodes_dir.glob("*.md")):
        if len(seeded) >= seed_cap:
            break
        fm_lines, body = _tq.read_node(p)
        if _tq.fm_get(fm_lines, "next_review") is not None:
            continue
        fm_lines = _tq.fm_set(fm_lines, "easiness_factor",
                              f"{SM2_SEED_EASINESS:.3f}")
        fm_lines = _tq.fm_set(fm_lines, "review_interval_days",
                              str(SM2_SEED_INTERVAL_DAYS))
        fm_lines = _tq.fm_set(fm_lines, "review_count",
                              str(SM2_SEED_REVIEW_COUNT))
        fm_lines = _tq.fm_set(fm_lines, "next_review", today_iso)
        _tq.write_node(p, fm_lines, body)
        seeded.append(p.name)
    # IncrementalSeed — Why: a next_review of today makes a freshly-seeded node immediately
    #     due, so it earns its first usage-derived review in this same sweep; the per-tick
    #     cap spreads the ~2.9k-node migration over days instead of one mass rewrite/storm.

    reviewed: list[dict] = []
    for due in sm2_due_for_review(memory_dir, today=today):
        if len(reviewed) >= review_cap:
            break
        p = nodes_dir / due["node"]
        fm_lines, _ = _tq.read_node(p)
        recalled, quality = _sm2_quality_from_usage(fm_lines)
        result = sm2_review_update(memory_dir, due["node"],
                                   recalled=recalled, quality=quality)
        result["quality"] = quality
        result["recalled"] = recalled
        reviewed.append(result)

    return {
        "seeded_count": len(seeded),
        "seeded": seeded[:10],
        "seed_cap_hit": len(seeded) >= seed_cap,
        "reviewed_count": len(reviewed),
        "reviewed": reviewed[:10],
        "review_cap_hit": len(reviewed) >= review_cap,
    }


# ---------------------------------------------------------------------------
# Compaction-aware skip filter
# ---------------------------------------------------------------------------


def compaction_skip_filter(memory_dir, transcript_chunks: list[str],
                           threshold: float = 0.78) -> dict:
    keep: list[dict] = []
    skip: list[dict] = []
    for i, c in enumerate(transcript_chunks):
        d = _bio.pattern_separation_decision(memory_dir, c, threshold=threshold)
        if d["action"] == "merge_into":
            skip.append({"chunk_index": i, "covered_by": d["target"],
                         "score": d["score"]})
        else:
            keep.append({"chunk_index": i, "reason": "novel",
                         "best_score": d["score"]})
    return {"summarize": keep, "skip_already_in_memory": skip,
            "skip_ratio": (len(skip) / max(1, len(transcript_chunks)))}


# --------------------------------------------------------------------------
# [Asthenosphere] samia.core.context_extension.scheduling
# Author:     code_warrior
# Project:    Asthenosphere — STAM/TIDE
# Version:    1.0.0
# Phase:      Phase-B modularization — the SM-2 spaced-repetition arm + the compaction-
#             aware skip filter, carved from the monolith with ZERO behavior change.
# Layer:      core (pure library, no daemon dependency)
# Role:       the scheduling/maintenance arm — the Wozniak SM-2 update + due-scan + the
#             dormant-loop driver (seed + usage-derived review), and the compaction
#             novelty gate (already-in-memory skip vs novel summarize).
# Stability:  stable — the canonical Wozniak constants live in sm2_review_update; the seed
#             defaults only fill its own fallbacks; the sweep caps bound per-tick churn.
# ErrorModel: returns {"error": ...} when a target node is missing; per-field parse errors
#             fall back to the SM-2 defaults.
# Depends:    .config (aliased _tq for frontmatter IO + _bio for pattern separation,
#             _nodes_dir, _read_full_fm, _dt).
# Exposes:    sm2_review_update / sm2_due_for_review / sm2_sweep_tick /
#             compaction_skip_filter (public) + _sm2_quality_from_usage + the SM2_* caps
#             (re-exported on the facade; SM2_* are part of the public surface).
# Lines:      265
# Updated:    2026-06-14
# Status:     active
# --------------------------------------------------------------------------
