"""samia.core.bio.outcome — Phase 4b + Fix C: the a-posteriori OUTCOME credit ISSUE-ID causal join.

Builds {edge_key: (sign, n_conf, channel, dt_last)} for balancing.accrue(outcome_credit_of=...).

AUTO channel (Fix A + Fix C): credit the genuine pairs that co-activated in archive rows tagged with
an issue_id that LATER produced a TEST-VERIFIED SUCCESS — i.e. the co-activations of the WORK that
caused the win. This is the causal attribution (the issue_id links the bounty-work recalls to its
outcome), NOT the post-hoc "co-present in a later recall of the outcome node" proxy. The model
contributes nothing; the SIGN is the attested success, the MAGNITUDE is system-computed in balancing.

CAPTURE: hebbian_record/archive_event thread issue_id onto the coact archive row (default None ->
parity). The bounty work session passes its issue_id at recall time (operator-confirmed taggable).

HUMAN channel (review-approve / operator_confirm keep-signal) rides the SAME issue-id join once the
proposal/work issue is taggable; AUTO (capped at WEAK by the dual coefficient) ships first.

HONEYPOT (by construction): a pair never co-active in a success-issue work row earns ZERO — the join
only iterates rows whose issue_id produced a verified success. Pure-ish: lazy imports, fail-soft -> {}.
"""

from __future__ import annotations

import json
import re
import datetime as _dt
from pathlib import Path

# sources that count as genuine work co-activation (mirror balancing.GENUINE_SOURCES; None = legacy)
_GENUINE_SOURCES = (None, "genuine", "operator", "cohort_validated")

# HUMAN keep-signal (FEAT-2026-06-22, re-keyed to COMPLETION): the operator-attested high-value
# signal is a proposal that reached the VERIFIED-COMPLETE terminal — implemented + evidence-validated
# + (operator_confirm or auto_on_evidence) per proposal_completion.py — NOT a mere review approval
# (approved != done). REVERT-AWARE: a proposal `reopened` AFTER its last `completed` is no longer a
# keep-signal (the completion was undone). Reads completion_events.jsonl (own ~/.local/share path; the
# proposal_completion write boundary), rows {proposal_id, event/new_stage, ts, ...}.
_COMPLETED_EVENTS = ("completed",)            # the verified-complete terminal transition
_REOPEN_EVENTS = ("reopened",)                # revert-not-latch: undoes a prior completion
_COMPLETION_EVENTS_LOG = (
    Path.home() / ".local" / "share" / "asthenos" / "sewe" / "completion_events.jsonl")
# FEAT-2026-06-22 operator-curated HUMAN reward: a completed proposal becomes a HUMAN anchor ONLY
# after the operator APPROVES it (via the Atoms HUMAN-reward panel / samia.runtime.human_reward).
# Store shape: {proposal_id: {"approved_at": iso, "approver": str}}.  human_keep_issues = completed
# ∩ approved, so nothing rewards until the operator opts it in (the panel curates the anchor set).
_HUMAN_REWARD_APPROVALS = (
    Path.home() / ".local" / "share" / "asthenos" / "sewe" / "human_reward_approvals.json")


def _issue_of(node_name: str):
    """Extract the issue id from an outcome node filename: (bounty_)outcome_<issue>_<attempt>.md.
    OUT-3 (audit 2026-06-20): the issue group is non-greedy and the optional legacy `attempt_` token is
    absorbed, so legacy `..._attempt_<n>.md` names parse to the same issue id as the current
    `..._<n>.md` form (the old greedy `(.+)_(\\d+)` captured `_attempt` into the issue -> join miss)."""
    m = re.match(r"(?:bounty_)?outcome_(.+?)_(?:attempt_)?(\d+)\.md$", node_name)
    return m.group(1) if m else None


def success_issues(memory_dir) -> set:
    """Issues that produced a TEST-VERIFIED SUCCESS outcome node (Fix A) — the causal anchor for AUTO
    credit. Only co-activations tagged with one of these issues are creditable. Fail-soft -> set()."""
    out = set()
    try:
        from samia.core.context_extension import readseam as _rs
        from samia.core import frontmatter as _fm
        for p in (memory_dir / "nodes").glob("*outcome_*.md"):
            try:
                # OUT-1 (audit 2026-06-20): frontmatter.parse() returns ((fm_dict, key_order), body),
                # so parse()[0] is the (dict, order) TUPLE — NOT the dict. The old `parse()[0] or {}`
                # handed a tuple to _is_test_verified_success(fm: dict), which raised AttributeError on
                # fm.get(), silently swallowed below -> success_issues() was ALWAYS empty (the AUTO
                # outcome channel was dead, masquerading as honeypot inertness). Extract the dict.
                parsed = _fm.parse(p.read_text(encoding="utf-8"))[0]
                meta = (parsed[0] if parsed else {}) or {}
                if _rs._is_test_verified_success(meta):
                    iss = _issue_of(p.name)
                    if iss:
                        out.add(iss)
            except Exception:
                continue
    except Exception:
        pass
    return out


def completed_proposals(memory_dir=None, log_path=None) -> set:
    """The CANDIDATE pool for the HUMAN reward: proposal ids that reached VERIFIED-COMPLETE (a
    `completed` event NOT undone by a later `reopened` — revert-aware). These are 'passed all tests
    etc' per proposal_completion's verification bar. They are NOT yet HUMAN anchors — the operator
    must APPROVE each (the Atoms panel / approved_human_rewards) before its credit applies to the web.
    Reads COMPLETION_EVENTS_LOG; `log_path` overridable for tests. Fail-soft -> set()."""
    try:
        p = Path(log_path) if log_path is not None else _COMPLETION_EVENTS_LOG
        if not p.exists():
            return set()
        last_complete, last_reopen = {}, {}
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if not line:
                continue
            try:
                d = json.loads(line)
            except Exception:
                continue
            pid = d.get("proposal_id")
            if not pid:
                continue
            ev = (d.get("event") or d.get("new_stage") or "").strip().lower()
            ts = str(d.get("ts") or "")
            if ev in _COMPLETED_EVENTS:
                last_complete[pid] = max(last_complete.get(pid, ""), ts)
            elif ev in _REOPEN_EVENTS:
                last_reopen[pid] = max(last_reopen.get(pid, ""), ts)
        return {pid for pid, ct in last_complete.items()
                if pid not in last_reopen or last_reopen[pid] < ct}
    except Exception:
        return set()


def approved_human_rewards(memory_dir=None, store_path=None) -> set:
    """The proposal ids the operator APPROVED for HUMAN reward (the Atoms panel's very-last-step web
    apply). Reads _HUMAN_REWARD_APPROVALS ({pid: {approved_at, approver}} or a list). `store_path`
    overridable for tests. Fail-soft -> set() (no approvals -> NOTHING rewards = the safe default)."""
    try:
        p = Path(store_path) if store_path is not None else _HUMAN_REWARD_APPROVALS
        if not p.exists():
            return set()
        d = json.loads(p.read_text(encoding="utf-8"))
        if isinstance(d, dict):
            return {pid for pid, v in d.items() if v}     # truthy entry = approved
        if isinstance(d, list):
            return set(d)
        return set()
    except Exception:
        return set()


def human_keep_issues(memory_dir, log_path=None, store_path=None) -> set:
    """HUMAN channel ANCHORS (FEAT-2026-06-22, operator-curated): a proposal is a HUMAN reward anchor
    iff it is VERIFIED-COMPLETE (completed_proposals) AND the operator APPROVED it for the web
    (approved_human_rewards) — the Atoms HUMAN-reward panel is that approval. So the pipeline is:
    SEWE-approve -> capture tags the work's recalls -> completed+verified (auto, shadow-logged credit)
    -> operator validates the web effect + approves (this gate) -> the credit applies. Empty until the
    operator approves something (the safe default: no HUMAN reward auto-fires). The join key is the
    proposal_id; magnitude is system-computed in balancing where HUMAN may cross the STRONG bar."""
    return completed_proposals(memory_dir, log_path) & approved_human_rewards(memory_dir, store_path)


def _row_t(r) -> float:
    try:
        return _dt.datetime.fromisoformat(str(r.get("ts")).replace("Z", "+00:00")).timestamp()
    except Exception:
        return 0.0


def build_outcome_credit(memory_dir, rows, now_t, succ=None, human=None) -> dict:
    """Fix C issue-id CAUSAL join (AUTO + FEAT-2026-06-22 HUMAN). For each archive row whose issue_id
    is anchored to a verified outcome AND whose source is genuine, credit every co-active pair:
      - HUMAN  if the issue_id is a human keep-signal (human_keep_issues) — operator-attested value;
      - AUTO   if the issue_id produced a TEST-VERIFIED SUCCESS (success_issues) — machine-attested.
    HUMAN DOMINATES: a pair touched by any HUMAN-anchored row is credited HUMAN (the stronger channel —
    balancing gives it EPI_OUTCOME_BASE_HUMAN and lets it cross the STRONG bar; AUTO caps at WEAK).
    Returns {key: (1.0, n_conf, channel, dt_last)} (n_conf = # distinct work DAYS; dt_last = seconds
    since the most-recent such co-activation). Empty when there are no anchored issues (-> inert).
    HONEYPOT holds: only anchored work rows are ever iterated. succ/human injectable for tests."""
    if succ is None:
        succ = success_issues(memory_dir)
    if human is None:
        human = human_keep_issues(memory_dir)
    if not succ and not human:
        return {}
    acc = {}  # key -> (set_of_days, last_t, channel)   channel: HUMAN dominates AUTO
    for r in rows or []:
        iss = r.get("issue_id")
        if not iss:
            continue
        if iss in human:
            ch = "HUMAN"
        elif iss in succ:
            ch = "AUTO"
        else:
            continue
        if r.get("source") not in _GENUINE_SOURCES:
            continue
        t = _row_t(r)
        day = int(t // 86400)
        nodes = sorted(set(r.get("nodes") or []))
        for i in range(len(nodes)):
            for j in range(i + 1, len(nodes)):
                k = f"{nodes[i]}::{nodes[j]}"
                days, lt, pch = acc.get(k, (None, 0.0, "AUTO"))
                if days is None:
                    days = set()
                days.add(day)
                nch = "HUMAN" if (ch == "HUMAN" or pch == "HUMAN") else "AUTO"
                acc[k] = (days, max(lt, t), nch)
    return {k: (1.0, len(days), ch, max(0.0, now_t - lt))
            for k, (days, lt, ch) in acc.items()}


# --------------------------------------------------------------------------
# [Asthenosphere] samia.core.bio.outcome
# Author:     code_warrior (Epiphanies v3 — Phase 4b / Fix C, a-posteriori outcome reward)
# Project:    Asthenosphere — STAM/TIDE — Epiphanies (demonstrated-value reward join)
# Version:    0.2.0  (audit 2026-06-20: OUT-1 frontmatter-unpack fix; OUT-3 legacy-name regex)
# Phase:      build — the issue-id CAUSAL join: credit genuine pairs co-active in the work that
#             produced a TEST-VERIFIED success; HONEYPOT-by-construction; AUTO capped to WEAK.
# Layer:      core (impure-lite: reads outcome nodes + the coact archive; lazy imports; fail-soft -> {}).
# Role:       build {edge_key: (sign, n_conf, channel, dt_last)} for balancing.accrue(outcome_credit_of=);
#             the model contributes only the polarity sign — magnitude is system-computed in balancing.
# Stability:  new — inert until verified-success issues + issue-tagged coact rows exist; honeypot holds.
# Depends:    samia.core.context_extension.readseam (_is_test_verified_success), samia.core.frontmatter.
# Exposes:    success_issues, build_outcome_credit (+ _issue_of).
# --------------------------------------------------------------------------
