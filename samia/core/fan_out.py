"""samia.core.fan_out -- Slice 2 typed @fan_out: bounded contract-typed parallel dispatch.

Generic 300-way fan-out is rejected. Every fan-out declares a *kind* whose
contract specifies the aggregation rule and disagreement policy. Touch-weight
gating prevents fan-out when overhead would exceed the parallelism gain.
Daemon-aware caps respect VRAM/parallelism budgets. Tier-aware briefing
prunes sub-agent context to relevant SAM chains.

This module is a planning + post-aggregation library. The actual sub-agent
dispatch happens in the caller (Claude Code Agent tool, etc.). The module
produces a FanOutSpec (with effective_parallelism, briefs, gate check) and
binds returned results into a consensus payload.

Public API:
  FanOutKind                                       enum
  FanOutSpec                                       dataclass
  plan_fan_out(kind, sub_tasks, ...)              -> FanOutSpec
  should_fan_out(spec, threshold)                 -> bool
  effective_parallelism(spec, daemon_cap)         -> int
  consensus_bind(kind, results)                   -> dict
  log_fan_out_event(spec, consensus, duration_s)  -> None

State:
  ~/.local/share/asthenos/handoff/fan_out_telemetry.jsonl
"""
from __future__ import annotations

import json
import os
import time
from collections import Counter
from dataclasses import dataclass, field
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path
from typing import Any, Optional

# -- Paths / constants ------------------------------------------------------

HANDOFF_DIR = Path.home() / ".local" / "share" / "asthenos" / "handoff"
TELEMETRY_FILE = HANDOFF_DIR / "fan_out_telemetry.jsonl"

DEFAULT_TOUCH_WEIGHT_THRESHOLD = 1.0
DEFAULT_PARALLELISM_CAP = 4
DAEMON_PARALLELISM_CAP_ENV = "ASTHENOS_FAN_OUT_DAEMON_CAP"
DEFAULT_DAEMON_CAP = 8
HEAVY_SUBTASK_THRESHOLD = 5.0


class FanOutKind(str, Enum):
    """Contract types for fan-out. Each binds an aggregation rule.

    db_scan        -- independent queries; aggregation = concat
    file_fan_in    -- read N files/regions; aggregation = combined corpus
    parallel_build -- N builds; all-must-succeed
    code_review    -- N reviewers on same code; vote-with-disagreement
    parallel_test  -- N test suites on same code; all-must-succeed
    """
    DB_SCAN = "db_scan"
    FILE_FAN_IN = "file_fan_in"
    PARALLEL_BUILD = "parallel_build"
    CODE_REVIEW = "code_review"
    PARALLEL_TEST = "parallel_test"


# Aggregation kinds: results are unioned; absence of a sub-task is OK
# unless explicit failures are present.
_AGGREGATION_KINDS = frozenset({FanOutKind.DB_SCAN, FanOutKind.FILE_FAN_IN})

# All-must-succeed kinds: any failure poisons the consensus.
_ALL_MUST_SUCCEED_KINDS = frozenset({
    FanOutKind.PARALLEL_BUILD, FanOutKind.PARALLEL_TEST,
})

# Vote kinds: each sub-task contributes a verdict; confidence = majority share.
_VOTE_KINDS = frozenset({FanOutKind.CODE_REVIEW})


# -- Spec types -------------------------------------------------------------

@dataclass
class SubTask:
    """One leaf of a fan-out: id, brief, expected artifact form, weight."""
    id: str
    brief: str
    expected_artifact: str = "text"
    touch_weight: float = 1.0
    tier_chains: list[str] = field(default_factory=list)


@dataclass
class FanOutSpec:
    """A typed fan-out plan. Produced by plan_fan_out, consumed by caller."""
    kind: FanOutKind
    sub_tasks: list[SubTask]
    parallelism_cap: int = DEFAULT_PARALLELISM_CAP
    touch_weight_threshold: float = DEFAULT_TOUCH_WEIGHT_THRESHOLD
    tier_chains_default: list[str] = field(default_factory=list)
    spec_id: str = ""

    @property
    def total_weight(self) -> float:
        return sum(t.touch_weight for t in self.sub_tasks)

    @property
    def n(self) -> int:
        return len(self.sub_tasks)


# -- Planning ---------------------------------------------------------------

def plan_fan_out(
    kind: FanOutKind | str,
    sub_tasks: list[dict | SubTask],
    *,
    parallelism_cap: int = DEFAULT_PARALLELISM_CAP,
    touch_weight_threshold: float = DEFAULT_TOUCH_WEIGHT_THRESHOLD,
    tier_chains_default: Optional[list[str]] = None,
    spec_id: Optional[str] = None,
) -> FanOutSpec:
    """Validate and normalize a fan-out plan. Returns a FanOutSpec.

    sub_tasks may be a list of dicts (with keys id, brief, ...) or SubTask
    instances. Empty sub_tasks raises ValueError. Unknown kind raises.
    """
    if isinstance(kind, str):
        try:
            kind = FanOutKind(kind)
        except ValueError as e:
            valid = ", ".join(k.value for k in FanOutKind)
            raise ValueError(f"unknown fan_out kind {kind!r}; valid: {valid}") from e
    if not isinstance(kind, FanOutKind):
        raise TypeError(f"kind must be FanOutKind or str, got {type(kind).__name__}")

    if not sub_tasks:
        raise ValueError("fan_out requires at least one sub_task")

    normalized: list[SubTask] = []
    seen_ids: set[str] = set()
    for i, st in enumerate(sub_tasks):
        if isinstance(st, SubTask):
            sub = st
        elif isinstance(st, dict):
            sid = st.get("id") or f"sub_{i}"
            sub = SubTask(
                id=str(sid),
                brief=str(st.get("brief", "")).strip(),
                expected_artifact=str(st.get("expected_artifact", "text")),
                touch_weight=float(st.get("touch_weight", 1.0)),
                tier_chains=list(st.get("tier_chains", [])),
            )
        else:
            raise TypeError(f"sub_task[{i}] must be dict or SubTask, got {type(st).__name__}")
        if not sub.brief:
            raise ValueError(f"sub_task[{sub.id}] has empty brief")
        if sub.id in seen_ids:
            raise ValueError(f"duplicate sub_task id: {sub.id}")
        seen_ids.add(sub.id)
        normalized.append(sub)

    if parallelism_cap < 1:
        raise ValueError(f"parallelism_cap must be >= 1, got {parallelism_cap}")

    sid = spec_id or f"fanout_{int(time.time())}_{kind.value}"
    return FanOutSpec(
        kind=kind,
        sub_tasks=normalized,
        parallelism_cap=parallelism_cap,
        touch_weight_threshold=touch_weight_threshold,
        tier_chains_default=list(tier_chains_default or []),
        spec_id=sid,
    )


# -- Gating + caps ----------------------------------------------------------

def should_fan_out(spec: FanOutSpec, threshold: Optional[float] = None) -> bool:
    """Touch-weight gate. Returns True iff fan-out is worth its overhead.

    Gate fires when total_weight >= threshold AND n >= 2.
    """
    th = threshold if threshold is not None else spec.touch_weight_threshold
    return spec.n >= 2 and spec.total_weight >= th


def effective_parallelism(
    spec: FanOutSpec, daemon_cap: Optional[int] = None,
) -> int:
    """Daemon-aware effective parallelism.

    effective = min(spec.parallelism_cap, daemon_cap, n)
    Heavy sub-tasks (any touch_weight > HEAVY_SUBTASK_THRESHOLD) downgrade
    the cap by 1 (floor of 1) since each one is more expensive.
    """
    if daemon_cap is None:
        env_val = os.environ.get(DAEMON_PARALLELISM_CAP_ENV)
        try:
            daemon_cap = int(env_val) if env_val else DEFAULT_DAEMON_CAP
        except ValueError:
            daemon_cap = DEFAULT_DAEMON_CAP
    if daemon_cap < 1:
        daemon_cap = 1
    cap = min(spec.parallelism_cap, daemon_cap, spec.n)
    if any(t.touch_weight > HEAVY_SUBTASK_THRESHOLD for t in spec.sub_tasks):
        cap = max(1, cap - 1)
    return cap


# -- Result types -----------------------------------------------------------

def _validate_result(r: Any, idx: int) -> dict:
    if not isinstance(r, dict):
        raise TypeError(f"result[{idx}] must be dict, got {type(r).__name__}")
    if "sub_task_id" not in r:
        raise ValueError(f"result[{idx}] missing 'sub_task_id'")
    if "success" not in r:
        raise ValueError(f"result[{idx}] missing 'success' (bool)")
    return r


# -- Consensus binder -------------------------------------------------------

def consensus_bind(
    kind: FanOutKind | str, results: list[dict],
) -> dict[str, Any]:
    """Apply the kind-bound aggregation rule. Returns consensus payload.

    Each result must be a dict with at least:
      - sub_task_id: str
      - success: bool
      - payload: any (optional)
      - error: str | None (when success=False)
      - verdict: str (required for code_review)

    Returns:
      {
        "kind": str,
        "n": int,
        "successes": int,
        "failures": int,
        "consensus": any,             # kind-shaped aggregation
        "disagreements": list[dict],  # entries that diverge from consensus
        "confidence": float,          # 0.0..1.0
        "by_source": dict,            # {sub_task_id: result}
      }
    """
    if isinstance(kind, str):
        kind = FanOutKind(kind)

    validated = [_validate_result(r, i) for i, r in enumerate(results)]
    if not validated:
        raise ValueError("consensus_bind requires at least one result")

    by_source = {r["sub_task_id"]: r for r in validated}
    successes = [r for r in validated if r.get("success")]
    failures = [r for r in validated if not r.get("success")]

    out: dict[str, Any] = {
        "kind": kind.value,
        "n": len(validated),
        "successes": len(successes),
        "failures": len(failures),
        "by_source": by_source,
    }

    if kind in _AGGREGATION_KINDS:
        out["consensus"] = [
            {"source": r["sub_task_id"], "payload": r.get("payload")}
            for r in successes
        ]
        out["disagreements"] = [
            {"source": r["sub_task_id"], "error": r.get("error", "unknown")}
            for r in failures
        ]
        out["confidence"] = (
            len(successes) / len(validated) if validated else 0.0
        )

    elif kind in _ALL_MUST_SUCCEED_KINDS:
        all_ok = len(failures) == 0
        out["consensus"] = {
            "all_succeeded": all_ok,
            "results": [
                {"source": r["sub_task_id"],
                 "success": bool(r.get("success")),
                 "payload": r.get("payload")}
                for r in validated
            ],
        }
        out["disagreements"] = [
            {"source": r["sub_task_id"], "error": r.get("error", "build/test failure")}
            for r in failures
        ]
        out["confidence"] = 1.0 if all_ok else 0.0

    elif kind in _VOTE_KINDS:
        verdicts = []
        missing_verdict: list[str] = []
        for r in successes:
            v = r.get("verdict")
            if v is None:
                missing_verdict.append(r["sub_task_id"])
            else:
                verdicts.append((r["sub_task_id"], str(v)))
        if missing_verdict:
            raise ValueError(
                f"code_review results missing 'verdict': {missing_verdict}"
            )
        counts = Counter(v for _, v in verdicts)
        if counts:
            top_verdict, top_count = counts.most_common(1)[0]
        else:
            top_verdict, top_count = None, 0
        out["consensus"] = {"verdict": top_verdict, "count": top_count,
                            "tally": dict(counts)}
        out["disagreements"] = [
            {"source": sid, "verdict": v}
            for sid, v in verdicts if v != top_verdict
        ] + [
            {"source": r["sub_task_id"], "error": r.get("error", "review failure")}
            for r in failures
        ]
        out["confidence"] = top_count / len(validated) if validated else 0.0

    else:
        raise ValueError(f"no consensus rule registered for kind: {kind}")

    return out


# -- Telemetry --------------------------------------------------------------

def log_fan_out_event(
    spec: FanOutSpec, consensus: dict[str, Any], duration_s: float,
    *, telemetry_file: Optional[Path] = None,
) -> None:
    """Append one event to fan_out_telemetry.jsonl. Fail-open."""
    tf = telemetry_file or TELEMETRY_FILE
    record = {
        "ts": datetime.now(timezone.utc).isoformat(),
        "spec_id": spec.spec_id,
        "kind": spec.kind.value,
        "n_subtasks": spec.n,
        "total_weight": spec.total_weight,
        "parallelism_cap": spec.parallelism_cap,
        "successes": consensus.get("successes", 0),
        "failures": consensus.get("failures", 0),
        "n_disagreements": len(consensus.get("disagreements", [])),
        "confidence": consensus.get("confidence", 0.0),
        "duration_s": float(duration_s),
    }
    try:
        tf.parent.mkdir(parents=True, exist_ok=True)
        with tf.open("a", encoding="utf-8") as f:
            f.write(json.dumps(record, sort_keys=True) + "\n")
    except Exception:
        pass
