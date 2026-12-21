"""samia.core.bio.programmatic_verifier — the MAIN (STAM/TIDE-native) programmatic auto-reward producer.

Layer 1 (Owns / Depends):
    Owns:    mint_success_anchor (the standalone minter — writes the un-gameable AUTO success-anchor
             node from supplied GREEN test evidence) + _is_green / validate_evidence; and
             verify_and_reward (the thin wrapper — RUNS a check, builds evidence, mints on green).
    Depends: samia.core.bio.outcome (the issue-id parse + the _is_test_verified_success shape it joins).

Layer 2 (What / Why):
    Why:  opencode is ISOLATED by design, so its bounty_outcome success nodes never reach this store ->
          the outcome-reward AUTO channel had 0 anchors. This is the STAM/TIDE-native producer: it mints
          the SAME success-anchor shape opencode does (type=reference + verified_by=test_execution +
          outcome_polarity=success + target_state=frozen, name outcome_<issue>_<n>.md) so the EXISTING
          AUTO join (outcome.success_issues / build_outcome_credit) credits the work — with ZERO human
          input. HUMAN (verified-complete proposals) stays the OPTIONAL high-value overlay.
    What: (a) mint_success_anchor(md, issue_id, evidence): refuses unless the evidence is GREEN
          (failed==0 ∧ passed>0) and names the suite/command that passed (auditable, un-gameable — no
          real green run -> no anchor). (b) verify_and_reward(md, issue_id, command): runs the command,
          parses the pass/fail summary, and mints on green. Both honor a `shadow` flag (project + report
          WITHOUT writing the node) so the producer can be monitored before it goes live.
"""
from __future__ import annotations

import datetime as _dt
import re
import subprocess
from pathlib import Path

from . import outcome as _oc

# pytest-style summary parse, e.g. "12 passed", "3 failed, 9 passed", "1 error"
_PASSED_RE = re.compile(r"(\d+)\s+passed")
_FAILED_RE = re.compile(r"(\d+)\s+(?:failed|error)")


def _is_green(evidence: dict) -> bool:
    """GREEN iff at least one test passed and NONE failed/errored. The un-gameable bar: a real
    all-pass run. (returncode, when supplied by the wrapper, must also be 0.)"""
    try:
        passed = int(evidence.get("passed", 0) or 0)
        failed = int(evidence.get("failed", 0) or 0)
        rc = evidence.get("returncode", 0)
        rc_ok = (rc in (0, None)) or (rc == 0)
        return passed > 0 and failed == 0 and rc_ok
    except (TypeError, ValueError):
        return False


def validate_evidence(evidence: dict) -> tuple[bool, str]:
    """The evidence MUST name what was verified (auditable): a `command` (or `suite`) string plus
    numeric pass/fail counts. Returns (ok, reason)."""
    if not isinstance(evidence, dict):
        return False, "evidence is not a dict"
    if not (evidence.get("command") or evidence.get("suite")):
        return False, "evidence names no command/suite (not auditable)"
    if "passed" not in evidence:
        return False, "evidence has no `passed` count"
    return True, "ok"


def _next_attempt(memory_dir: Path, issue_id: str) -> int:
    """The next attempt index for this issue's outcome nodes (so the name parses to a unique node)."""
    try:
        existing = list((Path(memory_dir) / "nodes").glob(f"outcome_{issue_id}_*.md"))
        existing += list((Path(memory_dir) / "nodes").glob(f"bounty_outcome_{issue_id}_*.md"))
        return len(existing) + 1
    except OSError:
        return 1


def mint_success_anchor(memory_dir, issue_id: str, evidence: dict, *, shadow: bool = False) -> dict:
    """(a) THE STANDALONE MINTER. Write the AUTO success-anchor node for `issue_id` from GREEN test
    `evidence` — the un-gameable 'this work was programmatically verified' record the AUTO channel
    credits. REFUSES (mints nothing) unless the evidence validates AND is green. The node carries the
    exact command/suite + counts so the anchor is AUDITABLE. `shadow=True` reports what WOULD be minted
    WITHOUT writing (monitor before live). Returns {minted, node?, issue, reason, evidence}. Fail-soft.

    The minted shape is outcome._is_test_verified_success-compatible (type=reference, verified_by=
    test_execution, outcome_polarity=success, target_state=frozen) and the name outcome_<issue>_<n>.md
    parses back to issue_id via outcome._issue_of, so success_issues() picks it up next consolidation."""
    md = Path(memory_dir)
    if not issue_id:
        return {"minted": False, "issue": issue_id, "reason": "no issue_id"}
    ok, why = validate_evidence(evidence)
    if not ok:
        return {"minted": False, "issue": issue_id, "reason": why}
    if not _is_green(evidence):
        return {"minted": False, "issue": issue_id, "reason": "evidence not green (need passed>0, failed==0)"}
    # round-trip guard: the name must parse back to THIS issue (so the join matches the tagged rows)
    n = _next_attempt(md, issue_id)
    name = f"outcome_{issue_id}_{n}.md"
    if _oc._issue_of(name) != issue_id:
        return {"minted": False, "issue": issue_id,
                "reason": f"issue_id does not round-trip through the outcome-name parse ({name})"}
    cmd = str(evidence.get("command") or evidence.get("suite") or "")
    passed = int(evidence.get("passed", 0) or 0)
    failed = int(evidence.get("failed", 0) or 0)
    ts = evidence.get("ts") or _dt.datetime.now().isoformat(timespec="seconds")
    if shadow:
        return {"minted": False, "shadow": True, "issue": issue_id, "would_node": name,
                "reason": "shadow (green; not written)", "evidence": {"command": cmd, "passed": passed}}
    try:
        body = (f"---\nname: {name[:-3]}\ntype: reference\nverified_by: test_execution\n"
                f"outcome_polarity: success\ntarget_state: frozen\nissue: {issue_id}\n"
                f"verified_command: {cmd}\ntests_passed: {passed}\ntests_failed: {failed}\n"
                f"verified_at: {ts}\n---\n"
                f"Programmatically verified success for issue `{issue_id}`: `{cmd}` -> "
                f"{passed} passed, {failed} failed. Minted by samia.core.bio.programmatic_verifier "
                f"(STAM/TIDE-native AUTO anchor; opencode-independent).\n")
        nodes = md / "nodes"
        nodes.mkdir(parents=True, exist_ok=True)
        (nodes / name).write_text(body, encoding="utf-8")
        return {"minted": True, "node": name, "issue": issue_id,
                "evidence": {"command": cmd, "passed": passed, "failed": failed}}
    except Exception as e:
        return {"minted": False, "issue": issue_id, "reason": f"write failed: {e}"}


def verify_and_reward(memory_dir, issue_id: str, command, *, cwd=None,
                      shadow: bool = False, timeout: int = 1800) -> dict:
    """(b) THE THIN WRAPPER. RUN `command` (a list argv, the safe form — no shell), parse its pytest-style
    pass/fail summary, build the evidence, and mint the AUTO anchor on GREEN (returncode 0 ∧ passed>0 ∧
    failed==0). `shadow=True` runs the check + reports but does not write the node. Fail-soft -> a dict
    with minted=False + reason on any error (never raises into a caller). Returns the mint result merged
    with {returncode, passed, failed}."""
    try:
        proc = subprocess.run(list(command), cwd=(str(cwd) if cwd else None),
                              capture_output=True, text=True, timeout=timeout)
        out = (proc.stdout or "") + "\n" + (proc.stderr or "")
        passed = max((int(m.group(1)) for m in _PASSED_RE.finditer(out)), default=0)
        failed = max((int(m.group(1)) for m in _FAILED_RE.finditer(out)), default=0)
        evidence = {"command": " ".join(map(str, command)), "passed": passed,
                    "failed": failed, "returncode": proc.returncode}
        res = mint_success_anchor(memory_dir, issue_id, evidence, shadow=shadow)
        res.update({"returncode": proc.returncode, "passed": passed, "failed": failed})
        return res
    except Exception as e:
        return {"minted": False, "issue": issue_id, "reason": f"verify error: {e}"}


# --------------------------------------------------------------------------
# [Asthenosphere] samia.core.bio.programmatic_verifier
# Author:     code_warrior
# Project:    Asthenosphere — STAM/TIDE — the STAM/TIDE-native programmatic AUTO-reward producer
# Role:       mint_success_anchor (standalone, evidence-gated) + verify_and_reward (thin run-and-mint
#             wrapper); both shadow-able. Feeds outcome.success_issues -> the AUTO outcome-reward join,
#             opencode-independent. HUMAN (verified-complete proposals) stays the optional overlay.
# Stability:  new — additive (writes only outcome_<issue>_<n>.md success anchors; nothing else mutated).
# --------------------------------------------------------------------------
