"""samia.core.opencode_drain -- drain opencode_traces.jsonl outcome records into spine nodes.

What: Reads verified bounty outcome traces from the SAM abyss layer
      (opencode_traces.jsonl, written by sam_manager) and materializes them
      as frontmatter nodes in the samia spine (nodes/*.md). Failure outcomes
      get target_state=frozen + material_grade=enriched so they resist decay;
      successes get target_state=live + material_grade=natural.
Why:  Without this drain, outcome traces stay in the flat abyss (layer 1) and
      never reach the spine. The decay system (tier.py:129-130) and memory_search
      operate on spine nodes, not the abyss. Diagnosed failure reasoning is
      lost to decay unless it is materialized as a frozen spine node.

Data-source note (fix 2026-05-31):
      sam.write() stores ONLY {address, content, content_hash} in the abyss
      JSONL. _node_meta and provenance_type go into the MANIFEST, never the
      abyss record. This drain therefore identifies outcome records by PARSING
      the 'content' field (a JSON-encoded string carrying the full bounty
      outcome record) and checking for the 'outcome' key. target_state and
      material_grade are DERIVED from the outcome value, not read from
      _node_meta.

Architecture:
  - Reads from: EXTERNAL_SAM_ABYSS/opencode_traces.jsonl (written by sam_manager)
  - Writes to:  <memory_dir>/nodes/outcome_<issue>_<attempt>.md (spine)
  - State file: <memory_dir>/.opencode_drain_state.json (cursor for idempotency)
  - Scheduled:  samia/runtime/scheduler.py, 3600s interval

Idempotency:
  - Tracks a set of seen content_hash values in the state file.
  - Re-runs skip any trace whose content_hash has already been materialized.
  - A stable id (outcome_{issue}_{attempt}) ensures even a state-file loss
    overwrites the same node file rather than creating duplicates.

Public API (parameterized on memory_dir + abyss_path):
  drain(memory_dir, abyss_path, force=False, dry=False) -> int  (exit code)
  drain_tick(memory_dir)                                 -> dict (scheduler)
"""

from __future__ import annotations

import json
import re
from datetime import date
from pathlib import Path
from typing import Optional
from samia.core.runtime_tag import opencode_runtime_tag


# What: Default abyss path for opencode traces
# Why: sam_manager writes to this fixed location; the drain reads from it
_DEFAULT_ABYSS = (
    Path.home() / 'Asthenosphere' / 'src' / 'workspace' / 'sam'
    / 'opencode_traces.jsonl'
)

# What: Sanitize filenames from issue identifiers
# Why: Issue IDs may contain characters invalid in filenames
_SAFE_RE = re.compile(r'[^a-zA-Z0-9_-]')


def _state_path(memory_dir: Path) -> Path:
    return memory_dir / '.opencode_drain_state.json'


def load_state(memory_dir: Path) -> dict:
    """What: Load persisted drain state. Why: Resume from last cursor."""
    p = _state_path(memory_dir)
    if not p.exists():
        return {'seen_hashes': [], 'last_drain_iso': None}
    try:
        data = json.loads(p.read_text(encoding='utf-8'))
        # What: Normalize seen_hashes to a list
        # Why: Older state files might have different shapes
        if 'seen_hashes' not in data:
            data['seen_hashes'] = []
        return data
    except Exception:
        return {'seen_hashes': [], 'last_drain_iso': None}


def save_state(memory_dir: Path, state: dict) -> None:
    """What: Persist drain state. Why: Idempotency across daemon restarts."""
    _state_path(memory_dir).write_text(
        json.dumps(state, indent=2), encoding='utf-8'
    )


def _safe_filename(issue: str, attempt: int) -> str:
    """What: Build a stable, filesystem-safe node filename.
    Why: Deterministic name ensures re-drains overwrite, never duplicate."""
    safe_issue = _SAFE_RE.sub('_', str(issue))[:80]
    return f'outcome_{safe_issue}_{attempt}.md'


def read_outcome_traces(abyss_path: Path, seen_hashes: set[str]) -> list[dict]:
    """What: Read abyss JSONL, parse content, filter to unseen outcome records.
    Why: The abyss record written by sam.write() contains ONLY {address, content,
         content_hash}. The 'content' field is a JSON-encoded string carrying the
         full outcome record from bounty_workflow (with 'outcome', 'issue',
         'reason', etc.). _node_meta and provenance_type land in the MANIFEST,
         never in the abyss -- so we identify outcome records by parsing content
         and checking for the 'outcome' key. Seen hashes are skipped for
         idempotency.
    """
    traces: list[dict] = []
    if not abyss_path.exists():
        return traces

    for line in abyss_path.read_text(encoding='utf-8').splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            rec = json.loads(line)
        except (json.JSONDecodeError, ValueError):
            continue

        content_hash = rec.get('content_hash', '')
        if content_hash in seen_hashes:
            continue

        # What: Parse the content field from the abyss record
        # Why: sam.write() stores content as a JSON-encoded string in the abyss.
        #      The bounty_workflow outcome record lives inside this string; we
        #      must parse it to access outcome/issue/reason/diagnosis fields.
        content_raw = rec.get('content', '')
        try:
            content = json.loads(content_raw) if isinstance(content_raw, str) else content_raw
        except (json.JSONDecodeError, ValueError):
            content = {}

        if not isinstance(content, dict):
            continue

        # What: Identify outcome records by the presence of an 'outcome' key
        # Why: Only bounty outcome traces have this field. Other opencode traces
        #      (general abyss entries) lack it and should be skipped.
        if 'outcome' not in content:
            continue

        traces.append({
            'content_hash': content_hash,
            'content': content,
        })

    return traces


def materialize_node(
    memory_dir: Path,
    trace: dict,
    today_iso: str,
    dry: bool = False,
) -> Optional[Path]:
    """What: Create a frontmatter spine node from a single outcome trace.
    Why: Spine nodes are queryable by memory_search and governed by decay_pass.
         target_state=frozen nodes survive decay (tier.py:129-130).

    Derives target_state and material_grade from the outcome field in the
    parsed content dict, NOT from _node_meta (which never reaches the abyss
    record -- sam.write() stores only {address, content, content_hash}).
    """
    from samia.core import frontmatter as fm

    content = trace.get('content', {})

    issue = content.get('issue', 'unknown')
    attempt = content.get('attempt', 0)
    outcome = content.get('outcome', 'unknown')
    is_failure = outcome in ('failure', 'partial')

    # FEAT-2026-06-20 Fix A (test-attested success = the un-gameable "helped do work" signal the
    # outcome-reward AUTO channel credits). A SUCCESS whose tests PASSED is materialized FROZEN +
    # verified, on a DISTINCT chain so the failure-association feature (readseam._is_failure_or_
    # diagnosis_node keys on {bounty_outcomes, verified_outcomes}) never surfaces it as a failure,
    # and the outcome-reward join (readseam._is_test_verified_success) can credit it positively.
    # test_result may be a dict {passed: bool}, a bool, or a string — parse defensively.
    tr = content.get('test_result')
    if isinstance(tr, dict):
        test_passed = bool(tr.get('passed'))
    elif isinstance(tr, bool):
        test_passed = tr
    elif isinstance(tr, str):
        test_passed = tr.strip().lower() in ('pass', 'passed', 'true', 'ok', 'success')
    else:
        test_passed = False
    is_verified_success = (not is_failure) and test_passed

    # What: Derive lifecycle fields from the outcome value
    # Why: failures/partials AND test-verified successes get frozen/enriched so they resist decay
    #      and stay JOINABLE; an unverified success stays live/natural (decays normally).
    target_state = 'frozen' if (is_failure or is_verified_success) else 'live'
    material_grade = 'enriched' if (is_failure or is_verified_success) else 'natural'
    # NOTE: the success chain must NOT contain the substring 'verified_outcomes' — the failure
    # predicate (readseam) does a substring match, so 'test_pass_outcomes' avoids that collision.
    chains = (['bounty_outcomes', 'test_pass_outcomes'] if is_verified_success
              else ['bounty_outcomes', 'verified_outcomes'])
    polarity = 'failure' if is_failure else ('success' if is_verified_success else 'unverified')

    node_fm = {
        'name': f'bounty_outcome_{issue}_{attempt}',
        'description': f'Verified bounty outcome -- {issue} attempt {attempt}',
        'type': 'reference',
        'chains': chains,
        'target_state': target_state,
        'material_grade': material_grade,
        'runtime': opencode_runtime_tag(),
        'tier': 'warm',
        'last_access': today_iso,
        'relevance': 0.75 if is_failure else (0.7 if is_verified_success else 0.55),
        'outcome_polarity': polarity,
        'verified_by': 'test_execution' if is_verified_success else '',
    }

    order = [
        'name', 'description', 'type', 'chains', 'target_state',
        'material_grade', 'runtime', 'tier', 'last_access', 'relevance',
        'outcome_polarity', 'verified_by',
    ]

    # What: Build node body with outcome details + diagnosis
    # Why: The body text is what memory_search indexes; diagnosis/reason must
    #      be in the body so it is queryable by future sessions
    body_lines = [
        f'Outcome: {outcome}',
        f'Issue: {issue}',
        f'Attempt: {attempt}',
        '',
    ]
    if content.get('reason'):
        body_lines.append(f'**Reason:** {content["reason"]}')
        body_lines.append('')
    if content.get('diagnosis'):
        body_lines.append(f'**Diagnosis:** {content["diagnosis"]}')
        body_lines.append('')
    if content.get('diff_summary'):
        body_lines.append(f'**Diff summary:** {content["diff_summary"]}')
        body_lines.append('')
    if content.get('ts'):
        body_lines.append(f'Timestamp: {content["ts"]}')
        body_lines.append('')

    body = '\n'.join(body_lines)

    nodes_dir = memory_dir / 'nodes'
    nodes_dir.mkdir(parents=True, exist_ok=True)
    node_path = nodes_dir / _safe_filename(issue, attempt)

    if dry:
        print(f'[opencode_drain] DRY: would write {node_path.name} '
              f'(outcome={outcome}, target_state={target_state})')
        return node_path

    # What: Skip if node file already exists (true filename idempotency)
    # Why: On state-file loss, re-draining would attempt to overwrite an
    #      existing frozen node. AUD61 (frontmatter.py:173-177) rejects
    #      writes to frozen nodes without override_frozen, causing a
    #      ValueError that is caught+swallowed in the drain loop, preventing
    #      the hash from being added to seen_set -> permanent retry loop.
    #      Primary defense: skip entirely if the file exists.
    if node_path.exists():
        print(f'[opencode_drain] SKIP: {node_path.name} already exists '
              f'(filename idempotency)')
        return node_path

    # What: Pass override_frozen=True as belt-and-suspenders defense
    # Why: If a race or edge case gets past the exists() check, this
    #      prevents AUD61 from rejecting the write and causing a permanent
    #      retry failure loop on state-file loss.
    fm.write_node(path=node_path, fm=node_fm, order=order, body=body,
                  override_frozen=True)
    return node_path


def drain(
    memory_dir: Path,
    abyss_path: Optional[Path] = None,
    force: bool = False,
    dry: bool = False,
) -> int:
    """What: Main drain entry point -- read abyss, materialize unseen outcomes.
    Why: Called by scheduler tick or manually for testing.

    Returns 0 on success, 1 on error.
    """
    if abyss_path is None:
        abyss_path = _DEFAULT_ABYSS

    state = load_state(memory_dir)
    seen_set = set(state.get('seen_hashes', []))

    traces = read_outcome_traces(abyss_path, seen_set)
    if not traces:
        print('[opencode_drain] no new outcome traces to drain')
        return 0

    today_iso = date.today().isoformat()
    materialized = 0

    for trace in traces:
        try:
            path = materialize_node(memory_dir, trace, today_iso, dry=dry)
            if path is not None:
                ch = trace.get('content_hash', '')
                if ch:
                    seen_set.add(ch)
                materialized += 1
        except Exception as exc:
            print(f'[opencode_drain] error materializing trace: {exc}')

    if not dry:
        state['seen_hashes'] = sorted(seen_set)
        state['last_drain_iso'] = today_iso
        save_state(memory_dir, state)

    print(f'[opencode_drain] materialized {materialized} outcome node(s) '
          f'(dry={dry})')
    return 0


def drain_tick(memory_dir: Path) -> dict:
    """What: Scheduler-compatible entry point for the 1h tick.
    Why: Follows the same (memory_dir) -> dict signature as decay_tick and
         sm2_sweep_tick so scheduler._run_job can call it uniformly.
    """
    try:
        rc = drain(memory_dir)
        return {'fired': True, 'exit_code': rc}
    except Exception as exc:
        return {'fired': True, 'exit_code': 1, 'error': str(exc)}


# --------------------------------------------------------------------------
# [Asthenosphere] samia.core.opencode_drain
# Author:     code_warrior
# Project:    Asthenosphere — STAM/TIDE
# Version:    1.0.0
# Phase:      FEAT-verified-outcome-writeback (consumer-side)
# Layer:      core (pure library, no daemon dependency)
# Role:       drain opencode_traces.jsonl outcome records into spine nodes
# Stability:  v1.1.0
# ErrorModel: drain() returns int exit code; materialize_node skips existing
#             node files (filename idempotency) and passes override_frozen=True
#             to fm.write_node() as belt-and-suspenders against AUD61 rejection.
# Depends:    json, re, datetime, pathlib (stdlib). samia.core.frontmatter.
# Exposes:    drain, drain_tick, load_state, save_state,
#             read_outcome_traces, materialize_node.
# Lines:      ~270
# Updated:    2026-06-14
# Status:     active
# --------------------------------------------------------------------------
