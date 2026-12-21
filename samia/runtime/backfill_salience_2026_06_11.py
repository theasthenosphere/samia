"""Backfill script: stamp salience on legacy nodes (leave-one-out surprise).

Layer 1 (Owns / Depends):
    Owns:    backfill_salience, run_one_batch, due_condition, register
    Depends: samia.core.bio (compute_salience), samia.core.frontmatter (read_node),
             samia.runtime.rem_cycle (gate_offline_op / read_cursor / write_cursor /
             register_offline_op), stdlib (sys, pathlib).

Layer 2 (What / Why):
    What: idempotent, idle/REM-gated, RESUMABLE backfill that computes + stamps the
          [0,1] `salience` frontmatter field on every legacy node that lacks it, USING
          the leave-one-out surprise correction (bio.compute_salience(...,
          exclude_self_from_surprise=True)) so an already-indexed node does NOT
          self-match to surprise≈0.
    Why:  FEAT-2026-06-11-memory-salience-coverage P2/P3. A probe found 0 of 8,772 live
          nodes carry a salience field (the FEAT-2026-06-07 axis is dormant corpus-wide)
          because stamping was wired only into mcp_server.memory_write_node. P1 fixes the
          forward write paths; THIS script fixes the legacy backlog. The leave-one-out
          surprise (P2) is the probe's key correction: a backfilled node IS already in
          the index, so without excluding its own row the surprise term self-matches to
          ~0 and the backfilled value collapses to contradiction+repetition (max ~0.38).

    SAFETY / CONTRACTS:
      - IDEMPOTENT: a node that already has a `salience` field is SKIPPED (re-running the
        backfill changes nothing). Force a recompute with force=True (tests only).
      - RESUMABLE: a persistent cursor (rem_cursors.json key "backfill_salience_2026_06_11")
        records the alphabetical position reached, so an interrupt resumes mid-corpus.
      - REM/IDLE-GATED: the registered op refuses to run outside REM (gate_offline_op).
        The plain backfill_salience(...) function is gate-free so unit tests + a manual
        operator run can drive it on a TEMPFILE corpus; the registered runner enforces
        the gate at the daemon seam.
      - FAIL-SOFT: a per-node error is logged into the result and skipped; one bad node
        never aborts the batch or corrupts another node.
      - DO NOT run on the live tree from CI/tests. It is unit-tested on a tempfile corpus.

Layer 3 (Changelog):
    2026-06-11  FEAT-2026-06-11-memory-salience-coverage-v01 P3 — new backfill.
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Optional

# The resumable-cursor key under <mem>/biomimetic/rem_cursors.json.
CURSOR_KEY = "backfill_salience_2026_06_11"

# Checkpoint the cursor every BATCH nodes so an interrupt loses at most one batch of
# progress (each node is itself idempotent, so a partial batch re-runs harmlessly).
BATCH = 50


def _nodes_dir(memory_dir: Path) -> Path:
    return Path(memory_dir) / "nodes"


def _node_has_salience(memory_dir: Path, fname: str) -> bool:
    """True iff the node already carries a `salience` frontmatter field.

    What: the idempotency predicate — a node that already has salience is left alone.
    Why:  re-running the backfill (or resuming after an interrupt) must be a no-op on
      already-stamped nodes. Fail-soft: an unreadable node is treated as NOT stamped so
      it gets one attempt (and fails soft per-node if still unreadable).
    """
    try:
        from samia.core import frontmatter as _fm
        fm, _order, _body = _fm.read_node(_nodes_dir(memory_dir) / fname)
        return "salience" in fm
    except Exception:
        return False


def _all_node_names(memory_dir: Path) -> list[str]:
    """Sorted node filenames (stable order for the resumable cursor)."""
    nd = _nodes_dir(memory_dir)
    if not nd.exists():
        return []
    return sorted(p.name for p in nd.glob("*.md"))


def remaining_count(memory_dir: Path) -> int:
    """How many nodes still LACK a salience field (the due-condition signal)."""
    return sum(1 for n in _all_node_names(memory_dir)
               if not _node_has_salience(memory_dir, n))


def backfill_salience(memory_dir: Path,
                      limit: Optional[int] = None,
                      force: bool = False,
                      use_cursor: bool = True) -> dict[str, Any]:
    """Stamp salience on legacy nodes (leave-one-out surprise), resumable + idempotent.

    What: walk the corpus in sorted order from the persisted cursor; for each node that
      lacks `salience` (or all nodes when force=True), call
      bio.compute_salience(..., write=True, exclude_self_from_surprise=True) so the
      surprise term excludes the node's own indexed row (the P2 leave-one-out). Checkpoint
      the cursor every BATCH nodes. When the corpus is exhausted, mark the cursor done.
    Why:  P3 — recover the realistic surprise on the 8,772 legacy nodes the forward write
      paths (P1) cannot reach. The leave-one-out is what makes the backfilled surprise
      non-degenerate (without it an indexed node self-matches to ~0).

    Args:
        memory_dir: the memory tree (a TEMPFILE dir in tests; NEVER the live tree from CI).
        limit: process at most this many nodes this call (None = until exhausted or BATCH
          boundary loop completes); used to bound a single REM slice.
        force: recompute even nodes that already carry salience (tests / a deliberate
          re-stamp); DEFAULT False keeps the idempotent skip.
        use_cursor: read/advance the persistent cursor (resume support); set False for a
          stateless single-shot pass in a test.

    Returns a result dict: {stamped, skipped, errors, scanned, done, cursor_node}.
    """
    from samia.core import bio as _bio

    names = _all_node_names(memory_dir)
    total = len(names)

    start_idx = 0
    if use_cursor:
        try:
            from samia.runtime import rem_cycle as _rem
            cur = _rem.read_cursor(memory_dir, CURSOR_KEY)
            last = cur.get("last_node") if isinstance(cur, dict) else None
            if last:
                # Resume AFTER the last fully-processed node (bisect the sorted list).
                import bisect
                start_idx = bisect.bisect_right(names, last)
        except Exception:
            start_idx = 0  # a cursor read failure restarts from the top (idempotent)

    result: dict[str, Any] = {"stamped": 0, "skipped": 0, "errors": 0,
                              "scanned": 0, "done": False, "cursor_node": None,
                              "total": total}

    processed_since_checkpoint = 0
    i = start_idx
    while i < total:
        fname = names[i]
        result["scanned"] += 1
        try:
            if not force and _node_has_salience(memory_dir, fname):
                result["skipped"] += 1
            else:
                # Leave-one-out surprise: exclude this node's own indexed row so it does
                # not self-match to surprise≈0 (the P2 correction). content=None lets
                # compute_salience load the node's own title+body for the surprise text.
                _bio.compute_salience(
                    memory_dir, fname, content=None, write=True,
                    exclude_self_from_surprise=True)
                result["stamped"] += 1
        except Exception as e:  # fail-soft per node — never abort the batch
            result["errors"] += 1
            result.setdefault("error_detail", {})[fname] = str(e)

        result["cursor_node"] = fname
        processed_since_checkpoint += 1
        i += 1

        # Checkpoint at every BATCH boundary so an interrupt loses <= one batch.
        if use_cursor and processed_since_checkpoint >= BATCH:
            _checkpoint(memory_dir, fname, done=False)
            processed_since_checkpoint = 0

        if limit is not None and result["scanned"] >= limit:
            break

    done = (i >= total)
    result["done"] = done
    if use_cursor:
        _checkpoint(memory_dir, result["cursor_node"], done=done)
    return result


def _checkpoint(memory_dir: Path, last_node: Optional[str], done: bool) -> None:
    """Persist the resume point (fail-soft).

    What: write {last_node, done, remaining} under CURSOR_KEY in rem_cursors.json.
    Why:  the resumable cursor (Q2/P3). `remaining` (NOT done) feeds the REM driver's
      work_remains so the cycle does not drain while legacy nodes are still unstamped.
    """
    try:
        from samia.runtime import rem_cycle as _rem
        _rem.write_cursor(memory_dir, CURSOR_KEY, {
            "last_node": last_node,
            "done": bool(done),
            "remaining": (not done),
        })
    except Exception:
        pass  # a cursor write failure is non-fatal; the next run re-scans (idempotent)


def due_condition(memory_dir: Path) -> bool:
    """REM due-condition: True iff any node still lacks a salience field.

    Why: the registered op is skipped in a cycle when nothing is left to backfill (no
      wasted work); once the corpus is fully stamped the backfill goes permanently idle.
    """
    try:
        return remaining_count(memory_dir) > 0
    except Exception:
        return False


def run_one_batch(memory_dir: Path) -> dict[str, Any]:
    """REM-gated single-batch runner (the registered offline-op fn).

    What: refuse-outside-REM (gate_offline_op), else process ONE BATCH of nodes and
      return a result dict carrying work_remaining for the REM driver.
    Why:  P2/P3 — heavy embedding-pass work runs ONLY in the sleep window and never
      competes with active cognition (bug_idle_pulse_hook_python_swarm). One batch per
      cycle keeps each REM slice bounded + interruptible; the cursor resumes next cycle.
    """
    try:
        from samia.runtime import rem_cycle as _rem
        if not _rem.gate_offline_op(Path(memory_dir), CURSOR_KEY):
            return {"fired": False, "refused": "not_in_rem", "op": CURSOR_KEY}
    except Exception:
        # If rem_cycle is unavailable, refuse rather than run ungated.
        return {"fired": False, "refused": "rem_unavailable", "op": CURSOR_KEY}

    res = backfill_salience(memory_dir, limit=BATCH, use_cursor=True)
    res["fired"] = True
    res["work_remaining"] = not res.get("done", False)
    res["made_progress"] = res.get("stamped", 0) > 0
    return res


def register(memory_dir: Optional[Path] = None) -> None:
    """Register the backfill as a REM offline-op (priority mid-band, cursor-tracked).

    What: hand run_one_batch to rem_cycle.register_offline_op with the due-condition +
      cursor key so the daemon runs it ONLY in REM, ONLY while nodes remain unstamped.
    Why:  P3 — the extensible home for offline reconciliation; registering does NOT run
      anything (produce-only). The daemon's REM driver invokes it under the gate.
    """
    from samia.runtime import rem_cycle as _rem
    _rem.register_offline_op(
        name=CURSOR_KEY,
        fn=run_one_batch,
        priority=120,  # after decay/prune (low), before the heaviest replay
        due_condition=due_condition,
        cursor_key=CURSOR_KEY,
    )


def main() -> None:
    """CLI entry: resumable, idempotent backfill over the live tree (operator-driven).

    NOTE: this resolves the LIVE memory root. The proposal forbids CI/tests from running
    it on the live tree; an operator may run it manually once P1 has landed. --dry-run
    only reports the remaining count without stamping.
    """
    from samia.core import paths as _paths
    memory_dir = _paths.resolve_memory_root()

    if "--dry-run" in sys.argv:
        rem = remaining_count(memory_dir)
        print(f"[backfill_salience] {rem} node(s) lack a salience field "
              f"(of {len(_all_node_names(memory_dir))} total). No writes (--dry-run).")
        return

    res = backfill_salience(memory_dir, use_cursor=True)
    print(f"[backfill_salience] stamped={res['stamped']} skipped={res['skipped']} "
          f"errors={res['errors']} scanned={res['scanned']} done={res['done']}")


if __name__ == "__main__":
    main()

# ---------------------------------------------------------------------------
# [Asthenosphere] samia.runtime.backfill_salience_2026_06_11
# Author:     code_warrior
# Project:    Asthenosphere — STAM/TIDE
# Version:    1.0.0
# proposal: FEAT-2026-06-11-memory-salience-coverage-v01 (P2 leave-one-out + P3 backfill)
# layer: runtime (idle/REM-gated, idempotent, resumable backfill)
# author: code_warrior   updated: 2026-06-11   status: active
# Updated:    2026-06-14
# Status:     active
# ---------------------------------------------------------------------------
