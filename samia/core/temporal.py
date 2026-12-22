"""samia.core.temporal — bi-temporal (valid-time) query over STAM/TIDE memory nodes.

Layer 1 (Owns / Depends):
    Owns:    migrate, query, show, set_valid — the four operations a CLI/MCP
                 wrapper drives (backfill valid_from, time-window recall, inspect,
                 edit a node's validity interval).
             infer_valid_from — the three-tier valid_from derivation
                 (last_access → earliest body date → file mtime).
             interval_contains, interval_overlaps — the point/range membership
                 predicates the query filters on.
             parse_date, iso, split_frontmatter, fm_get, fm_set, read_node,
                 write_node, load_node_event_time — frontmatter/date primitives.
    Depends: stdlib only (datetime, re, pathlib). samia.core.vector.query is
             imported LAZILY inside query() so the time-window scan has no hard
             dependency on a built vector index.
Layer 2 (What / Why):
    What: a node carries a valid_from/valid_to date interval in its frontmatter.
          query() scans nodes/ and keeps those whose interval matches an `at`
          point, a `since` lower bound, and/or a `range_pair` window, optionally
          pre-filtering the candidate set by semantic recall. migrate() backfills
          valid_from on nodes that lack it; show()/set_valid() inspect and edit it.
    Why:  recall must answer "what was true as of date D", not just "what mentions
          D". Validity is an interval (a fact holds from valid_from until valid_to
          / open-ended), so membership is interval logic, not string match. The
          library plane is parameterized on memory_dir and returns plain dicts so
          the CLI wrapper is argparse + print only and the MCP server reuses the
          identical logic — one query semantics, two front ends.

Layer 3 (Changelog):
    (carved from memory_temporal_query.py — library plane extracted from the
     original CLI script; no behavior change in the carve.)
"""

from __future__ import annotations

import datetime as _dt
import re
from pathlib import Path

DATE_RE = re.compile(r"\b(20\d{2})-(\d{2})-(\d{2})\b")


def _nodes_dir(memory_dir: Path) -> Path:
    return memory_dir / "nodes"


# parse_date — What: coerce a frontmatter date string (or sentinel) to a date|None.
def parse_date(s: str | None) -> _dt.date | None:
    if not s:
        return None
    s = s.strip().strip('"\'')
    if s.lower() in ("null", "none", "~"):
        return None
    try:
        return _dt.date.fromisoformat(s[:10])
    except ValueError:
        return None
# parse_date — Why: valid_to is legitimately open-ended, written as "null"/"~", so
#     those map to None (an open interval), not an error; s[:10] tolerates datetime
#     strings, and a malformed date fails soft to None rather than raising mid-scan.


def iso(d: _dt.date | None) -> str | None:
    return d.isoformat() if d else None


def parse_record_date(value) -> _dt.date | None:
    """Parse a record/transaction time (ISO datetime, numeric epoch, or date)."""
    if value is None:
        return None
    if isinstance(value, _dt.datetime):
        return value.date()
    if isinstance(value, _dt.date):
        return value
    s = str(value).strip().strip('"\'')
    if not s or s.lower() in ("null", "none", "~", "0"):
        return None
    try:
        if s.replace(".", "", 1).isdigit():
            return _dt.datetime.fromtimestamp(
                float(s), tz=_dt.timezone.utc).date()
        if "T" in s or " " in s or ":" in s or s.endswith("Z"):
            dt = _dt.datetime.fromisoformat(s.replace("Z", "+00:00"))
            if dt.tzinfo is not None:
                dt = dt.astimezone(_dt.timezone.utc)
            return dt.date()
    except (ValueError, OSError, OverflowError):
        pass
    return parse_date(s)


def _resolve_record_cutoff(record_cutoff=None, record_as_of=None,
                           known_at=None, knowledge_cutoff=None,
                           as_known_at=None) -> _dt.date | None:
    for v in (record_cutoff, record_as_of, known_at,
              knowledge_cutoff, as_known_at):
        if v is not None:
            return parse_record_date(v)
    return None


# split_frontmatter — What: split "---\n<fm>\n---\n<body>" into (fm_lines, body).
def split_frontmatter(text: str) -> tuple[list[str], str]:
    if not text.startswith("---"):
        return [], text
    end = text.find("\n---", 3)
    if end == -1:
        return [], text
    fm = text[3:end].lstrip("\n").splitlines()
    body = text[end + 4:].lstrip("\n")
    return fm, body
# split_frontmatter — Why: a node with no/unterminated frontmatter is not an error
#     here — it returns ([], whole-text) so callers treat it as a bodied node with no
#     validity fields, rather than dropping it from the scan.


def fm_get(fm_lines: list[str], key: str) -> str | None:
    pref = f"{key}:"
    for ln in fm_lines:
        if ln.startswith(pref):
            return ln[len(pref):].strip()
    return None


# fm_set — What: set key to value in fm_lines (replace in place, or append if absent).
def fm_set(fm_lines: list[str], key: str, value: str) -> list[str]:
    pref = f"{key}:"
    out = []
    found = False
    for ln in fm_lines:
        if ln.startswith(pref):
            out.append(f"{key}: {value}")
            found = True
        else:
            out.append(ln)
    if not found:
        out.append(f"{key}: {value}")
    return out
# fm_set — Why: replace-in-place preserves the surrounding frontmatter line order
#     (callers rewrite only valid_from/valid_to), and the append-on-absent branch is
#     what lets migrate() add valid_from to a node that never had it.


def write_node(path: Path, fm_lines: list[str], body: str) -> None:
    fm_text = "\n".join(fm_lines)
    out = f"---\n{fm_text}\n---\n{body}"
    path.write_text(out, encoding="utf-8")


def read_node(path: Path) -> tuple[list[str], str]:
    return split_frontmatter(path.read_text(encoding="utf-8"))


# infer_valid_from — What: derive a node's valid_from date via a three-tier fallback
#     — last_access frontmatter, else the earliest YYYY-MM-DD found in the body, else
#     the file's mtime — always returning a concrete date (never None).
def infer_valid_from(path: Path, fm_lines: list[str], body: str) -> _dt.date:
    la = parse_date(fm_get(fm_lines, "last_access"))
    if la:
        return la
    earliest: _dt.date | None = None
    for m in DATE_RE.finditer(body):
        try:
            d = _dt.date(int(m.group(1)), int(m.group(2)), int(m.group(3)))
            if earliest is None or d < earliest:
                earliest = d
        except ValueError:
            pass
    if earliest:
        return earliest
    return _dt.date.fromtimestamp(path.stat().st_mtime)
# infer_valid_from — Why: migration must stamp SOME valid_from on every legacy node, so
#     the tiers descend from most-trustworthy (an explicit access date) to a guaranteed
#     floor (mtime). Earliest body date — not latest — approximates when the fact first
#     became true. mtime is the weakest proxy (filesystem write, not event time) and is
#     the honest ceiling of what's recoverable from a node that records no date.


# migrate — What: backfill valid_from (and an open valid_to="null") on every node in
#     nodes/ that lacks valid_from; return counts + up to 5 examples. dry_run computes
#     the same plan without writing.
def migrate(memory_dir: Path, dry_run: bool = False) -> dict:
    nodes_dir = _nodes_dir(memory_dir)
    written = 0
    skipped = 0
    examples: list[str] = []
    for p in sorted(nodes_dir.glob("*.md")):
        fm_lines, body = read_node(p)
        if not fm_lines:
            continue
        # Idempotency: a node that already has valid_from is left byte-identical, so
        # re-running migrate only ever touches the not-yet-stamped remainder.
        if fm_get(fm_lines, "valid_from"):
            skipped += 1
            continue
        d = infer_valid_from(p, fm_lines, body)
        new_fm = fm_set(fm_lines, "valid_from", iso(d))
        if fm_get(new_fm, "valid_to") is None:
            new_fm = fm_set(new_fm, "valid_to", "null")
        if not dry_run:
            write_node(p, new_fm, body)
        written += 1
        if len(examples) < 5:
            examples.append(
                f"  {p.name}: valid_from={iso(d)} valid_to=null")
    return {"written": written, "skipped": skipped, "examples": examples}
# migrate — Why: bi-temporal recall is only meaningful once every node carries an
#     interval, so this one-time pass seeds the corpus. The skip-if-present guard makes
#     it idempotent (safe to re-run), and dry_run lets an operator preview the inferred
#     dates — which lean on the weakest infer_valid_from tier — before committing them.


def load_node_event_time(p: Path):
    fm_lines, body = read_node(p)
    name = fm_get(fm_lines, "name") or p.stem
    vf = parse_date(fm_get(fm_lines, "valid_from"))
    vt = parse_date(fm_get(fm_lines, "valid_to"))
    return vf, vt, name, body


# interval_contains — What: is point `at` inside the node's [vf, vt) interval?
def interval_contains(at: _dt.date, vf, vt) -> bool:
    if vf and at < vf:
        return False
    if vt and at >= vt:
        return False
    return True
# interval_contains — Why: a falsy vf/vt is an OPEN end (unknown start / still valid),
#     so each bound only constrains when present — an all-open node contains every date.
#     valid_to is the EXCLUSIVE end of the validity interval, matching the reality-axis
#     convention (`valid_to > as_of`) used by the canonical store and vector filters.


# interval_overlaps — What: does the query range [a, b] intersect the node's [vf, vt)?
def interval_overlaps(a: _dt.date, b: _dt.date, vf, vt) -> bool:
    lo = vf or _dt.date.min
    hi = vt or _dt.date.max
    return not (hi <= a or lo > b)
# interval_overlaps — Why: open ends are widened to date.min/date.max so the standard
#     "not (disjoint-left or disjoint-right)" test handles open intervals without a
#     separate branch per None case.


def _interval_matches(at, since, range_pair, vf, vt) -> bool:
    keep = True
    if at is not None:
        keep = keep and interval_contains(at, vf, vt)
    if since is not None:
        keep = keep and ((vt is None) or vt > since)
    if range_pair is not None:
        keep = keep and interval_overlaps(range_pair[0], range_pair[1], vf, vt)
    return keep


def successor_close_date(memory_dir: Path, loser: str, winner: str,
                         fallback: str | None = None) -> str:
    """Return the event-time close date for `loser`: when `winner` became valid.

    What: read both nodes' frontmatter valid_from. When the winner's valid_from
          parses and is not earlier than the loser's valid_from, use it as the
          loser's valid_to (the exclusive upper bound of the loser interval).
          If the winner has no usable valid_from, or it predates the loser,
          fall back to `fallback` (the caller's reconciliation/today date).
    Why: closing a retired claim on the reconciliation date leaves it reported
          as valid between the successor's valid_from and today in historical
          queries. The successor's event-time start is the boundary at which
          the replacement claim became valid.
    """
    def _valid_bounds(node: str) -> tuple[_dt.date | None, _dt.date | None]:
        fname = node if node.endswith(".md") else f"{node}.md"
        p = _nodes_dir(memory_dir) / fname
        if not p.exists():
            return None, None
        try:
            fm_lines, _ = read_node(p)
        except OSError:
            return None, None
        return (parse_date(fm_get(fm_lines, "valid_from")),
                parse_date(fm_get(fm_lines, "valid_to")))

    win_vf, _ = _valid_bounds(winner)
    lose_vf, lose_vt = _valid_bounds(loser)
    candidate: _dt.date | None = None
    if win_vf is not None and (lose_vf is None or win_vf >= lose_vf):
        candidate = win_vf
    if candidate is None and fallback:
        candidate = parse_date(fallback)
    if candidate is None:
        candidate = _dt.date.today()
    # Never EXTEND an already-closed loser interval just because a later
    # contradiction was reconciled: preserve the original event-time end.
    if lose_vt is not None and candidate > lose_vt:
        candidate = lose_vt
    return iso(candidate)


def _node_bounds_at(memory_dir: Path, fname: str,
                    when: _dt.date | None = None,
                    record_cutoff: _dt.date | None = None) -> tuple:
    """Find (fm, vf, vt, kind) for a node live or archived.

    Filters by effective-time membership (when) and optionally by record-time
    knowledge (record_cutoff: version must have been written/known by then).
    """
    nodes = _nodes_dir(memory_dir)
    live = nodes / fname
    candidates = []
    if live.exists():
        try:
            fm_lines, _ = read_node(live)
            vf = parse_date(fm_get(fm_lines, "valid_from"))
            vt = parse_date(fm_get(fm_lines, "valid_to"))
            fm = {}
            for ln in fm_lines:
                if ":" in ln:
                    k, _, v = ln.partition(":")
                    raw = v.strip()
                    if raw.lower() in ("null", "none", "~"):
                        fm[k.strip()] = "null"
                    elif raw.startswith("[") and raw.endswith("]"):
                        inner = raw[1:-1].strip()
                        fm[k.strip()] = ([x.strip() for x in inner.split(",")
                                          if x.strip()] if inner else [])
                    else:
                        try:
                            fm[k.strip()] = float(raw) if "." in raw else int(raw)
                        except ValueError:
                            fm[k.strip()] = raw
            candidates.append((fm, vf, vt, "live"))
        except OSError:
            pass
    arc_dir = memory_dir / "archive"
    if arc_dir.exists():
        try:
            for p in sorted(arc_dir.glob("*.superseded.json")):
                try:
                    r = __import__("json").loads(p.read_text(encoding="utf-8"))
                except Exception:
                    continue
                if str(r.get("original_name") or "") != fname[:-3]:
                    continue
                fm = dict(r.get("frontmatter_at_halt") or {})
                vf = parse_date(str(fm.get("valid_from") or ""))
                vt = parse_date(str(fm.get("valid_to") or ""))
                # Record-time lens: before this retirement was recorded, the node
                # was still live with its pre-close (open or original) validity.
                if record_cutoff is not None:
                    halt_d = parse_date(str(r.get("halt_ts") or ""))
                    if halt_d is not None and record_cutoff < halt_d:
                        rtxt = r.get("restore_text")
                        if rtxt:
                            try:
                                rlines, _ = split_frontmatter(str(rtxt))
                                pvf = parse_date(fm_get(rlines, "valid_from"))
                                pvt = parse_date(fm_get(rlines, "valid_to"))
                                if pvf is not None:
                                    vf = pvf
                                vt = pvt
                            except Exception:
                                vt = None
                        else:
                            vt = None
                candidates.append((fm, vf, vt, "archived"))
        except OSError:
            pass
    if record_cutoff is not None:
        filtered = []
        for fm, vf, vt, kind in candidates:
            known = parse_record_date(
                fm.get("written_at") or fm.get("last_access")
                or fm.get("valid_from"))
            if known is not None and known > record_cutoff:
                continue
            filtered.append((fm, vf, vt, kind))
        candidates = filtered
    if when is None:
        return candidates[0] if candidates else None
    for fm, vf, vt, kind in candidates:
        if interval_contains(when, vf, vt):
            return (fm, vf, vt, kind)
    return None


def _pending_actionability_map(memory_dir: Path,
                               at: _dt.date | None = None,
                               record_cutoff: _dt.date | None = None) -> dict[str, dict]:
    """Map node filename -> unresolved candidate statuses/conflicts.

    A pending conflict is scoped to the time window where both claims can be
    active (from max(valid_from) to min(explicit valid_to)); historical queries
    before the competing claim existed are NOT marked pending.
    """
    try:
        from samia.runtime import contradiction as _con
        cands = _con.list_supersession_candidates(
            memory_dir, unresolved_only=(record_cutoff is None))
    except Exception:
        return {}
    out: dict[str, dict] = {}
    for rec in cands:
        if record_cutoff is not None:
            try:
                cts = parse_record_date(rec.get("ts"))
            except Exception:
                cts = None
            if cts is not None and cts > record_cutoff:
                continue
            if rec.get("confirmed") or rec.get("dismissed"):
                rkey = "confirmed_at" if rec.get("confirmed") else "dismissed_at"
                try:
                    rts = parse_record_date(rec.get(rkey))
                except Exception:
                    rts = None
                # If it was resolved by the cutoff, it is not pending then; if
                # resolved LATER, replay the earlier pending state/status.
                if rts is not None and rts <= record_cutoff:
                    continue
                if rts is None:
                    continue
        old = str(rec.get("old_id") or "")
        new = str(rec.get("new_id") or "")
        status = str(rec.get("prior_status") or rec.get("status") or "candidate")
        ofn = old if old.endswith(".md") else (f"{old}.md" if old else "")
        nfn = new if new.endswith(".md") else (f"{new}.md" if new else "")
        ob = (_node_bounds_at(memory_dir, ofn, when=None,
                              record_cutoff=record_cutoff) if ofn else None)
        nb = (_node_bounds_at(memory_dir, nfn, when=None,
                              record_cutoff=record_cutoff) if nfn else None)
        vals = [b[1] for b in (ob, nb) if b and b[1] is not None]
        if vals:
            conflict_start = max(vals)
        else:
            conflict_start = None
        vts = []
        for b in (ob, nb):
            if b and b[2] is not None:
                vts.append(b[2])
        # Actual overlap ends at the earliest finite end; infinite only when
        # neither side has a finite valid_to.
        conflict_end = min(vts) if vts else None
        if at is not None:
            if conflict_start is not None and at < conflict_start:
                continue
            if conflict_end is not None and at >= conflict_end:
                continue
        for me, other in ((ofn, nfn), (nfn, ofn)):
            if not me:
                continue
            slot = out.setdefault(me, {"statuses": set(), "conflicts": set()})
            slot["statuses"].add(status)
            if other:
                slot["conflicts"].add(other)
    return out


def _is_external_evidence_ref(ref: str) -> bool:
    return bool(re.match(r"^[a-zA-Z][a-zA-Z0-9+.-]*://", ref or "")) or \
        ref.startswith(("urn:", "doi:"))


def _node_known_date(memory_dir: Path, fname: str) -> _dt.date | None:
    """Record-time date when a live node became known (written_at fallback)."""
    p = _nodes_dir(memory_dir) / fname
    if not p.exists():
        return None
    try:
        fm_lines, _ = read_node(p)
    except OSError:
        return None
    return parse_record_date(
        fm_get(fm_lines, "written_at") or fm_get(fm_lines, "last_access")
        or fm_get(fm_lines, "valid_from"))


def derive_confidence(memory_dir: Path, node_name: str,
                      as_of: _dt.date | None = None,
                      record_cutoff: _dt.date | None = None) -> dict:
    """Derive query-time confidence from immutable base + applicable evidence.

    What: keep the node's stored frontmatter confidence immutable; combine it
          with unique evidence-node confidences whose own validity interval
          contains `as_of` and which are not pending unresolved conflicts.
          External/URI evidence contributes as a provenance-only support entry.
          Pending-conflict nodes return derived_confidence=None with
          actionability="pending_conflict" (hard actionability gate).
    Why:  arbitration confidence must be a function of evidence applicable at the
          query time, not just a mutable scalar baked at write time.
    """
    fname = node_name if node_name.endswith(".md") else f"{node_name}.md"
    stem = fname[:-3]
    fm: dict = {}
    live_path = _nodes_dir(memory_dir) / fname
    try:
        if live_path.exists():
            parsed, _ = _parse_text(live_path.read_text(encoding="utf-8"))
            if parsed is not None:
                fm = dict(parsed[0])
        else:
            arc_dir = memory_dir / "archive"
            if arc_dir.exists():
                cands = []
                for p in sorted(arc_dir.glob("*.superseded.json")):
                    try:
                        r = __import__("json").loads(p.read_text(encoding="utf-8"))
                    except Exception:
                        continue
                    if str(r.get("original_name") or "") == stem:
                        cands.append(r)
                if cands:
                    cands.sort(key=lambda r: (str(r.get("halt_ts") or ""),
                                              int(r.get("archive_version") or 0)))
                    fm = dict(cands[-1].get("frontmatter_at_halt") or {})
    except Exception:
        fm = {}

    raw_base = fm.get("confidence")
    try:
        stored = float(raw_base) if raw_base is not None and str(raw_base) != "" else None
    except (TypeError, ValueError):
        stored = None

    when = as_of or _dt.date.today()
    pending = _pending_actionability_map(
        memory_dir, at=when, record_cutoff=record_cutoff)
    if fname in pending:
        return {"node": fname, "stored_confidence": stored,
                "derived_confidence": None, "actionability": "pending_conflict",
                "pending_status": sorted(pending[fname]["statuses"]),
                "conflicts_with": sorted(pending[fname]["conflicts"]),
                "evidence_used": [], "evidence_skipped": []}

    ev_raw = fm.get("evidence")
    ev_list = list(ev_raw) if isinstance(ev_raw, list) else (
        [ev_raw] if isinstance(ev_raw, str) and ev_raw.strip() else [])
    vals: list[tuple[str, float, float]] = []
    if stored is not None:
        vals.append(("base", 1.0, stored))
    used: list[dict] = []
    skipped: list[dict] = []
    seen_canon: set[str] = set()
    for ev in ev_list:
        ev_s = str(ev).strip().strip('"\'')
        if not ev_s:
            continue
        if _is_external_evidence_ref(ev_s):
            # Explicitly typed external provenance pointer.
            if ev_s in seen_canon:
                skipped.append({"evidence": ev_s,
                                "reason": "duplicate_evidence_alias"})
                continue
            seen_canon.add(ev_s)
            vals.append((ev_s, 0.25, 0.5))
            used.append({"evidence": ev_s, "confidence": 0.5,
                         "kind": "external_provenance"})
            continue
        # Internal node reference (aliases normalized by basename). Never fall
        # back to external provenance when a referenced node is missing/expired.
        ev_fname = Path(ev_s).name
        if not ev_fname.endswith(".md"):
            ev_fname += ".md"
        ev_stem = ev_fname[:-3]
        has_live = (_nodes_dir(memory_dir) / ev_fname).exists()
        has_arch = (memory_dir / "archive").exists() and any(
            (memory_dir / "archive").glob(f"{ev_stem}*.superseded.json"))
        if not has_live and not has_arch:
            skipped.append({"evidence": ev_s, "reason": "node_not_found"})
            continue
        if ev_fname in seen_canon:
            skipped.append({"evidence": ev_s,
                            "reason": "duplicate_evidence_alias"})
            continue
        ev_meta = _node_bounds_at(memory_dir, ev_fname, when=when,
                                  record_cutoff=record_cutoff)
        if ev_meta is None:
            reason = "node_not_valid_at_as_of"
            if record_cutoff is not None:
                base_meta = _node_bounds_at(memory_dir, ev_fname, when=None)
                if base_meta is not None:
                    ev_fm0 = base_meta[0]
                    known0 = parse_record_date(
                        ev_fm0.get("written_at") or ev_fm0.get("last_access")
                        or ev_fm0.get("valid_from"))
                    if known0 is not None and known0 > record_cutoff:
                        reason = "not_known_at_record_cutoff"
            skipped.append({"evidence": ev_s, "reason": reason})
            continue
        seen_canon.add(ev_fname)
        if ev_fname in pending:
            skipped.append({"evidence": ev_s, "reason": "pending_conflict"})
            continue
        ev_fm, _, _, ev_kind = ev_meta
        try:
            ec = (float(ev_fm.get("confidence"))
                  if ev_fm.get("confidence") is not None else 0.5)
        except (TypeError, ValueError):
            ec = 0.5
        ec = max(0.0, min(1.0, ec))
        vals.append((ev_fname, 1.0, ec))
        used.append({"evidence": ev_s, "evidence_node": ev_fname,
                     "kind": ev_kind, "confidence": ec})
    if vals:
        wsum = sum(w for _, w, _ in vals)
        derived = round(sum(w * v for _, w, v in vals) / wsum, 4)
    else:
        derived = None
    return {"node": fname, "stored_confidence": stored,
            "derived_confidence": derived, "actionability": "active",
            "as_of": iso(when), "evidence_used": used,
            "evidence_skipped": skipped}


def _parse_text(text: str):
    """Parse frontmatter text (tolerates a node with no frontmatter)."""
    lines, body = split_frontmatter(text)
    if not lines:
        return None, text
    fm = {}
    order = []
    for ln in lines:
        if ":" not in ln:
            continue
        k, _, v = ln.partition(":")
        k = k.strip()
        raw = v.strip()
        if raw.lower() in ("null", "none", "~"):
            val = "null"
        elif raw.lower() in ("true", "false"):
            val = raw.lower() == "true"
        elif raw.startswith("[") and raw.endswith("]"):
            inner = raw[1:-1].strip()
            val = [x.strip() for x in inner.split(",") if x.strip()] if inner else []
        else:
            try:
                val = float(raw) if "." in raw else int(raw)
            except ValueError:
                val = raw
        fm[k] = val
        order.append(k)
    return (fm, order), body


def _load_superseded_entries(memory_dir: Path) -> list[dict]:
    """Read archive/*.superseded.json entries for historical bitemporal recall."""
    import json
    arc_dir = memory_dir / "archive"
    if not arc_dir.exists():
        return []
    out: list[dict] = []
    for p in sorted(arc_dir.glob("*.superseded.json")):
        try:
            rec = json.loads(p.read_text(encoding="utf-8"))
        except Exception:
            continue
        fm = rec.get("frontmatter_at_halt")
        if not isinstance(fm, dict):
            fm = {}
        orig_file = str(rec.get("original_file") or "")
        orig_name = str(rec.get("original_name") or p.name.replace(".superseded.json", ""))
        node_fname = Path(orig_file).name if orig_file else f"{orig_name}.md"
        halt_date = parse_date(rec.get("halt_ts"))
        vf = parse_date(str(fm.get("valid_from") or "")) or parse_date(str(fm.get("last_access") or "")) or halt_date
        vt = parse_date(str(fm.get("valid_to") or "")) or halt_date
        pre_vf, pre_vt = vf, None
        rtxt = rec.get("restore_text")
        if rtxt:
            try:
                rlines, _ = split_frontmatter(str(rtxt))
                rvf = parse_date(fm_get(rlines, "valid_from"))
                rvt = parse_date(fm_get(rlines, "valid_to"))
                if rvf is not None:
                    pre_vf = rvf
                pre_vt = rvt
            except Exception:
                pass
        known = parse_record_date(
            fm.get("written_at") or fm.get("last_access") or fm.get("valid_from"))
        title = str(fm.get("name") or orig_name)
        desc = str(fm.get("description") or "")
        body = str(rec.get("body") or "")
        out.append({
            "node": node_fname,
            "title": title,
            "description": desc,
            "body": body,
            "vf": vf,
            "vt": vt,
            "preclose_vf": pre_vf,
            "preclose_vt": pre_vt,
            "record_known": known,
            "halt_date": parse_date(rec.get("halt_ts")),
            "superseded_by": rec.get("superseded_by"),
            "halt_ts": rec.get("halt_ts"),
            "runtime": fm.get("runtime"),
            "expert": fm.get("expert"),
            "written_at": fm.get("written_at"),
            "episode_seq": fm.get("episode_seq"),
        })
    return out


# query — What: scan candidate nodes and return up to top_k whose validity interval
#     satisfies the supplied filters (`at` point-contains, `since` lower-bound,
#     `range_pair` overlap), optionally pre-narrowing candidates by semantic recall.
def query(memory_dir: Path, at, since, range_pair,
          semantic: str | None, top_k: int,
          include_superseded: bool = False,
          include_derived_confidence: bool = False,
          record_cutoff=None, record_as_of=None, known_at=None,
          knowledge_cutoff=None, as_known_at=None) -> list[dict]:
    rc = _resolve_record_cutoff(record_cutoff, record_as_of, known_at,
                                knowledge_cutoff, as_known_at)
    include_history = include_superseded or (rc is not None)
    nodes_dir = _nodes_dir(memory_dir)
    semantic_note: str | None = None
    # SemanticPrefilter — What: when a semantic query is given, narrow candidates to the
    #     vector index's top hits (over-fetched 4x) instead of the whole nodes/ glob.
    if semantic:
        # In-package semantic recall via the core vector index. vector.query
        # signature is query(memory_dir, text, top_k=...) and returns dicts with
        # a "node" filename, so candidates map straight onto nodes_dir.
        from .vector import query as vec_query
        try:
            hits = vec_query(memory_dir, semantic, top_k=max(top_k * 4, 16))
            candidates = [nodes_dir / h["node"] for h in hits]
        except SystemExit as exc:
            # vector.query raises SystemExit("no index found") when no index has
            # been built. A public MCP caller must never get a process exit, so
            # fail soft to the non-semantic scan and record why semantic was
            # skipped instead of killing the host process.
            semantic_note = f"semantic recall unavailable: {exc}"
            candidates = sorted(nodes_dir.glob("*.md"))
    else:
        candidates = sorted(nodes_dir.glob("*.md"))
    # SemanticPrefilter — Why: the lazy import keeps the time-window scan free of any
    #     hard vector-index dependency; over-fetching 4x leaves headroom for the temporal
    #     filters below to discard hits and still reach top_k. SystemExit is caught (not
    #     a plain Exception) because that is vector.query's specific "no index" signal,
    #     and an MCP/library caller must degrade to a non-semantic scan, never exit.

    # IntervalFilter — What: apply each supplied filter to a node's [vf, vt] interval;
    #     keep stops as soon as one filter rejects, and the loop halts at top_k matches.
    pending_map = _pending_actionability_map(memory_dir, at=at,
                                             record_cutoff=rc)
    out: list[dict] = []
    for p in candidates:
        if not p.exists():
            continue
        if rc is not None:
            known = _node_known_date(memory_dir, p.name)
            if known is not None and known > rc:
                continue
        vf, vt, name, _ = load_node_event_time(p)
        if _interval_matches(at, since, range_pair, vf, vt):
            entry = {
                "node": p.name,
                "title": name,
                "valid_from": iso(vf),
                "valid_to": iso(vt),
            }
            pinfo = pending_map.get(p.name)
            if pinfo:
                entry["actionability"] = "pending_conflict"
                entry["pending_status"] = sorted(pinfo["statuses"])
                entry["conflicts_with"] = sorted(pinfo["conflicts"])
            else:
                entry["actionability"] = "active"
            if rc is not None:
                entry["record_cutoff"] = iso(rc)
            if include_derived_confidence:
                dc = derive_confidence(memory_dir, p.name, as_of=at,
                                       record_cutoff=rc)
                entry["stored_confidence"] = dc.get("stored_confidence")
                entry["derived_confidence"] = dc.get("derived_confidence")
                entry["confidence_detail"] = dc
            if include_history:
                entry["status"] = "live"
            out.append(entry)
            if not include_history and len(out) >= top_k:
                break
    # SupersededHistory — What: when include_superseded=True, ALSO include closed/retired
    #     nodes from archive/*.superseded.json matching the time window (and lexical overlap
    #     when semantic is given) so point-in-time queries answer "what was true back then".
    if include_history:
        q_tokens = [t for t in re.findall(r"[a-z0-9_]+", (semantic or "").lower()) if len(t) >= 2]
        live_entries = [e for e in out if e.get("node")]
        sup_hits: list[tuple[int, dict]] = []
        for rec in _load_superseded_entries(memory_dir):
            evf, evt = rec["vf"], rec["vt"]
            status = "superseded"
            if rc is not None:
                known = rec.get("record_known")
                if known is not None and known > rc:
                    continue
                halt_d = rec.get("halt_date")
                if halt_d is not None and rc < halt_d:
                    # Record-time lens before the correction was recorded: the
                    # old node was still live with its pre-close validity.
                    evf = (rec.get("preclose_vf")
                           if rec.get("preclose_vf") is not None else rec["vf"])
                    evt = rec.get("preclose_vt")
                    status = "live"
            # Deduplicate only when the SAME node + SAME interval is already
            # answered by a live (restored) copy; disjoint historical periods
            # must remain independently queryable.
            rvf, rvt = iso(evf), iso(evt)
            if any(e.get("node") == rec["node"]
                   and e.get("valid_from") == rvf
                   and e.get("valid_to") == rvt
                   for e in live_entries):
                continue
            if not _interval_matches(at, since, range_pair, evf, evt):
                continue
            lex_score = 0
            if q_tokens:
                hay = f"{rec['node']} {rec['title']} {rec['description']} {rec['body']}".lower()
                lex_score = sum(1 for t in q_tokens if t in hay)
                if lex_score == 0:
                    continue
            sup_entry = {
                "node": rec["node"],
                "title": rec["title"],
                "valid_from": iso(evf),
                "valid_to": iso(evt),
                "status": status,
                "actionability": "historical" if status == "superseded" else "active",
                "superseded_by": rec["superseded_by"],
                "halt_ts": rec["halt_ts"],
                "runtime": rec["runtime"],
                "expert": rec["expert"],
                "written_at": rec["written_at"],
                "episode_seq": rec["episode_seq"],
            }
            if status == "live":
                pinfo = pending_map.get(rec["node"])
                if pinfo:
                    sup_entry["actionability"] = "pending_conflict"
                    sup_entry["pending_status"] = sorted(pinfo["statuses"])
                    sup_entry["conflicts_with"] = sorted(pinfo["conflicts"])
            if rc is not None:
                sup_entry["record_cutoff"] = iso(rc)
            if include_derived_confidence:
                dc = derive_confidence(memory_dir, rec["node"], as_of=at,
                                       record_cutoff=rc)
                sup_entry["stored_confidence"] = dc.get("stored_confidence")
                sup_entry["derived_confidence"] = dc.get("derived_confidence")
                sup_entry["confidence_detail"] = dc
            sup_hits.append((
                lex_score,
                sup_entry,
            ))
        sup_hits.sort(key=lambda pair: (-pair[0], str(pair[1].get("halt_ts") or "")))
        sup_entries = [pair[1] for pair in sup_hits]
        if sup_entries and len(out) >= top_k:
            # Reserve bounded historical slots so open-ended live hits do not crowd out superseded history.
            keep_sup = min(len(sup_entries), max(1, top_k // 2))
            out = out[: max(0, top_k - keep_sup)] + sup_entries[:keep_sup]
        else:
            out = (out + sup_entries)[:top_k]
    # IntervalFilter — Why: filters compose with `and` so multiple time constraints
    #     intersect; an absent (None) filter is simply skipped, and short-circuiting at
    #     top_k bounds the scan cost on a large corpus.
    if semantic_note is not None:
        # Fail-soft diagnostic: semantic recall was requested but no index
        # exists, so these results are the non-semantic time scan. Surfaced as
        # a trailing diagnostic entry so callers can detect the degradation
        # without the query raising / exiting.
        out.append({"note": semantic_note})
    return out


# show — What: return one node's temporal frontmatter fields (validity + tier) as a dict.
def show(memory_dir: Path, node_name: str) -> dict:
    nodes_dir = _nodes_dir(memory_dir)
    p = nodes_dir / node_name
    if not p.suffix:
        p = p.with_suffix(".md")
    if not p.exists():
        raise FileNotFoundError(f"node not found: {p}")
    fm_lines, _ = read_node(p)
    return {
        "node": p.name,
        "name": fm_get(fm_lines, "name"),
        "valid_from": fm_get(fm_lines, "valid_from"),
        "valid_to": fm_get(fm_lines, "valid_to"),
        "last_access": fm_get(fm_lines, "last_access"),
        "tier": fm_get(fm_lines, "tier"),
    }


# set_valid — What: overwrite a node's valid_from and/or valid_to (each set only when
#     its argument is non-None), preserving the body.
def set_valid(memory_dir: Path, node_name: str,
              vf: str | None, vt: str | None) -> None:
    nodes_dir = _nodes_dir(memory_dir)
    p = nodes_dir / node_name
    if not p.suffix:
        p = p.with_suffix(".md")
    if not p.exists():
        raise FileNotFoundError(f"node not found: {p}")
    fm_lines, body = read_node(p)
    if vf is not None:
        fm_lines = fm_set(fm_lines, "valid_from", vf)
    if vt is not None:
        fm_lines = fm_set(fm_lines, "valid_to", vt)
    write_node(p, fm_lines, body)
# set_valid — Why: None means "leave this bound unchanged" (not "clear it"), so an
#     operator can correct just valid_to without disturbing valid_from; the literal
#     string is written through unparsed so sentinels like "null" round-trip exactly.


# --------------------------------------------------------------------------
# [Asthenosphere] samia.core.temporal
# Author:     code_warrior
# Project:    Asthenosphere — STAM/TIDE
# Version:    1.0.0
# Phase:      Carved from memory_temporal_query.py (library plane extraction).
# Layer:      core (pure library, no daemon dependency)
# Role:       bi-temporal (valid-time) query over STAM/TIDE memory nodes
# Stability:  stable -- bi-temporal query primitives; API parameterized on memory_dir.
# ErrorModel: query fails SOFT on a missing vector index (catches vector.query's
#             SystemExit, degrades to a non-semantic scan, appends a {"note": ...}
#             diagnostic); parse_date / split_frontmatter degrade malformed input to
#             None / empty-frontmatter rather than raising; show and set_valid raise
#             FileNotFoundError on an absent node.
# Depends:    datetime, re, pathlib (stdlib).
#             samia.core.vector.query (imported LAZILY in query(), semantic path only).
# Exposes:    migrate, query, show, set_valid, infer_valid_from,
#             interval_contains, interval_overlaps, parse_date, iso,
#             split_frontmatter, fm_get, fm_set, read_node, write_node,
#             load_node_event_time.
# Lines:      ~340
# Updated:    2026-06-14
# Status:     active
# --------------------------------------------------------------------------
