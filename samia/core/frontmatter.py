"""samia.core.frontmatter — YAML-ish frontmatter parsing and serialization.

Layer 1 (Owns / Depends):
    Owns:    parse(text) -> ((fm, order), body) | (None, text)
             serialize(fm, order, body) -> text
             parse_val(raw) -> typed scalar ; fmt_val(v) -> str
             read_node(path) -> (fm, order, body)
             write_node(path, fm, order, body, override_frozen, integrity_rewrite)
                 -> None
    Depends: re, pathlib, typing (stdlib only). write_node late-imports (all
             fail-open / optional) samia.runtime.migrations.aud61_target_state,
             samia.runtime.memory_guard, and samia.core.integrity.

Layer 2 (What / Why):
    What: a minimal YAML subset for SAM memory nodes — frontmatter delimited by
          `---` lines at the file start, one `key: value` per line, scalars typed
          as bool ('true'/'false'), int, float, list ('[a, b, c]'), or str; the
          body is everything after the closing `---`. parse() splits + types the
          header (tracking key insertion order); serialize() renders it back;
          read_node/write_node are the file-level wrappers, and write_node also
          runs the lifecycle/provenance validation + anchor/stage hooks.
    Why:  carved from duplicated logic in ~15 legacy tools (memory_ia.py,
          memory_session_boot.py, memory_temporal_query.py, ...). Order
          preservation matters because nodes are human-read/written, so a
          parse -> serialize round-trip must be stable. Byte-identical output
          guarantee: parse -> serialize on any node currently in memory/nodes/
          produces the same bytes (modulo the trailing-newline normalization the
          legacy serializers also performed). The optional write-time hooks are
          all fail-open so a missing dependency never blocks a node write.
"""

from __future__ import annotations
import re
from pathlib import Path
from typing import Any, Optional

_LIST_RE = re.compile(r"^\[(.*)\]$")

# FEAT-2026-06-18 internet-ingestion-scope v1 — provenance vocabulary.
# What: the closed value sets for the two enum-like provenance fields (source_type,
#   ingest_tier) plus the canonical ordered list of all seven provenance keys an
#   external write carries. PROVENANCE_FIELDS is the contract external_ingest.py
#   enforces (fail-closed: an external write missing any of these is refused).
# Why: the type enum had NO external-source marker, so a fetched item's lineage died
#   in the queue (the latent provenance bug the ingestion scope found). These fields
#   serialize that lineage INTO the node frontmatter at write time so tier, method,
#   source URI, and content hash travel with the node forever. ADDITIVE (D9): legacy
#   internal nodes carry none of these and are read as pre-provenance/internal; only
#   genuinely-external writes are required to populate them.
VALID_SOURCE_TYPES = {
    "internal",      # not externally ingested (legacy / first-party) — the default reader
    "dataset",       # curated dataset download (The Stack v2, FineWeb-Edu, HF card)
    "api",           # authenticated API response (arXiv, Wikipedia, Crossref, ...)
    "signed_corpus", # T0 cryptographically-attested bundle (SLSA / C2PA / DOI+sig)
    "scrape",        # open-web scrape (T2/T3 — v2, never written here in v1)
    "feed",          # RSS/Atom (T3 — v2)
    # L6 v2.5 — operator-originated HIGH-PROVENANCE source classes for the provenance-tiered
    # data strategy (operator-attested fetch context → eligible for the trusted channel; see
    # ingest_pipeline._TRUSTED_CHANNEL_SOURCE_TYPES). These name WHO/WHAT the operator captured;
    # the trust grant still rides on channel_tier (sanitized to these source_types), never the
    # source_type alone.
    "operator_transcript", # operator-authored / operator-captured conversation transcript
    "redteam_output",      # output the operator's own red-team harness produced
    "cross_llm_export",    # operator-exported cross-LLM session corpus (genesis-mining set)
    "operator_attested",   # anything the operator explicitly attests at fetch time
}
VALID_INGEST_TIERS = {"T0", "T1", "T2", "T3"}
PROVENANCE_FIELDS = (
    "source_type",       # one of VALID_SOURCE_TYPES — the source CLASS
    "source_uri",        # canonical locator (DOI / dataset URL / API endpoint)
    "source_version",    # revision-id / dataset version / DOI / PMID
    "content_hash",      # SHA-256 of the released body (content-addressing)
    "ingest_tier",       # one of VALID_INGEST_TIERS — the ASSIGNED trust tier
    "ingest_method",     # the channel string (auth_api / curated_download / signed_feed)
    "ingest_timestamp",  # ISO-8601 UTC of the release decision
)


def parse_val(raw: str) -> Any:
    """Parse one frontmatter scalar.

    Returns bool, int, float, list[str], or str (raw, after .strip()).
    Empty input returns "".
    """
    raw = raw.strip()
    if not raw:
        return ""
    if raw.lower() in ("true", "false"):
        return raw.lower() == "true"
    m = _LIST_RE.match(raw)
    if m:
        inner = m.group(1).strip()
        return [] if not inner else [p.strip() for p in inner.split(",") if p.strip()]
    try:
        if "." in raw:
            return float(raw)
        return int(raw)
    except ValueError:
        return raw


def fmt_val(v: Any) -> str:
    """Render a typed value back to its frontmatter string form."""
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, list):
        return "[" + ", ".join(str(x) for x in v) + "]"
    return str(v)


def parse(text: str) -> tuple[Optional[tuple[dict, list[str]]], str]:
    """Parse frontmatter + body.

    Returns ((fm_dict, key_order), body) on success, (None, text) if no
    frontmatter is present.
    """
    if not text.startswith("---"):
        return None, text
    end = text.find("\n---", 4)
    if end < 0:
        return None, text
    header = text[4:end]
    body = text[end + 4:].lstrip("\n")
    fm: dict = {}
    order: list[str] = []
    for line in header.splitlines():
        if ":" not in line:
            continue
        k, _, v = line.partition(":")
        k = k.strip()
        fm[k] = parse_val(v)
        order.append(k)
    return (fm, order), body


def serialize(fm: dict, order: list[str], body: str) -> str:
    """Render frontmatter + body back to text.

    Key emission rules:
      - Keys in `order` come first, in that order, but only if they're still
        present in `fm` (deletions in `fm` skip the line).
      - Keys added to `fm` after parsing (not in `order`) emit at the end in
        insertion order.
      - Trailing body has its trailing whitespace stripped and exactly one
        newline appended.

    Output shape:
      ---
      key1: val1
      key2: val2
      ---
      <body>
    """
    lines = ["---"]
    seen: set[str] = set()
    # TwoPassEmit — What: first pass emits keys in the recorded `order` (skipping any
    #     deleted from `fm`); second pass appends keys added to `fm` after parsing.
    for k in order:
        if k in fm and k not in seen:
            lines.append(f"{k}: {fmt_val(fm[k])}")
            seen.add(k)
    for k, v in fm.items():
        if k not in seen:
            lines.append(f"{k}: {fmt_val(v)}")
    # TwoPassEmit — Why: `seen` dedupes across the two passes so a key present in both
    #     order and fm emits once; this is what makes a parse -> serialize round-trip
    #     byte-stable while still letting callers add/remove keys after parsing.
    lines.append("---")
    lines.append("")
    return "\n".join(lines) + body.rstrip() + "\n"


def read_node(path: str | Path) -> tuple[dict, list[str], str]:
    """Read a node file and return (fm, order, body).

    Raises if the file lacks frontmatter — callers that want to handle nodes
    without frontmatter should call parse() directly.
    """
    text = Path(path).read_text(encoding="utf-8")
    parsed, body = parse(text)
    if parsed is None:
        raise ValueError(f"{path}: no frontmatter found")
    fm, order = parsed
    return fm, order, body


def write_node(path: str | Path, fm: dict, order: list[str], body: str,
               override_frozen: bool = False, integrity_rewrite: bool = False) -> None:
    """Write (fm, order, body) back to a node file.

    Parameters
    ----------
    override_frozen : bool
        If True, allow writing to a frozen node (operator action).
        Default False -- writes to frozen nodes are rejected by AUD61
        target_state enforcement.
    integrity_rewrite : bool
        If True, marks this as a content-integrity erosion / recall-repair rewrite
        of an EXISTING node (eroded chars or anchor-restore) -- NOT new semantic
        content. memory_guard SKIPS contradiction_smell for it: an integrity rewrite
        trivially overlaps the node's prior version + similar nodes, so the check
        would false-positive and cascade (BUG-2026-06-08 decay<->memory_guard).
    """
    # AUD61 Phase 2: validate target_state on writes.
    # What: ensures target_state is valid and respects lifecycle rules.
    # Why: prevents invalid state values and enforces frozen/archived
    #   immutability without requiring the migration to have run first
    #   (missing target_state defaults to "live" with no rejection).
    try:
        from samia.runtime.migrations.aud61_target_state import (
            validate_target_state,
            DEFAULT_TARGET_STATE,
        )
        target_state = fm.get("target_state")
        # What: read current state from existing file if it exists.
        # Why: lifecycle restrictions depend on the node's current state,
        #   not just the incoming value.
        current_state = None
        p = Path(path)
        if p.exists():
            try:
                existing_fm, _, _ = read_node(p)
                current_state = existing_fm.get("target_state")
            except (ValueError, OSError):
                pass
        ok, reason = validate_target_state(
            target_state, current_state=current_state, override=override_frozen,
        )
        if not ok:
            raise ValueError(f"AUD61 target_state validation failed: {reason}")
        # What: default target_state to "live" if absent.
        # Why: post-migration, all nodes should have target_state; defaulting
        #   ensures backward compatibility with code that hasn't been updated.
        if target_state is None:
            fm["target_state"] = DEFAULT_TARGET_STATE
            if "target_state" not in order:
                order.append("target_state")
    except ImportError:
        pass  # fail-open: migration module not yet available

    # FEAT-opencode-atoms-integration Phase 1: validate runtime provenance field.
    # FEAT-2026-06-25-opencode-parity-provenance (M0): widen to PER-MODEL tags.
    # FEAT-2026-11-18-antigravity-parity: widen to Antigravity runtime tags.
    # What: runtime is "main" (Claude default), legacy bare "opencode" / "antigravity", OR
    #   per-model forms "opencode/<provider>/<model>" / "antigravity/<provider>/<model>"
    #   / "antigravity/<model>" so STAM/TIDE can audit which model touched which node.
    VALID_RUNTIMES = {"opencode", "main", "antigravity"}  # legacy bare values (still valid)
    runtime = fm.get("runtime")
    _runtime_ok = (
        runtime is None
        or runtime in VALID_RUNTIMES
        or (
            isinstance(runtime, str)
            and runtime.count("/") in (1, 2)
            and runtime.split("/")[0] in ("opencode", "antigravity")
            and all(seg and all(c.isalnum() or c in "._-" for c in seg)
                    for seg in runtime.split("/")[1:])
        )
    )
    if not _runtime_ok:
        raise ValueError(
            "runtime must be 'main', 'opencode', 'antigravity', or "
            f"per-model '<runtime>/[<provider>/]<model>', got {runtime!r}"
        )

    # FEAT-2026-06-25-opencode-parity-provenance M5 (D8): shadow-first gate.
    # opencode-origin writes are marked shadow:true until the operator promotes
    # them (samia.core.opencode_shadow.promote). Fail-open: a shadow-gate error
    # must never block a write. Default ON during rollout (ASTHENOS_OPENCODE_SHADOW).
    try:
        from samia.core.opencode_shadow import should_shadow
        if should_shadow(runtime) and "shadow" not in fm:
            fm["shadow"] = True
            if "shadow" not in order:
                order.append("shadow")
    except Exception:
        pass

    # FEAT-2026-06-18 internet-ingestion-scope v1: validate provenance enum fields.
    # What: if source_type / ingest_tier are present, they must be drawn from the closed
    #   vocabulary; reject an out-of-vocab value fail-fast. Missing is acceptable — a
    #   legacy/internal node has no provenance fields and reads as source_type=internal.
    # Why: the type enum had no external-source marker, so an ingested item's lineage died
    #   in the queue. These fields carry source/tier/method/hash with the node; an invalid
    #   tier or source class would silently mis-route trust, so it is rejected at the write
    #   boundary (validate at the edge). ADDITIVE (D9): no backfill, only new writes carry
    #   them. external_ingest.py enforces the *presence* of the full set for external writes;
    #   here we only enforce *vocabulary* so internal writes stay untouched.
    source_type = fm.get("source_type")
    if source_type is not None and source_type not in VALID_SOURCE_TYPES:
        raise ValueError(
            f"source_type must be one of {sorted(VALID_SOURCE_TYPES)}, got {source_type!r}"
        )
    ingest_tier = fm.get("ingest_tier")
    if ingest_tier is not None and ingest_tier not in VALID_INGEST_TIERS:
        raise ValueError(
            f"ingest_tier must be one of {sorted(VALID_INGEST_TIERS)}, got {ingest_tier!r}"
        )

    # AUD48 Phase 1: stage the write for observation before committing.
    # What: logs the write to the memory_guard staging buffer.
    # Why: observation-only (default-pass); the write always proceeds.
    #      Phase 2 will add consensus validation between stage and commit.
    try:
        from samia.runtime.memory_guard import stage_write
        stage_write(
            kind="write_node",
            target=str(path),
            payload={
                "name": fm.get("name", ""),
                "keys": list(fm.keys()),
                "frontmatter_type": fm.get("type"),  # templated-content exclusion gate
                "integrity_rewrite": integrity_rewrite,  # BUG-2026-06-08 decay exclusion gate
            },
            caller="samia.core.frontmatter.write_node",
        )
    except Exception:
        pass  # fail-open: staging failure must never block the write

    # FEAT-2026-06-08 anchor-capture-on-write-path: capture/refresh the pristine recovery
    # anchor for the integrity decay axis. capture_on_write fired ONLY on the MCP write_node
    # op, so session-offloads + internal writers bypassed it and left nodes anchor-less (and
    # therefore un-erodable). Capture here so EVERY genuine writer anchors automatically. The
    # integrity_rewrite gate excludes erosion/repair rewrites (they must NEVER re-anchor a
    # degraded served body). Mutates fm/order (the integrity reset on a genuine rewrite) BEFORE
    # the serialize below so the reset persists. Lazy import dodges the frontmatter<->integrity
    # circular dep (same pattern as stage_write); fail-open so an anchor failure never blocks.
    if not integrity_rewrite:
        try:
            from samia.core import integrity as _integrity
            _p = Path(path)
            _integrity.capture_on_genuine_write(
                _p.parent.parent, _p.stem, fm, order, body)
        except Exception:
            pass  # fail-open: anchor capture must never block the write

    # Fresh-store bootstrap: create the parent dir (nodes/) so the first write
    # into a brand-new memory store does not FileNotFoundError. Internal writers
    # already do this ad hoc; doing it here makes write_node (and the MCP write
    # path that routes through it) self-bootstrapping.
    _out = Path(path)
    _out.parent.mkdir(parents=True, exist_ok=True)
    _out.write_text(serialize(fm, order, body), encoding="utf-8")


# --------------------------------------------------------------------------
# [Asthenosphere] samia.core.frontmatter
# Author:     code_warrior
# Project:    Asthenosphere — STAM/TIDE
# Version:    1.0.0
# Phase:      AUD15 (original) + AUD48 Phase 1 (staging hook)
#             + AUD61 Phase 2 (target_state write-time validation)
#             + FEAT-opencode-atoms-integration Phase 1 (runtime provenance validation)
#             + BUG-2026-05-13 templated-content exclusion (frontmatter_type in payload)
#             + FEAT-2026-06-18 internet-ingestion-scope v1 (provenance enum validation +
#               VALID_SOURCE_TYPES / VALID_INGEST_TIERS / PROVENANCE_FIELDS vocabulary)
# Layer:      core (pure library, no daemon dependency)
# Role:       YAML-ish frontmatter parsing and serialization
# Stability:  v1.3 -- frontmatter_type added to stage_write payload
# ErrorModel: read_node raises ValueError on missing frontmatter;
#             write_node raises ValueError on AUD61 target_state violation or on an
#             out-of-vocab source_type / ingest_tier (provenance enum validation);
#             AUD48 staging is fail-open (never blocks writes).
# Depends:    re, pathlib (stdlib).
#             samia.runtime.memory_guard (optional, fail-open).
#             samia.runtime.migrations.aud61_target_state (optional, fail-open).
# Exposes:    parse, serialize, parse_val, fmt_val, read_node, write_node,
#             VALID_SOURCE_TYPES, VALID_INGEST_TIERS, PROVENANCE_FIELDS.
# Lines:      ~330
# Updated:    2026-06-18
# Status:     active
# --------------------------------------------------------------------------
