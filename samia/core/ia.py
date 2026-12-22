"""samia.core.ia — IA runtime primitives: compress, freeze, thaw, merge, step_up.

Layer 1 (Owns / Depends):
    Owns:    Pool dataclass (load/save/recompute_density/next_addr — the
                 content-addressed segment store, atomic-saved).
             segment_body, segment_hash, compress_body, decompress_body — the
                 pool segmentation/compression primitives.
             compress, freeze, thaw, inspect, step_up, pool_stats, merge — the
                 lifecycle primitives the daemon's ia_consolidation job drives.
             forget_node (P0 cross-tier invalidation cascade), restore_node,
                 detect_wrong_deletion (P3a/P3b restorable supersession).
    Depends: stdlib only directly (hashlib, json, re, sys, dataclasses,
             datetime, pathlib; os lazily in Pool.save). samia.core.frontmatter
             (parse/serialize). LAZY in the cascade: web_store, bio, chain,
             vector (forget_node); vector (restore_node); fact_extractor (freeze
             enqueue, fail-open).
Layer 2 (What / Why):
    What: per design doc §1.1 + §1.3 the ia_consolidation job calls these
          directly — freeze cold nodes (compress body into the pool, write
          archive/<id>.frozen.json, drop from nodes/, cascade forget); thaw them
          back on demand; compress live bodies into the pool non-destructively;
          merge two same-chain nodes into one (binary SAM merge). The pool is
          content-addressed (segment_hash) so identical segments store once and
          ref-count up.
    Why:  freeze/merge remove a node FILE, which would otherwise strand dangling
          'ghost' edges across the graph — so every removal cascades through
          forget_node (edges.db + edge_weights + chains + vector). Supersession
          (contradiction / supersede) full-archives the live node FIRST so
          restore_node can un-forget it byte-exact; detect_wrong_deletion auto-
          restores a wrongly-deleted belief. Q4 OPERATOR OVERRIDE: auto-supersede
          is made safe by reversibility, so it deletes-but-restorably rather than
          surfacing-only. Acceptance: byte-identical to pre-refactor memory_ia.py
          CLI output on the same memory tree (design doc §8.1).

Layer 3 (Changelog):
    2026-06-07  P0 forget_node cross-tier cascade; P3a/P3b restorable
                supersede/restore + detect_wrong_deletion.
    2026-06-08  Pool.save() made atomic (pid-temp + os.replace) after a torn-tail
                race killed pool.json parsing and the relevance auto-freeze.
    2026-06-10  freeze enqueues a session_offload body for fact extraction
                (gated, fail-OPEN, ADDITIVE keep+link).
    2026-06-14  forget_node's chain-regeneration NOTE moved before `return stats`
                so the operator signal actually emits (was unreachable dead code).
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

from . import frontmatter as _fm


def _now_iso() -> str:
    return datetime.now(tz=timezone.utc).isoformat()


def _log_event(memory_dir: Path, event: dict) -> None:
    log_path = memory_dir / ".ia_events.jsonl"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    event = {"ts": _now_iso(), **event}
    with log_path.open("a", encoding="utf-8") as f:
        f.write(json.dumps(event) + "\n")


# ---- pool management ---------------------------------------------------------


# Pool — What: the content-addressed segment store at pool/pool.json — segments keyed
#     by content_hash with a ref-count, loaded/saved whole and density-tracked.
@dataclass
class Pool:
    memory_dir: Path
    version: int = 1
    compression_density: float = 0.0
    entries: dict = None  # pool_addr -> {content_hash, refs, description, content}

    @classmethod
    def load(cls, memory_dir: Path) -> "Pool":
        pool_path = memory_dir / "pool" / "pool.json"
        if not pool_path.exists():
            return cls(memory_dir=memory_dir, entries={})
        raw = json.loads(pool_path.read_text())
        return cls(
            memory_dir=memory_dir,
            version=raw.get("version", 1),
            compression_density=raw.get("compression_density", 0.0),
            entries=raw.get("entries", {}),
        )

    def save(self) -> None:
        import os
        pool_path = self.memory_dir / "pool" / "pool.json"
        pool_path.parent.mkdir(parents=True, exist_ok=True)
        data = (
            json.dumps(
                {
                    "version": self.version,
                    "compression_density": round(self.compression_density, 4),
                    "entries": self.entries,
                },
                indent=2,
            )
            + "\n"
        )
        # ATOMIC write (BUG-2026-06-08): a bare write_text is non-atomic + unlocked.
        # Concurrent IA.save() calls (daemon + MCP server + sessions each hold a pool)
        # raced and left one writer's valid JSON followed by another's STALE TAIL -- a
        # truncated-overwrite that broke pool.json parsing and silently killed the
        # relevance auto-freeze for ~2 days. Write a pid-unique temp then os.replace
        # (atomic rename): a concurrent reader sees old-or-new but never a partial file,
        # and racing replaces resolve to last-writer-wins with no torn tail.
        tmp = pool_path.with_name(f"{pool_path.name}.tmp.{os.getpid()}")
        tmp.write_text(data)
        os.replace(tmp, pool_path)

    def recompute_density(self) -> None:
        if not self.entries:
            self.compression_density = 0.0
            return
        total_refs = sum(e.get("refs", 0) for e in self.entries.values())
        if total_refs == 0:
            self.compression_density = 0.0
            return
        unique = len(self.entries)
        self.compression_density = max(0.0, 1.0 - (unique / total_refs))

    def next_addr(self) -> str:
        return f"POOL-{len(self.entries) + 1:04d}"
# Pool — Why: the pool is the dedup substrate — many nodes share segments, so storing
#     each segment once + ref-counting is what makes compression_density meaningful;
#     save() is atomic because the daemon, MCP server, and sessions each hold a pool and
#     a torn write silently breaks parsing for everyone.


def segment_body(body: str) -> list[tuple[str, str]]:
    """Split a node body into (segment_id, content) pairs.

    Segment heuristic: paragraphs (double-newline boundaries). Headers and
    bullet blocks are individual segments.
    """
    segments: list[tuple[str, str]] = []
    chunks = [c.strip() for c in re.split(r"\n\s*\n", body) if c.strip()]
    for i, chunk in enumerate(chunks):
        segments.append((f"seg-{i:03d}", chunk))
    return segments


def segment_hash(content: str) -> str:
    normalized = re.sub(r"\s+", " ", content.strip().lower())
    return hashlib.sha256(normalized.encode("utf-8")).hexdigest()[:16]


def compress_body(body: str, pool: Pool, node_id: str) -> tuple[dict, dict]:
    """Return (pool_refs, compressed_state).

    pool_refs: list of {pool_addr, segment_id} pointers.
    compressed_state: fields needed to reconstruct node body from pool + deltas.
    """
    refs: list[dict] = []
    deltas: dict = {}
    # SegmentDedup — What: for each body segment, reuse an existing pool entry with the
    #     same content_hash (bump its refs + ref_nodes) or mint a new POOL-NNNN entry.
    for seg_id, content in segment_body(body):
        h = segment_hash(content)
        found = None
        for pool_addr, entry in pool.entries.items():
            if entry.get("content_hash") == h:
                found = pool_addr
                break
        if found:
            pool.entries[found]["refs"] = pool.entries[found].get("refs", 0) + 1
            pool.entries[found].setdefault("ref_nodes", []).append(node_id)
            refs.append({"pool_addr": found, "segment_id": seg_id})
        else:
            addr = pool.next_addr()
            desc = content[:80].replace("\n", " ").strip()
            pool.entries[addr] = {
                "content_hash": h,
                "content": content,
                "refs": 1,
                "description": desc,
                "ref_nodes": [node_id],
            }
            refs.append({"pool_addr": addr, "segment_id": seg_id})
    # SegmentDedup — Why: content-addressing is the whole compression win — identical text
    #     across nodes collapses to one stored copy, and the per-node ref pointers are what
    #     let decompress_body reconstruct each body from the shared pool.
    pool.recompute_density()
    compressed = {"refs": refs, "deltas": deltas}
    return compressed, {"n_segments": len(refs)}


def decompress_body(compressed: dict, pool: Pool) -> str:
    parts: list[str] = []
    for ref in compressed.get("refs", []):
        addr = ref["pool_addr"]
        entry = pool.entries.get(addr)
        if not entry:
            parts.append(f"<MISSING POOL ENTRY {addr}>")
            continue
        parts.append(entry["content"])
    return "\n\n".join(parts) + "\n"


# ---- primitives --------------------------------------------------------------


def compress(memory_dir: Path, node_name: str) -> None:
    """Update the pool with segments from a live node, non-destructively.

    Unlike freeze(), the node stays in nodes/ and is not archived. The pool
    gains refs for any new segments and ref-count bumps for existing ones.
    """
    nodes = memory_dir / "nodes"
    node_path = nodes / f"{node_name}.md"
    if not node_path.exists():
        sys.exit(f"compress: no node {node_path}")
    text = node_path.read_text()
    parsed, body = _fm.parse(text)
    if parsed is None:
        sys.exit(f"compress: no frontmatter in {node_path}")
    fm, _order = parsed

    pool = Pool.load(memory_dir)
    node_id = str(fm.get("address", node_name))
    _compressed, stats = compress_body(body, pool, node_id)
    pool.save()

    _log_event(
        memory_dir,
        {
            "event": "compress",
            "node": node_name,
            "address": node_id,
            "n_segments": stats["n_segments"],
            "pool_density": pool.compression_density,
        },
    )
    print(
        f"[ia] compressed {node_name} into pool "
        f"(segments={stats['n_segments']}, pool_density={pool.compression_density:.3f})"
    )


# freeze — What: compress a cold node's body into the pool, write its full state to
#     archive/<id>.frozen.json, unlink the node file, then cascade forget_node so no
#     ghost edge survives; a session_offload also enqueues its body for fact extraction.
def freeze(memory_dir: Path, node_name: str) -> None:
    nodes = memory_dir / "nodes"
    archive = memory_dir / "archive"
    node_path = nodes / f"{node_name}.md"
    if not node_path.exists():
        sys.exit(f"freeze: no node {node_path}")
    text = node_path.read_text()
    parsed, body = _fm.parse(text)
    if parsed is None:
        sys.exit(f"freeze: no frontmatter in {node_path}")
    fm, order = parsed

    tier = str(fm.get("tier", "warm"))
    if tier == "hot":
        sys.exit(f"freeze: refusing to freeze hot node {node_name}. Demote first.")

    pool = Pool.load(memory_dir)
    node_id = str(fm.get("address", node_name))
    compressed, stats = compress_body(body, pool, node_id)
    pool.save()

    archive.mkdir(parents=True, exist_ok=True)
    frozen = {
        "node_id": node_id,
        "original_file": f"nodes/{node_name}.md",
        "original_name": node_name,
        "halt_ts": _now_iso(),
        "resume_ts": None,
        "frontmatter_at_halt": fm,
        "frontmatter_order": order,
        "compressed_state": compressed,
        "genealogy": fm.get("chains", []),
        "stats": stats,
    }
    out = archive / f"{node_id}.frozen.json"
    out.write_text(json.dumps(frozen, indent=2) + "\n")

    # FEAT-2026-06-10-memory-fact-extract-producer-v01 P1 — enqueue a
    # session-offload's body for write-time fact extraction (the episodic bulk
    # leaves the hot path exactly when its facts should be distilled). The body is
    # already in hand, so order vs unlink is safe (we use `body`, not the file).
    # What: when this node is a session_offload (type field, OR — conservatively —
    #   its name contains 'offload', mirroring is_excluded_node's filename check),
    #   append a {text,source,enqueued_by} record to .fact_extract_queue.jsonl.
    # Why: Q1d — freeze is one of the two consolidation-shaped producer feeds. The
    #   CALL is gated on fact_extract_enabled() so flag-off = zero new writes, and
    #   the whole thing is try/except fail-OPEN: freeze must NEVER break on an
    #   enqueue failure (mirrors freeze's other side-effects). ADDITIVE/keep+link:
    #   the source is still archived/forgotten exactly as before — extraction never
    #   destroys evidence.
    _node_type = str(fm.get("type", "")).strip().lower()
    _is_offload = (_node_type == "session_offload"
                   or "offload" in node_name.lower())
    if _is_offload:
        try:
            from . import fact_extractor as _fx
            if _fx.fact_extract_enabled():
                _fx.enqueue_for_extraction(memory_dir, body, node_id, "freeze")
        except Exception:
            pass  # fail-open: freeze must never break on an enqueue failure

    node_path.unlink()
    # FEAT-2026-06-07 P0: cascade the node's death across the graph so it leaves no ghost edge.
    forget_node(memory_dir, node_name, reason="freeze")
    _log_event(
        memory_dir,
        {
            "event": "freeze",
            "node": node_name,
            "address": node_id,
            "n_segments": stats["n_segments"],
            "pool_density": pool.compression_density,
        },
    )
    print(
        f"[ia] froze {node_name} → {out.name} "
        f"(segments={stats['n_segments']}, pool_density={pool.compression_density:.3f})"
    )
# freeze — Why: freezing is a node DEATH on the live graph, not just a move, so the order
#     is load-spill-archive THEN unlink THEN cascade — the compressed body is captured
#     before the file goes, and forget_node runs last so the archive is the sole survivor.


def thaw(memory_dir: Path, frozen_id: str) -> None:
    nodes = memory_dir / "nodes"
    archive = memory_dir / "archive"
    fp = archive / f"{frozen_id}.frozen.json"
    if not fp.exists():
        candidates = list(archive.glob(f"*{frozen_id}*.frozen.json"))
        if len(candidates) == 1:
            fp = candidates[0]
        else:
            sys.exit(f"thaw: no unique archive match for {frozen_id}: {candidates}")

    frozen = json.loads(fp.read_text())
    if frozen.get("resume_ts"):
        sys.exit(f"thaw: CONFLICT — already resumed at {frozen['resume_ts']}")

    pool = Pool.load(memory_dir)
    body = decompress_body(frozen["compressed_state"], pool)

    fm = frozen["frontmatter_at_halt"]
    order = frozen["frontmatter_order"]
    fm["tier"] = "warm"
    fm["relevance"] = 0.5
    fm["last_access"] = _now_iso().split("T")[0]

    name = frozen["original_name"]
    nodes.mkdir(parents=True, exist_ok=True)
    (nodes / f"{name}.md").write_text(_fm.serialize(fm, order, body))

    frozen["resume_ts"] = _now_iso()
    fp.write_text(json.dumps(frozen, indent=2) + "\n")

    _log_event(memory_dir, {"event": "thaw", "node": name, "address": frozen["node_id"]})
    print(f"[ia] thawed {frozen['node_id']} → nodes/{name}.md")


def inspect(memory_dir: Path, frozen_id: str) -> None:
    archive = memory_dir / "archive"
    fp = archive / f"{frozen_id}.frozen.json"
    if not fp.exists():
        cands = list(archive.glob(f"*{frozen_id}*.frozen.json"))
        if len(cands) == 1:
            fp = cands[0]
        else:
            sys.exit(f"inspect: no unique archive match for {frozen_id}")
    frozen = json.loads(fp.read_text())
    fm = frozen["frontmatter_at_halt"]
    print(f"Node:      {frozen['original_name']}")
    print(f"Address:   {frozen['node_id']}")
    print(f"Halt ts:   {frozen['halt_ts']}")
    print(f"Resume ts: {frozen.get('resume_ts') or '(still frozen)'}")
    print(f"Genealogy: {frozen.get('genealogy', [])}")
    print(f"Chains:    {fm.get('chains', [])}")
    print(f"Segments:  {frozen['stats']['n_segments']}")
    print(f"Description: {fm.get('description', '')}")


def step_up(memory_dir: Path, address: str) -> None:
    """Traversal primitive. Find chain containing this address, return prior sibling."""
    chains = memory_dir / "chains"
    if not chains.exists():
        sys.exit("step_up: no chains/ directory")
    for chain_file in sorted(chains.glob("*.json")):
        manifest = json.loads(chain_file.read_text())
        members = manifest["members"]
        for i, m in enumerate(members):
            if m["addr"] == address:
                if i == 0:
                    print(f"{address}  (chain head, no step_up)")
                    return
                prior = members[i - 1]
                print(f"{prior['addr']}  {prior['file']}")
                return
    sys.exit(f"step_up: {address} not found in any chain")


def pool_stats(memory_dir: Path) -> None:
    pool = Pool.load(memory_dir)
    total_refs = sum(e.get("refs", 0) for e in pool.entries.values())
    print(f"Pool entries:         {len(pool.entries)}")
    print(f"Total refs:           {total_refs}")
    print(f"Compression density:  {pool.compression_density:.3f}")
    if pool.entries:
        ranked = sorted(
            pool.entries.items(),
            key=lambda kv: kv[1].get("refs", 0),
            reverse=True,
        )[:5]
        print("Top entries by refs:")
        for addr, e in ranked:
            print(f"  {addr}  refs={e['refs']:3d}  {e['description'][:60]}")


def merge(memory_dir: Path, node_a: str, node_b: str) -> None:
    """SAM binary merge — iterative, bounded, verifiable."""
    nodes = memory_dir / "nodes"
    pa = nodes / f"{node_a}.md"
    pb = nodes / f"{node_b}.md"
    for p in (pa, pb):
        if not p.exists():
            sys.exit(f"merge: missing {p}")

    parsed_a, body_a = _fm.parse(pa.read_text())
    parsed_b, body_b = _fm.parse(pb.read_text())
    if parsed_a is None or parsed_b is None:
        sys.exit("merge: frontmatter missing")
    fm_a, order_a = parsed_a
    fm_b, _ = parsed_b

    # MergeGuards — What: refuse a merge across disjoint chains or involving a hot node;
    #     only same-chain, non-hot pairs proceed to fold.
    chains_a = fm_a.get("chains", [])
    chains_b = fm_b.get("chains", [])
    if not (set(chains_a) & set(chains_b)):
        sys.exit(
            f"merge: refusing cross-chain merge. "
            f"{node_a}:{chains_a} vs {node_b}:{chains_b}"
        )

    if fm_a.get("tier") == "hot" or fm_b.get("tier") == "hot":
        sys.exit("merge: refusing hot-node merge")
    # MergeGuards — Why: a binary SAM merge collapses two beliefs into one — crossing
    #     chains would fuse unrelated lineages, and a hot node is live working memory that
    #     must be demoted first, so both are hard refusals rather than silent merges.

    merged_name = f"{node_a}__merged_{node_b}"
    merged_fm = {**fm_b, **fm_a}
    merged_fm["name"] = f"[MERGED] {fm_a.get('name', node_a)} + {fm_b.get('name', node_b)}"

    # FEAT-opencode-atoms-integration Phase 1: runtime provenance inheritance.
    # What: inherit runtime from source nodes on merge.
    # Why: if both sources share the same runtime, the merged node keeps it.
    #   If they differ, default to "main" (conservative -- cross-runtime
    #   merges are a Phase 3 concern).
    runtime_a = fm_a.get("runtime", "main")
    runtime_b = fm_b.get("runtime", "main")
    merged_fm["runtime"] = runtime_a if runtime_a == runtime_b else "main"
    merged_fm["description"] = (
        f"MERGED {fm_a.get('description', '')} | {fm_b.get('description', '')}"
    )[:200]
    merged_fm["access_count"] = int(fm_a.get("access_count", 0)) + int(
        fm_b.get("access_count", 0)
    )
    merged_fm["relevance"] = max(
        float(fm_a.get("relevance", 0.5)), float(fm_b.get("relevance", 0.5))
    )
    merged_fm["last_access"] = max(
        str(fm_a.get("last_access", "")), str(fm_b.get("last_access", ""))
    )
    merged_body = (
        f"# Merged node\n\n"
        f"## From {node_a}\n\n{body_a.strip()}\n\n"
        f"## From {node_b}\n\n{body_b.strip()}\n"
    )

    out = nodes / f"{merged_name}.md"
    out.write_text(_fm.serialize(merged_fm, order_a, merged_body))
    pa.unlink()
    pb.unlink()
    # FEAT-2026-06-07 P0: cascade both source deaths so their edges don't dangle as ghosts.
    forget_node(memory_dir, node_a, reason="merge")
    forget_node(memory_dir, node_b, reason="merge")

    _log_event(
        memory_dir,
        {
            "event": "merge",
            "a": node_a,
            "b": node_b,
            "result": merged_name,
            "chain": chains_a[0] if chains_a else None,
        },
    )
    print(f"[ia] merged {node_a} + {node_b} → nodes/{merged_name}.md")


def _append_forgotten_log(memory_dir: Path, node_id: str, reason: str) -> None:
    """Audit trail of every forget_node call -> biomimetic/forgotten_log.jsonl.

    Freeze also keeps its archive/*.frozen.json; this is the uniform "what was purged and
    why" record, and the only provenance artifact for contradiction-purges.
    """
    bio_dir = memory_dir / "biomimetic"
    bio_dir.mkdir(parents=True, exist_ok=True)
    rec = {"id": node_id, "reason": reason, "ts": _now_iso()}
    with (bio_dir / "forgotten_log.jsonl").open("a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")


# _ARCHIVE_REASONS — What: the forget reasons that mean "this node is being replaced
#   by a competing claim" and so must be FULL-archived (restorable), not just logged.
# _ARCHIVE_REASONS — Why: Q4 OPERATOR OVERRIDE — auto-supersede made safe by
#   reversibility via restore_node. Both the online auto-supersede path
#   (reason="contradiction") and the operator-confirmed supersession path
#   (reason="supersede", mcp_server.memory_confirm_supersession) retire a node for being
#   superseded; BOTH must archive the full node so restore_node can un-forget it byte-exact.
#   freeze/merge are NOT here — they archive (freeze) or fold (merge) the node themselves.
_ARCHIVE_REASONS: set[str] = {"contradiction", "supersede"}


def _snapshot_graph_state(memory_dir: Path, fname: str,
                          db_dir: Optional[str]) -> dict:
    """Capture the live graph state touching `fname` before forget_node deletes it.

    What: snapshot (a) edges.db rows + node mass row touching fname, (b)
          edge_weights.json pairs touching fname, and (c) chain members/edges
          containing fname's member addresses. Fail-soft per store.
    Why:  reversible supersession means restore_node must be able to put the
          original associative graph back, not just the markdown file + vector.
    """
    snap: dict = {"db_dir": db_dir, "edges_db": {"edges": [], "node_row": None},
                  "edge_weights": {}, "chains": {}}
    try:
        from . import web_store as _ws
        if os.path.exists(_ws._db_path(db_dir)):
            conn = _ws.connect(db_dir)
            try:
                conn.row_factory = sqlite3.Row
                rows = conn.execute(
                    "SELECT * FROM edges WHERE src_node=? OR dst_node=?",
                    (fname, fname)).fetchall()
                snap["edges_db"]["edges"] = [dict(r) for r in rows]
                nr = conn.execute(
                    "SELECT * FROM nodes WHERE node_id=?", (fname,)).fetchone()
                if nr is not None:
                    snap["edges_db"]["node_row"] = dict(nr)
            finally:
                conn.close()
    except Exception:
        pass
    try:
        from . import bio as _bio
        weights = _bio._load_edge_weights(memory_dir)
        snap["edge_weights"] = {
            k: v for k, v in weights.items()
            if fname in k.split("::")
        }
    except Exception:
        pass
    try:
        from . import chain as _chain
        chains_dir = memory_dir / "chains"
        if chains_dir.exists():
            for cname in _chain.list_chains(chains_dir):
                try:
                    data = _chain.load_chain(chains_dir, cname)
                except Exception:
                    continue
                members = []
                addrs: set[str] = set()
                for m in data.get("members") or []:
                    if not isinstance(m, dict):
                        continue
                    base = str(m.get("file") or "").split("/")[-1]
                    if base == fname:
                        members.append(m)
                        if m.get("addr"):
                            addrs.add(str(m["addr"]))
                edges = [e for e in (data.get("edges") or [])
                         if isinstance(e, dict)
                         and (e.get("from") in addrs or e.get("to") in addrs)]
                if members or edges:
                    snap["chains"][cname] = {"members": members, "edges": edges}
    except Exception:
        pass
    return snap


_CLAIM_SPLIT_RE = re.compile(r"(?<=[.!?])\s+|\n+")
_CLAIM_STOPWORDS = {
    "a", "an", "the", "and", "or", "is", "are", "was", "were", "be", "been",
    "of", "to", "in", "on", "at", "by", "for", "with", "from", "that", "this",
    "it", "as", "has", "have", "had", "will", "would", "can", "could", "should",
    "new", "old", "current", "now", "still", "also", "uses", "use", "using",
}
# Lightweight event/attribute synonym folding so paraphrased corrections still
# match the old subclaim without relying on exact word overlap.
_CLAIM_ATTR_TOKENS = {
    "host", "hosts", "hosted", "hosting", "run", "runs", "running",
    "operate", "operates", "operating", "serve", "serves", "serving",
    "deploy", "deploys", "deployed", "deployment", "migrate", "migrates",
    "migrated", "migration", "move", "moves", "moved", "switch", "switches",
    "switched", "train", "trains", "training", "provider", "engine",
    "backend", "platform", "compute", "storage", "database", "db", "model",
    "version", "stack", "runs", "moved", "migrated", "switched",
}


def _claim_tokens(text: str, drop: set[str] | None = None) -> set[str]:
    out: set[str] = set()
    for t in re.findall(r"[a-z0-9_]+", (text or "").lower()):
        if len(t) < 2 or t in _CLAIM_STOPWORDS:
            continue
        if drop and t in drop:
            continue
        if t in _CLAIM_ATTR_TOKENS:
            out.add("__attribute__")
        else:
            out.add(t)
    return out


def preserve_unaffected_subclaims(memory_dir: Path, old_fname: str,
                                  new_fname: str) -> list[str]:
    """Split a compound node and preserve subclaims untouched by the successor.

    What: compare sentence/line claim units of the old node against the new
          successor's body. If the old node has both conflicting and unaffected
          units, write the unaffected units as a new live sibling node inheriting
          the old validity/confidence/provenance, returning its filename.
    Why:  whole-node retirement of a compound claim can hide unrelated facts
          (e.g. Host=A + License=MIT superseded by Host=B keeps License=MIT).
    """
    nodes = memory_dir / "nodes"
    old_name = old_fname if old_fname.endswith(".md") else f"{old_fname}.md"
    new_name = new_fname if new_fname.endswith(".md") else f"{new_fname}.md"
    old_path = nodes / old_name
    new_path = nodes / new_name
    if not old_path.exists() or not new_path.exists():
        return []
    try:
        parsed_old, old_body = _fm.parse(old_path.read_text(encoding="utf-8"))
        _, new_body = _fm.parse(new_path.read_text(encoding="utf-8"))
    except Exception:
        return []
    if parsed_old is None:
        return []
    fm_old, order_old = parsed_old
    units = [u.strip() for u in _CLAIM_SPLIT_RE.split(old_body or "")
             if u.strip()]
    if len(units) < 2:
        return []
    # Shared project/title words are not evidence that two claims are the same
    # subclaim; drop them from the comparison vocabulary.
    title_tokens = set(re.findall(
        r"[a-z0-9_]+",
        " ".join([str(fm_old.get("name") or ""),
                  str(fm_old.get("description") or "")]).lower()))
    unit_raw = [set(re.findall(r"[a-z0-9_]+", u.lower())) for u in units]
    common_tokens = set.intersection(*unit_raw) if unit_raw else set()
    drop_tokens = title_tokens | common_tokens
    new_tokens = _claim_tokens(new_body, drop=drop_tokens)
    if not new_tokens:
        return []
    conflicting: list[str] = []
    unaffected: list[str] = []
    for unit in units:
        ut = _claim_tokens(unit, drop=drop_tokens)
        if ut and (ut & new_tokens):
            conflicting.append(unit)
        elif not ut:
            # A unit made only of shared project-name/stop words cannot be
            # independently preserved; treat as conflicting to avoid reviving it.
            conflicting.append(unit)
        else:
            unaffected.append(unit)
    if not conflicting or not unaffected:
        return []
    old_stem = old_name[:-3]
    base = f"{old_stem}_unaffected"
    res_stem = base
    i = 2
    while (nodes / f"{res_stem}.md").exists() or res_stem in (old_stem,
                                                              new_name[:-3]):
        res_stem = f"{base}_{i}"
        i += 1
    fm_new = dict(fm_old)
    old_title = str(fm_old.get("name") or old_stem)
    fm_new["name"] = f"{old_title} (unaffected)"
    fm_new["description"] = (
        f"{fm_old.get('description', old_title)} — preserved unaffected subclaims")
    old_vt = fm_old.get("valid_to")
    fm_new["valid_to"] = (
        str(old_vt) if old_vt is not None
        and str(old_vt).strip().lower() not in ("", "none", "null", "~")
        else "null")
    fm_new["derived_from"] = old_name
    order_new = list(order_old)
    for key in ("name", "description", "valid_to", "derived_from"):
        if key not in order_new:
            order_new.append(key)
    body_new = "\n".join(unaffected)
    (nodes / f"{res_stem}.md").write_text(
        _fm.serialize(fm_new, order_new, body_new), encoding="utf-8")
    return [f"{res_stem}.md"]


def _archive_superseded(memory_dir: Path, node: str, reason: str,
                        superseded_by: Optional[str],
                        db_dir: Optional[str] = None,
                        restore_text: Optional[str] = None) -> Optional[dict]:
    """FEAT-2026-06-07 P3a — full-node archive for a superseded node.

    What: read the still-live node file and write archive/<node_id>.superseded.json with the
          node's full frontmatter, key order, RAW body, and original raw text, then unlink the
          file. Returns the archive record, or None if the file is already gone.
    Why:  the Q4 OVERRIDE makes supersession auto + reversible (online auto-supersede or
          operator-confirmed). freeze stores a *compressed* state (needs the Pool to thaw);
          supersession must restore byte-exact without the Pool, so we store the uncompressed
          body + the original raw text. This is the only supersession provenance richer than
          the {id,reason,ts} forgotten-log line.
    """
    nodes = memory_dir / "nodes"
    archive = memory_dir / "archive"
    name = node[:-3] if node.endswith(".md") else node
    node_path = nodes / f"{name}.md"
    if not node_path.exists():
        return None
    raw = node_path.read_text(encoding="utf-8")
    parsed, body = _fm.parse(raw)
    fm, order = (parsed if parsed is not None else ({}, []))
    node_id = str(fm.get("address", name))
    archive.mkdir(parents=True, exist_ok=True)
    # Immutable version history: never overwrite an earlier retirement record for
    # this node. Move the existing canonical latest record to a numbered history
    # file before writing the new canonical latest record.
    canonical = archive / f"{name}.superseded.json"
    hist_versions: list[int] = []
    for p in archive.glob(f"{name}.*.superseded.json"):
        mid = p.name[len(name) + 1:-len(".superseded.json")]
        if mid.isdigit():
            hist_versions.append(int(mid))
    max_hist = max(hist_versions) if hist_versions else 0
    if canonical.exists():
        old_v = None
        try:
            old_rec = json.loads(canonical.read_text(encoding="utf-8"))
            if isinstance(old_rec.get("archive_version"), int):
                old_v = old_rec["archive_version"]
        except Exception:
            old_v = None
        if old_v is None:
            old_v = max_hist + 1 if max_hist else 1
        while (archive / f"{name}.{old_v}.superseded.json").exists():
            old_v += 1
        canonical.rename(archive / f"{name}.{old_v}.superseded.json")
        max_hist = max(max_hist, old_v)
    version = max_hist + 1
    while (archive / f"{name}.{version}.superseded.json").exists():
        version += 1
    rec = {
        "node_id": node_id,
        "original_file": f"nodes/{name}.md",
        "original_name": name,
        "archive_version": version,
        "halt_ts": _now_iso(),
        "restore_ts": None,
        "frontmatter_at_halt": fm,
        "frontmatter_order": order,
        "body": body,
        "original_text": raw,
        "restore_text": restore_text,
        "reason": reason,
        "superseded_by": superseded_by,
        "graph_snapshot": _snapshot_graph_state(memory_dir, f"{name}.md", db_dir),
    }
    # Keyed by file stem (the node id callers pass) so restore_node finds the
    # latest period directly; older periods remain as <name>.<version>.superseded.json.
    tmp = canonical.with_name(f".{canonical.name}.tmp.{os.getpid()}")
    tmp.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")
    os.replace(tmp, canonical)
    node_path.unlink()
    return rec


def forget_node(memory_dir: Path, node: str, reason: str = "manual",
                db_dir: Optional[str] = None,
                superseded_by: Optional[str] = None,
                restore_text: Optional[str] = None) -> dict:
    """FEAT-2026-06-07 P0 — cross-tier invalidation cascade.

    Retire a dead/wrong node from EVERY live-graph store so node death leaves no dangling
    'ghost' edge (the audited corruption): hard-delete its edges in edges.db (all ref_kinds)
    + edge_weights.json, strip its chain membership + edges, and tombstone its vector entry
    (excluded at query, hard-dropped on next rebuild). Append a forgotten-log entry. The node
    FILE is expected already gone (freeze archives it; merge folds it). The EXCEPTION is the
    supersession reasons in _ARCHIVE_REASONS ({"contradiction","supersede"}, P3a/P3b): the
    file is still live, so we full-archive it (archive/<id>.superseded.json) BEFORE the
    cascade so restore_node can un-forget it byte-exact. Q4 OPERATOR OVERRIDE — auto-supersede
    is made safe by reversibility via restore_node, so BOTH the online auto-supersede path
    (reason="contradiction") and the operator-confirmed path (reason="supersede") archive.
    Idempotent and fail-soft per store (one store erroring never blocks the others). Returns a
    per-store count dict.
    """
    fname = node if node.endswith(".md") else f"{node}.md"
    stats: dict = {"node": fname, "reason": reason}
    # FEAT-2026-06-07 P3a/P3b: a "replaced by a competing claim" reason = reversible
    # auto-supersede → full archive first so restore_node can un-forget byte-exact.
    if reason in _ARCHIVE_REASONS:
        arc = _archive_superseded(memory_dir, node, reason, superseded_by,
                                  db_dir=db_dir, restore_text=restore_text)
        stats["superseded_archive"] = (
            f"archive/{fname[:-3]}.superseded.json" if arc else None)
    # CascadeStores — What: invalidate this node across the four live-graph stores —
    #     edges.db, edge_weights.json, chain membership, vector index — each in its own
    #     try/except so one store's failure is recorded but never blocks the rest.
    try:
        from . import web_store as _ws
        stats["edges_db"] = _ws.forget_node_edges(fname, db_dir)
    except Exception as e:
        stats["edges_db"] = {"error": str(e)}
    try:
        from . import bio as _bio
        stats["edge_weights"] = _bio.forget_node_weights(memory_dir, fname)
    except Exception as e:
        stats["edge_weights"] = {"error": str(e)}
    try:
        from . import chain as _chain
        stats["chains"] = _chain.strip_member(memory_dir / "chains", fname)
    except Exception as e:
        stats["chains"] = {"error": str(e)}
    try:
        from . import vector as _vec
        stats["vector"] = _vec.tombstone_node(memory_dir, fname)
    except Exception as e:
        stats["vector"] = {"error": str(e)}
    try:
        from ..runtime import contradiction as _con
        # DeathCascade — What: dismiss the dying node's OWN unresolved candidate rows so
        #     they never become ghosts (files gone, row un-sweepable). Reason="supersede"
        #     carries superseded_by: the caller is ABOUT to confirm that exact pair, so it
        #     is reserved from dismissal — Step 3 of memory_confirm_supersession marks it
        #     confirmed after this cascade returns, and a death-dismiss here would eat the
        #     row before the confirm could (0 candidates_confirmed regression).
        # DeathCascade — Why: an archive/freeze/supersede is the one moment we know a node
        #     died; cleaning the candidate store then is cheaper and louder than any later
        #     .exists() sweep, and across every caller of forget_node the cascade is the
        #     universal choke point (passive, online auto-supersede, abstraction confirm,
        #     manual forget).
        _reserved = None
        if reason == "supersede" and superseded_by is not None:
            _reserved = superseded_by
        stats["supersession_candidates"] = _con.dismiss_candidates_for_node(
            memory_dir, fname, reserved_by=_reserved)
    except Exception as e:
        stats["supersession_candidates"] = {"error": str(e)}
    _append_forgotten_log(memory_dir, fname, reason)
    # The chain-regeneration NOTE precedes the return so it actually emits: forget_node
    #   strips chain membership, leaving the manifest stale, and the operator must re-run
    #   memory_migrate.py to rebuild it.
    print(f"[ia] NOTE: chain manifest needs regeneration — run memory_migrate.py")
    return stats
    # CascadeStores — Why: node death must leave no dangling 'ghost' edge anywhere, so the
    #     cascade touches every store that could reference it; per-store fail-soft keeps a
    #     partial outage (e.g. a locked edges.db) from aborting the whole invalidation.


def _restore_graph_state(memory_dir: Path, rec: dict,
                         db_dir: Optional[str] = None) -> dict:
    """Replay archive graph_snapshot with endpoint revalidation.

    Only restore an edge/weight/chain link when both endpoint node files still
    exist live, and never overwrite a fresher live edge/weight already present.
    Rejected entries stay in the archive snapshot and are reported in `skipped`.
    """
    snap = rec.get("graph_snapshot") or {}
    out: dict = {"edges_db": None, "edge_weights": None, "chains": None,
                 "skipped": []}
    nodes_dir = memory_dir / "nodes"
    try:
        live = {p.name for p in nodes_dir.glob("*.md")}
    except OSError:
        live = set()

    def _fname(x: str) -> str:
        s = str(x)
        return s if s.endswith(".md") else f"{s}.md"

    edb = snap.get("edges_db") or {}
    rows = edb.get("edges") or []
    node_row = edb.get("node_row")
    if rows or node_row:
        try:
            from . import web_store as _ws
            target = db_dir
            if target is None:
                stored = snap.get("db_dir")
                if stored and Path(str(stored)).is_dir():
                    target = str(stored)
            conn = _ws.connect(target)
            try:
                conn.row_factory = sqlite3.Row
                restored = skipped = 0
                for row in rows:
                    cols = list(row.keys())
                    if not cols:
                        continue
                    src = row.get("src_node", "")
                    dst = row.get("dst_node", "")
                    if _fname(src) not in live or _fname(dst) not in live:
                        skipped += 1
                        out["skipped"].append({
                            "store": "edges_db", "src": src, "dst": dst,
                            "ref_kind": row.get("ref_kind"),
                            "reason": "dangling_endpoint",
                        })
                        continue
                    existing = conn.execute(
                        "SELECT 1 FROM edges WHERE src_node=? AND dst_node=? "
                        "AND ref_kind=?",
                        (src, dst, row.get("ref_kind")),
                    ).fetchone()
                    if existing is not None:
                        skipped += 1
                        out["skipped"].append({
                            "store": "edges_db", "src": src, "dst": dst,
                            "ref_kind": row.get("ref_kind"),
                            "reason": "existing_edge_preserved",
                        })
                        continue
                    conn.execute(
                        f"INSERT OR IGNORE INTO edges ({', '.join(cols)}) "
                        f"VALUES ({', '.join('?' for _ in cols)})",
                        tuple(row[c] for c in cols),
                    )
                    restored += 1
                if node_row:
                    cols = list(node_row.keys())
                    conn.execute(
                        f"INSERT OR IGNORE INTO nodes ({', '.join(cols)}) "
                        f"VALUES ({', '.join('?' for _ in cols)})",
                        tuple(node_row[c] for c in cols),
                    )
                conn.commit()
                out["edges_db"] = {"restored": restored, "skipped": skipped,
                                   "node_row": bool(node_row)}
            finally:
                conn.close()
        except Exception as e:
            out["edges_db"] = {"error": str(e)}
    ew_snap = snap.get("edge_weights") or {}
    if ew_snap:
        try:
            from . import bio as _bio
            cur = _bio._load_edge_weights(memory_dir)
            added = skipped = 0
            for key, val in ew_snap.items():
                parts = key.split("::")
                if len(parts) != 2 or _fname(parts[0]) not in live or _fname(parts[1]) not in live:
                    skipped += 1
                    out["skipped"].append({
                        "store": "edge_weights", "key": key,
                        "reason": "dangling_endpoint"})
                    continue
                if key in cur:
                    skipped += 1
                    out["skipped"].append({
                        "store": "edge_weights", "key": key,
                        "reason": "existing_edge_preserved"})
                    continue
                cur[key] = val
                added += 1
            if added:
                _bio._save_edge_weights(memory_dir, cur)
            out["edge_weights"] = {"restored": added, "skipped": skipped}
        except Exception as e:
            out["edge_weights"] = {"error": str(e)}
    chains_snap = snap.get("chains") or {}
    if chains_snap:
        try:
            from . import chain as _chain
            chains_dir = memory_dir / "chains"
            touched = members_added = edges_added = 0
            for cname, sdata in chains_snap.items():
                try:
                    data = _chain.load_chain(chains_dir, cname)
                except Exception:
                    data = {"name": cname, "members": [], "edges": []}
                changed = False
                members = data.get("members") or []
                have_addrs = {str(m.get("addr")) for m in members
                              if isinstance(m, dict) and m.get("addr")}
                for m in sdata.get("members") or []:
                    if not isinstance(m, dict):
                        continue
                    mf = str(m.get("file") or "").split("/")[-1]
                    if mf and _fname(mf) not in live:
                        out["skipped"].append({
                            "store": "chains", "chain": cname,
                            "member": m.get("addr") or mf,
                            "reason": "dangling_member"})
                        continue
                    if str(m.get("addr")) not in have_addrs:
                        members.append(m)
                        if m.get("addr"):
                            have_addrs.add(str(m["addr"]))
                        members_added += 1
                        changed = True
                data["members"] = members
                valid_addrs = set()
                for m in members:
                    if not isinstance(m, dict) or not m.get("addr"):
                        continue
                    mf = str(m.get("file") or "").split("/")[-1]
                    if mf and _fname(mf) in live:
                        valid_addrs.add(str(m["addr"]))
                edges = data.get("edges") or []
                existing_keys = {
                    (e.get("from"), e.get("to"), e.get("label"))
                    for e in edges if isinstance(e, dict)
                }
                for e in sdata.get("edges") or []:
                    if not isinstance(e, dict):
                        continue
                    frm, to = str(e.get("from")), str(e.get("to"))
                    if frm not in valid_addrs or to not in valid_addrs:
                        out["skipped"].append({
                            "store": "chains", "chain": cname,
                            "from": frm, "to": to,
                            "reason": "dangling_endpoint"})
                        continue
                    ek = (e.get("from"), e.get("to"), e.get("label"))
                    if ek in existing_keys:
                        out["skipped"].append({
                            "store": "chains", "chain": cname,
                            "from": frm, "to": to,
                            "reason": "existing_edge_preserved"})
                        continue
                    edges.append(e)
                    existing_keys.add(ek)
                    edges_added += 1
                    changed = True
                data["edges"] = edges
                if changed:
                    _chain.save_chain(chains_dir, cname, data)
                    touched += 1
            out["chains"] = {"chains_touched": touched,
                             "members_restored": members_added,
                             "edges_restored": edges_added,
                             "skipped": sum(1 for x in out["skipped"]
                                            if x.get("store") == "chains")}
        except Exception as e:
            out["chains"] = {"error": str(e)}
    return out


def restore_node(memory_dir: Path, node_id: str,
                 db_dir: Optional[str] = None,
                 rollback_date: Optional[str] = None,
                 archive_version: Optional[int] = None) -> dict:
    """FEAT-2026-06-07 P3a — un-forget a superseded node from its archive.

    Default restore is RECORD PRESERVATION: recreates the node with its closed
    historical validity interval, un-tombstones its vector entry, restores the
    still-valid archived graph edges (endpoint-revalidated), stamps restore_ts,
    logs a restore event. It does NOT make the old claim current again.

    Passing an explicit ISO `rollback_date` authorizes a NEW effective validity
    interval starting on that date (valid_to null) for the restored live node,
    while the archive keeps the original closed historical interval. The
    original confidence/frontmatter fields are preserved in both modes.
    """
    archive = memory_dir / "archive"
    nodes = memory_dir / "nodes"
    stem = node_id[:-3] if node_id.endswith(".md") else node_id
    canonical = archive / f"{stem}.superseded.json"
    fp = None
    if archive_version is not None:
        try:
            want_v = int(archive_version)
        except (TypeError, ValueError):
            return {"restored": False, "node": node_id,
                    "error": f"invalid archive_version: {archive_version!r}"}
        if canonical.exists():
            try:
                crec = json.loads(canonical.read_text(encoding="utf-8"))
                if int(crec.get("archive_version", -1)) == want_v:
                    fp = canonical
            except Exception:
                pass
        if fp is None:
            hp = archive / f"{stem}.{want_v}.superseded.json"
            if hp.exists():
                fp = hp
        if fp is None:
            return {"restored": False, "node": node_id,
                    "error": f"no superseded archive version {want_v} for {node_id}"}
    else:
        fp = canonical
        if not fp.exists():
            cands = list(archive.glob(f"*{stem}*.superseded.json"))
            if len(cands) == 1:
                fp = cands[0]
            elif len(cands) > 1:
                def _vkey(p: Path):
                    try:
                        return int(json.loads(
                            p.read_text(encoding="utf-8")).get("archive_version", 0))
                    except Exception:
                        return 0
                fp = max(cands, key=_vkey)
            else:
                return {"restored": False, "node": node_id,
                        "error": f"no unique superseded archive for {node_id}"}

    rec = json.loads(fp.read_text(encoding="utf-8"))
    if rec.get("restore_ts"):
        return {"restored": False, "node": node_id,
                "skipped": f"already restored at {rec['restore_ts']}"}

    from . import temporal as _temporal
    rb = None
    if rollback_date is not None:
        rb_d = _temporal.parse_date(str(rollback_date))
        if rb_d is None:
            return {"restored": False, "node": node_id,
                    "error": f"invalid rollback_date: {rollback_date!r}"}
        rb = rb_d.isoformat()

    name = rec["original_name"]
    nodes.mkdir(parents=True, exist_ok=True)
    out_path = nodes / f"{name}.md"
    if rb is not None:
        base_text = (rec.get("restore_text") if rec.get("restore_text") is not None
                     else rec.get("original_text"))
        if base_text is not None:
            out_path.write_text(base_text, encoding="utf-8")
        else:
            out_path.write_text(
                _fm.serialize(rec["frontmatter_at_halt"], rec["frontmatter_order"],
                              rec["body"]), encoding="utf-8")
        try:
            _temporal.set_valid(memory_dir, f"{name}.md", rb, "null")
        except Exception:
            pass
        # Time-specific rollback: close the live successor on the same approved
        # date so old/new do not remain simultaneously current afterward.
        sup = rec.get("superseded_by")
        if sup:
            sup_fname = str(sup) if str(sup).endswith(".md") else f"{sup}.md"
            sup_path = nodes / sup_fname
            if sup_path.exists():
                try:
                    cur_vt = _temporal.parse_date(
                        str(_temporal.show(memory_dir, sup_fname).get("valid_to") or ""))
                    if cur_vt is None or cur_vt > rb_d:
                        _temporal.set_valid(memory_dir, sup_fname, None, rb)
                except Exception:
                    pass
    elif rec.get("original_text") is not None:
        # Default record restoration: closed historical interval preserved.
        out_path.write_text(rec["original_text"], encoding="utf-8")
    elif rec.get("restore_text") is not None:
        out_path.write_text(rec["restore_text"], encoding="utf-8")
    else:
        out_path.write_text(
            _fm.serialize(rec["frontmatter_at_halt"], rec["frontmatter_order"],
                          rec["body"]), encoding="utf-8")

    # Un-tombstone the vector entry so recall re-admits the restored node.
    vec_stat: dict = {}
    try:
        from . import vector as _vec
        vec_stat = _vec.untombstone_node(memory_dir, f"{name}.md")
    except Exception as e:
        vec_stat = {"error": str(e)}

    graph_stat = _restore_graph_state(memory_dir, rec, db_dir=db_dir)
    if graph_stat.get("skipped"):
        rec["restore_skipped_graph"] = graph_stat["skipped"]

    rec["restore_ts"] = _now_iso()
    if rb is not None:
        rec["rollback_date"] = rb
    fp.write_text(json.dumps(rec, indent=2) + "\n", encoding="utf-8")

    ev = {"event": "restore", "node": name, "address": rec.get("node_id")}
    if rb is not None:
        ev["rollback_date"] = rb
    _log_event(memory_dir, ev)
    _append_forgotten_log(memory_dir, f"{name}.md", "restore")
    return {"restored": True, "node": f"{name}.md",
            "file": f"nodes/{name}.md", "vector": vec_stat,
            "rollback_date": rb,
            "edges_db": graph_stat.get("edges_db"),
            "edge_weights": graph_stat.get("edge_weights"),
            "chains": graph_stat.get("chains"),
            "skipped_graph": graph_stat.get("skipped") or []}


def detect_wrong_deletion(memory_dir: Path, new_node_id: str) -> dict:
    """FEAT-2026-06-07 P3a — self-healing watch: auto-restore a wrongly-deleted node.

    What: on a fresh write, if its subject (frontmatter name) matches a superseded node whose
          superseder (superseded_by) is now itself absent — i.e. the claim that justified the
          deletion is gone or the original claim is being re-asserted — call restore_node and
          mark it auto-restored. Returns {restored: [...], checked: int}.
    Why:  Q4 — auto-deletion is acceptable *only because it is reversible*. This closes the
          loop: a deletion that turns out wrong (the belief is re-asserted, or its superseder
          vanished) is undone automatically rather than waiting for an operator.
    """
    archive = memory_dir / "archive"
    nodes = memory_dir / "nodes"
    restored: list[str] = []
    checked = 0
    if not archive.exists():
        return {"restored": restored, "checked": checked}

    new_name = new_node_id[:-3] if new_node_id.endswith(".md") else new_node_id
    new_path = nodes / f"{new_name}.md"
    new_subject = ""
    new_body = ""
    if new_path.exists():
        parsed, new_body = _fm.parse(new_path.read_text(encoding="utf-8"))
        if parsed is not None:
            new_subject = str(parsed[0].get("name", "")).strip().lower()

    def _tokens(text: str) -> set[str]:
        return set(re.findall(r"[a-z0-9_]+", (text or "").lower()))

    new_tokens = _tokens(new_body)
    for fp in sorted(archive.glob("*.superseded.json")):
        rec = json.loads(fp.read_text(encoding="utf-8"))
        if rec.get("restore_ts"):
            continue  # already restored
        checked += 1
        arc_subject = str(
            rec.get("frontmatter_at_halt", {}).get("name", "")).strip().lower()
        superseded_by = rec.get("superseded_by")
        sup_name = (superseded_by[:-3] if isinstance(superseded_by, str)
                    and superseded_by.endswith(".md") else superseded_by)
        # Wrong deletion if: (a) the original claim itself is re-asserted by the
        # new write (same subject AND closer to archived old claim than current
        # superseder — not merely same subject), or (b) the superseder vanished.
        reasserted = False
        if bool(new_subject) and new_subject == arc_subject and new_tokens:
            old_tokens = _tokens(str(rec.get("body") or ""))
            old_overlap = len(new_tokens & old_tokens)
            if old_overlap > 0:
                sup_overlap = 0
                sup_path = nodes / f"{sup_name}.md" if sup_name else None
                if sup_path and sup_path.exists():
                    parsed_sup, sup_body = _fm.parse(
                        sup_path.read_text(encoding="utf-8"))
                    sup_overlap = len(new_tokens & _tokens(sup_body))
                reasserted = old_overlap > sup_overlap
        superseder_gone = (
            sup_name is not None and not (nodes / f"{sup_name}.md").exists())
        if reasserted or superseder_gone:
            res = restore_node(memory_dir, rec["original_name"])
            if res.get("restored"):
                restored.append(rec["original_name"])
    return {"restored": restored, "checked": checked}


# --------------------------------------------------------------------------
# [Asthenosphere] samia.core.ia
# Author:     code_warrior
# Project:    Asthenosphere — STAM/TIDE
# Version:    1.0.0
# Phase:      Carved from memory_ia.py — §1.1/§1.3 IA primitives, then
#             FEAT-2026-06-07 P0 (forget cascade) + P3a/P3b (restorable
#             supersede/restore/detect) + FEAT-2026-06-10 P1 (freeze fact-extract
#             enqueue, gated + fail-OPEN + ADDITIVE).
# Layer:      core library (runtime primitives the daemon's ia_consolidation drives)
# Role:       IA runtime primitives: compress, freeze, thaw, merge, step_up
# Stability:  stable -- API parameterized on memory_dir; CLI-output-compatible
#             with pre-refactor memory_ia.py (design doc §8.1).
# ErrorModel: compress/freeze/thaw/inspect/step_up/merge sys.exit on bad input
#             (CLI primitives). Pool.save is atomic (pid-temp + os.replace).
#             forget_node is fail-SOFT per store (each store's error captured,
#             never blocks the rest); freeze's fact-extract enqueue is fail-OPEN.
#             restore_node / detect_wrong_deletion return status dicts, no raise.
# Depends:    hashlib, json, re, sys, dataclasses, datetime, pathlib, os (stdlib);
#             samia.core.frontmatter. LAZY: web_store, bio, chain, vector
#             (cascade); fact_extractor (freeze enqueue, fail-open).
# Exposes:    Pool, segment_body, segment_hash, compress_body, decompress_body,
#             compress, freeze, thaw, inspect, step_up, pool_stats, merge,
#             forget_node, restore_node, detect_wrong_deletion.
# Lines:      ~760
# Updated:    2026-06-14
# Status:     active
# --------------------------------------------------------------------------
