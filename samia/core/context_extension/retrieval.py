"""samia.core.context_extension.retrieval — the chainogram retrieval family.

Layer 1 (Owns / Depends):
    Owns:    the sparse chain-level retrieval primitives — chainogram_retrieve (the
             budget-bounded base scorer + read-seam hook), chainogram_retrieve_bridged
             (entity-bridge augmentation), chainogram_retrieve_hybrid (union, no rerank),
             chainogram_retrieve_reranked (cross-encoder rerank), and
             chainogram_retrieve_contextual (contextual-seed index).
    Depends: .config (the aliased _bio/_ct/_ei/_vic/_vi, the _vi_* shims, _nodes_dir /
             _chains_dir / _node_text, the _is_atom_chain classifier, the lazy reranker
             _get_reranker + _RERANKER_NAME, the budget defaults); .temporal
             (temporal_weight_enabled + _apply_temporal_envelope); .readseam
             (_resolve_read_seam_top_n + _query_failure_associations); lazily
             samia.core.semantic_recall (function-local in chainogram_retrieve to break
             the context_extension<->semantic_recall cycle).

Layer 2 (What / Why):
    What: turns a query into a budget-packed node set — base retrieval scores chains by
          (relevance + Hebbian density [+ optional temporal envelope]), packs members
          under the token budget, and optionally surfaces failure associations; the
          variants layer entity bridges / hybrid union / cross-encoder rerank / a
          contextual seed index on top.
    Why:  PATCH SEAM — chainogram_retrieve is a mock.patch.object(cx, "chainogram_retrieve")
          target (test_semantic_recall_p2 mocks it on the facade to hermetically drive
          mcp_server.memory_chainogram_retrieve; mcp_server + semantic_recall reach it
          through `from .. import context_extension as _cx`, so the patch lands). The
          bridged + contextual variants therefore reach chainogram_retrieve THROUGH the
          package facade (function-local `from .. import context_extension as _pkg`) so a
          package-level patch rebinds what they run, mirroring the merge_consumer exemplar.
"""

from __future__ import annotations

# Single-owned deps + helpers, reached THROUGH the config leaf. The temporal envelope +
# the read-seam are sibling arms, imported by name (acyclic: config <- {temporal, readseam}
# <- retrieval).
from .config import (
    DEFAULT_BUDGET_TOKENS,
    _RERANKER_NAME,
    _bio,
    _chains_dir,
    _ct,
    _ei,
    _get_reranker,
    _is_atom_chain,
    _node_text,
    _nodes_dir,
    _vi,
    _vi_manifest,
    _vi_query,
    _vic,
)
from .readseam import _query_failure_associations, _resolve_read_seam_top_n
from .temporal import _apply_temporal_envelope, temporal_weight_enabled

# FEAT-2026-06-21 temporal-lookup TRIM (§ temporal-recall benchmark). A precise "when /
# what-year" question answers at ONE node, but the default chain packing surfaces up to
# max_chains whole episodes (many candidate dates) and the reader picks a distractor —
# the measured cat2 dilution. For DETECTED temporal-lookup queries (gated by
# ASTHENOS_TEMPORAL_TRIM; default OFF => byte-identical) pack best-node-FIRST with a
# per-chain member cap (drop the within-chain distractor dates, keep the representative
# gold node) plus an optional chain-count cut. Every knob is env-tunable so the
# evid_hit / cloud-acc sweep picks the recall-safe operating point without code edits.
import re as _re_tl

_TEMPORAL_LOOKUP_RE = _re_tl.compile(
    r"\b(when|what\s+year|which\s+year|what\s+month|which\s+month|what\s+date|"
    r"which\s+date|what\s+day|how\s+long\s+ago|how\s+many\s+(?:years|months|weeks|days))\b",
    _re_tl.IGNORECASE,
)


def _looks_temporal_lookup(query: str) -> bool:
    """True for precise 'when / what-year' single-fact temporal lookups (the TRIM target)."""
    try:
        return bool(_TEMPORAL_LOOKUP_RE.search(query or ""))
    except Exception:
        return False


# ---------------------------------------------------------------------------
# Primitive A — Sparse engram retrieval
# ---------------------------------------------------------------------------


# CoactSurface edge_weights READ cache (FEAT-2026-06-21 hardening). _bio._load_edge_weights
# was a fresh ~6.8MB json.loads on EVERY recall (~45ms, red-team 2026-06-21). This caches the
# read-only recall load keyed on the file MTIME, so a heal that rewrites edge_weights.json
# invalidates it automatically. Single-entry (latest mtime only). The hebbian WRITE path is
# untouched — this is a read-side cache exclusive to the coact lane.
_COACT_EW_CACHE: dict = {}


def _coact_edge_weights(memory_dir):
    """mtime-cached read of the recall-graph edge weights (read-only coact path)."""
    try:
        fp = _bio._bio_paths(memory_dir)["edge_weights"]
        mt = fp.stat().st_mtime
    except Exception:
        try:
            return _bio._load_edge_weights(memory_dir)
        except Exception:
            return {}
    key = (str(fp), mt)
    if key not in _COACT_EW_CACHE:
        _COACT_EW_CACHE.clear()
        try:
            _COACT_EW_CACHE[key] = _bio._load_edge_weights(memory_dir)
        except Exception:
            _COACT_EW_CACHE[key] = {}
    return _COACT_EW_CACHE[key]


def chainogram_retrieve(memory_dir, query: str,
                        budget_tokens: int = DEFAULT_BUDGET_TOKENS,
                        max_chains: int = 8,
                        include_singletons: bool = False,
                        _vi_module=None,
                        include_failure_associations: bool = False,
                        failure_top_n: int | None = None,
                        _web_db_dir: str | None = None) -> dict:
    """Sparse chain-level retrieval bounded by a token budget."""
    vi = _vi_module if _vi_module is not None else _vi
    manifest_path = _vi_manifest(vi, memory_dir)
    if not manifest_path.exists():
        return {"error": f"no vector index at {manifest_path}"}

    nodes_dir = _nodes_dir(memory_dir)
    chains_dir = _chains_dir(memory_dir)

    # FEAT-2026-06-10 Q4a — semantic-arm chain SELECTION skip. When the semantic arm is
    # on, atom mini-chains (fx_-prefixed ids, or chains whose first member resolves to a
    # type:semantic node) are EXCLUDED from candidate selection (loop below): the atom
    # population is served by the peer semantic arm and the two populations meet in the
    # composer (semantic_recall.recall), not inside this episodic arm. Resolved ONCE here,
    # gated by the flag so the unflagged path never even resolves a type — flag off =>
    # byte-identical to today's selection. Lazy import dodges the context_extension<->
    # semantic_recall cycle. RELATIVE-IMPORT REWRITE: monolith's `from . import
    # semantic_recall` → `from ..`.
    _semantic_arm_on = False
    try:
        from .. import semantic_recall as _sr
        _semantic_arm_on = _sr.semantic_arm_enabled()
    except Exception:
        _semantic_arm_on = False
    # FEAT-2026-06-21 episodic-lane OVERFETCH knob (INERT by default — see finding). The
    # loop below EXCLUDES atom chains when the arm is on; on an atom-saturated store (live
    # ~99% atom chains) a top-24 query returns all atoms -> 0 episodic chains survive and
    # the episodic lane goes dark. A naive overfetch (mirroring atom_retrieve's 8*k,
    # semantic_recall.py:262) does NOT fix it live: the non-atom episodic nodes rank ~510+
    # at cosine ~0.16 (atoms dominate the top), so a USEFUL overfetch (~500+) is both deep
    # AND costly — _bio._addr_for_node is O(chains) PER hit, so 8x top_k = 8x that scan for
    # zero episodic gain. So this defaults to 1 (top_k=24, byte-identical to before). A real
    # un-starve needs exclude-at-QUERY + a faster node->chain index + a live eval harness to
    # prove it helps (the episodic content is largely redundant with the atoms derived from
    # it) — NOT shipped. The env knob stays as an opt-in lever for that future validated work.
    import os as _os_of
    _top_k = 24
    if _semantic_arm_on:
        try:
            _of = max(1, int(_os_of.environ.get("ASTHENOS_EPISODIC_OVERFETCH", "1")))
        except (TypeError, ValueError):
            _of = 1
        _top_k = 24 * _of
    hits = _vi_query(vi, memory_dir, query, top_k=_top_k)
    # ChainScoreAccum — What: fold per-node vector hits up to their owning CHAIN, summing
    #     S_c and tracking each chain's best (highest-cosine) representative node.
    chain_scores: dict[str, dict] = {}
    for h in hits:
        ca = _bio._addr_for_node(memory_dir, h["node"])
        if not ca:
            continue
        chain_name, addr = ca
        if _semantic_arm_on and _is_atom_chain(memory_dir, chain_name):
            continue
        info = chain_scores.setdefault(chain_name, {
            "score": 0.0, "best_node": h["node"], "best_score": 0.0,
            "addrs": set(),
        })
        info["score"] += float(h["score"])
        info["addrs"].add(addr)
        if h["score"] > info["best_score"]:
            info["best_score"] = float(h["score"])
            info["best_node"] = h["node"]
    # ChainScoreAccum — Why: retrieval is CHAIN-level (an episode is a chain, not a lone
    #     node), so node cosines aggregate into a single chain cue; best_node is the
    #     representative the temporal envelope reads at (need/dist evaluate at best_node(c)).

    # Hebbian density boost. After this loop info["score"] = S_c + 0.05·H_c — the
    # raw additive base cue (S_c summed at :434, H_c counted here). This is the
    # byte-identical baseline; the temporal block below ONLY runs flagged-on.
    for cname in chain_scores:
        try:
            chain = _ct.load_chain(chains_dir, cname)
        except (SystemExit, FileNotFoundError):
            continue
        edges = chain.get("edges") or []
        hebb = sum(1 for e in edges if e.get("label") == "hebbian")
        chain_scores[cname]["score"] += 0.05 * hebb

    # Temporal-recall envelope (FEAT-2026-06-11 P1, §2). Flagged-off this whole
    # block is skipped, so info["score"] stays the raw S_c + 0.05·H_c above and the
    # sort is byte-identical to today (§2.6). Flagged-on, each term whose weight
    # clears ε (§16.2-Q5 compute-skip) is accumulated, pool min-max normalized, and
    # folded into score(c) = (S + 0.05·H + γ·TĈ)·(1 + λN·N̂ + λK·K̂ + λD·D̂). In P1
    # every weight defaults to 0.0 and every hook returns 0.0, so even flagged-on
    # the score is unchanged — the scaffold is a provable no-op until calibration.
    # The flag reader + the fold live in the temporal sibling arm.
    if temporal_weight_enabled():
        _apply_temporal_envelope(memory_dir, chain_scores, hits)

    ordered = sorted(chain_scores.items(), key=lambda kv: -kv[1]["score"])

    # Temporal-lookup TRIM (FEAT-2026-06-21, gated). For a detected precise "when / year"
    # query, optionally cut the chain count and pack best-node-first with a per-chain
    # member cap to drop the within-chain distractor dates. Flag-off => trim_active False
    # => eff_max_chains == max_chains and full member packing == byte-identical to today.
    import os as _os_tl
    _trim_on = _os_tl.environ.get("ASTHENOS_TEMPORAL_TRIM", "0") not in ("0", "", "false", "False")
    trim_active = _trim_on and _looks_temporal_lookup(query)
    if trim_active:
        eff_max_chains = int(_os_tl.environ.get("ASTHENOS_TEMPORAL_TRIM_MAXCHAINS", str(max_chains)))
        _npc = int(_os_tl.environ.get("ASTHENOS_TEMPORAL_TRIM_NPC", "1"))
        trim_nodes_per_chain = _npc if _npc > 0 else None
    else:
        eff_max_chains = max_chains
        trim_nodes_per_chain = None
    ordered = ordered[:eff_max_chains]

    loaded_nodes: list[dict] = []
    skipped: list[dict] = []
    spent = 0
    seen_files: set[str] = set()
    chosen_chains: list[str] = []

    # CoactSurface budget reserve (FEAT-2026-06-21, HARDENED). The original hardcoded 0.7
    # reserve stranded ~30% of budget on the ~88% of recalls whose loaded set has NO genuine
    # neighbor (red-team 2026-06-21). The reserve is now env-tunable and DEFAULTS TO 0.0 — the
    # coact lane uses only genuinely-leftover budget, so there is no stranding; an operator who
    # wants guaranteed coact room can set ASTHENOS_COACT_RESERVE_FRAC (clamped [0,0.5]).
    # Flag-off -> chain_budget == budget_tokens -> byte-identical to the prior behavior.
    import os as _os_cb
    _coact_on = _os_cb.environ.get("ASTHENOS_COACT_SURFACE", "0") not in ("0", "", "false", "False")
    _reserve_frac = 0.0
    if _coact_on:
        try:
            _reserve_frac = min(0.5, max(0.0, float(_os_cb.environ.get("ASTHENOS_COACT_RESERVE_FRAC", "0.0"))))
        except (TypeError, ValueError):
            _reserve_frac = 0.0
    chain_budget = budget_tokens - int(budget_tokens * _reserve_frac) if _coact_on else budget_tokens

    # SingletonPack — What: optionally pack the chain-less top hits (no chain address)
    #     into the budget first, highest-cosine first.
    n_singletons = 0
    if include_singletons:
        for h in sorted(hits, key=lambda x: -float(x["score"])):
            if _bio._addr_for_node(memory_dir, h["node"]):
                continue
            fname = h["node"]
            if fname in seen_files:
                continue
            seen_files.add(fname)
            p = nodes_dir / fname
            if not p.suffix:
                p = p.with_suffix(".md")
            if not p.exists():
                continue
            tok, _ = _node_text(p)
            entry = {"node": p.name, "tokens": tok,
                     "chain": "<singleton>", "addr": None,
                     "score": float(h["score"])}
            if spent + tok <= chain_budget:
                loaded_nodes.append(entry)
                spent += tok
                n_singletons += 1
            else:
                skipped.append(entry)
    # SingletonPack — Why: a strong hit on a node that belongs to no chain would otherwise
    #     be invisible to a chain-only loader; this surfaces it, but only when the caller
    #     opts in (default off keeps the result chain-pure).

    # ChainMemberPack — What: walk the top-ranked chains in order, dereference each member
    #     file once (dedup via seen_files), and pack it until the token budget is spent.
    for cname, info in ordered:
        try:
            chain = _ct.load_chain(chains_dir, cname)
        except (SystemExit, FileNotFoundError):
            continue
        chosen_chains.append(cname)
        members = chain.get("members") or []
        if trim_active:
            # best-node-FIRST: lead with the chain's representative (the highest-cosine node
            # the temporal envelope scored at), then cap members-per-chain so the within-chain
            # distractor dates drop while the gold representative survives. best_node may be a
            # bare id or a nodes/-relative path -> compare basenames; no match -> stable order
            # (graceful: packs the chain's first member instead of failing).
            _best = info.get("best_node") or ""
            _best_base = (_best[:-3] if _best.endswith(".md") else _best).split("/")[-1]

            def _is_best(m):
                f = m.get("file") if isinstance(m, dict) else None
                if not f:
                    return False
                fb = (f[:-3] if f.endswith(".md") else f).split("/")[-1]
                return fb == _best_base

            members = sorted(members, key=lambda m: 0 if _is_best(m) else 1)
            if trim_nodes_per_chain is not None:
                members = members[:trim_nodes_per_chain]
        for m in members:
            f = m.get("file") if isinstance(m, dict) else None
            if not f or f in seen_files:
                continue
            seen_files.add(f)
            p = memory_dir / f if f.startswith("nodes/") else nodes_dir / f
            if not p.suffix:
                p = p.with_suffix(".md")
            if not p.exists():
                continue
            tok, _ = _node_text(p)
            entry = {"node": p.name, "tokens": tok, "chain": cname,
                     "addr": m.get("addr"), "score": info["best_score"]}
            if spent + tok <= chain_budget:
                loaded_nodes.append(entry)
                spent += tok
            else:
                skipped.append(entry)
    # ChainMemberPack — Why: an episode is served whole-chain-at-a-time so co-occurring
    #     context arrives together; a member that overflows the budget is recorded in
    #     skipped (not silently dropped) so the caller can see what the budget cut.

    # CoactSurface (FEAT-2026-06-21) — What: after the semantic chains pack the budget,
    #     surface the strongest co-activated NEIGHBORS of the already-loaded nodes that no
    #     chain brought in (highest summed edge_weights count_genuine first), within the
    #     remaining budget. Why: chain selection mirrors the semantic structure on a single
    #     store, so the Hebbian heal reinforces the top chain but never REORDERS it — a
    #     strongly-healed cross-chain/turn->fact edge was invisible to recall. This node-level
    #     lane is the path through which the heal CHANGES what loads. Gated default-OFF (env
    #     ASTHENOS_COACT_SURFACE), budget-bounded, fail-soft (flag-off == byte-identical).
    n_coact = 0
    import os as _os
    if (_os.environ.get("ASTHENOS_COACT_SURFACE", "0") not in ("0", "", "false", "False")
            and spent < budget_tokens):
        # cap n_coact (env-tunable, default 2) so one genuine hub (e.g. full_aud, 114
        # genuine neighbors) cannot fill the whole leftover band with popularity-ranked
        # neighbors (red-team flooding concern). Mass has NO query-relevance gate, so a
        # tight cap is the bound.
        try:
            _coact_max = max(1, int(_os.environ.get("ASTHENOS_COACT_MAX", "2")))
        except (TypeError, ValueError):
            _coact_max = 2
        ew = _coact_edge_weights(memory_dir)   # mtime-cached (was a fresh ~6.8MB load EVERY call)
        loaded_set = {e["node"] for e in loaded_nodes}
        mass: dict[str, float] = {}
        for key, val in (ew.items() if isinstance(ew, dict) else []):
            parts = str(key).split("::")
            if len(parts) != 2:
                continue
            a, b = parts
            w = float(val.get("count_genuine", val.get("w", 0.0))) if isinstance(val, dict) else 0.0
            if w <= 0:
                continue
            if a in loaded_set and b not in loaded_set:
                mass[b] = mass.get(b, 0.0) + w
            elif b in loaded_set and a not in loaded_set:
                mass[a] = mass.get(a, 0.0) + w
        for nm, m in sorted(mass.items(), key=lambda kv: -kv[1]):
            if spent >= budget_tokens or n_coact >= _coact_max:
                break
            fname = nm if nm.endswith(".md") else nm + ".md"
            if fname in seen_files:
                continue
            p = nodes_dir / fname
            if not p.exists():
                continue
            tok, _ = _node_text(p)
            if spent + tok > budget_tokens:
                continue
            seen_files.add(fname)
            loaded_nodes.append({"node": p.name, "tokens": tok, "chain": "<coact>",
                                 "addr": None, "score": m})
            spent += tok
            n_coact += 1

    rationale = (f"top-{len(chosen_chains)} chains by "
                 "(relevance + Hebbian density), packed under budget")
    if include_singletons:
        rationale += f"; +{n_singletons} singleton hit(s)"
    if n_coact:
        rationale += f"; +{n_coact} co-activation neighbor(s)"
    if trim_active:
        rationale += (f"; temporal-lookup trim (<= "
                      f"{trim_nodes_per_chain if trim_nodes_per_chain is not None else 'all'}"
                      f" node/chain, {eff_max_chains} chains)")

    out = {
        "loaded_chains": chosen_chains,
        "loaded_nodes": loaded_nodes,
        "skipped_nodes": skipped,
        "budget_tokens": budget_tokens,
        "spent_tokens": spent,
        "n_singletons": n_singletons,
        "rationale": rationale,
    }

    # What: optionally surface cross-chain failure/diagnosis associations from
    #   the coactivation web (read-seam).
    # Why: closes the read side of the failure-experience storm — during
    #   diagnosis, callers see prior failures that are Hebbian-associated with
    #   the loaded nodes, ranked by weight x recency. Additive-only key;
    #   existing callers ignore it via dict.get(). The read-seam lives in the
    #   readseam sibling arm.
    if include_failure_associations:
        eff_n = _resolve_read_seam_top_n(failure_top_n)
        all_loaded_names = [n["node"] for n in loaded_nodes]
        assocs = _query_failure_associations(
            memory_dir, all_loaded_names, eff_n, db_dir=_web_db_dir,
        )
        out["failure_associations"] = assocs
        if assocs:
            rationale += f"; +{len(assocs)} failure association(s) from web"
            out["rationale"] = rationale

    return out


# ---------------------------------------------------------------------------
# Primitive A.3 — Entity-bridge augmented retrieval
# ---------------------------------------------------------------------------


def chainogram_retrieve_bridged(memory_dir, query: str,
                                budget_tokens: int = DEFAULT_BUDGET_TOKENS,
                                max_chains: int = 8,
                                max_bridge_nodes: int = 8,
                                include_singletons: bool = True,
                                bridge_reserve_frac: float = 0.25) -> dict:
    bridge_reserve = int(budget_tokens * bridge_reserve_frac)
    chain_budget = budget_tokens - bridge_reserve
    # PATCH SEAM — call chainogram_retrieve THROUGH the package facade so a package-level
    # mock.patch.object(cx, "chainogram_retrieve") rebinds the attribute this variant
    # actually runs (mirrors the merge_consumer exemplar). Function-local import dodges
    # any import-time facade<->retrieval cycle.
    from .. import context_extension as _pkg
    out = _pkg.chainogram_retrieve(memory_dir, query, budget_tokens=chain_budget,
                                   max_chains=max_chains,
                                   include_singletons=include_singletons)
    if "error" in out:
        return out
    if _ei is None:
        out["bridge_nodes_added"] = 0
        out["rationale"] = (out.get("rationale", "") +
                            "; entity index unavailable")
        return out

    bridges = _ei.query_bridges(memory_dir, query,
                                max_bridge_nodes=max_bridge_nodes)
    if "error" in bridges:
        out["bridge_nodes_added"] = 0
        out["rationale"] = out.get("rationale", "") + "; " + bridges["error"]
        return out

    nodes_dir = _nodes_dir(memory_dir)
    loaded_files = {n["node"] for n in out.get("loaded_nodes") or []}
    spent = int(out.get("spent_tokens") or 0)
    n_added = 0
    for b in bridges.get("bridge_nodes") or []:
        fname = b["node"]
        if fname in loaded_files:
            continue
        p = nodes_dir / fname
        if not p.suffix:
            p = p.with_suffix(".md")
        if not p.exists():
            continue
        tok, _ = _node_text(p)
        if spent + tok > budget_tokens:
            out.setdefault("skipped_nodes", []).append({
                "node": p.name, "tokens": tok, "chain": "<bridge>",
                "addr": None, "score": float(b["score"]),
            })
            continue
        out.setdefault("loaded_nodes", []).append({
            "node": p.name, "tokens": tok, "chain": "<bridge>",
            "addr": None, "score": float(b["score"]),
            "matched_entities": b["entities"],
        })
        loaded_files.add(p.name)
        spent += tok
        n_added += 1

    out["spent_tokens"] = spent
    out["bridge_nodes_added"] = n_added
    out["matched_entities"] = bridges.get("matched_entities") or []
    out["rationale"] = (out.get("rationale", "") +
                        f"; +{n_added} entity-bridge nodes "
                        f"({len(out['matched_entities'])} entities matched)")
    return out


# ---------------------------------------------------------------------------
# Primitive A.2 — Hybrid union retrieval (no rerank)
# ---------------------------------------------------------------------------


def chainogram_retrieve_hybrid(memory_dir, query: str,
                               budget_tokens: int = DEFAULT_BUDGET_TOKENS,
                               max_chains: int = 12,
                               extra_topk: int = 12) -> dict:
    if not _vi_manifest(_vi, memory_dir).exists():
        return {"error": "no vector index — run memory_vector_index.py build"}

    nodes_dir = _nodes_dir(memory_dir)
    chains_dir = _chains_dir(memory_dir)

    hits = _vi_query(_vi, memory_dir, query, top_k=max(40, extra_topk + 24))
    chain_scores: dict[str, float] = {}
    for h in hits:
        ca = _bio._addr_for_node(memory_dir, h["node"])
        if not ca:
            continue
        chain_name, _ = ca
        chain_scores[chain_name] = chain_scores.get(chain_name, 0.0) \
            + float(h["score"])

    ordered_chains = sorted(chain_scores.items(),
                            key=lambda kv: -kv[1])[:max_chains]

    candidates: dict[str, dict] = {}
    top10_files = {h["node"] for h in hits[:10]}

    n_singletons = 0
    for h in hits:
        if _bio._addr_for_node(memory_dir, h["node"]):
            continue
        fname = h["node"]
        p = nodes_dir / fname
        if not p.suffix:
            p = p.with_suffix(".md")
        if not p.exists() or fname in candidates:
            continue
        tok, _ = _node_text(p)
        candidates[fname] = {"node": p.name, "tokens": tok,
                             "chain": "<singleton>", "addr": None,
                             "vec_score": float(h["score"]),
                             "in_top10": fname in top10_files}
        n_singletons += 1

    chosen_chain_names: list[str] = []
    for cname, cscore in ordered_chains:
        try:
            chain = _ct.load_chain(chains_dir, cname)
        except (SystemExit, FileNotFoundError):
            continue
        chosen_chain_names.append(cname)
        for m in chain.get("members") or []:
            f = m.get("file") if isinstance(m, dict) else None
            if not f or f in candidates:
                continue
            p = memory_dir / f if f.startswith("nodes/") else nodes_dir / f
            if not p.suffix:
                p = p.with_suffix(".md")
            if not p.exists():
                continue
            tok, _ = _node_text(p)
            vec_score = next((float(h["score"]) for h in hits
                              if h["node"] == p.name), 0.0)
            candidates[p.name] = {"node": p.name, "tokens": tok,
                                  "chain": cname, "addr": m.get("addr"),
                                  "vec_score": vec_score,
                                  "chain_score": cscore,
                                  "in_top10": p.name in top10_files}

    n_extra = 0
    for h in hits[:extra_topk]:
        fname = h["node"]
        if fname in candidates:
            continue
        p = nodes_dir / fname
        if not p.suffix:
            p = p.with_suffix(".md")
        if not p.exists():
            continue
        tok, _ = _node_text(p)
        candidates[fname] = {"node": p.name, "tokens": tok,
                             "chain": "<topk>", "addr": None,
                             "vec_score": float(h["score"]),
                             "in_top10": fname in top10_files}
        n_extra += 1

    # HybridBlend — What: score each candidate as 0.55·vec + 0.20·(chain_score / pool-max)
    #     + 0.15·top10, normalizing the chain term by the pool's strongest chain.
    max_chain_score = max((c.get("chain_score", 0.0)
                           for c in candidates.values()), default=1.0) or 1.0
    for c in candidates.values():
        chain_norm = c.get("chain_score", 0.0) / max_chain_score
        c["hybrid_score"] = (0.55 * c["vec_score"]
                             + 0.20 * chain_norm
                             + 0.15 * (1.0 if c["in_top10"] else 0.0))
    # HybridBlend — Why: vector relevance dominates but chain membership + being a raw
    #     top-10 hit add tie-breaking lift; normalizing chain_score keeps the three terms
    #     on a comparable scale so the fixed weights mean the same across queries.

    ordered = sorted(candidates.values(), key=lambda c: -c["hybrid_score"])

    loaded_nodes: list[dict] = []
    skipped: list[dict] = []
    spent = 0
    for c in ordered:
        entry = {"node": c["node"], "tokens": c["tokens"], "chain": c["chain"],
                 "addr": c["addr"], "score": c["hybrid_score"],
                 "vec_score": c["vec_score"]}
        if spent + c["tokens"] <= budget_tokens:
            loaded_nodes.append(entry)
            spent += c["tokens"]
        else:
            skipped.append(entry)

    return {
        "loaded_chains": chosen_chain_names,
        "loaded_nodes": loaded_nodes,
        "skipped_nodes": skipped,
        "budget_tokens": budget_tokens,
        "spent_tokens": spent,
        "n_singletons": n_singletons,
        "n_extra_topk": n_extra,
        "n_candidates": len(candidates),
        "rationale": (f"hybrid union: {len(chosen_chain_names)} chains + "
                      f"{n_singletons} singletons + {n_extra} extra top-k, "
                      "ranked by 0.55·vec + 0.20·chain + 0.15·top10"),
    }


# ---------------------------------------------------------------------------
# Primitive A.1 — Cross-encoder reranked engram retrieval
# ---------------------------------------------------------------------------


def chainogram_retrieve_reranked(memory_dir, query: str,
                                 budget_tokens: int = DEFAULT_BUDGET_TOKENS,
                                 max_chains: int = 12,
                                 candidate_pool: int = 40,
                                 include_singletons: bool = True) -> dict:
    if not _vi_manifest(_vi, memory_dir).exists():
        return {"error": "no vector index — run memory_vector_index.py build"}

    nodes_dir = _nodes_dir(memory_dir)
    chains_dir = _chains_dir(memory_dir)

    hits = _vi_query(_vi, memory_dir, query, top_k=candidate_pool)
    chain_scores: dict[str, dict] = {}
    for h in hits:
        ca = _bio._addr_for_node(memory_dir, h["node"])
        if not ca:
            continue
        chain_name, addr = ca
        info = chain_scores.setdefault(chain_name, {
            "score": 0.0, "best_score": 0.0, "addrs": set(),
        })
        info["score"] += float(h["score"])
        info["addrs"].add(addr)
        if h["score"] > info["best_score"]:
            info["best_score"] = float(h["score"])

    for cname in chain_scores:
        try:
            chain = _ct.load_chain(chains_dir, cname)
        except (SystemExit, FileNotFoundError):
            continue
        edges = chain.get("edges") or []
        chain_scores[cname]["score"] += 0.05 * sum(
            1 for e in edges if e.get("label") == "hebbian"
        )

    ordered_chains = sorted(chain_scores.items(),
                            key=lambda kv: -kv[1]["score"])[:max_chains]

    candidates: list[dict] = []
    seen_files: set[str] = set()
    n_singletons = 0
    if include_singletons:
        for h in sorted(hits, key=lambda x: -float(x["score"])):
            if _bio._addr_for_node(memory_dir, h["node"]):
                continue
            fname = h["node"]
            if fname in seen_files:
                continue
            seen_files.add(fname)
            p = nodes_dir / fname
            if not p.suffix:
                p = p.with_suffix(".md")
            if not p.exists():
                continue
            tok, body = _node_text(p)
            candidates.append({"node": p.name, "tokens": tok, "body": body,
                               "chain": "<singleton>", "addr": None,
                               "vec_score": float(h["score"])})
            n_singletons += 1

    chosen_chain_names: list[str] = []
    for cname, info in ordered_chains:
        try:
            chain = _ct.load_chain(chains_dir, cname)
        except (SystemExit, FileNotFoundError):
            continue
        chosen_chain_names.append(cname)
        for m in chain.get("members") or []:
            f = m.get("file") if isinstance(m, dict) else None
            if not f or f in seen_files:
                continue
            seen_files.add(f)
            p = memory_dir / f if f.startswith("nodes/") else nodes_dir / f
            if not p.suffix:
                p = p.with_suffix(".md")
            if not p.exists():
                continue
            tok, body = _node_text(p)
            candidates.append({"node": p.name, "tokens": tok, "body": body,
                               "chain": cname, "addr": m.get("addr"),
                               "vec_score": float(info["best_score"])})

    if not candidates:
        return {
            "loaded_chains": [], "loaded_nodes": [], "skipped_nodes": [],
            "budget_tokens": budget_tokens, "spent_tokens": 0,
            "n_singletons": 0, "n_candidates": 0,
            "rationale": "no candidates",
        }

    # CrossEncoderRerank — What: re-score every candidate by a cross-encoder over the
    #     (query, body[:2000]) pair, then re-sort by that score instead of the vector cosine.
    reranker = _get_reranker()
    pairs = [(query, c["body"][:2000]) for c in candidates]
    ce_scores = reranker.predict(pairs, show_progress_bar=False)
    for c, s in zip(candidates, ce_scores):
        c["ce_score"] = float(s)

    candidates.sort(key=lambda c: -c["ce_score"])
    # CrossEncoderRerank — Why: bi-encoder cosine is recall-cheap but imprecise; a
    #     cross-encoder reads query+body jointly and reorders the SMALL candidate pool for
    #     precision. Body is truncated to 2000 chars to bound the per-pair model cost.

    loaded_nodes: list[dict] = []
    skipped: list[dict] = []
    spent = 0
    for c in candidates:
        entry = {"node": c["node"], "tokens": c["tokens"], "chain": c["chain"],
                 "addr": c["addr"], "score": c["ce_score"],
                 "vec_score": c["vec_score"]}
        if spent + c["tokens"] <= budget_tokens:
            loaded_nodes.append(entry)
            spent += c["tokens"]
        else:
            skipped.append(entry)

    return {
        "loaded_chains": chosen_chain_names,
        "loaded_nodes": loaded_nodes,
        "skipped_nodes": skipped,
        "budget_tokens": budget_tokens,
        "spent_tokens": spent,
        "n_singletons": n_singletons,
        "n_candidates": len(candidates),
        "reranker": _RERANKER_NAME,
        "rationale": (f"cross-encoder reranked {len(candidates)} candidates "
                      f"({n_singletons} singletons + chain members from "
                      f"{len(chosen_chain_names)} chains)"),
    }


# ---------------------------------------------------------------------------
# Primitive A.4 — Contextual-seed engram retrieval
# ---------------------------------------------------------------------------


def chainogram_retrieve_contextual(memory_dir, query: str,
                                   budget_tokens: int = DEFAULT_BUDGET_TOKENS,
                                   max_chains: int = 8,
                                   include_singletons: bool = True) -> dict:
    if _vic is None:
        return {"error": "memory_vector_index_contextual unavailable"}
    if not _vi_manifest(_vic, memory_dir).exists():
        return {"error": (f"no contextual index — run "
                          f"memory_vector_index_contextual.py build")}
    # PATCH SEAM — same as bridged: reach chainogram_retrieve through the package facade so
    # a package-level patch rebinds what this variant runs.
    from .. import context_extension as _pkg
    out = _pkg.chainogram_retrieve(memory_dir, query, budget_tokens=budget_tokens,
                                   max_chains=max_chains,
                                   include_singletons=include_singletons,
                                   _vi_module=_vic)
    if "rationale" in out:
        out["rationale"] = "[contextual-seed] " + out["rationale"]
    out["seed_index"] = "contextual"
    return out


# --------------------------------------------------------------------------
# [Asthenosphere] samia.core.context_extension.retrieval
# Author:     code_warrior
# Project:    Asthenosphere — STAM/TIDE
# Version:    1.0.0
# Phase:      Phase-B modularization — the chainogram retrieval family (Primitive A +
#             A.1-A.4) carved from the monolith with ZERO behavior change.
# Layer:      core (pure library, no daemon dependency)
# Role:       the query→budget-packed-node-set primitives — base scorer + the entity-
#             bridge / hybrid-union / cross-encoder-rerank / contextual-seed variants.
# Stability:  stable — chainogram_retrieve is the public facade PATCH SEAM; the temporal
#             envelope it folds in is default-off (flag-off byte-identical to baseline).
# ErrorModel: returns {"error": ...} on a missing vector index; per-chain load failures
#             (SystemExit/FileNotFoundError) are skipped; the temporal + read-seam arms
#             are fail-soft internally.
# Depends:    .config (aliased deps + helpers + the lazy reranker + budget defaults),
#             .temporal (flag reader + envelope fold), .readseam (top-N + the query);
#             lazily samia.core.semantic_recall + the package facade (for the patch-seam
#             reach in the bridged/contextual variants).
# Exposes:    chainogram_retrieve / chainogram_retrieve_bridged /
#             chainogram_retrieve_hybrid / chainogram_retrieve_reranked /
#             chainogram_retrieve_contextual (all public, re-exported on the facade).
# Lines:      617
# Updated:    2026-06-14
# Status:     active
# --------------------------------------------------------------------------
