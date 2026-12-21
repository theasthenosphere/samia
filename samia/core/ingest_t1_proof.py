"""samia.core.ingest_t1_proof — the end-to-end T1 proof path for the ingestion spine.

Layer 1 (Owns / Depends):
    Owns:    one lawful, lightweight T1 ingestion run end-to-end:
             fetch_arxiv_record (an authenticated-API-style fetch — mocked by default so
             it runs with NO network, exactly the same shape as a live arXiv/Crossref
             call) and prove_t1_ingestion (run the fetched record through the full
             quarantine spine and assert the released SAM node carries the right tier +
             provenance). This is the proof, not a production fetcher.
    Depends: samia.core.ingest_pipeline (run_pipeline), samia.core.external_ingest /
             frontmatter (to read back + assert the released node). hashlib, pathlib
             (stdlib only — NO network in the default mocked path).

Layer 2 (What / Why):
    What: T1 is the reputable-curated tier — an arXiv record fetched over an
          authenticated API carries a per-record id (the arXiv id = source_version), a
          canonical URI (the DOI/abs URL), and TLS+auth channel identity. fetch_arxiv_
          record returns exactly that shape. prove_t1_ingestion feeds it through
          run_pipeline (fetch+screen -> content-analysis -> metadata+release), then reads
          the SAM node back and asserts: it was released (not quarantined), its
          ingest_tier is T1, and all seven provenance fields are present and consistent
          (content_hash == sha256 of the stored body).
    Why:  the scope says "prove the pipeline works end-to-end on the strongest-native-
          provenance tier first." A live network fetch is incidental — the load-bearing
          thing is that a real-shaped T1 record flows fetch -> verify -> quarantine ->
          release-with-provenance and lands in SAM at the assigned tier. The fetch is
          mocked by default so the proof is deterministic, lawful, and GPU-free; a live
          fetcher swaps in behind fetch_arxiv_record's signature without touching the
          proof.
"""

from __future__ import annotations

import hashlib
from pathlib import Path
from typing import Any, Optional

from . import frontmatter as _fm
from . import ingest_pipeline as _ip


# A small, real-shaped arXiv record used by the mocked fetch. The abstract is a short
# lawful excerpt-shaped placeholder; the metadata fields mirror what the arXiv API
# returns (id, doi, version, license).
_MOCK_ARXIV = {
    "arxiv_id": "2410.13722",
    "title": "Persistent Pre-Training Poisoning of LLMs",
    "abstract": (
        "We study whether a small fraction of poisoned tokens introduced during "
        "pre-training survives subsequent alignment. Across model scales we find a "
        "residual effect that persists through RLHF, motivating provenance controls "
        "on any corpus admitted to weight updates."
    ),
    "doi": "10.48550/arXiv.2410.13722",
    "version": "v1",
    "license": "arXiv.org perpetual, non-exclusive license",
}


def fetch_arxiv_record(arxiv_id: str = "2410.13722",
                       live: bool = False) -> dict[str, Any]:
    """Fetch one arXiv record over an authenticated-API-style channel (mocked default).

    What: returns a fetched-item dict in the exact shape the quarantine spine expects —
      the body (title + abstract), the source class/method/pipeline tiers, the provenance
      seeds (source_type=api, source_uri=the DOI/abs URL, source_version=the arXiv id),
      and the ingest_method string. With live=False (default) it returns the deterministic
      mocked record (NO network); a live fetcher swaps in behind this signature.
    Why: arXiv-over-authenticated-API is a canonical T1 source — strong native provenance
      (per-record id + DOI + TLS+auth) but not cryptographically attested (so not T0). The
      mock keeps the proof deterministic, lawful, and offline; the SHAPE is what the spine
      verifies, not the byte volume.
    """
    if live:
        # Live ALLOWLISTED fetch over the arXiv export API (HTTPS-only, content-addressed
        # raw-response fixture). Falls back to a recorded fixture on a network error so the
        # live path is reproducible offline; a policy refusal (bad host/scheme) still raises.
        from . import ingest_fetch as _fetch
        return _fetch.fetch_arxiv_abstract(arxiv_id)
    rec = dict(_MOCK_ARXIV)
    rec["arxiv_id"] = arxiv_id
    body = f"{rec['title']}\n\n{rec['abstract']}"
    return {
        # body + identity
        "name": f"arxiv_{arxiv_id.replace('.', '_')}",
        "title": rec["title"],
        "description": f"arXiv:{arxiv_id} — abstract (T1 authenticated-API ingest)",
        "body": body,
        "type_": "reference",
        "chains": ["external_ingest", "arxiv"],
        # METHOD-CAPS-TIER inputs — arXiv-via-auth-API is T1 on all three legs.
        "source_class": "T1",
        "method_tier": "T1",
        "pipeline_tier": "T1",
        # provenance seeds (tier is ASSIGNED by the pipeline's min(), not set here)
        "source_type": "api",
        "source_uri": f"https://arxiv.org/abs/{arxiv_id}",
        "source_version": arxiv_id,
        "ingest_method": "authenticated_api",
        # carried for the audit envelope
        "license": rec["license"],
        "doi": rec["doi"],
    }


def prove_t1_ingestion(memory_dir: Path,
                       quarantine_dir: Optional[Path] = None,
                       arxiv_id: str = "2410.13722") -> dict[str, Any]:
    """Run ONE T1 record through the full spine and assert it released with provenance.

    What: fetch the (mocked) arXiv record, run it through run_pipeline (the full
      fetch+screen -> content-analysis -> metadata+release spine), then read the released
      SAM node back and verify: status=released, ingest_tier=T1, all seven provenance
      fields present, and content_hash == sha256 of the stored body. Returns a proof
      report {released, tier, node, provenance, checks}.
    Why: this is the end-to-end demonstration the spine works — a real-shaped T1 record
      flows from fetch to a provenance-stamped SAM node at the correct tier, with the
      content-address tying the trust decision to the exact stored bytes. Raises
      AssertionError if any leg of the proof fails (so a CI/test run catches a regression).
    """
    item = fetch_arxiv_record(arxiv_id)
    # L6-v2 FIX-1: trusted curated fetch (allowlisted arXiv T1 channel) → declare the trusted
    # channel_tier="T1" for the curated gate policy. Gate policy is never taken from the item's
    # own fields; only this trusted fetcher grants it. The stored tier is still weakest-link T1.
    summary = _ip.run_pipeline([item], memory_dir, quarantine_dir, channel_tier="T1")

    assert summary["released"] == 1, f"expected 1 release, got {summary}"
    res = summary["results"][0]
    assert res["status"] == "released", f"item was not released: {res}"
    assert res["tier"] == "T1", f"expected T1, got {res['tier']}"

    node_name = res["node"]
    node_path = Path(memory_dir) / "nodes" / node_name
    assert node_path.exists(), f"released node missing on disk: {node_path}"
    fm, _order, body = _fm.read_node(node_path)

    checks: dict[str, Any] = {}
    for field in _fm.PROVENANCE_FIELDS:
        checks[field] = fm.get(field)
        assert fm.get(field) not in (None, ""), \
            f"released node missing provenance field {field!r}: {fm}"
    assert fm["ingest_tier"] == "T1", f"node ingest_tier != T1: {fm['ingest_tier']}"
    assert fm["source_type"] == "api", f"node source_type != api: {fm['source_type']}"
    # source_version is coerced to str on read (frontmatter.parse_val types numeric-looking
    # scalars); compare against the stored str form, not the parsed scalar type.
    assert str(fm["source_version"]) == arxiv_id, \
        f"node source_version != {arxiv_id}: {fm['source_version']}"

    # Content-address proof: the stored body hashes to the recorded content_hash.
    stored_hash = hashlib.sha256(body.encode("utf-8")).hexdigest()
    assert stored_hash == fm["content_hash"], (
        f"content_hash does not match stored body: "
        f"{fm['content_hash']} != {stored_hash}")
    checks["content_hash_matches_body"] = True

    return {
        "released": True,
        "tier": "T1",
        "node": node_name,
        "provenance": {k: fm.get(k) for k in _fm.PROVENANCE_FIELDS},
        "checks": checks,
        "summary": summary,
    }


# --------------------------------------------------------------------------
# [Asthenosphere] samia.core.ingest_t1_proof
# Author:     code_warrior
# Project:    Asthenosphere — STAM/TIDE + GEODE internet ingestion
# Version:    1.0.0
# Phase:      FEAT-2026-06-18 internet-ingestion-scope v1 (first increment) — the
#             end-to-end T1 proof path: one authenticated-API (arXiv) record through
#             the full quarantine spine, released to SAM with provenance at tier T1.
# Layer:      core (pure library; mocked fetch by default — NO network, NO torch/GPU).
# Role:       prove fetch -> verify -> quarantine -> release-with-provenance works e2e.
# Stability:  v1 — fetch is mocked (live=False); deterministic + lawful. A live fetcher
#             swaps in behind fetch_arxiv_record without touching prove_t1_ingestion.
# ErrorModel: prove_t1_ingestion raises AssertionError if any proof leg fails;
#             fetch_arxiv_record(live=True) raises NotImplementedError (out of v1 scope).
# Depends:    samia.core.ingest_pipeline (run_pipeline), samia.core.frontmatter
#             (read_node + PROVENANCE_FIELDS). hashlib, pathlib (stdlib).
# Exposes:    fetch_arxiv_record, prove_t1_ingestion.
# Lines:      ~160
# Updated:    2026-06-18
# Status:     active
# --------------------------------------------------------------------------
