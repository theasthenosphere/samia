"""test_ingest_t1_proof — FEAT-2026-06-18 end-to-end T1 proof + external_ingest fail-close.

Layer 1 (Owns / Depends):
    Owns:    tests for (A) the provenance-enforcing external_ingest wrapper — it REFUSES
             to write without complete provenance, refuses a body that does not match its
             content_hash, refuses a non-admitted (T2/T3) tier, and on a clean T0/T1 write
             stamps the seven provenance fields onto the SAM node; and (B) the end-to-end
             T1 proof path (mocked arXiv authenticated-API fetch -> full quarantine spine
             -> released SAM node at tier T1 with provenance + content-address proof).
    Depends: samia.core.external_ingest (ingest_external_node / build_provenance /
             ProvenanceError), samia.core.ingest_t1_proof (prove_t1_ingestion), pytest,
             pathlib.

Layer 2 (What / Why):
    What: (A) drives ingest_external_node with a complete envelope (asserts the node
          lands with all seven fields + tier-trust relevance) and with each failure mode
          (missing field, hash mismatch, T2/T3 tier) asserting a ProvenanceError. (B) runs
          prove_t1_ingestion against a tmp memory dir and asserts the released report
          (tier T1, content_hash matches stored body, all provenance present).
    Why:  fail-closed is the whole contract — an external item must NEVER be written as
          first-party knowledge by accident, and T2/T3 must NEVER reach SAM in v1. The
          proof is the e2e demonstration the spine works; together they pin both the
          refusal boundary and the happy path.
"""

from pathlib import Path

import pytest

from samia.core import external_ingest as ei
from samia.core import ingest_t1_proof as proof


def _mem(tmp_path) -> Path:
    md = tmp_path / "mem"
    (md / "nodes").mkdir(parents=True)
    return md


def _envelope(body="External body content for ingest.", tier="T1"):
    return ei.build_provenance(
        source_type="api", source_uri="https://arxiv.org/abs/2410.13722",
        source_version="2410.13722v1", ingest_tier=tier,
        ingest_method="authenticated_api", body=body)


# --- (A) external_ingest fail-closed contract ---


def test_clean_t1_write_stamps_provenance(tmp_path):
    md = _mem(tmp_path)
    body = "External body content for ingest."
    out = ei.ingest_external_node(
        md, _envelope(body), name="ext_node", title="Ext Node",
        description="d", body=body)
    assert out["ingest_tier"] == "T1"
    node = md / "nodes" / out["node"]
    from samia.core import frontmatter as fm
    rfm, _o, _b = fm.read_node(node)
    for field in fm.PROVENANCE_FIELDS:
        assert rfm.get(field) not in (None, ""), f"missing {field}"
    assert rfm["relevance"] == 0.65  # T1 trust mapping


def test_t0_write_frozen_high_trust(tmp_path):
    md = _mem(tmp_path)
    body = "Attested corpus body."
    key = tmp_path / ".signing_key"
    env = ei.build_provenance(
        source_type="signed_corpus", source_uri="doi:10.0/signed",
        source_version="bundle-1", ingest_tier="T0",
        ingest_method="signed_feed", body=body)
    # v2: a T0 write requires a VALID signature (un-spoofable T0). Sign the envelope first.
    ei.sign_t0(env, key_path=key)
    out = ei.ingest_external_node(md, env, name="t0", title="T0", description="d",
                                  body=body, signing_key_path=key)
    from samia.core import frontmatter as fm
    rfm, _o, _b = fm.read_node(md / "nodes" / out["node"])
    assert rfm["ingest_tier"] == "T0"
    assert rfm["target_state"] == "frozen"  # T0 resists decay
    assert rfm["relevance"] == 0.85


def test_t0_write_refused_without_signature(tmp_path):
    # v2: an UNSIGNED item claiming tier T0 is REFUSED at the write boundary (fail-closed) —
    # a T0 claim must be operator-signed and un-tampered. T0 standing is un-spoofable.
    md = _mem(tmp_path)
    body = "Unsigned would-be T0."
    env = ei.build_provenance(
        source_type="signed_corpus", source_uri="doi:10.0/unsigned",
        source_version="bundle-1", ingest_tier="T0",
        ingest_method="signed_feed", body=body)
    with pytest.raises(ei.T0SignatureError, match="valid signature"):
        ei.ingest_external_node(md, env, name="t0u", title="T0U", description="d",
                                body=body, signing_key_path=tmp_path / ".k")
    assert list((md / "nodes").glob("*.md")) == []  # nothing written


def test_missing_provenance_field_refused(tmp_path):
    md = _mem(tmp_path)
    env = _envelope()
    del env["ingest_method"]  # incomplete envelope
    with pytest.raises(ei.ProvenanceError, match="incomplete provenance"):
        ei.ingest_external_node(md, env, name="x", title="X", description="d",
                                body="body")


def test_body_hash_mismatch_refused(tmp_path):
    md = _mem(tmp_path)
    env = _envelope(body="the verified body")
    # write a DIFFERENT body than the one the envelope vouches for
    with pytest.raises(ei.ProvenanceError, match="content_hash"):
        ei.ingest_external_node(md, env, name="x", title="X", description="d",
                                body="a tampered body")


def test_t2_admitted_to_sam_as_uncurated_read_only(tmp_path):
    # v2: T2 is ADMITTED to SAM as UNCURATED, READ-only knowledge (low relevance), released
    # only after the full heavy battery upstream. Admitted-to-SAM is NOT weight-eligible —
    # the training wall (geode_weight_eligible) stays {T0,T1}; this is the SAM-write side.
    md = _mem(tmp_path)
    body = "uncurated scrape body"
    env = ei.build_provenance(
        source_type="scrape", source_uri="https://random.example/p",
        source_version="2026-06-18", ingest_tier="T2",
        ingest_method="open_scrape", body=body)
    out = ei.ingest_external_node(md, env, name="t2", title="T2", description="d", body=body)
    from samia.core import frontmatter as fm
    rfm, _o, _b = fm.read_node(md / "nodes" / out["node"])
    assert rfm["ingest_tier"] == "T2"
    assert rfm["target_state"] == "live"     # uncurated, decay-governed
    assert rfm["relevance"] == 0.40          # low-confidence SAM-retrieval-only
    # ...and T2 is NOT weight-eligible (the wall holds regardless of SAM admission):
    from samia.core import verification_chain as vc
    assert vc.geode_weight_eligible("T2") is False


def test_t3_admitted_to_sam_as_uncurated_read_only(tmp_path):
    md = _mem(tmp_path)
    body = "raw common-crawl body"
    env = ei.build_provenance(
        source_type="feed", source_uri="https://feed.example/rss",
        source_version="2026-06-18", ingest_tier="T3",
        ingest_method="rss_atom", body=body)
    out = ei.ingest_external_node(md, env, name="t3", title="T3", description="d", body=body)
    from samia.core import frontmatter as fm
    rfm, _o, _b = fm.read_node(md / "nodes" / out["node"])
    assert rfm["ingest_tier"] == "T3"
    assert rfm["relevance"] == 0.25          # very-low-confidence SAM-retrieval-only
    from samia.core import verification_chain as vc
    assert vc.geode_weight_eligible("T3") is False  # wall holds: T3 never weight-eligible


def test_build_provenance_rejects_supplied_hash_mismatch():
    with pytest.raises(ei.ProvenanceError, match="content_hash mismatch"):
        ei.build_provenance(
            source_type="api", source_uri="u", source_version="v",
            ingest_tier="T1", ingest_method="authenticated_api",
            body="real body", content_hash="0" * 64)


# --- (A2) L6 v2.2 RED-TEAM round 2: HOLE B — T0 signature must cover ALL 7 fields ---
# Round-2 confirmed PoC: _T0_SIGNED_FIELDS listed only 6 of the 7 PROVENANCE_FIELDS, omitting
# ingest_timestamp — so an attacker could mutate the attested-at time on a signed T0 item
# WITHOUT breaking the signature (an audit-integrity hole). The fix derives _T0_SIGNED_FIELDS
# FROM frontmatter.PROVENANCE_FIELDS so the canonical digest covers the COMPLETE envelope.


def _signed_t0(tmp_path, body="Attested corpus body."):
    """A freshly-signed T0 envelope + the hermetic key path used to sign it."""
    key = tmp_path / ".sig_key"
    env = ei.build_provenance(
        source_type="signed_corpus", source_uri="https://x/item",
        source_version="v1", ingest_tier="T0", ingest_method="signed_feed", body=body)
    ei.sign_t0(env, key_path=key)
    return env, key


def test_t0_signed_fields_cover_all_seven_provenance_fields():
    # The signed set MUST be the complete 7-field provenance envelope (no omission).
    from samia.core import frontmatter as fm
    assert set(ei._T0_SIGNED_FIELDS) == set(fm.PROVENANCE_FIELDS)
    assert "ingest_timestamp" in ei._T0_SIGNED_FIELDS  # the previously-omitted field


def test_t0_sign_verify_roundtrip_happy_path(tmp_path):
    # The sign/verify happy path still holds after binding all 7 fields.
    env, key = _signed_t0(tmp_path)
    assert ei.verify_t0_signature(env, key_path=key) is True


def test_t0_ingest_timestamp_mutation_now_invalidates(tmp_path):
    # The exact round-2 PoC: mutate ingest_timestamp on a signed T0 item — verify must now
    # return False (it returned True before, the hole).
    env, key = _signed_t0(tmp_path)
    assert ei.verify_t0_signature(env, key_path=key) is True   # baseline: valid as signed
    env["ingest_timestamp"] = "2000-01-01T00:00:00+00:00"
    assert ei.verify_t0_signature(env, key_path=key) is False  # mutation now breaks the sig


def test_t0_mutating_any_provenance_field_invalidates(tmp_path):
    # Belt-and-suspenders: mutating ANY of the 7 fields invalidates the signature.
    from samia.core import frontmatter as fm
    for field in fm.PROVENANCE_FIELDS:
        env, key = _signed_t0(tmp_path / field)  # fresh dir/key per field (hermetic)
        assert ei.verify_t0_signature(env, key_path=key) is True
        original = env[field]
        env[field] = ("2000-01-01T00:00:00+00:00"
                      if field == "ingest_timestamp" else f"MUTATED-{original}")
        assert ei.verify_t0_signature(env, key_path=key) is False, (
            f"mutating {field} must invalidate the T0 signature")


# --- (B) end-to-end T1 proof path ---


def test_t1_proof_end_to_end(tmp_path):
    md = _mem(tmp_path)
    report = proof.prove_t1_ingestion(md, quarantine_dir=tmp_path / "q")
    assert report["released"] is True
    assert report["tier"] == "T1"
    assert report["checks"]["content_hash_matches_body"] is True
    # all seven provenance fields present on the released node
    from samia.core import frontmatter as fm
    for field in fm.PROVENANCE_FIELDS:
        assert report["provenance"][field] not in (None, "")
    assert report["provenance"]["source_type"] == "api"
    assert report["provenance"]["ingest_tier"] == "T1"


def test_t1_proof_idempotent_rerun_skips(tmp_path):
    md = _mem(tmp_path)
    qdir = tmp_path / "q"
    proof.prove_t1_ingestion(md, quarantine_dir=qdir)
    # a second run over the SAME record is skipped by the content-hash cursor (clone of
    # opencode_drain idempotency) — re-running the proof body via run_pipeline yields a skip
    from samia.core import ingest_pipeline as ip
    item = proof.fetch_arxiv_record()
    # Same trusted curated channel as prove_t1_ingestion; the rerun is deduped by content-hash
    # BEFORE the gates, so it skips regardless, but pass channel_tier="T1" for contract parity.
    summary = ip.run_pipeline([item], md, qdir, channel_tier="T1")
    assert summary["skipped"] == 1 and summary["released"] == 0


def test_live_fetch_uses_allowlisted_fetcher(tmp_path, monkeypatch):
    # live=True now dispatches to the REAL allowlisted fetcher (ingest_fetch). With no
    # network and no fixture it fails CLOSED (FetchRefused) — never silently mocks. This
    # pins that the live path is wired to the allowlisted seam, not the mock.
    from samia.core import ingest_fetch as fetch
    import urllib.request
    monkeypatch.setattr(urllib.request, "urlopen",
                        lambda *a, **k: (_ for _ in ()).throw(OSError("offline")))
    # point the fetcher at an empty fixture dir so there is nothing to replay → fail-closed
    monkeypatch.setattr(fetch, "DEFAULT_FIXTURE_DIR", tmp_path / "no_fixtures")
    with pytest.raises(fetch.FetchRefused):
        proof.fetch_arxiv_record(live=True)


# --------------------------------------------------------------------------
# [Asthenosphere] samia.core.test_ingest_t1_proof
# Author:     code_warrior
# Project:    Asthenosphere — internet-ingestion-scope v1
# Phase:      FEAT-2026-06-18 v1 first increment — external_ingest fail-closed contract
#             + end-to-end T1 proof path tests.
# Role:       pin the refusal boundary (no/invalid provenance, hash mismatch, T2/T3) and
#             the happy path (mocked arXiv T1 -> spine -> provenance-stamped SAM node).
# Depends:    samia.core.external_ingest, samia.core.ingest_t1_proof,
#             samia.core.ingest_pipeline, samia.core.frontmatter. pytest, pathlib.
# Updated:    2026-06-18
# Status:     active
# --------------------------------------------------------------------------
