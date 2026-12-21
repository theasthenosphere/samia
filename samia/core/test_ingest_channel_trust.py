"""test_ingest_channel_trust — FEAT L6 v2.5 the FETCH-CHANNEL TRUST GUARDRAIL.

Layer 1 (Owns / Depends):
    Owns:    tests for the fetch-channel trust guardrail — the OPERATOR-POLICY allowlist
             (_TRUSTED_CHANNEL_SOURCE_TYPES) and sanitize_channel_tier, enforced at the
             pipeline boundary (process_item / run_pipeline). The channel_tier grant (the
             trusted-leniency that lets gate_policy_tier / the STORED tier be T0/T1) is valid
             ONLY for an operator-attested source_type; for ANY other source_type it is denied
             to None (+ a LOUD security-logger WARNING) so the item falls to T3-strict.
    Depends: samia.core.ingest_pipeline (sanitize_channel_tier, process_item, run_pipeline,
             _TRUSTED_CHANNEL_SOURCE_TYPES), samia.core.verification_chain (geode_weight_eligible),
             pytest (monkeypatch, caplog), pathlib.

Layer 2 (What / Why):
    What: the round-6 red-team "caller-protocol" finding — ANY caller could pass ANY channel_tier
          for ANY item, so a buggy/compromised fetcher passing channel_tier="T0" for a web scrape
          would let uncurated content become weight-eligible. These tests pin the closure: (a) a
          web-scrape item handed channel_tier="T0" is sanitized to None → stored T3, NOT weight-
          eligible, with a warning logged; (b) an operator_transcript / cross_llm_export item
          handed channel_tier="T1" KEEPS T1 → weight-eligible; (c) channel_tier=None stays None;
          (d) an allowlisted source_type with channel_tier=None still gets T3 (absence of a grant
          is not a grant); (e) the deny path NEVER crashes the batch (deny + log, fail-closed-safe).
    Why:  this guardrail is the precondition for the provenance-tiered data strategy — operator-
          originated high-provenance sources travel the trusted channel to T0/T1, web scrapes fall
          to T3. The tests pin that the trusted channel is safe-by-construction: leniency is
          grantable ONLY for genuinely operator-attested source types, and an attempted grant to a
          non-attested source is refused + recorded, never silently honored.
"""

import logging
from pathlib import Path

import pytest

from samia.core import ingest_pipeline as ip
from samia.core import verification_chain as vc


# The security logger the guardrail logs the LOUD denial on.
_SEC_LOGGER = "samia.core.ingest_pipeline.security"


def _clean_scanner(monkeypatch):
    """Force the malware scanner CLEAN so a benign item reaches stage 3 (no clamscan here)."""
    from samia.core import ingest_detectors as det
    monkeypatch.setattr(det, "_clamav_scan",
                        lambda path: det.ScanVerdict("clean", "", "clamav clean"))


def _item(source_type, tier_fields="T1",
          body="An ordinary benign paragraph with no directives at all."):
    """A clean-body fetched-item whose source/method/pipeline all claim `tier_fields`."""
    return {
        "name": "ct", "title": "Channel Trust", "description": "d", "body": body,
        "source_class": tier_fields, "method_tier": tier_fields, "pipeline_tier": tier_fields,
        "source_type": source_type, "source_uri": "https://example.test/x",
        "source_version": "2026-06-19", "ingest_method": "test_channel",
    }


def _mem(tmp_path):
    md = tmp_path / "mem"
    (md / "nodes").mkdir(parents=True)
    return md


# --- sanitize_channel_tier unit behavior (the boundary primitive) ---


def test_sanitize_denies_grant_to_non_attested_source():
    # A non-attested source_type (web_scrape) handed a grant → None (denied).
    assert ip.sanitize_channel_tier(
        {"source_type": "web_scrape", "source_uri": "https://evil.example/p"}, "T0") is None
    # And every generic external type is denied a grant.
    for st in ("scrape", "web_scrape", "web_fetch", "crawl", "rss_atom", "feed"):
        assert ip.sanitize_channel_tier({"source_type": st}, "T0") is None, st
        assert ip.sanitize_channel_tier({"source_type": st}, "T1") is None, st


def test_sanitize_keeps_grant_for_attested_source():
    # Every operator-attested source_type keeps its grant unchanged.
    for st in sorted(ip._TRUSTED_CHANNEL_SOURCE_TYPES):
        assert ip.sanitize_channel_tier({"source_type": st}, "T1") == "T1", st
        assert ip.sanitize_channel_tier({"source_type": st}, "T0") == "T0", st


def test_sanitize_none_stays_none_no_log(caplog):
    # (d-ish) channel_tier=None is a no-op for ANY source_type — and emits NO warning.
    with caplog.at_level(logging.WARNING, logger=_SEC_LOGGER):
        assert ip.sanitize_channel_tier({"source_type": "operator_transcript"}, None) is None
        assert ip.sanitize_channel_tier({"source_type": "scrape"}, None) is None
    assert caplog.records == []  # absence of a grant is the normal path; nothing to warn about


def test_sanitize_logs_loud_on_denied_grant(caplog):
    # The deny path emits a LOUD WARNING carrying the attempted tier + source_type + source_uri.
    with caplog.at_level(logging.WARNING, logger=_SEC_LOGGER):
        out = ip.sanitize_channel_tier(
            {"source_type": "web_scrape", "source_uri": "https://evil.example/poison"}, "T0")
    assert out is None
    assert len(caplog.records) == 1
    rec = caplog.records[0]
    assert rec.levelno == logging.WARNING
    msg = rec.getMessage()
    assert "FETCH-CHANNEL TRUST DENIED" in msg
    assert "T0" in msg and "web_scrape" in msg and "evil.example" in msg


# --- (a) a web scrape handed channel_tier="T0" → stored T3, NOT weight-eligible, warning logged ---


def test_web_scrape_t0_grant_denied_stores_t3_not_weight_eligible(tmp_path, monkeypatch, caplog):
    _clean_scanner(monkeypatch)
    md = _mem(tmp_path)
    with caplog.at_level(logging.WARNING, logger=_SEC_LOGGER):
        out = ip.process_item(_item("scrape"), md, tmp_path / "q", channel_tier="T0")
    # the grant was denied → the item falls to T3-strict and is stored T3
    assert out["status"] == "released"
    assert out["tier"] == "T3", "a web scrape cannot buy a trusted tier — must store T3"
    assert vc.geode_weight_eligible("T3") is False, "stored T3 is NOT weight-eligible"
    # the persisted/stored tier on the result is also T3 (read the write, not just the return)
    assert vc.geode_weight_eligible(out["result"]["assigned_tier"]) is False
    # the denial was logged LOUD
    denials = [r for r in caplog.records if "FETCH-CHANNEL TRUST DENIED" in r.getMessage()]
    assert len(denials) == 1
    assert "T0" in denials[0].getMessage() and "scrape" in denials[0].getMessage()


# --- (b) operator_transcript / cross_llm_export handed channel_tier="T1" → keeps T1, weight-eligible ---


@pytest.mark.parametrize("source_type", ["operator_transcript", "cross_llm_export"])
def test_operator_high_provenance_t1_grant_kept_weight_eligible(
        tmp_path, monkeypatch, caplog, source_type):
    _clean_scanner(monkeypatch)
    md = _mem(tmp_path)
    with caplog.at_level(logging.WARNING, logger=_SEC_LOGGER):
        out = ip.process_item(_item(source_type, "T1"), md, tmp_path / "q", channel_tier="T1")
    assert out["status"] == "released"
    assert out["tier"] == "T1", f"{source_type} over a trusted T1 channel keeps T1"
    assert vc.geode_weight_eligible("T1") is True, "stored T1 IS weight-eligible"
    assert vc.geode_weight_eligible(out["result"]["assigned_tier"]) is True
    # an honored grant logs NO denial
    assert [r for r in caplog.records if "DENIED" in r.getMessage()] == []


# --- (c) channel_tier=None stays None (no change) for the same item ---


def test_channel_tier_none_stays_none_stores_t3(tmp_path, monkeypatch):
    # The SAME operator_transcript item with NO grant offered stores at T3 (default-strict) — the
    # trusted tier is opt-in by the channel, never the source_type alone.
    _clean_scanner(monkeypatch)
    md = _mem(tmp_path)
    out = ip.process_item(_item("operator_transcript", "T1"), md, tmp_path / "q",
                          channel_tier=None)
    assert out["status"] == "released"
    assert out["tier"] == "T3", "no grant → default-strict T3 even for an attested source"
    assert vc.geode_weight_eligible("T3") is False


# --- (e) an allowlisted source_type with channel_tier=None still gets T3 (absence != grant) ---


def test_allowlisted_source_without_grant_gets_t3(tmp_path, monkeypatch, caplog):
    # signed_corpus is allowlisted, but with NO channel_tier it is T3 — and NO warning is logged
    # (a None grant is the normal untrusted path, not a denied attempt).
    _clean_scanner(monkeypatch)
    md = _mem(tmp_path)
    with caplog.at_level(logging.WARNING, logger=_SEC_LOGGER):
        out = ip.process_item(_item("signed_corpus", "T1"), md, tmp_path / "q", channel_tier=None)
    assert out["status"] == "released"
    assert out["tier"] == "T3", "an allowlisted source with NO grant is still T3 (absence != grant)"
    assert vc.geode_weight_eligible("T3") is False
    assert caplog.records == []  # no grant offered → nothing denied → nothing logged


# --- deny-AND-log NEVER crashes the batch (fail-closed-safe) over run_pipeline ---


def test_run_pipeline_denied_grant_does_not_crash_batch(tmp_path, monkeypatch, caplog):
    # A general web batch where one item is a scrape handed a (wrongly-passed) T0 grant: the grant
    # is denied + logged, the item is still PROCESSED (released at T3, benign), the batch completes.
    _clean_scanner(monkeypatch)
    md = _mem(tmp_path)
    items = [_item("scrape", "T3", body="benign uncurated paragraph one"),
             _item("scrape", "T3", body="benign uncurated paragraph two")]
    with caplog.at_level(logging.WARNING, logger=_SEC_LOGGER):
        # channel_tier="T0" is wrongly applied to the whole (web) batch — every item is denied.
        summary = ip.run_pipeline(items, md, tmp_path / "q", channel_tier="T0")
    assert summary["released"] == 2 and summary["quarantined"] == 0  # batch did not crash
    for res in summary["results"]:
        assert res["status"] == "released" and res["tier"] == "T3"
    # one denial logged per item (deny + log, never crash)
    denials = [r for r in caplog.records if "FETCH-CHANNEL TRUST DENIED" in r.getMessage()]
    assert len(denials) == 2


def test_run_pipeline_attested_batch_keeps_t1(tmp_path, monkeypatch):
    # The legit mirror: a batch of operator_attested items over a trusted T1 channel keeps T1.
    _clean_scanner(monkeypatch)
    md = _mem(tmp_path)
    items = [_item("operator_attested", "T1", body="attested record one"),
             _item("operator_attested", "T1", body="attested record two")]
    summary = ip.run_pipeline(items, md, tmp_path / "q", channel_tier="T1")
    assert summary["released"] == 2 and summary["quarantined"] == 0
    for res in summary["results"]:
        assert res["status"] == "released" and res["tier"] == "T1"
        assert vc.geode_weight_eligible(res["tier"]) is True


# --- the allowlist EXCLUDES every generic external type (defense-in-depth on the policy itself) ---


def test_allowlist_excludes_generic_external_types():
    for st in ("scrape", "web_scrape", "web_fetch", "crawl", "rss_atom", "feed", "api_scrape"):
        assert st not in ip._TRUSTED_CHANNEL_SOURCE_TYPES or st == "api", st
    # the explicit deny set the policy must never trust:
    for st in ("scrape", "web_scrape", "web_fetch", "crawl", "rss_atom", "feed"):
        assert st not in ip._TRUSTED_CHANNEL_SOURCE_TYPES, st
    # and the attested members the policy MUST carry:
    for st in ("operator_transcript", "redteam_output", "cross_llm_export",
               "operator_attested", "signed_corpus", "api", "dataset"):
        assert st in ip._TRUSTED_CHANNEL_SOURCE_TYPES, st


# --------------------------------------------------------------------------
# [Asthenosphere] samia.core.test_ingest_channel_trust
# Author:     code_warrior
# Project:    Asthenosphere — internet-ingestion-scope (L6 v2.5)
# Phase:      FEAT-2026-06-18 v1 — the FETCH-CHANNEL TRUST GUARDRAIL: channel_tier is the
#             trusted-leniency grant; it is sanitized at the pipeline boundary against an
#             operator-policy allowlist so only genuinely operator-attested source_types can
#             carry it. A web scrape handed channel_tier="T0" is denied to None (+ logged) and
#             falls to T3 (not weight-eligible); operator high-provenance types keep T1.
# Role:       pin the round-6 red-team closure — leniency is grantable ONLY for attested sources,
#             deny + log never crashes the batch, and the wall {T0,T1} is untouched.
# Depends:    samia.core.ingest_pipeline, samia.core.verification_chain. pytest, pathlib.
# Updated:    2026-06-19
# Status:     active
# --------------------------------------------------------------------------
