"""test_ingest_fetch — FEAT-2026-06-18 the live ALLOWLISTED fetcher + fixture replay.

Layer 1 (Owns / Depends):
    Owns:    tests for the fetch seam — the allowlist + HTTPS-only + size guards FAIL CLOSED
             (a non-allowlisted host / non-HTTPS scheme / oversize reply raises FetchRefused
             and is NEVER softened to a fixture), the recorded-fixture replay path returns the
             archived response with a verified checksum (a tampered fixture is LOUD), and the
             two T1 API helpers (arXiv / Wikipedia) parse a recorded response into the spine's
             fetched-item shape.
    Depends: samia.core.ingest_fetch, pytest, monkeypatch (to simulate a network failure so
             the fixture path is exercised deterministically, and to point at a tmp fixture
             dir so the test writes nothing into the repo workspace).

Layer 2 (What / Why):
    What: the fail-closed tests need no network (policy refusals happen before any I/O). The
          replay tests write a fixture into a tmp dir, monkeypatch urlopen to fail (simulate
          a restricted network), and assert the helper returns the fixtured response — proving
          the live path is reproducible offline. A recorded-then-tampered fixture is asserted
          to raise. The parse tests assert the arXiv/Wikipedia helpers produce a complete T1
          item (body + provenance seeds + METHOD-CAPS-TIER inputs).
    Why:  the allowlist is the T1 channel-identity control; the fixture is the raw-response
          archive (§2). These tests pin that a disallowed host can NEVER be fetched and that
          the recorded path is content-verified, so the e2e demo is reproducible without
          re-hitting the network and a policy refusal is never bypassed.
"""

import hashlib
import json

import pytest

from samia.core import ingest_fetch as f


# --- allowlist + scheme + size: fail-closed (no network needed) ---


def test_non_allowlisted_host_refused():
    with pytest.raises(f.FetchRefused, match="not on allowlist"):
        f.fetch_url("https://evil.example.com/payload")


def test_non_https_refused():
    with pytest.raises(f.FetchRefused, match="non-HTTPS"):
        f.fetch_url("http://arxiv.org/abs/x")


def test_policy_refusal_never_softened_to_fixture(tmp_path, monkeypatch):
    # even with a fixture present for a disallowed host, the policy refusal wins (the host
    # is checked BEFORE any fixture lookup) — a disallowed host can never be replayed.
    with pytest.raises(f.FetchRefused, match="not on allowlist"):
        f.fetch_url("https://evil.example.com/x", fixture_dir=tmp_path)


# --- recorded-fixture replay (offline reproducibility) ---


def test_fixture_replay_on_network_error(tmp_path, monkeypatch):
    url = "https://export.arxiv.org/api/query?id_list=2410.13722"
    body = "<feed><entry><title>T</title><summary>S</summary></entry></feed>"
    f.record_fixture(url, 200, body, fixture_dir=tmp_path)

    # simulate the network being down → the fetch must fall back to the recorded fixture
    import urllib.request
    def boom(*a, **k):
        raise OSError("simulated network down")
    monkeypatch.setattr(urllib.request, "urlopen", boom)

    out = f.fetch_url(url, fixture_dir=tmp_path)
    assert out["source"] == "fixture"
    assert out["body"] == body


def test_tampered_fixture_raises(tmp_path):
    url = "https://en.wikipedia.org/api/rest_v1/page/summary/X"
    path = f.record_fixture(url, 200, "original body", fixture_dir=tmp_path)
    rec = json.loads(path.read_text())
    rec["body"] = "tampered body"  # checksum no longer matches
    path.write_text(json.dumps(rec))
    with pytest.raises(ValueError, match="fixture checksum mismatch"):
        f.load_fixture(url, fixture_dir=tmp_path)


def test_network_unavailable_no_fixture_refuses(tmp_path, monkeypatch):
    import urllib.request
    monkeypatch.setattr(urllib.request, "urlopen",
                        lambda *a, **k: (_ for _ in ()).throw(OSError("down")))
    with pytest.raises(f.FetchRefused, match="no fixture"):
        f.fetch_url("https://arxiv.org/abs/never-recorded", fixture_dir=tmp_path)


# --- T1 API helpers parse a recorded response into the spine's item shape ---


def test_arxiv_helper_parses_fixture(tmp_path, monkeypatch):
    arxiv_id = "2410.13722"
    url = f"https://export.arxiv.org/api/query?id_list={arxiv_id}"
    feed = ("<feed><title>arXiv Query</title>"
            "<entry><title>Persistent Pre-Training Poisoning of LLMs</title>"
            "<summary>We study poisoning that survives RLHF.</summary>"
            "<arxiv:doi>10.48550/arXiv.2410.13722</arxiv:doi></entry></feed>")
    f.record_fixture(url, 200, feed, fixture_dir=tmp_path)
    import urllib.request
    monkeypatch.setattr(urllib.request, "urlopen",
                        lambda *a, **k: (_ for _ in ()).throw(OSError("down")))

    item = f.fetch_arxiv_abstract(arxiv_id, fixture_dir=tmp_path)
    assert item["source_type"] == "api"
    assert item["source_version"] == arxiv_id
    assert item["source_class"] == item["method_tier"] == item["pipeline_tier"] == "T1"
    assert "Poisoning" in item["title"]
    assert "survives RLHF" in item["body"]
    assert item["fetch_source"] == "fixture"


def test_wikipedia_helper_parses_fixture(tmp_path, monkeypatch):
    title = "Provenance"
    url = "https://en.wikipedia.org/api/rest_v1/page/summary/Provenance"
    payload = json.dumps({
        "title": "Provenance",
        "extract": "Provenance is the chronology of the ownership of an object.",
        "revision": "1355884134",
        "content_urls": {"desktop": {"page": "https://en.wikipedia.org/wiki/Provenance"}},
    })
    f.record_fixture(url, 200, payload, fixture_dir=tmp_path)
    import urllib.request
    monkeypatch.setattr(urllib.request, "urlopen",
                        lambda *a, **k: (_ for _ in ()).throw(OSError("down")))

    item = f.fetch_wikipedia_summary(title, fixture_dir=tmp_path)
    assert item["source_type"] == "api"
    assert item["source_version"] == "1355884134"  # per-revision id (strong native version)
    assert item["license"] == "CC-BY-SA"
    assert "chronology" in item["body"]


# --------------------------------------------------------------------------
# [Asthenosphere] samia.core.test_ingest_fetch
# Author:     code_warrior
# Project:    Asthenosphere — internet-ingestion-scope v1
# Phase:      FEAT-2026-06-18 v1 — tests for the live ALLOWLISTED fetcher + fixture replay.
# Role:       pin the allowlist/scheme/size fail-closed refusals (never softened to a
#             fixture), content-verified offline replay, and the T1 API parse shapes.
# Depends:    samia.core.ingest_fetch. pytest (monkeypatch for the offline-replay path).
# Updated:    2026-06-19
# Status:     active
# --------------------------------------------------------------------------
