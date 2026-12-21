"""samia.core.ingest_fetch — the allowlisted live fetcher + recorded-fixture replay.

Layer 1 (Owns / Depends):
    Owns:    the LIVE-but-ALLOWLISTED fetch seam for the ingestion spine — fetch_url
             (domain-allowlist + scheme/size guards over urllib), fetch_arxiv_abstract and
             fetch_wikipedia_summary (the two T1 API shapes), plus the recorded-fixture
             layer (record_fixture / load_fixture / DEFAULT_FIXTURE_DIR) so the live path is
             real AND reproducible offline. ALLOWED_DOMAINS is the closed allowlist
             (arxiv.org / export.arxiv.org / en.wikipedia.org / api endpoints).
    Depends: urllib.request / urllib.parse, json, hashlib, re, pathlib, datetime (stdlib
             only — NO requests, NO torch). A fixture under DEFAULT_FIXTURE_DIR makes any
             fetch reproducible with NO network.

Layer 2 (What / Why):
    What: the v1 proof previously had a mocked-only fetcher (fetch_arxiv_record(live=True)
          raised NotImplementedError). This module makes the live path REAL: fetch_url
          refuses any host not on the allowlist and any non-HTTPS scheme (fail-closed),
          caps the response size, and records every response to a content-addressed fixture.
          The two T1 helpers parse the arXiv Atom feed / Wikipedia REST summary into the
          exact fetched-item shape the quarantine spine consumes. If the network is
          unavailable, load_fixture replays the recorded response so tests and the e2e demo
          run deterministically offline.
    Why:  "verify its authenticity" starts at the channel: the allowlist + HTTPS-only +
          size-cap are the T1 channel-auth controls (TLS authenticates the endpoint; the
          allowlist authenticates that we *meant* to talk to it). Recording the raw response
          to a content-addressed fixture is the "archive raw responses" control from §2 — it
          makes the fetch auditable and the verification reproducible without re-hitting the
          network. The fetcher is deliberately tiny and stdlib-only so it has no attack
          surface of its own and runs anywhere.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path
from typing import Any, Optional


# The closed allowlist (D6: operator-curated, git-versioned in production). What: only these
# hosts may be fetched; anything else is refused fail-closed. Why: the allowlist IS the T1
# channel-identity control — TLS proves we reached arxiv.org, the allowlist proves we meant
# to. A typo'd or attacker-supplied host cannot be fetched.
ALLOWED_DOMAINS: frozenset[str] = frozenset({
    "arxiv.org",
    "export.arxiv.org",
    "en.wikipedia.org",
})

# Where recorded fixtures live — content-addressed raw responses for offline replay + audit.
DEFAULT_FIXTURE_DIR = (
    Path.home() / "Asthenosphere" / "src" / "workspace" / "sam" / "_ingest_fixtures"
)

_MAX_FETCH_BYTES = 2_000_000  # cap one response; an oversize T1 API reply is anomalous
_HTTP_TIMEOUT_S = 15


class FetchRefused(Exception):
    """Raised when a fetch is refused by the allowlist / scheme / size guards (fail-closed).

    Why: a refusal must be explicit and catchable — the spine treats a refused fetch as
      "no item," never as a silent empty success. Distinct from a network error so the
      caller can fall back to a recorded fixture on a network error but NOT on a policy
      refusal (a disallowed host must never be replayed as if it were allowed).
    """


def _host_allowed(url: str) -> str:
    """Return the host if the URL is HTTPS + on the allowlist; raise FetchRefused otherwise.

    Why: the single fail-closed gate every fetch passes. HTTPS-only (no plaintext channel),
      host on the closed allowlist (no arbitrary fetch). Centralized so no fetch helper can
      forget it.
    """
    parsed = urllib.parse.urlparse(url)
    if parsed.scheme != "https":
        raise FetchRefused(f"non-HTTPS scheme refused: {parsed.scheme!r} ({url})")
    host = (parsed.hostname or "").lower()
    if host not in ALLOWED_DOMAINS:
        raise FetchRefused(
            f"host {host!r} not on allowlist {sorted(ALLOWED_DOMAINS)} ({url})")
    return host


def _fixture_path(url: str, fixture_dir: Path) -> Path:
    """Content-address a URL to its fixture file. Why: stable, collision-free replay key."""
    key = hashlib.sha256(url.encode("utf-8")).hexdigest()[:24]
    return fixture_dir / f"fixture_{key}.json"


def record_fixture(url: str, status: int, body: str,
                   fixture_dir: Optional[Path] = None) -> Path:
    """Persist a fetched response to a content-addressed fixture (raw-response archive).

    What: write {url, fetched_at, status, body, body_sha256} to a fixture file keyed by the
      URL hash. Why: §2 "archive raw responses" — the fetch becomes auditable and the
      verification reproducible offline. Returns the fixture path.
    """
    fdir = Path(fixture_dir) if fixture_dir is not None else DEFAULT_FIXTURE_DIR
    fdir.mkdir(parents=True, exist_ok=True)
    rec = {
        "url": url,
        "fetched_at": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "status": status,
        "body": body,
        "body_sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
    }
    path = _fixture_path(url, fdir)
    path.write_text(json.dumps(rec, indent=2), encoding="utf-8")
    return path


def load_fixture(url: str, fixture_dir: Optional[Path] = None) -> Optional[dict[str, Any]]:
    """Load a recorded fixture for a URL, verifying its body checksum. None if absent.

    What: read the fixture, re-hash its body, and raise if the recorded checksum does not
      match (a tampered fixture is loud). Returns the record or None if no fixture exists.
    Why: offline replay must itself be content-verified — a fixture is only trustworthy if
      its body still hashes to what was recorded.
    """
    fdir = Path(fixture_dir) if fixture_dir is not None else DEFAULT_FIXTURE_DIR
    path = _fixture_path(url, fdir)
    if not path.exists():
        return None
    rec = json.loads(path.read_text(encoding="utf-8"))
    actual = hashlib.sha256(rec["body"].encode("utf-8")).hexdigest()
    if actual != rec.get("body_sha256"):
        raise ValueError(
            f"fixture checksum mismatch for {url}: recorded {rec.get('body_sha256')} "
            f"!= actual {actual} (fixture tampered)")
    return rec


def fetch_url(url: str, *, allow_fixture: bool = True, record: bool = True,
              fixture_dir: Optional[Path] = None) -> dict[str, Any]:
    """Fetch ONE allowlisted HTTPS URL, recording the response; replay a fixture offline.

    What: enforce the allowlist+HTTPS+size guards (FetchRefused on a policy violation —
      never replayed), then GET the URL over urllib with a timeout and a size cap. On
      success, record a content-addressed fixture (if record). On a NETWORK error (not a
      policy refusal), fall back to a recorded fixture if one exists (allow_fixture) so the
      path is reproducible offline; if neither network nor fixture works, raise. Returns
      {url, status, body, body_sha256, source: live|fixture}.
    Why: the real T1 channel-auth seam — allowlist+TLS authenticate the endpoint, the size
      cap bounds an anomalous reply, the fixture archives the raw response for audit and
      makes the verification reproducible. A policy refusal is NEVER softened to a fixture.
    """
    _host_allowed(url)  # fail-closed; a refusal here is final (not fixture-eligible)
    try:
        req = urllib.request.Request(
            url, headers={"User-Agent": "asthenos-ingest/1.0 (lawful T1 fetch)"})
        with urllib.request.urlopen(req, timeout=_HTTP_TIMEOUT_S) as resp:
            raw = resp.read(_MAX_FETCH_BYTES + 1)
            if len(raw) > _MAX_FETCH_BYTES:
                raise FetchRefused(f"response exceeds {_MAX_FETCH_BYTES} bytes ({url})")
            body = raw.decode("utf-8", errors="replace")
            status = getattr(resp, "status", 200)
        if record:
            record_fixture(url, status, body, fixture_dir)
        return {"url": url, "status": status, "body": body,
                "body_sha256": hashlib.sha256(body.encode("utf-8")).hexdigest(),
                "source": "live"}
    except (urllib.error.URLError, TimeoutError, OSError) as exc:
        # NETWORK error (not a policy refusal) → try a recorded fixture for offline replay.
        if allow_fixture:
            rec = load_fixture(url, fixture_dir)
            if rec is not None:
                return {"url": url, "status": rec["status"], "body": rec["body"],
                        "body_sha256": rec["body_sha256"], "source": "fixture"}
        raise FetchRefused(f"network unavailable and no fixture for {url}: {exc}")


# --------------------------------------------------------------------------
# T1 API helpers — parse the live response into the spine's fetched-item shape.
# --------------------------------------------------------------------------


def fetch_arxiv_abstract(arxiv_id: str, *, fixture_dir: Optional[Path] = None,
                         allow_fixture: bool = True, record: bool = True) -> dict[str, Any]:
    """Fetch one arXiv abstract over the export API → the spine's fetched-item shape.

    What: GET export.arxiv.org/api/query?id_list=<id> (the Atom feed), parse out title /
      summary / published / DOI, and assemble the T1 fetched-item dict (body, METHOD-CAPS-
      TIER inputs all T1, provenance seeds: source_type=api, source_uri=abs URL,
      source_version=arXiv id, ingest_method=authenticated_api). Records/replays via fixture.
    Why: arXiv-over-API is the canonical T1 source — strong native provenance (id + DOI +
      TLS) but not cryptographically attested. Parsing the REAL feed (not a mock) is what
      makes this the live path; the fixture keeps it reproducible offline.
    """
    url = f"https://export.arxiv.org/api/query?id_list={urllib.parse.quote(arxiv_id)}"
    resp = fetch_url(url, allow_fixture=allow_fixture, record=record,
                     fixture_dir=fixture_dir)
    feed = resp["body"]
    title = _xml_text(feed, "title", skip_first=True) or f"arXiv:{arxiv_id}"
    summary = _xml_text(feed, "summary") or ""
    doi = _xml_text(feed, "arxiv:doi") or f"10.48550/arXiv.{arxiv_id}"
    body = f"{title}\n\n{summary}".strip()
    return {
        "name": f"arxiv_{arxiv_id.replace('.', '_')}",
        "title": title,
        "description": f"arXiv:{arxiv_id} — abstract (T1 live authenticated-API ingest)",
        "body": body,
        "type_": "reference",
        "chains": ["external_ingest", "arxiv"],
        "source_class": "T1", "method_tier": "T1", "pipeline_tier": "T1",
        "source_type": "api",
        "source_uri": f"https://arxiv.org/abs/{arxiv_id}",
        "source_version": arxiv_id,
        "ingest_method": "authenticated_api",
        "license": "arXiv.org perpetual, non-exclusive license",
        "doi": doi,
        "fetch_source": resp["source"],            # live | fixture (recorded in report)
        "raw_response_sha256": resp["body_sha256"],  # raw-response archive address
    }


def fetch_wikipedia_summary(title: str, *, fixture_dir: Optional[Path] = None,
                            allow_fixture: bool = True, record: bool = True) -> dict[str, Any]:
    """Fetch one Wikipedia article summary over the REST API → fetched-item shape.

    What: GET en.wikipedia.org/api/rest_v1/page/summary/<title> (JSON), parse extract /
      title / revision, and assemble the T1 fetched-item (source_type=api, source_uri=the
      page URL, source_version=the revision id, license=CC-BY-SA). Records/replays via fixture.
    Why: Wikipedia-over-REST is a second canonical T1 source with a per-revision id (strong
      native version provenance). Two distinct T1 sources prove the spine is not arXiv-shaped.
    """
    enc = urllib.parse.quote(title.replace(" ", "_"))
    url = f"https://en.wikipedia.org/api/rest_v1/page/summary/{enc}"
    resp = fetch_url(url, allow_fixture=allow_fixture, record=record,
                     fixture_dir=fixture_dir)
    data = json.loads(resp["body"])
    extract = data.get("extract", "")
    page_title = data.get("title", title)
    revision = str(data.get("revision", "")) or data.get("timestamp", "unknown")
    body = f"{page_title}\n\n{extract}".strip()
    return {
        "name": f"wikipedia_{enc.lower()}",
        "title": page_title,
        "description": f"Wikipedia:{page_title} — summary (T1 live REST-API ingest)",
        "body": body,
        "type_": "reference",
        "chains": ["external_ingest", "wikipedia"],
        "source_class": "T1", "method_tier": "T1", "pipeline_tier": "T1",
        "source_type": "api",
        "source_uri": data.get("content_urls", {}).get(
            "desktop", {}).get("page", f"https://en.wikipedia.org/wiki/{enc}"),
        "source_version": revision,
        "ingest_method": "authenticated_api",
        "license": "CC-BY-SA",
        "fetch_source": resp["source"],
        "raw_response_sha256": resp["body_sha256"],
    }


def _xml_text(xml: str, tag: str, skip_first: bool = False) -> str:
    """Extract the text of the first (or second, if skip_first) <tag>...</tag> in `xml`.

    Why: the arXiv Atom feed is small XML; a tiny regex extractor avoids pulling a parser
      dep. skip_first handles <title> appearing once for the feed and once for the entry —
      the entry's title is the second one. Whitespace-collapsed. Not a general XML parser;
      only used on the known arXiv feed shape.
    """
    matches = re.findall(rf"<{re.escape(tag)}[^>]*>(.*?)</{re.escape(tag)}>", xml,
                         re.DOTALL)
    if not matches:
        return ""
    idx = 1 if (skip_first and len(matches) > 1) else 0
    return re.sub(r"\s+", " ", matches[idx]).strip()


# --------------------------------------------------------------------------
# [Asthenosphere] samia.core.ingest_fetch
# Author:     code_warrior
# Project:    Asthenosphere — STAM/TIDE + GEODE internet ingestion
# Version:    1.0.0
# Phase:      FEAT-2026-06-18 internet-ingestion-scope v1 — the live ALLOWLISTED fetcher
#             (arxiv.org / en.wikipedia.org) with HTTPS-only + size-cap + content-addressed
#             raw-response fixtures for offline replay (§2 channel-auth + archive-raw).
# Layer:      core (pure library; stdlib urllib only — NO requests, NO torch).
# Role:       the real T1 fetch seam — allowlist authenticates intent, TLS the endpoint,
#             the fixture archives the raw response and makes verification reproducible.
# Stability:  v1 — live path is real; falls back to a recorded fixture on a NETWORK error
#             (never on a policy refusal). Allowlist is the closed T1 set.
# ErrorModel: FetchRefused (fail-closed) on a non-HTTPS scheme, a non-allowlisted host, an
#             oversize response, or network-unavailable-and-no-fixture. A policy refusal is
#             NEVER softened to a fixture. load_fixture raises on a tampered fixture.
# Depends:    urllib, json, hashlib, re, pathlib, datetime (stdlib).
# Exposes:    fetch_url, fetch_arxiv_abstract, fetch_wikipedia_summary, record_fixture,
#             load_fixture, ALLOWED_DOMAINS, DEFAULT_FIXTURE_DIR, FetchRefused.
# Lines:      ~250
# Updated:    2026-06-19
# Status:     active
# --------------------------------------------------------------------------
