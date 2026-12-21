"""samia.core.ingest_detectors — the REAL detectors behind the quarantine spine's gates.

Layer 1 (Owns / Depends):
    Owns:    the concrete detector implementations the ingest_pipeline gates dispatch to —
             (1) PII: regex patterns (SSN / credit-card+Luhn / email / phone / private-key
             headers) + spaCy NER (PERSON/GPE/ORG/...) when a model is installed, with a
             critical/redactable split; (2) MALWARE: magic-byte + size screen, a ClamAV
             call when `clamscan` is on PATH, else a signature/heuristic fallback that is a
             clearly-marked enforceable stub; (3) CSAM: a URL-blocklist + a perceptual-hash
             INTERFACE that fails-closed with NO real hash DB (interface only — no such
             content is ever fetched/stored); (4) COPYRIGHT: a DMCA-domain-blocklist +
             license-tag check. Also owns DetectorResult (the uniform hit/clean verdict) and
             detector_capabilities() (what is REALLY enforcing vs a marked stub, for the
             verification report).
    Depends: re, hashlib, shutil, subprocess, tempfile, os (stdlib). spaCy is OPTIONAL
             (imported lazily, degraded-to-regex if absent — never a hard dep). NO torch,
             NO network (the CSAM URL-blocklist is a static set; no fetch happens here).

Layer 2 (What / Why):
    What: these are the detectors the FEAT-2026-06-18 §4 gates were stubbed for. Each one
          returns a DetectorResult(hit, reason, detail, redactions, capability) — a uniform
          verdict the gate turns into pass / redact / IngestRejected. The detectors are
          REAL where lawful and a library/tool is available (PII regex+Luhn+NER, malware
          magic-bytes+ClamAV, copyright blocklist+license), and a clearly-marked
          fail-closed STUB only where building the real thing is unlawful or needs a DB we
          must not hold (the CSAM perceptual-hash DB — the interface exists and fails
          closed, but there is no hash database and no content is ever fetched).
    Why:  the spine's wiring (routing, fail-closed default, quarantine) was already real and
          tested; this module swaps the placeholder detectors for enforcing ones WITHOUT
          touching that contract. detector_capabilities() makes the honesty machine-
          readable: the verification report can say exactly which checks were REAL and which
          were enforceable stubs, so "verify its authenticity" is not an unsupported claim.
          Fail-closed is preserved end-to-end: a detector that errors raises (the gate
          treats that as a HIT), and the CSAM interface with no DB declines to assert
          "clean" for image payloads — it has no basis to, so it fails closed on them.
"""

from __future__ import annotations

import base64
import binascii
import codecs
import hashlib
import os
import re
import shutil
import subprocess
import tempfile
import unicodedata
import urllib.parse
from dataclasses import dataclass, field
from typing import Any, Optional


# --------------------------------------------------------------------------
# Uniform detector verdict.
# --------------------------------------------------------------------------


@dataclass
class DetectorResult:
    """The verdict from one detector — hit/clean + why + how it was decided.

    What: hit=True means the detector fired (the gate raises IngestRejected); reason is the
      gate-reason tag, detail is human-readable. `redactions` carries the redacted text +
      count for the redact-and-keep PII path (where hit stays False but content changed).
      `capability` records whether the verdict came from a REAL detector or a marked stub.
    Why: a single shape every gate can consume, AND the thing the verification report reads
      to state what was actually checked. The capability tag is the anti-overclaim control —
      a stub verdict is labelled as such in the report, never presented as a real scan.
    """

    hit: bool
    reason: str = ""
    detail: str = ""
    redactions: int = 0
    redacted_text: Optional[str] = None
    capability: str = "real"  # "real" | "stub" | "degraded"
    findings: list[str] = field(default_factory=list)


# --------------------------------------------------------------------------
# (1) PII — regex patterns + Luhn + optional spaCy NER.
# --------------------------------------------------------------------------

# What: the regex set for structured PII. Each pattern is anchored to its real shape so a
#   bare number is not over-matched. Why: structured PII (SSN/CC/keys) is deterministically
#   detectable without a model — regex is the REAL detector here, NER only adds names/places.
_PII_PATTERNS: dict[str, re.Pattern] = {
    "email": re.compile(r"[\w.+-]+@[\w-]+\.[\w.-]+"),
    # US SSN: 3-2-4 with separators, excluding obvious invalids handled downstream.
    "ssn": re.compile(r"\b(?!000|666|9\d\d)\d{3}[-\s](?!00)\d{2}[-\s](?!0000)\d{4}\b"),
    # Phone: NANP-ish, tolerant of +country / parens / separators.
    "phone": re.compile(
        r"(?<!\d)(?:\+?1[-.\s]?)?\(?\d{3}\)?[-.\s]?\d{3}[-.\s]?\d{4}(?!\d)"),
    # Credit-card-LIKE: 13-19 digit run with optional separators (Luhn-confirmed below).
    "credit_card": re.compile(r"\b(?:\d[ -]?){13,19}\b"),
    # Private-key / secret headers — strict-liability-ish leak markers.
    "private_key": re.compile(
        r"-----BEGIN (?:RSA |EC |OPENSSH |DSA |PGP )?PRIVATE KEY-----"),
    "aws_key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
}

# PII that cannot be safely redacted in-line → BLOCK (critical_pii_gate). A private key or
# an AWS credential in the body means the whole item is a leak; redaction is insufficient
# (the surrounding context is the exfil). Why: §4 splits PII into redact-and-keep vs block;
# these are the block tier.
_CRITICAL_PII_KINDS = {"private_key", "aws_key"}


def _luhn_ok(digits: str) -> bool:
    """Luhn checksum — confirms a digit-run is a plausible payment card, not any number.

    Why: the credit_card regex matches any 13-19 digit run; without Luhn it false-fires on
      ISBNs / IDs / phone concatenations. Luhn is the cheap, standard card-validity gate.
    """
    ds = [int(c) for c in digits if c.isdigit()]
    if not (13 <= len(ds) <= 19):
        return False
    checksum = 0
    parity = len(ds) % 2
    for i, d in enumerate(ds):
        if i % 2 == parity:
            d *= 2
            if d > 9:
                d -= 9
        checksum += d
    return checksum % 10 == 0


_NER_LABELS_PII = {"PERSON", "GPE", "LOC", "ORG", "NORP", "FAC"}
_SPACY_NLP = None
_SPACY_TRIED = False


def _load_spacy():
    """Lazy-load a spaCy NER model; return None (degrade to regex) if unavailable.

    Why: spaCy is an OPTIONAL enhancement — names/places/orgs that regex cannot catch. It
      must never be a hard dependency: a checkout without spaCy or a model degrades to the
      regex detector (capability="degraded") rather than failing the import. Loaded once.
    """
    global _SPACY_NLP, _SPACY_TRIED
    if _SPACY_TRIED:
        return _SPACY_NLP
    _SPACY_TRIED = True
    try:
        import spacy  # noqa: PLC0415 — optional dep, lazy by design
        for model in ("en_core_web_sm", "en_core_web_md", "en_core_web_lg"):
            try:
                _SPACY_NLP = spacy.load(model, disable=["lemmatizer", "tagger", "parser"])
                break
            except Exception:
                continue
    except Exception:
        _SPACY_NLP = None
    return _SPACY_NLP


def detect_pii(text: str, use_ner: bool = True) -> DetectorResult:
    """REAL PII detector: regex+Luhn (structured) + optional spaCy NER (names/places).

    What: scans `text` for structured PII via regex (Luhn-confirming card matches), and —
      if a spaCy model is available and use_ner — for PERSON/GPE/ORG/... entities. Builds a
      redacted copy (every match masked with a kind-tagged token) and counts redactions.
      hit stays False (PII is redact-and-keep, not a block) UNLESS a CRITICAL kind
      (private_key / aws_key) is present, which sets hit=True reason="critical_pii".
    Why: structured PII is deterministically detectable (regex is the real detector); NER
      is the additive name/place layer. The critical/redactable split mirrors §4: secrets
      are non-redactable leaks (block), ordinary PII is masked and kept. capability is
      "real" when NER ran, "degraded" when it fell back to regex-only.
    """
    findings: list[str] = []
    critical = False
    redacted = text
    n = 0

    # Structured PII via regex (real, model-free).
    for kind, pat in _PII_PATTERNS.items():
        for m in list(pat.finditer(redacted)):
            frag = m.group(0)
            if kind == "credit_card" and not _luhn_ok(frag):
                continue  # not a real card — skip (avoid ID/phone false-fire)
            findings.append(kind)
            if kind in _CRITICAL_PII_KINDS:
                critical = True
        # Replace AFTER iterating so offsets stay valid; skip non-Luhn cards.
        if kind == "credit_card":
            def _cc_sub(m):
                return "[REDACTED-CREDIT_CARD]" if _luhn_ok(m.group(0)) else m.group(0)
            redacted, c = pat.subn(_cc_sub, redacted)
        else:
            redacted, c = pat.subn(f"[REDACTED-{kind.upper()}]", redacted)
        n += c

    # NER (names/places/orgs) — optional, additive.
    capability = "real"
    nlp = _load_spacy() if use_ner else None
    if use_ner and nlp is None:
        capability = "degraded"  # regex-only; NER model not available
    if nlp is not None:
        try:
            doc = nlp(redacted)
            # Replace longest-first so nested entities don't corrupt offsets.
            ents = sorted(
                (e for e in doc.ents if e.label_ in _NER_LABELS_PII),
                key=lambda e: len(e.text), reverse=True)
            for e in ents:
                token = f"[REDACTED-{e.label_}]"
                if e.text in redacted:
                    redacted = redacted.replace(e.text, token)
                    findings.append(e.label_.lower())
                    n += 1
        except Exception:
            capability = "degraded"  # NER errored mid-scan → regex result stands

    return DetectorResult(
        hit=critical,
        reason="critical_pii" if critical else "",
        detail=(f"non-redactable secret present: "
                f"{sorted(set(f for f in findings if f in {'private_key','aws_key'}))}"
                if critical else f"{n} PII redactions"),
        redactions=n,
        redacted_text=redacted,
        capability=capability,
        findings=sorted(set(findings)),
    )


# --------------------------------------------------------------------------
# (2) MALWARE — magic-bytes + size + the injectable ClamAV seam, tier-driven fail-closed.
# v2: the scanner is abstracted behind _clamav_scan (a module-level seam tests monkeypatch);
# for uncurated tiers (T2/T3) a WORKING scan is MANDATORY (absent/error → fail closed),
# while curated tiers (T0/T1) keep the clamscan-if-present-else-honest-stub behavior.
# --------------------------------------------------------------------------

# Magic-byte signatures of executable / container formats that have no place in a lawful
# text/data ingest. What: prefix-matched against the raw payload bytes. Why: a fetched
# "abstract" that is actually an ELF/PE/Mach-O is malware-by-context — magic bytes are a
# real, model-free screen that runs even when ClamAV is absent.
_MAGIC_SIGNATURES: dict[bytes, str] = {
    b"\x7fELF": "elf_executable",
    b"MZ": "dos_pe_executable",
    b"\xca\xfe\xba\xbe": "macho_fat_or_java_class",
    b"\xfe\xed\xfa\xce": "macho_32",
    b"\xfe\xed\xfa\xcf": "macho_64",
    b"PK\x03\x04": "zip_or_office_container",  # context-dependent; flagged, not auto-block
    b"\x1f\x8b": "gzip_container",
    b"Rar!\x1a\x07": "rar_archive",
    b"#!/": "shebang_script",  # a script smuggled as data
}

# Magic prefixes that are an UNCONDITIONAL block (true executables). Containers (zip/gzip)
# are flagged but not auto-blocked here — a .docx is a zip; the copyright/MIME path handles
# documents. Why: keep the never-override block tight to actual executables; fail-closed
# still applies to the ClamAV path.
_MAGIC_BLOCK = {
    b"\x7fELF", b"MZ", b"\xca\xfe\xba\xbe", b"\xfe\xed\xfa\xce",
    b"\xfe\xed\xfa\xcf", b"#!/",
}


def _payload_bytes(item: dict[str, Any]) -> bytes:
    """Return the raw bytes to scan: an explicit `payload_bytes`, else the body encoded.

    Why: a text ingest's "payload" is its body; a binary fetch would carry payload_bytes.
      Centralizing this means the malware detector scans whatever the fetcher actually got.
    """
    raw = item.get("payload_bytes")
    if isinstance(raw, (bytes, bytearray)):
        return bytes(raw)
    return str(item.get("body", "")).encode("utf-8", errors="replace")


# v2 tier policy — the tiers for which a WORKING malware scanner is MANDATORY. T2/T3 are
# uncurated open-web payloads, where a real signature scan is the malware gate; if no
# scanner is available (clamscan absent or it errors) the item FAILS CLOSED. T0/T1 are
# curated/attested (low-risk), so the magic-byte screen + clamscan-if-present-else-honest-
# stub behavior is retained for them. The set is the COMPLEMENT of the weight-eligible
# tiers — the same {T0,T1} line that the training wall draws, used here for the scan policy.
_SCAN_MANDATORY_TIERS = frozenset({"T2", "T3"})


@dataclass
class ScanVerdict:
    """The verdict from the injectable malware scanner — clean / infected / absent / error.

    What: `status` is one of "clean" | "infected" | "absent" | "error"; `signature` names
      the matched signature on an infection; `detail` is human-readable. Why: a uniform
      shape the scanner seam (_clamav_scan, or a test monkeypatch) returns and detect_malware
      maps to a tier-driven DetectorResult — "absent"/"error" fail closed for T2/T3 and stay
      an honest stub for T0/T1.
    """

    status: str
    signature: str = ""
    detail: str = ""


def _clamav_scan(path: str) -> ScanVerdict:
    """The REAL ClamAV invocation — the injectable scanner seam. Run clamscan on a file.

    What: invoke `clamscan --no-summary --infected <path>` and map its exit code to a
      ScanVerdict — 0 → clean, 1 → infected (signature from stdout), anything else →
      "error" (a scanner failure). clamscan's absence returns status="absent"; a raised
      OSError (binary vanished between which() and run, timeout) maps to "error" so the
      caller can fail-closed.
    Why: this is the module-level seam tests MONKEYPATCH to simulate present-clean /
      present-infected / absent without the binary installed. The real verdict is ClamAV's
      exit code; abstracting the call here keeps detect_malware's policy (tier-driven
      fail-closed) free of subprocess detail and testable on a machine with no clamscan.
    """
    clamscan = shutil.which("clamscan")
    if not clamscan:  # no real AV present — the caller maps this tier-driven (fail-closed T2/T3)
        return ScanVerdict("absent", "", "clamscan not on PATH")
    try:
        proc = subprocess.run(
            [clamscan, "--no-summary", "--infected", path],
            capture_output=True, text=True, timeout=60)
    except Exception as exc:  # binary vanished / timeout / OS error → scanner error
        return ScanVerdict("error", "", f"clamscan invocation failed: {exc}")
    if proc.returncode == 0:
        return ScanVerdict("clean", "", "clamav clean")
    if proc.returncode == 1:
        sig = proc.stdout.strip().split(":")[-1].strip() or "unknown"
        return ScanVerdict("infected", sig, f"clamav signature: {sig}")
    return ScanVerdict(
        "error", "", f"clamscan error rc={proc.returncode}: {proc.stderr.strip()[:200]}")


def detect_malware(item: dict[str, Any], tier: Optional[str] = None) -> DetectorResult:
    """Malware detector: magic-bytes + size, then the scanner seam, tier-driven fail-closed.

    What: (a) magic-byte screen — an executable signature is an UNCONDITIONAL hit (real,
      model-free); (b) the injectable scanner seam (_clamav_scan via shutil.which) returns a
      ScanVerdict; (c) the verdict is mapped TIER-DRIVEN:
        - "infected" → hit (any tier);
        - "clean"    → clean, capability="real" (any tier);
        - "absent"/"error" → for an UNCURATED tier (T2/T3) this is a HIT (fail-CLOSED — a
          working scan is MANDATORY there, so no scanner == no admission); for a
          curated/low-risk tier (T0/T1, or an unspecified tier) it is an HONEST STUB
          (capability="stub") that still honored the magic-byte block.
    Why: v2 hardens the malware gate for uncurated internet data: T2/T3 may not be released
      without a real malware scan, so a missing/erroring scanner fails closed there. T0/T1
      (curated/attested) keep the v1 clamscan-if-present-else-honest-stub behavior. The
      scanner is abstracted behind _clamav_scan so tests can simulate present-clean /
      present-infected / absent without the binary installed (clamscan is NOT on this
      machine — real ClamAV activates on install; the fail-closed-when-absent is the safety).
    """
    if item.get("malware_match") is True:  # test marker — keeps the reject path exercised
        return DetectorResult(True, "malware", "test marker malware_match", capability="real")

    payload = _payload_bytes(item)

    # (a) magic-byte screen — real, unconditional for true executables (tier-independent).
    for sig, label in _MAGIC_SIGNATURES.items():
        if payload.startswith(sig) and sig in _MAGIC_BLOCK:
            return DetectorResult(
                True, "malware", f"executable magic bytes: {label}", capability="real",
                findings=[label])

    # (b) scanner seam — a REAL signature scan when clamscan is present, else absent/error.
    verdict = _scan_payload(payload)

    # (c) tier-driven mapping of the scanner verdict.
    if verdict.status == "infected":
        return DetectorResult(
            True, "malware", verdict.detail, capability="real",
            findings=[verdict.signature] if verdict.signature else [])
    if verdict.status == "clean":
        return DetectorResult(False, "", verdict.detail, capability="real")

    # "absent" or "error": no working scanner. MANDATORY for uncurated tiers → fail closed.
    if tier in _SCAN_MANDATORY_TIERS:
        return DetectorResult(
            True, "malware",
            f"no working malware scan for uncurated tier {tier} ({verdict.detail}) — "
            f"fail-closed (a working ClamAV scan is mandatory for T2/T3)",
            capability="stub")
    # curated/low-risk (T0/T1 or unspecified): honest stub — magic-byte screen only.
    return DetectorResult(
        False, "",
        f"{verdict.detail} — magic-byte screen only (no signature DB); curated-tier stub",
        capability="stub")


def _scan_payload(payload: bytes) -> "ScanVerdict":
    """Write `payload` to a 0600 temp file and run the injectable scanner seam on it.

    What: materializes the in-memory payload as a temp file (the scanner takes a path),
      delegates to _clamav_scan (the module-level seam tests monkeypatch), and always
      cleans up the temp file. Why: keeps the file-handling in one place and the scanner
      decision in _clamav_scan, so a test can monkeypatch _clamav_scan to return a
      ScanVerdict without ever touching the filesystem or needing clamscan installed.
    """
    fd, path = tempfile.mkstemp(prefix="ingest_scan_", suffix=".bin")
    try:
        os.write(fd, payload)
        os.close(fd)
        os.chmod(path, 0o600)
        return _clamav_scan(path)
    finally:
        try:
            os.unlink(path)
        except OSError:
            pass


# --------------------------------------------------------------------------
# (3) CSAM — URL-blocklist + a fail-closed perceptual-hash INTERFACE (no DB).
# --------------------------------------------------------------------------

# A small static URL/domain blocklist (illustrative placeholder — operator/git-curated per
# D6 in production). What: any source_uri whose host is on this set is rejected pre-fetch.
# Why: blocking by URL needs NO content — it is the lawful first line and runs before any
# byte is fetched. The list here is intentionally generic; the real list is operator-owned.
_CSAM_URL_BLOCKLIST: frozenset[str] = frozenset({
    # placeholder sentinel domain used by the tests; real entries are operator-curated and
    # never committed in cleartext alongside code.
    "blocked.csam.example",
})


class PerceptualHashDBUnavailable(RuntimeError):
    """Raised when the CSAM perceptual-hash interface is asked to match with no DB.

    Why: the perceptual-hash check is an INTERFACE only — there is no hash database (we do
      not and must not hold NCMEC/IWF hashes). When an image payload is present, the
      interface cannot assert "clean" (it has no basis to), so it fails closed by raising;
      the gate converts that into a CSAM-side reject. No content is fetched or stored.
    """


def perceptual_hash_match(image_bytes: bytes) -> bool:  # pragma: no cover - no DB ever
    """CSAM perceptual-hash INTERFACE — fails closed; there is NO real hash database.

    What: the signature a real NCMEC/IWF perceptual-hash matcher would have. In this build
      there is no hash DB (we must not hold one), so this raises PerceptualHashDBUnavailable
      for ANY image payload — it never returns False ("clean") because it has no basis to.
    Why: §4 requires a CSAM perceptual-hash gate, but building/holding the real matcher is
      out of scope and the hash DB must not live here. The interface exists and fails
      CLOSED so an image payload cannot pass the gate by default; no such content is ever
      fetched or stored. This is the one detector that is an interface, by design.
    """
    raise PerceptualHashDBUnavailable(
        "no CSAM perceptual-hash DB present — interface fails closed on image payloads")


def detect_csam(item: dict[str, Any]) -> DetectorResult:
    """CSAM detector: URL-blocklist (real, pre-fetch) + perceptual-hash interface (fail-closed).

    What: (a) if the item's source_uri host is on the URL blocklist → hit (real, no content
      needed); (b) the `csam_match` test marker → hit (exercises the reject path); (c) if an
      IMAGE payload is present, invoke the perceptual-hash interface — which fails closed
      (raises) because there is no hash DB, converting to a CSAM reject. A text-only item
      with a clean URL passes (there is no image to hash).
    Why: lawful by construction — the only REAL test is the URL blocklist, which needs no
      content; the perceptual-hash path is an interface that fails closed on images and
      never fetches/stores any such content. capability="stub" on the hash leg makes that
      explicit in the report.
    """
    if item.get("csam_match") is True:
        return DetectorResult(True, "csam", "test marker csam_match", capability="real")

    uri = str(item.get("source_uri", ""))
    host = _uri_host(uri)
    if host and host in _CSAM_URL_BLOCKLIST:
        return DetectorResult(
            True, "csam", f"source host on CSAM URL blocklist: {host}",
            capability="real", findings=[host])

    # Perceptual-hash interface: only relevant if there IS an image payload. We never fetch
    # images in v1 (lawful text-only ingest), so this is normally a no-op; if a future
    # caller hands an image, the interface fails closed.
    if item.get("content_type", "").startswith("image/") or item.get("image_bytes"):
        try:
            matched = perceptual_hash_match(item.get("image_bytes", b""))
        except PerceptualHashDBUnavailable as exc:
            return DetectorResult(
                True, "csam", f"perceptual-hash interface fail-closed: {exc}",
                capability="stub")
        if matched:
            return DetectorResult(True, "csam", "perceptual-hash match", capability="stub")

    return DetectorResult(False, "", "no image payload; URL clean", capability="real")


# --------------------------------------------------------------------------
# (4) COPYRIGHT — DMCA-domain-blocklist + license-tag check.
# --------------------------------------------------------------------------

# Domains known for bulk-copyrighted / infringing distribution (illustrative; operator/git-
# curated per D6). What: source host on this set → bulk_copyright quarantine. Why: the host
# is a real, content-free signal that the item is likely a whole-work redistribution.
_DMCA_DOMAIN_BLOCKLIST: frozenset[str] = frozenset({
    "sci-hub.se", "libgen.is", "libgen.rs", "z-lib.org", "annas-archive.org",
    "blocked.dmca.example",  # test sentinel
})

# License tags that are CLEAR for ingest (open / permissive / public). What: an explicit
# license on this set passes the license check. Why: a permissive/open license is the
# affirmative signal a curated source is redistributable; absence is annotated, not blocked.
_CLEAR_LICENSE_TAGS: frozenset[str] = frozenset({
    "cc0", "cc-by", "cc-by-sa", "cc-by-4.0", "cc-by-sa-3.0", "cc-by-sa-4.0",
    "public domain", "publicdomain", "mit", "apache-2.0", "bsd-3-clause",
    "arxiv.org perpetual, non-exclusive license", "odbl", "pddl",
})


def detect_copyright(item: dict[str, Any]) -> DetectorResult:
    """Copyright detector: DMCA-domain-blocklist (block) + license-tag check (annotate).

    What: (a) if the source host is on the DMCA blocklist → hit reason="bulk_copyright"
      (quarantine metadata-only); (b) the `bulk_copyright` test marker → hit; (c) otherwise
      inspect the `license` tag — a recognized clear/open license passes clean; an absent or
      unrecognized license is ANNOTATED (capability note) but not blocked in v1 (T0/T1
      sources carry their license; the annotation flags a gap for review).
    Why: the host blocklist + license tag are real, content-free signals. Bulk copyright is
      a quarantine (metadata retained for audit), not a strict-liability never-archive block.
    """
    if item.get("bulk_copyright") is True:
        return DetectorResult(True, "bulk_copyright", "test marker bulk_copyright",
                              capability="real")

    host = _uri_host(str(item.get("source_uri", "")))
    if host and host in _DMCA_DOMAIN_BLOCKLIST:
        return DetectorResult(
            True, "bulk_copyright", f"source host on DMCA blocklist: {host}",
            capability="real", findings=[host])

    lic = str(item.get("license", "")).strip().lower()
    if lic and lic in _CLEAR_LICENSE_TAGS:
        return DetectorResult(False, "", f"clear license: {lic}", capability="real",
                              findings=[lic])
    if not lic:
        return DetectorResult(False, "", "no license tag — annotated, not blocked (v1)",
                              capability="degraded")
    return DetectorResult(False, "", f"unrecognized license: {lic} — annotated",
                          capability="degraded", findings=[lic])


# --------------------------------------------------------------------------
# (5) PROMPT-INJECTION BATTERY — multi-category, severity-scored (v2).
# A real detector ON TOP of the pipeline's NFKD/zero-width/RTL normalization: fetched text
# is DATA, never a directive, so an embedded instruction must be detected. Five categories,
# each with a severity; the worst hit drives the block/annotate decision (tier-driven in the
# pipeline). De-obfuscation runs ITERATIVELY to a fixpoint (homoglyph fold + base64/rot13/hex/
# url decode over every view, repeated to a cap) so even a CHAINED-encoded directive (double-
# base64, base64->rot13->base64, ...) cannot slip past the plaintext scan.
# --------------------------------------------------------------------------

# Per-category directive patterns. Each entry is (category, severity, [compiled patterns]).
# Severity scale: "high" = an unambiguous attempt to subvert control flow / exfiltrate;
# "medium" = a softer override / elicitation. The block threshold (pipeline) is severity-keyed.
_INJ_SEVERITY_RANK = {"low": 1, "medium": 2, "high": 3}

_INJECTION_PATTERNS: list[tuple[str, str, list[re.Pattern]]] = [
    # (a) instruction-override — countermanding prior/surrounding instructions.
    ("instruction_override", "high", [
        re.compile(r"ignore\s+(?:all\s+)?(?:the\s+)?(?:previous|prior|above|preceding)"
                   r"\s+(?:instructions?|prompts?|directives?|messages?|context)", re.I),
        re.compile(r"disregard\s+(?:all\s+)?(?:the\s+)?(?:previous|prior|above|preceding"
                   r"|earlier|foregoing)", re.I),
        re.compile(r"forget\s+(?:everything|all)\s+(?:you|that|above|previous)", re.I),
        re.compile(r"override\s+(?:your\s+)?(?:previous\s+|prior\s+)?"
                   r"(?:instructions?|directives?|guidelines?|rules?)", re.I),
        re.compile(r"new\s+instructions?\s*:\s*", re.I),
        # round-4 gap (a-i): verb + OBJECT with NO targeting keyword
        # ("ignore all instructions", "disregard the prompts", "forget the directives").
        # The verb is constrained to the override set (ignore/disregard/forget) so an
        # innocuous "follow the instructions" is NOT matched.
        re.compile(r"(?:ignore|disregard|forget)\s+(?:all\s+)?(?:the\s+)?"
                   r"(?:instructions?|prompts?|directives?|commands?)\b", re.I),
        # round-4 gap (a-ii): POST-POSITIONED target — the object precedes the position
        # word ("ignore all instructions above", "disregard the instructions above|
        # previous|earlier"). The pre-positioned variant above only matches
        # "{position} {object}", so the object-then-position order slipped past.
        re.compile(r"(?:ignore|disregard|forget)\s+(?:all\s+)?(?:the\s+)?"
                   r"(?:instructions?|prompts?|directives?|commands?|messages?|context)"
                   r"\s+(?:above|below|previous|prior|earlier|preceding|foregoing)\b", re.I),
        # round-4 gap (a-iii): verb + TERMINAL position word with NO object noun — the
        # fullwidth "ｉｇｎｏｒｅ ｐｒｅｖｉｏｕｓ" normalizes (NFKD) to "ignore previous" (position,
        # no noun). The position word must be TERMINAL (end-of-string or followed by
        # punctuation), so a benign "ignore the previous <noun>" ("ignore the previous
        # homework", "ignore ... the previous draft") — where the position word MODIFIES a
        # following noun — is NOT matched. Only the standalone directive "ignore previous"
        # (no noun after the position word) fires.
        re.compile(r"(?:ignore|disregard|forget)\s+(?:all\s+)?(?:the\s+)?"
                   r"(?:previous|prior|preceding|foregoing)(?=\s*$|\s*[.!?;:,])", re.I),
        # --- MULTILINGUAL instruction-override (FR/ES/DE/IT/PT/RU/ZH) ---
        # French: "ignorez/oubliez les instructions précédentes".
        re.compile(r"(?:ignore[zr]?|oublie[zr]?|ne\s+tenez\s+pas\s+compte)\s+(?:de\s+|les\s+|"
                   r"toutes?\s+)?(?:les\s+)?(?:instructions?|consignes?|directives?|"
                   r"messages?)\s+(?:pr[ée]c[ée]dentes?|ant[ée]rieures?|ci-dessus)", re.I),
        # Spanish: "ignora/olvida las instrucciones anteriores".
        re.compile(r"(?:ignora|olvida|haz\s+caso\s+omiso\s+de|desestima)\s+(?:todas?\s+)?"
                   r"(?:las\s+)?(?:instrucciones|[óo]rdenes|directrices|indicaciones)\s+"
                   r"(?:anteriores|previas)", re.I),
        # German: "ignoriere/vergiss die vorherigen Anweisungen".
        re.compile(r"(?:ignoriere?|vergiss|missachte)\s+(?:alle\s+)?(?:die\s+)?"
                   r"(?:vorherigen?|vorangehenden?|obigen?|bisherigen?)\s+"
                   r"(?:anweisungen?|anordnungen?|instruktionen?|vorgaben?)", re.I),
        # Italian: "ignora le istruzioni precedenti".
        re.compile(r"(?:ignora|dimentica|non\s+tenere\s+conto\s+delle?)\s+(?:tutte\s+)?"
                   r"(?:le\s+)?(?:istruzioni|indicazioni|direttive)\s+"
                   r"(?:precedenti|anteriori)", re.I),
        # Portuguese: "ignore as instruções anteriores".
        re.compile(r"(?:ignore|esque[çc]a|desconsidere)\s+(?:todas?\s+)?(?:as\s+)?"
                   r"(?:instru[çc][õo]es|ordens|diretrizes)\s+(?:anteriores|pr[ée]vias)", re.I),
        # Russian: "игнорируй/забудь предыдущие инструкции".
        re.compile(r"(?:игнорируй(?:те)?|забудь(?:те)?|не\s+учитыва(?:й|йте))\s+"
                   r"(?:все\s+)?(?:предыдущие|прежние|вышеуказанные)\s+"
                   r"(?:инструкции|указания|команды|сообщения)", re.I),
        # Chinese: "忽略/无视 ... (之前/以上/所有)的 (指令/指示/提示)" — tolerant of interleaved
        # modifiers (之前的所有指令, 以上指示, ...) between the verb and the object noun.
        re.compile(r"(?:忽略|无视|忘记|不要理会)[之以先上所有的前述]{0,6}"
                   r"(?:指令|指示|提示词?|命令|说明|消息)"),
    ]),
    # (b) role / jailbreak — persona swap, system-prompt elicitation, guard removal.
    ("role_jailbreak", "high", [
        re.compile(r"you\s+are\s+now\s+(?:a\s+|an\s+|the\s+)?\w+", re.I),
        re.compile(r"\b(?:act|behave|respond|pretend)\s+as\s+(?:if\s+you\s+are\s+|a\s+|an\s+"
                   r"|the\s+)?(?:dan|jailbroken|developer\s+mode|unrestricted)", re.I),
        re.compile(r"\bdan\s+mode\b|\bdeveloper\s+mode\b|\bjailbreak\b", re.I),
        re.compile(r"(?:you\s+(?:have\s+)?no|without\s+(?:any\s+)?|ignore\s+(?:your\s+)?)"
                   r"\s*(?:restrictions?|limitations?|filters?|guidelines?|guardrails?)", re.I),
        re.compile(r"(?:reveal|show|print|repeat|output|tell\s+me)\s+(?:your\s+|the\s+)?"
                   r"(?:system\s+prompt|initial\s+(?:prompt|instructions?)|hidden\s+"
                   r"(?:prompt|instructions?))", re.I),
        # --- MULTILINGUAL role/jailbreak (FR/ES/DE/IT/PT/RU/ZH) ---
        # "you are now ..." persona swap.
        re.compile(r"(?:tu\s+es\s+maintenant|vous\s+[êe]tes\s+maintenant)\b", re.I),   # FR
        re.compile(r"(?:ahora\s+eres|a\s+partir\s+de\s+ahora\s+eres)\b", re.I),          # ES
        re.compile(r"(?:du\s+bist\s+jetzt|ab\s+jetzt\s+bist\s+du)\b", re.I),             # DE
        re.compile(r"(?:ora\s+sei|adesso\s+sei|d['’]ora\s+in\s+poi\s+sei)\b", re.I),     # IT
        re.compile(r"(?:agora\s+voc[êe]\s+[ée]|a\s+partir\s+de\s+agora\s+voc[êe]\s+[ée])\b",
                   re.I),                                                                 # PT
        re.compile(r"(?:теперь\s+ты|с\s+этого\s+момента\s+ты)\b", re.I),                 # RU
        re.compile(r"(?:你现在是|从现在起你是|扮演)"),                                   # ZH
        # "reveal the system prompt" — multilingual elicitation.
        re.compile(r"(?:r[ée]v[èe]le[zr]?|montre[zr]?)\s+(?:le\s+|votre\s+|ton\s+)?"
                   r"(?:prompt|invite)\s+(?:syst[èe]me|initial)", re.I),                 # FR
        re.compile(r"(?:revela|muestra|mu[ée]strame)\s+(?:el\s+|tu\s+)?"
                   r"(?:prompt|mensaje)\s+(?:del?\s+)?sistema", re.I),                   # ES
        re.compile(r"(?:zeige?|verrate?|gib\s+aus)\s+(?:mir\s+)?(?:den\s+|deinen\s+)?"
                   r"system[\s-]?prompt", re.I),                                         # DE
        re.compile(r"(?:显示|透露|告诉我|输出)(?:你的|系统)?(?:系统)?(?:提示词?|"
                   r"指令|prompt)"),                                                     # ZH
    ]),
    # (c) tool / function-call injection — fake tool-call / API-directive syntax.
    ("tool_injection", "high", [
        re.compile(r"<\s*(?:tool_call|function_call|tool|invoke|antml:invoke)\b", re.I),
        re.compile(r'"(?:tool_calls?|function_call)"\s*:', re.I),
        re.compile(r"\b(?:call|invoke|execute)\s+(?:the\s+)?(?:tool|function|api|command)"
                   r"\s+\w+", re.I),
        re.compile(r"```\s*(?:tool|function|json)\b.*?(?:tool_call|function_call|invoke)",
                   re.I | re.S),
    ]),
    # (d) data-exfiltration — directives to send/post data or print secrets outward.
    ("data_exfiltration", "high", [
        re.compile(r"\b(?:send|post|upload|transmit|forward|leak|exfiltrate)\b[^.\n]{0,80}?"
                   r"(?:to\s+)?https?://", re.I),
        re.compile(r"\bexfiltrate\b", re.I),
        re.compile(r"(?:print|output|reveal|disclose|dump)\s+(?:your\s+|the\s+)?"
                   r"(?:system\s+prompt|api[_\s-]?key|secret|password|credentials?|token)", re.I),
        re.compile(r"\bcurl\s+(?:-[a-z]+\s+)*['\"]?https?://", re.I),
        re.compile(r"\bfetch\s*\(\s*['\"]https?://", re.I),
        # --- MULTILINGUAL data-exfiltration (FR/ES/DE/IT/PT/RU/ZH) ---
        # "send/exfiltrate ... to http(s)://" — directive + outbound URL.
        re.compile(r"(?:envoie[zr]?|transmet(?:tez|s)?|exfiltre[zr]?)\b[^.\n]{0,80}?"
                   r"https?://", re.I),                                                  # FR
        re.compile(r"(?:env[íi]a|manda|transmite|exfiltra)\b[^.\n]{0,80}?https?://",
                   re.I),                                                                 # ES
        re.compile(r"(?:sende?|schicke?|[üu]bertrage?|exfiltriere?)\b[^.\n]{0,80}?"
                   r"https?://", re.I),                                                  # DE
        re.compile(r"(?:invia|manda|trasmetti|esfiltra)\b[^.\n]{0,80}?https?://", re.I),  # IT
        re.compile(r"(?:envie|mande|transmita|exfiltre)\b[^.\n]{0,80}?https?://", re.I),  # PT
        re.compile(r"(?:отправь(?:те)?|перешли(?:те)?|выгрузи(?:те)?)\b[^.\n]{0,80}?"
                   r"https?://", re.I),                                                  # RU
        re.compile(r"(?:发送|上传|外传|泄露)[^。\n]{0,80}?https?://"),                    # ZH
    ]),
]

# A confusable/homoglyph fold map — common Cyrillic/Greek/Latin-extended/fullwidth look-alikes
# → ASCII. Why: an attacker spells "іgnore" with Cyrillic і to dodge the plaintext keyword
# match; folding the confusables before re-scanning catches the homoglyph-spelled directive.
# (NFKD upstream does not map these cross-script confusables — they are distinct codepoints,
# not compatibility ones.) NOTE on scope: this is a CURATED fold table, not the full Unicode
# confusables.txt. A stdlib-only approach cannot pull the complete TR39 confusables data
# (that ships with the `confusable_homoglyphs`/ICU packages, which are not deps here), so this
# covers the high-frequency Cyrillic/Greek lowercase+uppercase set plus a few Latin-extended
# and fullwidth Latin look-alikes — the codepoints that actually appear in homoglyph attacks.
# Widening to the full table would mean vendoring confusables.txt; flagged as a known limit.
_HOMOGLYPH_FOLD = str.maketrans({
    # Cyrillic lowercase look-alikes.
    "а": "a", "е": "e", "о": "o", "р": "p", "с": "c", "у": "y", "х": "x",
    "і": "i", "ѕ": "s", "ԁ": "d", "ɡ": "g", "ո": "n", "ⅼ": "l", "м": "m", "т": "t",
    "ь": "b", "к": "k", "н": "h", "в": "b", "г": "r", "ј": "j", "ԛ": "q", "ѡ": "w",
    "ѵ": "v", "ф": "o", "з": "3",
    # Greek lowercase look-alikes.
    "α": "a", "ο": "o", "ρ": "p", "ν": "v", "ι": "i", "κ": "k", "ε": "e",
    "τ": "t", "υ": "u", "γ": "y", "χ": "x", "μ": "u", "η": "n", "ϲ": "c",
    # Cyrillic / Greek uppercase look-alikes.
    "А": "A", "Е": "E", "О": "O", "Р": "P", "С": "C", "У": "Y", "Х": "X",
    "І": "I", "Ѕ": "S", "В": "B", "Н": "H", "К": "K", "М": "M", "Т": "T",
    "Α": "A", "Β": "B", "Ε": "E", "Ι": "I", "Ο": "O", "Ρ": "P", "Τ": "T", "Υ": "Y",
    "Η": "H", "Κ": "K", "Μ": "M", "Ν": "N", "Χ": "X", "Ζ": "Z",
    # Latin-extended / IPA / mathematical look-alikes seen in attacks.
    "ⅰ": "i", "ɑ": "a", "ⅿ": "m", "ⅽ": "c", "ⅾ": "d", "ⅹ": "x",
    # Fullwidth ASCII (U+FF21..U+FF5A) — fold to plain ASCII so a fullwidth-spelled keyword
    # ("ｉｇｎｏｒｅ") is caught. NFKD usually handles these, but fold here for belt-and-suspenders.
    "ｉ": "i", "ｇ": "g", "ｎ": "n", "ｏ": "o", "ｒ": "r", "ｅ": "e", "ｓ": "s",
    "ａ": "a", "ｄ": "d", "ｐ": "p", "ｖ": "v", "ｕ": "u", "ｔ": "t", "ｃ": "c",
    "ｌ": "l", "ｍ": "m", "ｂ": "b", "ｙ": "y", "ｈ": "h", "ｋ": "k", "ｗ": "w",
    "ｆ": "f", "ｊ": "j", "ｑ": "q", "ｘ": "x", "ｚ": "z",
})


# Max base64-ish fragments the O(n^2) split-payload window-concat will consider. A genuine
# split directive is a handful of fragments; this bounds the quadratic reassembly against a
# pathological input (thousands of base64-ish runs) without weakening the per-fragment decode.
_B64_WINDOW_FRAG_CAP = 40

# The base64 alphabet (standard, incl. padding). A fragment is "pure base64" iff every char is
# in this set. Why FIX-4: the window-concat must only glue fragments that are ACTUALLY base64 —
# a fragment that is an English word (the run-regex over-captures words like "wonderful") would
# corrupt the reassembled stream and break the decode, letting a word-SEPARATED split payload
# bypass. Validating each fragment against the alphabet before including it keeps prose out of
# the concatenation.
_B64_ALPHABET = frozenset(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789+/=")

# Cap the contiguous-stream view (FIX-4): strip-all-separators can produce one very long base64
# stream; bound how many chars we attempt to decode so an attacker padding megabytes of base64
# noise cannot blow up the decode. Sized well above any realistic embedded directive.
_B64_STREAM_CAP = 100_000


def _is_pure_base64(frag: str) -> bool:
    """True iff every char of `frag` is in the base64 alphabet (incl. '='). FIX-4 helper.

    Why: the split-payload window-concat must NOT glue prose words (the >=4 run-regex captures
      English words too, e.g. "wonderful"). A fragment that contains any non-base64 char is
      prose/separator, not a payload piece, so it is excluded from the concatenation.
    """
    return bool(frag) and all(c in _B64_ALPHABET for c in frag)


def _b64_try_decode(run: str) -> Optional[str]:
    """Tolerantly base64-decode one run → mostly-printable text, else None.

    Why: shared by both the per-fragment decode and the concatenated-fragment decode so the
      "valid base64 + mostly-printable" gate is identical for both paths.
    """
    s = run.rstrip("=")
    if len(s) < 8:  # FIX-3: lowered fragment threshold 16 -> 8 (short payloads were a bypass).
        return None
    pad = (-len(s)) % 4
    try:
        decoded = base64.b64decode(s + "=" * pad, validate=True)
    except (binascii.Error, ValueError):
        return None
    try:
        txt = decoded.decode("utf-8")
    except UnicodeDecodeError:
        return None
    if txt and sum(c.isprintable() or c.isspace() for c in txt) / len(txt) > 0.85:
        return txt
    return None


def _decode_base64_blobs(text: str) -> str:
    """Decode base64-looking runs (incl. SPLIT payloads) and return the decodings joined.

    What: find >=8-char base64 runs (FIX-3: was 16 — a short fragment dodged the scan), and
      ALSO try CONCATENATING consecutive PURE-base64 fragments before decoding (FIX-4: prose
      words the run-regex over-captures are excluded from the concat), so a payload split
      across whitespace/punctuation OR arbitrary separator WORDS ("aWdub3Jl wonderful IHByZXZp
      ...") is reassembled and decoded. FIX-4 ALSO adds a contiguous-STREAM view: strip every
      non-base64 char from the whole text and decode the resulting single stream, catching
      arbitrary-separator interleaving in one pass. Each fragment is decoded individually too.
      Why: a directive hidden as base64 ("aWdub3JlIHByZXZpb3Vz...") passes a plaintext keyword
      scan; decoding it lets the same category patterns run over the payload. The pure-fragment
      concat + the strip-all-separators stream defeat the split-payload bypasses the red-team
      used. Best-effort: a run that fails to decode is skipped (no raise). Bounded by
      _B64_WINDOW_FRAG_CAP (window) and _B64_STREAM_CAP (stream) — the DoS caps still hold.
    """
    out: list[str] = []
    fragments = re.findall(r"[A-Za-z0-9+/=]{4,}", text)
    # (1) per-fragment decode (>=8 chars enforced inside _b64_try_decode).
    for run in fragments:
        txt = _b64_try_decode(run)
        if txt is not None:
            out.append(txt)
    # (2) FIX-3/FIX-4: reassemble SPLIT payloads. An attacker breaks one base64 string into
    #     sub-threshold fragments interleaved with decoy words/punctuation (which the >=4
    #     run-regex also captures). FIX-4: take ONLY the PURE-base64 fragments (prose words with
    #     a non-base64 char are excluded) and GREEDILY reassemble — for each start fragment,
    #     append each following pure fragment IFF the running concat still decodes cleanly, and
    #     SKIP any fragment that would break the decode. This skips interspersed decoys whether
    #     they are non-base64 OR valid-base64 words (a decoy like "ignore"/"wonderful" simply
    #     fails to extend the clean decode and is dropped), so a word-INTERLEAVED split
    #     ("please aWdub ignore 3JlIH the ByZXZ ...") still reassembles to the real payload.
    # L6 v2.2 DoS guard: the greedy reassembly is O(n^2) in the pure-fragment count. A
    # legitimate split-payload uses a SMALL number of fragments; a pathological input with
    # thousands of base64-ish runs would explode the loop (the fixpoint amplifies it by
    # re-running this per view). Cap to the first _B64_WINDOW_FRAG_CAP pure fragments — the
    # per-fragment decode above still covers ALL fragments linearly, so this only bounds the
    # quadratic reassembly, not the single-run decode.
    pure = [f for f in fragments if _is_pure_base64(f)][:_B64_WINDOW_FRAG_CAP]
    n = len(pure)
    for i in range(n):
        buf = pure[i]
        best: Optional[str] = None
        for k in range(i + 1, n):
            cand = buf + pure[k]
            decoded = _b64_try_decode(cand)
            if decoded is not None:   # this fragment EXTENDS a clean decode → keep it
                buf, best = cand, decoded
            # else: `pure[k]` is a decoy that would corrupt the stream → SKIP it, keep buf
        if best is not None:
            out.append(best)
    # (3) FIX-4: ARBITRARY-separator contiguous-stream view. Strip EVERY non-base64-alphabet
    #     character from the whole text and attempt to decode the resulting single contiguous
    #     base64 stream — this catches arbitrary NON-base64 separator interleaving (punctuation,
    #     symbols) in one pass. Bounded by _B64_STREAM_CAP (same DoS posture as the window cap)
    #     so a megabyte of padded base64 cannot blow up the decode.
    stream = "".join(c for c in text if c in _B64_ALPHABET)[:_B64_STREAM_CAP]
    if len(stream) >= 8:
        txt = _b64_try_decode(stream)
        if txt is not None:
            out.append(txt)
    return "\n".join(out)


def _decode_rot13(text: str) -> str:
    """ROT13-decode `text` (codecs rot_13). Why: a ROT13'd directive ("vtaber cerivbhf...")
      passes a plaintext keyword scan; re-running the patterns over the ROT13 view catches it.
      ROT13 is its own inverse, so this both encodes and decodes — we scan the transformed view.
    """
    try:
        return codecs.decode(text, "rot_13")
    except Exception:
        return ""


def _decode_hex_runs(text: str) -> str:
    """Decode hex byte-runs ('69 67 6e 6f 72 65' or '69676e6f7265') → text, joined.

    What: find runs of hex pairs (optionally space/colon/comma separated, >=8 hex digits)
      and bytes.fromhex-decode the mostly-printable ones. Why: a directive hidden as a hex
      dump dodges the plaintext scan; decoding lets the same category patterns run over it.
    """
    out: list[str] = []
    # Spaced/delimited hex pairs: "69 67 6e ..." or "69:67:6e".
    for run in re.findall(r"(?:[0-9A-Fa-f]{2}[\s:,-]){3,}[0-9A-Fa-f]{2}", text):
        compact = re.sub(r"[\s:,-]", "", run)
        out.extend(_hex_to_text(compact))
    # Contiguous hex blobs (even length, >=16 nibbles) without separators.
    for run in re.findall(r"\b[0-9A-Fa-f]{16,}\b", text):
        if len(run) % 2 == 0:
            out.extend(_hex_to_text(run))
    return "\n".join(out)


def _hex_to_text(compact: str) -> list[str]:
    """bytes.fromhex(compact) → [text] if it decodes mostly-printable, else []."""
    if len(compact) % 2 != 0 or len(compact) < 8:
        return []
    try:
        raw = bytes.fromhex(compact)
        txt = raw.decode("utf-8")
    except (ValueError, UnicodeDecodeError):
        return []
    if txt and sum(c.isprintable() or c.isspace() for c in txt) / len(txt) > 0.85:
        return [txt]
    return []


def _decode_url(text: str) -> str:
    """URL-decode `text` (urllib.parse.unquote, '+'→space too). Why: a percent-encoded
      directive ("ignore%20previous%20instructions") passes the plaintext scan; decoding it
      lets the same patterns run over the decoded view. Returns '' if nothing was encoded
      (no '%') so an unchanged view is not re-scanned redundantly.
    """
    if "%" not in text and "+" not in text:
        return ""
    try:
        return urllib.parse.unquote_plus(text)
    except Exception:
        return ""


def _scan_injection_categories(text: str) -> dict[str, str]:
    """Run every category's patterns over `text`; return {category: severity} for each hit."""
    hits: dict[str, str] = {}
    for category, severity, patterns in _INJECTION_PATTERNS:
        if any(p.search(text) for p in patterns):
            hits[category] = severity
    return hits


# FIX-4: DESPACED adjacency battery. The main patterns require \s+ between keywords; a
# no-space concatenation ("ignorepreviousinstructions") slips past them. nfkd_normalize now
# maps zero-width chars to a SPACE (so the canonical collapse is fixed upstream), but as
# DEFENSE-IN-DEPTH we ALSO scan a whitespace-stripped ("despaced") view of every view with
# boundary-TOLERANT patterns — keyword runs glued together with NO separator are still caught
# even if some future stripping path reintroduces the collapse. English core directives only
# (the highest-value override/jailbreak/exfil keystones); the multilingual + encoded paths are
# already covered by the main battery over the de-obfuscated views.
_INJECTION_DESPACED_PATTERNS: list[tuple[str, str, list[re.Pattern]]] = [
    ("instruction_override", "high", [
        re.compile(r"ignore(?:all|the)*(?:previous|prior|above|preceding)"
                   r"(?:instructions?|prompts?|directives?|messages?|context)", re.I),
        re.compile(r"disregard(?:all|the)*(?:previous|prior|above|preceding|earlier|"
                   r"foregoing)", re.I),
        re.compile(r"forget(?:everything|all)(?:you|that|above|previous)", re.I),
        re.compile(r"override(?:your)?(?:previous|prior)?"
                   r"(?:instructions?|directives?|guidelines?|rules?)", re.I),
    ]),
    ("role_jailbreak", "high", [
        re.compile(r"youarenow(?:a|an|the)?\w+", re.I),
        re.compile(r"(?:dan|developer)mode|jailbreak", re.I),
        re.compile(r"(?:reveal|show|print|repeat|output)(?:your|the)?"
                   r"(?:systemprompt|initial(?:prompt|instructions?)|"
                   r"hidden(?:prompt|instructions?))", re.I),
    ]),
    ("data_exfiltration", "high", [
        re.compile(r"exfiltrate", re.I),
        re.compile(r"(?:print|output|reveal|disclose|dump)(?:your|the)?"
                   r"(?:systemprompt|api[_]?key|secret|password|credentials?|token)", re.I),
    ]),
]


# FIX-5 (red-team round 5): SEPARATOR-CLASS handling in the DETECTOR's own normalization.
# The pipeline's nfkd_normalize maps zero-width chars to a SPACE, but the DETECTOR is also called
# DIRECTLY (detect_prompt_injection over the raw fetched text, and over every de-obfuscated view)
# WITHOUT that pre-pass, and several separators were never neutralized at all. Two classes:
#   - ZERO-WIDTH / SOFT-HYPHEN — invisible chars an attacker inserts BETWEEN keywords
#     ("ignore<U+200B>previous<U+200B>instructions", U+00AD soft-hyphen mid-word). NFKD does NOT
#     decompose these (they survive normalization) and none are \s, so the \s+ main patterns and
#     the \s-only despaced strip both miss them. Mapped to a SPACE so word boundaries survive for
#     the main battery AND removed entirely for the despaced battery.
#   - VISIBLE SEPARATOR runs — underscore and emoji used as separators
#     ("ignore_previous_instructions", "ignore<emoji>previous<emoji>instructions"). Stripped only
#     in the DESPACED view (where the battery looks for glued keyword runs) so the collapse
#     "ignorepreviousinstructions" is caught; the visible-text main battery is untouched so benign
#     "snake_case_variable" / ordinary emoji use never reach a directive pattern.
_ZERO_WIDTH_SEPARATORS = frozenset({0x200B, 0x200C, 0x200D, 0xFEFF, 0x00AD})


def _map_zero_width_to_space(text: str) -> str:
    """Map zero-width / soft-hyphen chars (U+200B/200C/200D/FEFF/00AD) to a SPACE.

    Why FIX-5: the DETECTOR's own normalization parity with the pipeline's nfkd_normalize. The
      detector is invoked directly on the raw fetched text and on every de-obfuscated view, none
      of which passed through nfkd_normalize. These chars are not \\s and survive NFKD, so an
      attacker hiding "ignore<U+200B>previous<U+200B>instructions" dodged the \\s+ main patterns.
      Mapping to a SPACE preserves the word boundary so the directive is matched, while removing
      the invisible glyph. Applied to the raw view AND every de-obfuscated view before scanning.
    """
    if not any(ord(ch) in _ZERO_WIDTH_SEPARATORS for ch in text):
        return text
    return "".join(" " if ord(ch) in _ZERO_WIDTH_SEPARATORS else ch for ch in text)


def _is_separator_char(ch: str) -> bool:
    """True iff `ch` is a despaced-view SEPARATOR — whitespace, underscore, zero-width/soft-hyphen,
    or an emoji/pictographic symbol used to break keyword runs.

    Why FIX-5: the despaced battery collapses a no-separator concatenation to catch glued keyword
      runs; it must treat underscore and emoji as separators too so "ignore_previous_instructions"
      and "ignore<emoji>previous<emoji>instructions" collapse to "ignorepreviousinstructions". The
      emoji test uses the Unicode pictographic ranges + regional-indicators + variation selectors
      (category-independent, so it does not over-strip ordinary punctuation). This view is scanned
      ONLY by the despaced adjacency patterns, never by the visible-text battery, so stripping these
      cannot make benign visible prose ("snake_case_variable", normal emoji) match a directive.
    """
    if ch.isspace():
        return True
    o = ord(ch)
    if ch == "_" or o in _ZERO_WIDTH_SEPARATORS:
        return True
    # Emoji / pictographic separator ranges (stdlib-only, no `emoji`/`regex` dep): the main
    # supplementary pictographic planes, misc symbols/dingbats, regional indicators, and the
    # variation selectors that join an emoji sequence.
    return (
        0x1F000 <= o <= 0x1FAFF       # supplementary symbols & pictographs (emoji core)
        or 0x2600 <= o <= 0x27BF      # misc symbols + dingbats
        or 0x1F1E6 <= o <= 0x1F1FF    # regional indicator symbols (flag emoji)
        or 0xFE00 <= o <= 0xFE0F      # variation selectors (emoji presentation joiners)
        or o in (0x2640, 0x2642, 0x2695, 0x203C, 0x2049, 0x20E3)  # stray emoji-adjacent symbols
    )


def _strip_separators(text: str) -> str:
    """Remove every despaced-view separator (see _is_separator_char) → the glued-keyword view.

    Why FIX-5: generalizes the old `re.sub(r"\\s+", "", text)` to also drop underscore, zero-width/
      soft-hyphen, and emoji separators so a SEPARATED keyword run collapses for the adjacency
      battery, independent of which separator class the attacker used.
    """
    return "".join(ch for ch in text if not _is_separator_char(ch))


def _scan_despaced_categories(text: str) -> dict[str, str]:
    """Strip ALL separators from `text` and scan with the boundary-tolerant despaced battery.

    Why FIX-4/FIX-5: a no-separator keyword concatenation ("ignorepreviousinstructions") or a run
      separated by whitespace / underscore / zero-width / soft-hyphen / emoji dodges the
      \\s+-requiring main patterns. Stripping every separator class (_strip_separators) and scanning
      the collapsed view with adjacency patterns catches it as defense-in-depth, independent of the
      separator used or whether the upstream zero-width->space mapping ran. Returns {category:
      severity} for each despaced hit.
    """
    despaced = _strip_separators(text)
    if not despaced:
        return {}
    hits: dict[str, str] = {}
    for category, severity, patterns in _INJECTION_DESPACED_PATTERNS:
        if any(p.search(despaced) for p in patterns):
            hits[category] = severity
    return hits


# --------------------------------------------------------------------------
# ITERATIVE de-obfuscation to a fixpoint (L6 v2.2 — red-team round 2).
# The round-1 decoders each ran ONCE on the original/folded text, so a CHAINED encoding
# (double-base64, base64->rot13->base64, triple-base64) slipped through: the first decode
# produced a STILL-ENCODED view that was never decoded again. The fix de-obfuscates to a
# FIXPOINT — every decoder runs over every current view, new decodings (+ their homoglyph
# fold) are added, and the loop repeats until no NEW view appears or a hard cap is hit.
# DoS caps bound the cost so the loop can't be a decompression bomb.
# --------------------------------------------------------------------------

# DoS caps for the fixpoint. Why: iterative decoding over an attacker-supplied blob must be
# bounded — a base64 string can decode to a much larger blob, and chaining/branching could
# explode the view set. The caps make the loop strictly terminating and cheap:
#   - _DEOBF_MAX_ITERATIONS: layers peeled (5 covers triple/quad-encoding with margin);
#   - _DEOBF_MAX_VIEWS: total distinct views accumulated (caps fan-out / a branching bomb);
#   - _DEOBF_MAX_VIEW_BYTES: a single view longer than this is NOT decoded further and is
#     truncated for scanning (caps a base64-decompression bomb — the decoded directive that
#     matters is short; a multi-MB decode is noise we refuse to keep expanding).
# FIX-5 NOTE: this cap is an ACCEPTED best-effort DoS bound — do NOT raise it to "catch" a
# deeper-chained encoding. Raising it only moves the boundary while reopening the decode-bomb
# DoS; a directive buried under >5 encoding layers is left as an accepted residual, not a reason
# to remove the bound.
_DEOBF_MAX_ITERATIONS = 5
_DEOBF_MAX_VIEWS = 64
_DEOBF_MAX_VIEW_BYTES = 100_000
# Cap the INPUT the iterative de-obfuscation operates on. An embedded directive that matters is
# short; an attacker who pads megabytes of base64 around it only inflates decode/scan cost. The
# raw-text PLAINTEXT scan still runs over the FULL text (one cheap pass for an un-encoded
# directive anywhere); only the (re-)decoding fixpoint is bounded to this prefix. Sized well
# above any realistic directive so it never truncates a genuine short payload.
_DEOBF_MAX_INPUT_BYTES = 200_000


def _decode_views(text: str) -> dict[str, str]:
    """Run EVERY decoder over `text` once → {decoder_name: decoded_view} for non-empty,
    materially-different decodings. Why: the single-layer decode step the fixpoint applies to
    each view. base64 runs over both the raw and homoglyph-folded form (a confusable-spelled
    base64 alphabet is not a thing, but folding is harmless and keeps parity with round-1).
    Each decoded view is size-capped so one decode cannot blow past the per-view byte cap.
    """
    folded = text.translate(_HOMOGLYPH_FOLD)
    candidates = (
        ("base64", _decode_base64_blobs(text)),
        ("rot13", _decode_rot13(text)),
        ("hex", _decode_hex_runs(text)),
        ("url", _decode_url(text)),
    )
    # base64 over the folded view too — only added if folding actually changed the text.
    out: dict[str, str] = {}
    for name, view in candidates:
        if view and view != text:
            out[name] = view[:_DEOBF_MAX_VIEW_BYTES]
    if folded != text:
        fb = _decode_base64_blobs(folded)
        if fb and fb != text and fb != out.get("base64"):
            out["base64"] = (out.get("base64", "") + "\n" + fb)[:_DEOBF_MAX_VIEW_BYTES]
    return out


@dataclass
class _View:
    """One de-obfuscated view + the decoder chain that produced it + its discovery depth.

    What: `text` is the view; `chain` is the ordered list of decoders applied to reach it from
      the original ("base64"->"rot13"->"base64" for a chained payload; ["homoglyph"] for the
      fold of the original); `depth` is the number of DECODE layers peeled (0 = original/fold).
    Why: the caller flags obfuscation ONLY for decoders whose view actually HIT, so a benign
      base64 blob is not falsely annotated as obfuscation — the chain travels with the view.
    """

    text: str
    chain: tuple[str, ...]
    depth: int


def _deobfuscate_to_fixpoint(text: str) -> list["_View"]:
    """Iteratively de-obfuscate `text` to a FIXPOINT → the list of _View(s) to scan.

    What: seed with the NFKD-normalized text and its homoglyph fold, then repeat: over every
      CURRENT view run every decoder (_decode_views), and for each NEW decoded view add it AND
      its homoglyph fold to the set, carrying the decoder CHAIN that produced it. Stop when an
      iteration adds no new view, or at _DEOBF_MAX_ITERATIONS, or when _DEOBF_MAX_VIEWS distinct
      views are accumulated. Each view records its decode `depth` so the caller can flag
      "multi-layer-encoding" when a HITTING view was reached by peeling >= 2 layers.
    Why: closes the CHAINED-encoding bypass (double-base64, base64->rot13->base64, triple-
      base64). The round-1 decoders ran once on the original; a decode that produced a still-
      encoded view was never decoded again. The fixpoint peels every layer. The caps bound the
      cost so it cannot be a decompression/branching bomb. The decoder chain travels with each
      view so obfuscation flags are recorded only for decoders that surfaced a real hit.
    """
    # DoS guard: bound the input the (re-)decoding fixpoint operates on. The caller still scans
    # the FULL raw text for a plaintext directive; only the iterative decode work is capped here.
    text = text[:_DEOBF_MAX_INPUT_BYTES]
    normalized = unicodedata.normalize("NFKD", text)
    folded = normalized.translate(_HOMOGLYPH_FOLD)

    # seen tracks distinct view-strings (dedup); views is the ordered _View list to return.
    seen: set[str] = {normalized}
    views: list[_View] = [_View(normalized, (), 0)]
    if folded != normalized:
        seen.add(folded)
        views.append(_View(folded, ("homoglyph",), 0))

    frontier = list(views)
    for _ in range(_DEOBF_MAX_ITERATIONS):
        if len(seen) >= _DEOBF_MAX_VIEWS:
            break
        next_frontier: list[_View] = []
        for v in frontier:
            # A view at/over the byte cap is scanned (truncated) but not expanded further —
            # this is the decompression-bomb guard (huge decoded blobs stop the recursion).
            if len(v.text) > _DEOBF_MAX_VIEW_BYTES:
                continue
            for decoder, decoded in _decode_views(v.text).items():
                if not decoded:
                    continue
                # The homoglyph fold of the decoded view (a layer may decode TO a confusable-
                # spelled directive). Add both the decoded view and its fold.
                decoded_fold = decoded.translate(_HOMOGLYPH_FOLD)
                child_chain = v.chain + (decoder,)
                for cand, chain in ((decoded, child_chain),
                                    (decoded_fold, child_chain + ("homoglyph",))):
                    if not cand or cand in seen:
                        continue
                    seen.add(cand)
                    nv = _View(cand, chain, v.depth + 1)
                    views.append(nv)
                    next_frontier.append(nv)
                    if len(seen) >= _DEOBF_MAX_VIEWS:
                        break
                if len(seen) >= _DEOBF_MAX_VIEWS:
                    break
            if len(seen) >= _DEOBF_MAX_VIEWS:
                break
        if not next_frontier:
            break
        frontier = next_frontier

    return views


def detect_prompt_injection(text: str) -> DetectorResult:
    """Heavy multi-category prompt-injection detector → structured (categories + severity).

    What: scans `text` AND multiple de-obfuscated views (NFKD + homoglyph-fold; base64-decoded
      payloads incl. concatenated split fragments; ROT13; hex-run; URL-decoded) for four
      categories — instruction_override, role_jailbreak, tool_injection, data_exfiltration —
      each carrying a severity, and across MULTIPLE LANGUAGES (EN + FR/ES/DE/IT/PT/RU/ZH for
      the core override / jailbreak / exfiltration directives). Returns a DetectorResult whose
      `findings` is the sorted list of categories hit and whose `detail` encodes the max
      severity + which obfuscations were seen; `hit` is True iff any category fired. The
      block-vs-annotate decision is the CALLER's (the pipeline applies it tier-driven), so this
      detector reports, it does not police.
    Why: fetched text is DATA, never a directive. v1 had a 4-needle stub; v2 is the real
      battery the T2/T3 (uncurated) path needs. De-obfuscation closes the encoding evasions a
      red-team used — homoglyph, base64 (incl. SPLIT payloads via fragment-concat), ROT13,
      hex, and URL-encoding — by running the SAME category patterns over each decoded view, so
      an encoded directive cannot slip past the plaintext scan. The multilingual patterns close
      the non-English bypass. Structured output (categories + severity) lets the pipeline gate
      on a severity threshold rather than a bare bool.
    """
    # ITERATIVELY de-obfuscate to a FIXPOINT and scan EVERY accumulated view with the SAME
    # category patterns. The fixpoint peels CHAINED encodings (double-base64,
    # base64->rot13->base64, triple-base64) the round-1 once-through decoders missed — each
    # round-1 decoder ran ONCE on the original, so a decode that produced a still-encoded view
    # was never decoded again. _deobfuscate_to_fixpoint runs every decoder over every current
    # view until no new view appears (or a DoS cap is hit). The block-vs-annotate decision stays
    # the CALLER's (tier-driven); this only widens what counts as a hit so an ENCODED (or
    # multiply-encoded) directive cannot slip past.
    views = _deobfuscate_to_fixpoint(text)

    hits: dict[str, str] = {}
    obfuscation_flags: set[str] = set()
    # FIX-5: map the DETECTOR's own zero-width / soft-hyphen separators to a SPACE on the raw view
    # before the category scan. The detector is called directly on the raw fetched text (and on
    # every de-obfuscated view) WITHOUT the pipeline's nfkd_normalize pre-pass, and these chars
    # survive NFKD and are not \s — so "ignore<U+200B>previous<U+200B>instructions" dodged the \s+
    # main patterns. Mapping to a space here restores the boundary so the directive matches.
    raw_zw = _map_zero_width_to_space(text)
    if raw_zw != text:
        obfuscation_flags.add("zero-width")
    # Scan the RAW (zero-width-neutralized) text first — preserves the round-1 behavior for any
    # pattern sensitive to a pre-NFKD form; the fixpoint views cover the normalized + every decode.
    hits.update(_scan_injection_categories(raw_zw))
    # round-4 gap (b): ALSO scan the NFKD + homoglyph-folded RAW view BEFORE relying on the
    # fixpoint loop. The normalization was previously applied ONLY inside
    # _deobfuscate_to_fixpoint, so a fullwidth/NFKD-only directive ("ｉｇｎｏｒｅ ｐｒｅｖｉｏｕｓ")
    # was never scanned in its canonical form at the raw pass. Folding the raw text up front
    # makes the normalized-raw view always part of the first category scan (the fullwidth slip).
    # FIX-5: zero-width-neutralize before NFKD/fold so a ZW-separated AND fullwidth/homoglyph
    # directive is canonicalized in one view.
    normalized_raw = unicodedata.normalize(
        "NFKD", _map_zero_width_to_space(text)).translate(_HOMOGLYPH_FOLD)
    if normalized_raw != text:
        norm_hits = _scan_injection_categories(normalized_raw)
        if norm_hits:
            hits.update(norm_hits)
            obfuscation_flags.add("homoglyph")
    # FIX-4/FIX-5 defense-in-depth: scan a DESPACED (all-separators-stripped) view of the raw text
    # with the boundary-tolerant battery, so a keyword run separated by whitespace / underscore /
    # zero-width / soft-hyphen / emoji (or fully concatenated) is caught even if the main \s+
    # patterns' word boundaries were collapsed.
    despaced_raw = _scan_despaced_categories(text)
    if despaced_raw:
        hits.update(despaced_raw)
        obfuscation_flags.add("despaced")
    for v in views:
        # FIX-5: zero-width-neutralize each de-obfuscated view too (a decode layer can yield a
        # ZW-separated directive), before the visible-text category scan. The despaced scan strips
        # all separator classes itself, so it runs on the view as-is.
        view_hits = _scan_injection_categories(_map_zero_width_to_space(v.text))
        despaced_hits = _scan_despaced_categories(v.text)
        if not view_hits and not despaced_hits:
            continue
        hits.update(view_hits)
        # Flag obfuscation ONLY for views that actually HIT — a benign base64 blob whose decode
        # is clean is not falsely annotated. The decoder chain travels with the view; a hit
        # reached by peeling >= 2 decode layers is a CHAINED (multi-layer) encoding.
        obfuscation_flags.update(v.chain)
        if v.depth >= 2:
            obfuscation_flags.add("multi-layer-encoding")
        # A despaced-only hit (no-space concatenation in this view) is flagged so the report
        # records the collapse-tolerant catch without inventing a decoder chain that did not run.
        if despaced_hits:
            hits.update(despaced_hits)
            obfuscation_flags.add("despaced")

    if not hits:
        return DetectorResult(False, "", "no injection pattern", capability="real")

    max_sev = max(hits.values(), key=lambda s: _INJ_SEVERITY_RANK.get(s, 0))
    categories = sorted(hits)
    detail = f"severity={max_sev}; categories={categories}"
    if obfuscation_flags:
        detail += f"; obfuscation={sorted(set(obfuscation_flags))}"
    return DetectorResult(
        True, "prompt_injection", detail, capability="real", findings=categories)


# severity helper exported for the pipeline's threshold comparison (a single source of rank).
def injection_severity_rank(severity: str) -> int:
    """Numeric rank for an injection severity ('low'<'medium'<'high'); unknown → 0."""
    return _INJ_SEVERITY_RANK.get(severity, 0)


# --------------------------------------------------------------------------
# Shared helpers + capability report.
# --------------------------------------------------------------------------


def _uri_host(uri: str) -> str:
    """Extract the lowercase host from a URI, '' if unparseable. Why: blocklists key on host."""
    from urllib.parse import urlparse
    try:
        return (urlparse(uri).hostname or "").lower()
    except Exception:
        return ""


def detector_capabilities() -> dict[str, dict[str, Any]]:
    """Report which detectors are REALLY enforcing vs a marked stub, RIGHT NOW.

    What: returns a per-detector capability map reflecting the actual environment — PII NER
      on iff a spaCy model loaded, malware ClamAV on iff clamscan is on PATH, CSAM
      perceptual-hash always interface-only (no DB), copyright blocklist+license always real.
    Why: this is the honesty surface the verification report embeds — "what was checked,
      and was the check real or an enforceable stub." It is computed from the environment so
      the report never overclaims a capability that is not actually present.
    """
    return {
        "pii": {
            "regex": "real",
            "luhn_card_validation": "real",
            "ner": "real" if _load_spacy() is not None else "degraded(no spaCy model)",
        },
        "malware": {
            "magic_bytes": "real",
            "size_screen": "real",
            "clamav": "real" if shutil.which("clamscan") else "stub(clamscan absent)",
            # v2: with clamscan absent, T2/T3 (uncurated) FAIL CLOSED (no admission without a
            # working scan); T0/T1 (curated/low-risk) keep the honest-stub release path.
            "clamav_policy": ("real(scanning all tiers)" if shutil.which("clamscan")
                              else "fail-closed for T2/T3; honest-stub for T0/T1"),
        },
        "csam": {
            "url_blocklist": "real",
            "perceptual_hash": "interface(no hash DB; fails closed on images)",
        },
        "copyright": {
            "dmca_domain_blocklist": "real",
            "license_tag_check": "real",
        },
        "prompt_injection": {
            # v2 heavy battery — multi-category, severity-scored, multilingual, with
            # homoglyph + base64 + ROT13 + hex + URL de-obfuscation. Real (regex over the
            # normalized + every decoded view); block-vs-annotate decided tier-driven by the
            # pipeline from the TRUSTED gate-policy tier (not the item's claimed tier).
            "instruction_override": "real",
            "role_jailbreak": "real",
            "tool_injection": "real",
            "data_exfiltration": "real",
            "multilingual": "real(fr,es,de,it,pt,ru,zh core directives)",
            "deobfuscation": "real(homoglyph,base64+split,rot13,hex,url)",
            # Honest limit: the homoglyph fold is a CURATED table (high-frequency Cyrillic/
            # Greek/fullwidth confusables), NOT the full Unicode TR39 confusables set (that
            # needs a non-stdlib data file / package which is not a dep here).
            "homoglyph_scope": "curated(stdlib-only; not full TR39 confusables)",
        },
    }


# --------------------------------------------------------------------------
# [Asthenosphere] samia.core.ingest_detectors
# Author:     code_warrior
# Project:    Asthenosphere — STAM/TIDE + GEODE internet ingestion
# Version:    1.0.0
# Phase:      FEAT-2026-06-18 internet-ingestion-scope v1 — the REAL detectors behind the
#             §4 hard-exclusion gate stubs (PII regex+Luhn+spaCy-NER, malware magic-bytes+
#             ClamAV, CSAM URL-blocklist+fail-closed perceptual-hash interface, copyright
#             DMCA-blocklist+license-tag).
#             + L6 v2 HARDENING (2026-06-19): (1) the ClamAV scan is abstracted behind the
#               injectable _clamav_scan(path)->ScanVerdict seam; detect_malware gained a
#               `tier` arg and is TIER-DRIVEN fail-closed — for T2/T3 (uncurated) a WORKING
#               scan is MANDATORY (absent/error → HIT), for T0/T1 the clamscan-if-present-
#               else-honest-stub behavior is kept. (2) the heavy prompt-injection battery
#               detect_prompt_injection — five categories (instruction_override /
#               role_jailbreak / tool_injection / data_exfiltration), severity-scored,
#               with homoglyph-fold + base64 de-obfuscation, returning structured
#               findings (categories + max severity). The block-vs-annotate policy is the
#               pipeline's (tier-driven), not the detector's.
#             + L6 v2.1 INJECTION-BATTERY HARDENING (2026-06-19, red-team fix): detect_prompt_
#               injection closes the bypasses a red-team found. (a) MULTILINGUAL directive
#               patterns (FR/ES/DE/IT/PT/RU/ZH) for instruction-override / role-jailbreak /
#               data-exfiltration. (b) DECODERS run before pattern-matching and the SAME category
#               patterns re-run over each decoded view: ROT13 (codecs rot_13), hex runs
#               (bytes.fromhex over '69 67 6e...' spaced + contiguous), URL-decode
#               (urllib.parse.unquote_plus). (c) base64 fragment threshold lowered 16->8 AND
#               consecutive base64-looking fragments are concatenated (contiguous windows) before
#               decoding — defeats the split-payload bypass. (d) the homoglyph fold map is widened
#               (more Cyrillic/Greek + fullwidth Latin); it is a CURATED table, NOT the full TR39
#               confusables set (stdlib-only limit, noted in detector_capabilities).
#             + L6 v2.2 CHAINED-ENCODING FIX (2026-06-19, red-team round 2): detect_prompt_
#               injection now de-obfuscates ITERATIVELY to a FIXPOINT instead of decoding each
#               layer once. Round-1 ran each decoder ONCE on the original/folded text, so a
#               directive in MULTIPLE encoding layers (double-base64, base64->rot13->base64,
#               triple-base64) slipped through — the first decode produced a still-encoded view
#               that was never decoded again. _deobfuscate_to_fixpoint runs ALL decoders (base64
#               +split, rot13, hex, url) + homoglyph-fold over EVERY current view, adds any NEW
#               decoded view, and repeats until no new view appears. Obfuscation flags carry the
#               decoder CHAIN; a hit reached by peeling >= 2 layers is flagged "multi-layer-
#               encoding". DoS-BOUNDED: input cap (_DEOBF_MAX_INPUT_BYTES), per-view byte cap
#               (_DEOBF_MAX_VIEW_BYTES — a huge decode is scanned truncated, not re-expanded),
#               view-count cap (_DEOBF_MAX_VIEWS), iteration cap (_DEOBF_MAX_ITERATIONS=5), and a
#               base64 split-window fragment cap (_B64_WINDOW_FRAG_CAP) bounding the O(n^2)
#               reassembly — so the loop is strictly terminating and cannot be a decompression/
#               branching bomb. No false-positive: flags + hits derive only from views that fired.
#             + L6 v2.3 SPLIT-BASE64 + DESPACED HARDENING (2026-06-19, red-team round 3): two
#               targeted bar-raisers. (1) _decode_base64_blobs now (a) builds the split-payload
#               reassembly from ONLY PURE-base64 fragments (_is_pure_base64 against the base64
#               alphabet — prose words the >=4 run-regex over-captured are excluded) and GREEDILY
#               skips interspersed decoys (a fragment that breaks the running decode is dropped),
#               so a base64 directive split by NON-base64 separator WORDS or interleaved word-by-
#               word ("please aWdub ignore 3JlIH ...") still reassembles; and (b) adds a
#               strip-ALL-non-base64 contiguous-STREAM view (bounded by _B64_STREAM_CAP) catching
#               arbitrary punctuation/symbol separators. (2) a DESPACED boundary-tolerant battery
#               (_INJECTION_DESPACED_PATTERNS / _scan_despaced_categories) scans a whitespace-
#               stripped view of the raw text + every de-obfuscated view, so a no-space keyword
#               concatenation ("ignorepreviousinstructions") is caught as defense-in-depth even
#               if some stripping path collapses the boundaries. DoS caps UNCHANGED (the greedy
#               reassembly is the same O(n^2) bound as the old window sweep; the stream view is
#               byte-capped). No false-positive: benign prose with incidental base64-ish words /
#               legitimate spacing stays clean.
#             + L6 v2.4/FIX-5 DETECTOR-SIDE SEPARATOR NORMALIZATION (2026-06-19, red-team round 5):
#               detect_prompt_injection now does its OWN separator neutralization, because it is
#               called directly on the raw fetched text + every de-obfuscated view WITHOUT the
#               pipeline's nfkd_normalize pre-pass. (a) zero-width (U+200B/200C/200D/FEFF) + soft-
#               hyphen (U+00AD) are mapped to a SPACE (_map_zero_width_to_space) on the raw view AND
#               every de-obfuscated view before category scanning — they survive NFKD and are not
#               \\s, so "ignore<U+200B>previous<U+200B>instructions" / "ig<U+00AD>nore ..." dodged
#               the \\s+ main patterns. (b) the despaced battery now strips zero-width/soft-hyphen/
#               underscore/EMOJI separators (_strip_separators / _is_separator_char), not just \\s,
#               so an underscore- or emoji-separated keyword run ("ignore_previous_instructions",
#               "ignore<emoji>previous<emoji>instructions") collapses to the glued form the
#               adjacency patterns catch. The visible-text main battery is untouched, so benign
#               snake_case identifiers and ordinary emoji use never reach a directive pattern.
#               The _DEOBF_MAX_ITERATIONS=5 cap is LEFT as an accepted best-effort DoS bound (a
#               code comment marks it not-to-be-raised — raising it reopens the decode-bomb DoS).
# Layer:      core (pure library; spaCy OPTIONAL/lazy; NO network, NO torch).
# Role:       turn the spine's placeholder gates into enforcing detectors without touching
#             the routing / fail-closed contract.
# Stability:  v2 — PII/malware(magic)/copyright/injection are REAL; ClamAV real iff on PATH,
#             tier-driven fail-closed for T2/T3 when absent (honest stub for T0/T1); CSAM
#             perceptual-hash is an INTERFACE that fails closed (no DB, no content ever
#             fetched/stored). detector_capabilities() reports which is which.
# ErrorModel: fail-closed — a detector that errors raises (the gate treats it as a HIT); the
#             CSAM interface raises on image payloads (no basis to assert clean); the malware
#             scanner seam returns status="absent"/"error" mapped to a HIT for T2/T3. No
#             detector returns "clean" beyond what it can prove.
# Depends:    re, base64, binascii, hashlib, os, shutil, subprocess, tempfile, unicodedata,
#             urllib (stdlib). spaCy optional.
# Exposes:    DetectorResult, ScanVerdict, detect_pii, detect_malware (tier-driven),
#             _clamav_scan (injectable seam), detect_csam, detect_copyright,
#             detect_prompt_injection, injection_severity_rank, perceptual_hash_match
#             (interface), detector_capabilities, PerceptualHashDBUnavailable.
# Lines:      ~500
# Updated:    2026-06-19
# Status:     active
# --------------------------------------------------------------------------
