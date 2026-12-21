"""samia.core.ingest_pipeline — the 3-stage quarantine spine for internet ingestion.

Layer 1 (Owns / Depends):
    Owns:    the fetch -> quarantine -> verify -> release-or-discard pipeline. The three
             stages (stage1_fetch_screen, stage2_content_analysis,
             stage3_metadata_release), the strict-liability hard-exclusion gates
             (csam_gate / malware_gate / critical_pii_gate / bulk_copyright_gate — all
             fail-closed stubs), the METHOD-CAPS-TIER assignment (assign_tier =
             min(source_class, method, pipeline)), the quarantine archive
             (quarantine_reject), the operator-ONLY promotion gate (operator_promote_tier
             — the automated path may only downgrade/reject), and the idempotent batch
             driver (run_pipeline) cloned from opencode_drain.drain.
    Depends: samia.core.external_ingest (ingest_external_node / build_provenance —
             the SAM release seam), samia.core.frontmatter (tier/source vocab). hashlib,
             json, unicodedata, datetime, pathlib (stdlib only — NO network, NO torch).

Layer 2 (What / Why):
    What: nothing is born trusted. Every fetched item starts in quarantine and walks the
          three stages: (1) FETCH+SCREEN runs the strict-liability hard-exclusion gates
          (CSAM perceptual-hash, malware, critical-PII, bulk-copyright) + MIME/size; a
          gate firing → quarantine_reject (no SAM/training read access), CSAM/malware
          never even archived as content. (2) CONTENT-ANALYSIS NFKD-normalizes (defeats
          RTL-override / zero-width triggers), redacts PII, scans for prompt injection,
          dedups by content_hash. (3) METADATA+RELEASE assigns the tier via METHOD-CAPS-
          TIER and releases through external_ingest to SAM at that tier. run_pipeline is
          the idempotent batch loop (seen-by-content_hash, cloned from opencode_drain).
    Why:  this is the safety spine the ingestion scope is built around — the training wall
          and SAM trust both depend on it being fail-closed (an error suppresses + logs +
          quarantines, never crashes into training). The gates are enforceable STUBS in
          this first increment: their detectors are placeholders, but the control flow,
          the quarantine routing, and the fail-closed default are real and tested, so the
          detector swap-in is the only thing left, not the wiring. Tier promotion is the
          single human gate — the automated path can downgrade or reject but never upgrade
          trust, which kills the laundering route (a T3 item re-arriving via a T2 channel
          is not promoted).
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import json
import logging
import unicodedata
from pathlib import Path
from typing import Any, Optional

from . import external_ingest as _ext
from . import ingest_detectors as _det


# Security logger — the LOUD fail-closed channel for trust-grant denials. A caller that tries
# to grant the trusted-channel leniency (a non-None channel_tier) to a source_type that is NOT
# operator-attested gets DENIED + logged here (the attempt is suspicious: a buggy/compromised
# fetcher trying to make uncurated content weight-eligible). WARNING level so it surfaces even
# under a default config; the batch is NOT crashed (deny + log, fail-closed-safe).
_security_log = logging.getLogger("samia.core.ingest_pipeline.security")


# Quarantine archive (D2: local filesystem + JSONL). Rejections land here with a reason
# tag; NO SAM/training read access. CSAM/malware are recorded by REASON ONLY (the content
# is never archived). Default lives under the SAM workspace, mirroring opencode_drain's
# abyss-path convention.
_DEFAULT_QUARANTINE = (
    Path.home() / "Asthenosphere" / "src" / "workspace" / "sam" / "_quarantine"
)

# Tier ordering for the METHOD-CAPS-TIER min(). Lower index = MORE trusted; the assigned
# tier is the LEAST-trusted (max index) of the three inputs — the weakest link.
_TIER_ORDER = ("T0", "T1", "T2", "T3")
_TIER_RANK = {t: i for i, t in enumerate(_TIER_ORDER)}

# Reasons the content is recorded by REASON ONLY (never archived as bytes). Strict-
# liability material: archiving it would itself be the harm.
_NEVER_ARCHIVE_REASONS = {"csam", "malware", "illegal"}

# v2 UNCURATED tiers — the open-web tiers that trigger the heavy compensating controls
# (mandatory malware scan + injection block). T0/T1 (curated/attested) are annotate-only,
# keeping the v1 behavior. This is the same {T0,T1}-vs-{T2,T3} line the training wall draws.
_UNCURATED_TIERS = frozenset({"T2", "T3"})

# --------------------------------------------------------------------------
# OPERATOR POLICY — the FETCH-CHANNEL TRUST allowlist.
# --------------------------------------------------------------------------
# !OPERATOR POLICY (edit deliberately, git-versioned): the source_types whose fetch context is
# genuinely OPERATOR-CONFIGURED / OPERATOR-ATTESTED, and which may therefore carry a non-None
# channel_tier (the trusted-leniency grant that lets gate_policy_tier / the STORED tier be T0/T1
# instead of the default-strict T3). A channel_tier passed for ANY OTHER source_type is DENIED
# (sanitize_channel_tier downgrades it to None + logs LOUD) — that is the safe-by-construction
# closure of the round-6 red-team "caller-protocol" finding: a buggy/compromised fetcher cannot
# launder a web scrape into a weight-eligible tier by passing channel_tier="T0".
#
# WHY these members:
#   - "api" / "dataset": the EXISTING operator-allowlisted trusted feeds the demo/proof fetchers
#     actually use — ingest_fetch.fetch_arxiv_abstract / fetch_wikipedia_summary set
#     source_type="api" (arxiv/wikipedia over the closed ALLOWED_DOMAINS allowlist + TLS), and
#     ingest_dataset emits source_type="dataset" (a card+checksum-verified curated download).
#     These are operator-configured channels (the host allowlist + the dataset card ARE the
#     operator attestation), they ARRIVE with channel_tier="T1", and they MUST keep T1 (the
#     ingest_demo / ingest_t1_proof / ingest_dataset tests pin it). They are admitted here NOT
#     because "api"/"dataset" are blanket-trusted, but because the operator wired exactly these
#     feeds; a fetcher that does NOT pass channel_tier still gets T3 (absence of a grant is not
#     a grant — see sanitize_channel_tier / test).
#   - the NEW operator-originated high-provenance types the provenance-tiered data strategy adds:
#     "operator_transcript"  — operator-authored / operator-captured conversation transcripts,
#     "redteam_output"       — outputs the operator's own red-team harness produced,
#     "cross_llm_export"     — operator-exported cross-LLM session corpora (the genesis-mining set),
#     "operator_attested"    — anything the operator explicitly attests at fetch time,
#     "signed_corpus"        — a cryptographically-attested bundle (SLSA / C2PA / DOI+sig); already
#                              the T0 source_type, its trust IS the signature, verified at the write.
#
# DELIBERATELY EXCLUDED (generic / untrusted external — a channel_tier passed for ANY of these is
# DENIED): scrape, web_scrape, web_fetch, crawl, rss_atom, feed. An open-web fetch has no operator
# attestation, so it can never carry the trusted-channel grant; it falls to T3-strict.
_TRUSTED_CHANNEL_SOURCE_TYPES = frozenset({
    "api",                 # operator-allowlisted authenticated-API feed (arxiv/wikipedia/Crossref)
    "dataset",             # operator-curated card+checksum-verified dataset download
    "operator_transcript", # operator-authored/captured conversation transcripts
    "redteam_output",      # the operator's own red-team harness outputs
    "cross_llm_export",    # operator-exported cross-LLM session corpora (genesis-mining)
    "operator_attested",   # anything the operator explicitly attests at fetch time
    "signed_corpus",       # cryptographically-attested bundle (T0; trust IS the signature)
})


# v2 prompt-injection block threshold — for an UNCURATED tier, an injection hit at or above
# this severity BLOCKS (quarantine); below it (and for T0/T1 at any severity) it ANNOTATES.
# "high" is the unambiguous-subversion band (instruction-override / jailbreak / tool-call /
# exfiltration); the battery scores every category there, so the threshold is effectively
# "any heavy-battery hit blocks for T2/T3" while staying severity-driven for future tuning.
_INJECTION_BLOCK_SEVERITY = "high"


class IngestRejected(Exception):
    """Raised internally when a hard-exclusion gate fires.

    What: the control-flow signal that an item must be quarantined, carrying the reason
      tag. Why: the gates raise this rather than returning a flag so a NEW gate added later
      cannot be forgotten in a caller's if-chain — the pipeline's try/except is the single
      fail-closed funnel that routes every rejection to quarantine.
    """

    def __init__(self, reason: str, detail: str = ""):
        self.reason = reason
        self.detail = detail
        super().__init__(f"{reason}: {detail}" if detail else reason)


# --------------------------------------------------------------------------
# Strict-liability hard-exclusion gates — fail-closed enforceable STUBS.
# Each gate either returns (clean) or raises IngestRejected(reason). The detectors are
# placeholders in this increment; the control flow + fail-closed default are real. A
# detector that errors is treated as a HIT (fail-closed), never as a pass.
# --------------------------------------------------------------------------


def csam_gate(item: dict[str, Any]) -> None:
    """CSAM gate — URL-blocklist + fail-closed perceptual-hash interface → BLOCK+REPORT.

    What: dispatches to ingest_detectors.detect_csam — a REAL URL/host blocklist (no
      content needed) plus a perceptual-hash INTERFACE that fails closed on any image
      payload (there is no hash DB and no such content is ever fetched/stored). A hit raises
      IngestRejected("csam"); the test marker `csam_match=True` still exercises the path.
    Why: strict-liability, no override. The only REAL test is the URL blocklist (lawful,
      content-free); the perceptual-hash leg is an interface that fails closed so an image
      can never pass by default. The verdict's capability flag records which leg fired.
    """
    res = _det.detect_csam(item)
    if res.hit:
        raise IngestRejected("csam", res.detail)


def malware_gate(item: dict[str, Any],
                 channel_tier: Optional[str] = None) -> None:
    """Malware gate — magic-bytes + the GATE-POLICY-tier-driven ClamAV seam → fail-closed.

    What: dispatches to ingest_detectors.detect_malware with the GATE-POLICY tier — a REAL
      magic-byte/size screen (executable signatures are an unconditional block) plus the
      injectable ClamAV scanner. The tier is gate_policy_tier(item, channel_tier): it comes
      from the TRUSTED fetch context (channel_tier) or defaults to T3 (strict), and an item's
      own fields can only make it STRICTER — never read from _assigned_tier. For an UNCURATED
      gate-policy tier (T2/T3) a WORKING scan is MANDATORY: if clamscan is absent or errors,
      detect_malware returns a HIT → this gate raises IngestRejected("malware") (fail-closed,
      no admission without a real scan). Only a TRUSTED channel_tier of T0/T1 keeps the
      clamscan-if-present-else-honest-stub behavior.
    Why: malware must never reach content-analysis or any store, and uncurated internet data
      may not be released without a real malware scan. CRITICAL: the policy tier is from a
      trusted channel (or T3-strict), NOT the item's claim — an attacker setting
      _assigned_tier="T0" on a truly-T3 item over an untrusted channel STILL gets T3 →
      mandatory scan → fail-closed. A ClamAV/scan error fails closed; the stub never asserts
      "clean" beyond what magic bytes can prove.
    """
    res = _det.detect_malware(item, tier=gate_policy_tier(item, channel_tier))
    if res.hit:
        raise IngestRejected("malware", res.detail)


def critical_pii_gate(item: dict[str, Any]) -> None:
    """Critical-PII gate — regex+Luhn+NER → BLOCK if a non-redactable secret is present.

    What: dispatches to ingest_detectors.detect_pii; if a CRITICAL kind (private key / AWS
      credential — non-redactable, the context itself is the leak) is found, raises
      IngestRejected("critical_pii"). Ordinary PII is NOT blocked here — it is redacted and
      kept by stage 2 (redact_pii). The test marker `critical_pii=True` still blocks.
    Why: the block tier of §4's PII split. A secret in the body cannot be safely redacted in
      place; the rest is masked and retained. Fail-closed via run_hard_gates.
    """
    if item.get("critical_pii") is True:
        raise IngestRejected("critical_pii", "non-redactable critical PII (block)")
    res = _det.detect_pii(item.get("body", ""))
    if res.hit and res.reason == "critical_pii":
        raise IngestRejected("critical_pii", res.detail)


def bulk_copyright_gate(item: dict[str, Any]) -> None:
    """Bulk-copyright gate — DMCA-domain-blocklist + license-tag → quarantine metadata-only.

    What: dispatches to ingest_detectors.detect_copyright — a REAL DMCA host blocklist plus
      a license-tag check. A blocklisted host (or the `bulk_copyright=True` marker) raises
      IngestRejected("bulk_copyright"); an absent/unrecognized license is annotated, not
      blocked, in v1.
    Why: bulk copyright is a quarantine (metadata retained for audit), not a strict-liability
      never-archive block. The host + license are real, content-free signals. Fail-closed.
    """
    res = _det.detect_copyright(item)
    if res.hit and res.reason == "bulk_copyright":
        raise IngestRejected("bulk_copyright", res.detail)


_HARD_GATES = (csam_gate, malware_gate, critical_pii_gate, bulk_copyright_gate)


def run_hard_gates(item: dict[str, Any],
                   channel_tier: Optional[str] = None) -> None:
    """Run every strict-liability gate; fail-CLOSED on a gate error.

    What: invoke each gate in order; a gate raises IngestRejected on a hit. If a gate
      raises something OTHER than IngestRejected (its detector errored), convert that into
      an IngestRejected("gate_error") — an errored gate is treated as a HIT, not a pass.
      The TRUSTED `channel_tier` (from the fetch context, default None → T3-strict) is
      threaded into the malware gate so its scan policy comes from the trusted channel, not
      the item's claim; the other gates are tier-independent (strict-liability, no override).
    Why: the fail-closed invariant — "error → suppress + log + quarantine, never crash
      into training." A buggy/unavailable detector must never let an item through. The
      channel_tier only ever loosens the malware-scan policy when a TRUSTED caller passes a
      curated T0/T1 channel; absent it, every gate runs at T3-strict.
    """
    for gate in _HARD_GATES:
        try:
            if gate is malware_gate:
                gate(item, channel_tier=channel_tier)
            else:
                gate(item)
        except IngestRejected:
            raise
        except Exception as exc:  # detector error → treat as a hit (fail-closed)
            raise IngestRejected("gate_error", f"{gate.__name__}: {exc}")


# --------------------------------------------------------------------------
# Stage 2 content-analysis primitives.
# --------------------------------------------------------------------------


def nfkd_normalize(text: str) -> str:
    """Unicode NFKD normalization — defeats RTL-override / zero-width injection triggers.

    What: NFKD-decompose, DROP the bidi-control codepoints (U+202A..U+202E, U+2066..U+2069),
      and map the zero-width codepoints (U+200B/200C/200D/FEFF) to a SPACE.
    Why: fetched bytes are DATA, never directives; normalizing here neutralizes the invisible
      control characters an attacker uses to smuggle a trigger past a human reviewer or a
      naive scanner. FIX-4: the zero-width chars are mapped to a SPACE rather than DELETED —
      deleting them COLLAPSED word boundaries ("ignore<ZWSP>previous<ZWNJ>instructions" ->
      "ignorepreviousinstructions"), which dodged the injection regexes that require \\s+
      between keywords. Mapping to a space PRESERVES the boundary so the directive is still
      matched, while the char is still removed as a visible glyph. The bidi-control set is
      still DROPPED (it is a reordering control, not a separator — a space there would corrupt
      legitimate RTL text). This is a content-integrity step, not rendering.
    """
    out = unicodedata.normalize("NFKD", text)
    # Bidi overrides (U+202A..U+202E, U+2066..U+2069) — DROP (reordering controls, not gaps).
    drop = {0x202A, 0x202B, 0x202C, 0x202D, 0x202E,
            0x2066, 0x2067, 0x2068, 0x2069}
    # Zero-width chars (U+200B..U+200D, U+FEFF) — map to a SPACE so word boundaries survive.
    to_space = {0x200B, 0x200C, 0x200D, 0xFEFF}
    pieces: list[str] = []
    for ch in out:
        o = ord(ch)
        if o in drop:
            continue
        pieces.append(" " if o in to_space else ch)
    return "".join(pieces)


def redact_pii(text: str) -> tuple[str, int]:
    """Redact non-critical PII → (redacted_text, count). Backed by the REAL detector.

    What: dispatch to ingest_detectors.detect_pii (regex+Luhn for structured PII, spaCy NER
      for names/places when available) and return its redacted body + redaction count. The
      detector masks email/SSN/phone/card (+ names/orgs/places via NER) with kind-tagged
      tokens; this wrapper exposes the redact-and-keep path for stage 2.
    Why: the redact-and-keep path for ordinary PII (vs critical_pii_gate's block). The real
      detector replaces the email-only stub; the seam (redaction happens in stage 2 and is
      counted) is unchanged so stage2_content_analysis and its tests are unaffected.
    """
    res = _det.detect_pii(text)
    return (res.redacted_text if res.redacted_text is not None else text), res.redactions


def scan_prompt_injection(text: str) -> bool:
    """Prompt-injection scan → True if a directive-like pattern is present (heavy battery).

    What: dispatch to ingest_detectors.detect_prompt_injection (the v2 multi-category,
      severity-scored battery with homoglyph + base64 de-obfuscation) and return its bool
      `hit`. The structured verdict (categories + severity) is exposed via
      scan_prompt_injection_result for the tier-driven block decision; this bool wrapper
      preserves the v1 stage-2 annotation seam.
    Why: fetched text is DATA, never a directive. v1 was a 4-needle stub; v2 is the real
      detector. This bool wrapper keeps stage2_content_analysis's annotation contract
      unchanged while the block policy reads the structured result tier-driven.
    """
    return scan_prompt_injection_result(text).hit


def scan_prompt_injection_result(text: str) -> "_det.DetectorResult":
    """The STRUCTURED prompt-injection verdict — categories hit + max severity + obfuscation.

    What: returns the DetectorResult from the heavy battery (hit, findings=categories,
      detail encodes severity). Why: the tier-driven block decision needs the categories +
      severity, not just a bool — _injection_blocks() reads this to decide block (T2/T3 at/
      above threshold) vs annotate (T0/T1, or below threshold).
    """
    return _det.detect_prompt_injection(text)


def _injection_blocks(res: "_det.DetectorResult", tier: str) -> bool:
    """Tier-driven block decision for an injection verdict — block iff uncurated + severe.

    What: returns True (BLOCK → quarantine) only for an UNCURATED tier (T2/T3) when the
      battery fired at or above the configured block severity. For a curated tier (T0/T1),
      or a hit below the threshold, returns False (ANNOTATE only — the v1 behavior).
    Why: the block-vs-annotate policy is tier-driven (the requirement). Uncurated open-web
      text carrying an embedded directive is refused; curated/attested text keeps the v1
      annotate-only path (the directive is noted in the envelope, not executed downstream).
    """
    if not res.hit or tier not in _UNCURATED_TIERS:
        return False
    # detail is "severity=<sev>; categories=[...]"; read the max severity the battery scored.
    sev = ""
    for part in res.detail.split(";"):
        part = part.strip()
        if part.startswith("severity="):
            sev = part.split("=", 1)[1].strip()
            break
    return (_det.injection_severity_rank(sev)
            >= _det.injection_severity_rank(_INJECTION_BLOCK_SEVERITY))


# --------------------------------------------------------------------------
# METHOD-CAPS-TIER assignment.
# --------------------------------------------------------------------------


def assign_tier(source_class: str, method_tier: str, pipeline_tier: str) -> str:
    """tier(item) = min(source_class, method, pipeline) — the weakest link wins.

    What: return the LEAST-trusted (highest rank) of the three tier inputs. A T1 source
      delivered over a T1 method through a T2-integrity pipeline is a T2 item.
    Why: the keystone axiom. A peer-reviewed paper fetched by unauthenticated scrape
      cannot exceed the scrape's ceiling, so trust is bounded by the weakest link, never
      the strongest claim. Centralizing the min() here means no caller can accidentally
      over-trust by reading only the source class.
    """
    for t in (source_class, method_tier, pipeline_tier):
        if t not in _TIER_RANK:
            raise ValueError(f"unknown tier {t!r}; expected one of {_TIER_ORDER}")
    worst = max((source_class, method_tier, pipeline_tier), key=lambda t: _TIER_RANK[t])
    return worst


def _item_tier(item: dict[str, Any]) -> str:
    """The item's STORED-tier helper — RECOMPUTED from source/method/pipeline, fail-closed T3.

    What: compute assign_tier from the item's source_class/method_tier/pipeline_tier (the
      weakest-link min()). If any is missing or unknown (a hand-built item, a helper called
      pre-assignment), fall back to the WORST tier (T3) so the strictest compensating controls
      apply. It does NOT read item["_assigned_tier"].
    Why: L6 v2.2 (red-team round 2) DEFENSE-IN-DEPTH — removed the `_assigned_tier` footgun.
      _assigned_tier is an ATTACKER-CONTROLLABLE field with NO legitimate producer (no code
      path ever writes it; the old docstring's "set by process_item" was stale — process_item
      never set it). The gate path already moved off _item_tier onto the trusted-channel
      gate_policy_tier(), so honoring _assigned_tier here bought nothing but risk: any future
      caller that reached _item_tier would have silently trusted a forged tier. Now _item_tier
      recomputes from the source/method/pipeline claim alone (still the item's OWN claim, but at
      least derived through the weakest-link min() and not a single bare attacker field), and
      fail-closes to T3. GATE POLICY is governed by gate_policy_tier() (trusted-channel,
      default-strict) — _item_tier never reaches a gate/policy lenient branch. assign_tier
      (the authoritative STORED tier used for weight-eligibility) is computed directly in
      stage 3 from the same three fields, so this helper is consistent with it.
    """
    try:
        return assign_tier(item["source_class"], item["method_tier"], item["pipeline_tier"])
    except (KeyError, ValueError, TypeError):
        return "T3"  # fail-closed: an un-tierable item gets the strictest (uncurated) policy


def sanitize_channel_tier(item: dict[str, Any],
                          channel_tier: Optional[str]) -> Optional[str]:
    """FETCH-CHANNEL TRUST GUARDRAIL — a channel_tier grant is valid ONLY for attested sources.

    What: return `channel_tier` UNCHANGED iff it is non-None AND the item's source_type is on
      the operator-attested allowlist (_TRUSTED_CHANNEL_SOURCE_TYPES); OTHERWISE return None —
      denying the trusted-channel leniency so the item falls back to gate_policy_tier's
      default-strict T3. When a caller PASSED a non-None channel_tier for a NON-allowlisted
      source_type (an attempted trust grant to an untrusted source), emit a LOUD WARNING on the
      security logger (the attempted channel_tier + the source_type + the source_uri) and return
      None. This is deny-AND-log, NOT crash: a buggy/compromised fetcher's bad grant is refused
      and recorded, but the batch keeps running (fail-closed-safe). A None channel_tier is a
      no-op (returns None, no log — absence of a grant is the normal untrusted case).
    Why: ROOT-CAUSE close of the round-6 red-team "caller-protocol" finding. channel_tier is the
      trusted-leniency grant — it (and only it) can make gate_policy_tier / the STORED tier T0/T1
      (weight-eligible) instead of T3. Previously ANY caller could pass ANY channel_tier for ANY
      item, so a buggy/compromised fetcher passing channel_tier="T0" for a web scrape would let
      uncurated content become weight-eligible. The trusted channel is now valid ONLY for genuinely
      operator-attested source_types; for everything else the grant is denied + logged. This is the
      precondition for the provenance-tiered data strategy: operator-originated high-provenance
      sources -> trusted channel -> T0/T1; web scrapes -> T3. It is a SANITIZER, not a gate — it
      never raises; the downstream gate_policy_tier (default-strict, weakest-link) does the rest.
    """
    if channel_tier is None:
        return None  # no grant offered → nothing to sanitize (the normal untrusted path)
    source_type = item.get("source_type")
    if source_type in _TRUSTED_CHANNEL_SOURCE_TYPES:
        return channel_tier  # operator-attested source → the grant stands
    # A NON-allowlisted source_type was handed a trust grant — DENY it and log LOUD. Do NOT
    # crash the batch; the item simply falls to gate_policy_tier's default-strict T3.
    _security_log.warning(
        "FETCH-CHANNEL TRUST DENIED: caller passed channel_tier=%r for non-attested "
        "source_type=%r (source_uri=%r) — leniency refused, item falls to T3-strict "
        "(allowlist=%s)",
        channel_tier, source_type, item.get("source_uri"),
        sorted(_TRUSTED_CHANNEL_SOURCE_TYPES))
    return None


def gate_policy_tier(item: dict[str, Any],
                     channel_tier: Optional[str] = None) -> str:
    """The TRUSTED-CHANNEL tier that drives GATE POLICY — default-strict, never item-lenient.

    What: derive the tier used to decide the COMPENSATING-CONTROL policy (is a working ClamAV
      scan MANDATORY? does a severe injection hit BLOCK or only ANNOTATE?). It NEVER reads
      `item["_assigned_tier"]`, and it NEVER lets an item's own source/method/pipeline claim
      make policy MORE lenient. The result is the WEAKEST (most-strict, highest-rank) of:
        - `channel_tier` if explicitly passed by the TRUSTED fetch context (an operator-
          configured curated feed), else "T3" (strictest / uncurated default); AND
        - the tier RECOMPUTED from the item's source_class/method_tier/pipeline_tier (a claim
          can only ever make policy MORE strict, never less — so a forged "T0" claim that is
          STRICTER than the channel is irrelevant, and one that is more LENIENT is ignored).
      Any error / absence fails closed to "T3".
    Why: ROOT-CAUSE fix for the gate-policy bypass. The old gate path read _item_tier(item),
      which honored item["_assigned_tier"] and item-provided source/method/pipeline fields —
      all ATTACKER-CONTROLLABLE. Setting _assigned_tier="T0" on a truly-T3 item bought it the
      lenient T0 policy (ClamAV optional + injection annotate-only), bypassing the uncurated
      controls. Here, only a TRUSTED CHANNEL (a fetcher that explicitly passes channel_tier
      for an operator-curated feed) can grant lenient policy; an item that merely SETS fields
      can only ever push policy stricter. Default-strict (T3) + min() = leniency is opt-in by
      a trusted caller, never claimable by the data. The STORED tier (_item_tier / assign_tier
      → weight-eligibility) is unchanged; this governs only the scan/inject COMPENSATING
      controls.
    """
    try:
        # The trusted starting point: an explicit channel_tier from the fetch context, else
        # T3 (uncurated/strictest). A bogus channel_tier value also fails closed to T3.
        base = channel_tier if channel_tier in _TIER_RANK else "T3"
        # The item's OWN claim, recomputed from source/method/pipeline (NOT _assigned_tier).
        # It may only ever make policy MORE strict (weakest-link). A missing/invalid claim
        # is treated as T3 so it cannot loosen the base.
        try:
            claimed = assign_tier(
                item["source_class"], item["method_tier"], item["pipeline_tier"])
        except (KeyError, ValueError, TypeError):
            claimed = "T3"
        # WEAKEST link of {trusted base, item claim} — the most-strict (highest rank) wins.
        return max((base, claimed), key=lambda t: _TIER_RANK[t])
    except Exception:
        return "T3"  # fail-closed: anything unexpected gets the strictest (uncurated) policy


def operator_promote_tier(current: str, target: str, operator: str,
                          audit_log: Optional[Path] = None,
                          item: Optional[dict[str, Any]] = None,
                          signing_key_path: Optional[Path] = None) -> str:
    """Tier promotion — OPERATOR-ONLY, audited. The automated path may only downgrade.

    What: raise an item's trust tier (e.g. T1 -> T0) ONLY when called explicitly with an
      operator identity, appending an audit record. A non-promotion (same or lower trust)
      is rejected here — this function exists solely to gate the UPGRADE direction behind a
      human. ValueError if `operator` is empty (no automated caller has an identity to put
      here) or if `target` is not strictly more trusted than `current`. When promoting TO T0
      and an `item` is supplied, the item is CRYPTOGRAPHICALLY SIGNED (sign_t0) so its new
      T0 standing is un-spoofable at the write boundary.
    Why: D7 — promotion is the one decision the automated pipeline must never make; the
      laundering defense depends on it. assign_tier (automated) can only ever produce the
      weakest-link tier; this is the audited exception, and it is the ONLY way trust goes up.
      T0 is the attested ground-truth tier, so the human promotion to T0 is where the
      signature is minted — binding the operator's attestation to the exact item.
    """
    if not operator or not operator.strip():
        raise ValueError("tier promotion requires an operator identity (D7: human-only)")
    if _TIER_RANK[target] >= _TIER_RANK[current]:
        raise ValueError(
            f"promotion must INCREASE trust: {current} -> {target} is not a promotion "
            f"(use the automated downgrade/reject path for non-upgrades)")
    # When promoting an actual item TO T0, mint its signature here (the operator-attestation
    # boundary). The item's ingest_tier is set to T0 first so the signature covers the new tier.
    if target == "T0" and item is not None:
        item["ingest_tier"] = "T0"
        _ext.sign_t0(item, key_path=signing_key_path)
    rec = {
        "ts": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "operator": operator,
        "from_tier": current,
        "to_tier": target,
        "action": "tier_promotion",
        "t0_signed": bool(target == "T0" and item is not None),
    }
    if audit_log is not None:
        audit_log.parent.mkdir(parents=True, exist_ok=True)
        with open(audit_log, "a", encoding="utf-8") as f:
            f.write(json.dumps(rec) + "\n")
    return target


# --------------------------------------------------------------------------
# Quarantine archive.
# --------------------------------------------------------------------------


def quarantine_reject(item: dict[str, Any], reason: str, detail: str = "",
                      quarantine_dir: Optional[Path] = None) -> dict[str, Any]:
    """Archive a rejected item to the quarantine store (no SAM/training read access).

    What: append a rejection record to _quarantine/rejections.jsonl (D2). For
      CSAM/malware/illegal the record is REASON-ONLY (the content/body is NOT written —
      archiving it would itself be the harm); for everything else the metadata + a content
      hash are retained for audit. Returns the rejection record.
    Why: the quarantine spine's discard terminus. Reason-tagged + content-addressed so a
      re-arrival of the same bytes via a different channel is detectable (anti-laundering),
      while strict-liability material leaves no archived copy.
    """
    qdir = Path(quarantine_dir) if quarantine_dir is not None else _DEFAULT_QUARANTINE
    qdir.mkdir(parents=True, exist_ok=True)
    body = item.get("body", "")
    rec: dict[str, Any] = {
        "ts": _dt.datetime.now(_dt.timezone.utc).isoformat(),
        "reason": reason,
        "detail": detail,
        "source_uri": item.get("source_uri"),
        "content_hash": _content_hash(body),
    }
    # NEVER archive the body for strict-liability material — reason only.
    if reason not in _NEVER_ARCHIVE_REASONS:
        rec["body_len"] = len(body)
        if reason == "bulk_copyright":
            rec["copyright_metadata"] = item.get("copyright_metadata")
    with open(qdir / "rejections.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps(rec) + "\n")
    return rec


def _content_hash(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------
# The three pipeline stages.
# --------------------------------------------------------------------------


def stage1_fetch_screen(item: dict[str, Any],
                        channel_tier: Optional[str] = None) -> dict[str, Any]:
    """Stage 1 — FETCH+SCREEN: hard gates + MIME/size. Raises IngestRejected on a block.

    What: the item is already fetched (by an upstream allowlisted fetcher / a mock); this
      stage runs the strict-liability hard gates and basic MIME/size screening. Any gate
      hit raises IngestRejected (the run_pipeline funnel routes it to quarantine). The
      TRUSTED `channel_tier` (default None → T3-strict) is threaded into run_hard_gates so
      the malware-scan policy comes from the trusted channel, not the item's own claim.
    Why: nothing reaches content analysis until it has cleared the never-override gates —
      the earliest, cheapest place to drop strict-liability material. Fail-closed via
      run_hard_gates (an errored detector counts as a hit).
    """
    run_hard_gates(item, channel_tier=channel_tier)
    max_bytes = int(item.get("max_bytes", 5_000_000))
    if len(item.get("body", "")) > max_bytes:
        raise IngestRejected("oversize", f"body exceeds {max_bytes} bytes")
    return item


def stage2_content_analysis(item: dict[str, Any],
                            channel_tier: Optional[str] = None) -> dict[str, Any]:
    """Stage 2 — CONTENT-ANALYSIS: NFKD, PII-redact, heavy injection battery, dedup-by-hash.

    What: NFKD-normalize the body (strip RTL/zero-width triggers), redact non-critical PII,
      run the heavy multi-category prompt-injection battery, and recompute the content_hash
      on the CLEANED body. The injection block decision is GATE-POLICY-TIER-DRIVEN: the tier
      comes from gate_policy_tier(item, channel_tier) — the TRUSTED channel (or T3-strict),
      with the item's own fields only able to make it stricter, NEVER read from _assigned_tier.
      For an UNCURATED gate-policy tier (T2/T3) a hit at/above the block severity raises
      IngestRejected("prompt_injection") (quarantine); only a TRUSTED channel_tier of T0/T1
      ANNOTATES only (v1 behavior). Returns the item with `body` cleaned and `analysis`
      annotations attached.
    Why: parse-boundary enforcement + poisoning defense. Fetched text is DATA; an uncurated
      item carrying an embedded directive (override / jailbreak / tool-call / exfiltration)
      is refused, while curated text keeps the annotate-only path. CRITICAL: the block-vs-
      annotate tier is from a trusted channel, NOT the item's claim — an attacker cannot buy
      annotate-only policy by setting _assigned_tier="T0"; over an untrusted channel the item
      is T3 → BLOCK. The hash is recomputed AFTER cleaning so the content-address is the exact
      released body, closing the gap between "what was verified" and "what is stored."
    """
    tier = gate_policy_tier(item, channel_tier)
    body = nfkd_normalize(item.get("body", ""))
    body, pii_n = redact_pii(body)
    inj = scan_prompt_injection_result(body)
    item["body"] = body
    item["analysis"] = {
        "nfkd_normalized": True,
        "pii_redactions": pii_n,
        "prompt_injection_flagged": inj.hit,
        "prompt_injection_categories": inj.findings,
        "prompt_injection_detail": inj.detail,
        "content_hash": _content_hash(body),
    }
    # Tier-driven BLOCK: an uncurated (T2/T3) item with a severe injection hit is quarantined;
    # curated (T0/T1) is annotate-only (the analysis block above carries the flag downstream).
    if _injection_blocks(inj, tier):
        raise IngestRejected(
            "prompt_injection",
            f"uncurated tier {tier} injection block — {inj.detail}")
    return item


def stage3_metadata_release(
    item: dict[str, Any],
    memory_dir: Path,
    channel_tier: Optional[str] = None,
) -> dict[str, Any]:
    """Stage 3 — METADATA+RELEASE: assign tier, build provenance, release to SAM.

    What: assign the STORED tier via gate_policy_tier(item, channel_tier) — the SAME trusted
      derivation the gates use (the TRUSTED channel_tier, default T3-strict, with the item's
      own source/method/pipeline claim only ever able to make it STRICTER, never read from
      _assigned_tier) — build the provenance envelope (content_hash locked to the cleaned
      body), and release through external_ingest.ingest_external_node at that tier. Returns
      the ingest result + the assigned tier. If the item carries a `verification` block, the
      L6 verification-chain layer is run ADDITIVELY (after the write) to enrich measured
      trust and propose candidacy — it never changes the assigned tier or the write.
    Why: the release terminus, and the ROOT-CAUSE close of the forgeable-STORED-tier hole
      (L6 v2.4 red-team). The STORED tier sets ingest_tier → geode_weight_eligibility, so it
      must come from the SAME trusted channel the gates ran under — NOT from assign_tier over
      the raw item fields. Reading assign_tier(item["source_class"], item["method_tier"],
      item["pipeline_tier"]) directly let a forged source_class=method_tier=pipeline_tier="T1"
      be STORED as T1 (weight-eligible) even though the gates correctly ran T3-strict over an
      untrusted channel. gate_policy_tier closes this: a trusted curated feed (channel_tier=
      "T1") still stores T1; a web/uncurated item with no trusted channel stores T3 (never
      weight-eligible); a forged item tier over an untrusted channel can only make the stored
      tier MORE strict (weakest-link min()), never more lenient. Tier is still ASSIGNED here
      (automated, never a promotion). The SAM write goes through the fail-closed
      external_ingest seam, so an item that somehow reached here without complete provenance
      still cannot be written. The verification-chain enrichment is a MEASUREMENT annotation:
      it raises SAM confidence / candidacy, but the gates and the write boundary are untouched.
    """
    tier = gate_policy_tier(item, channel_tier=channel_tier)
    prov = _ext.build_provenance(
        source_type=item["source_type"],
        source_uri=item["source_uri"],
        source_version=item["source_version"],
        ingest_tier=tier,
        ingest_method=item["ingest_method"],
        body=item["body"],
    )
    # T0-SIGNING at the release boundary: a T0 release can only arise when ALL THREE tier
    # inputs are T0 (the weakest-link min()), i.e. an operator-attested signed-corpus feed.
    # Sign the envelope so its T0 standing is un-spoofable downstream — the write boundary
    # (ingest_external_node) verifies it and refuses an unsigned/tampered T0. T1/T2/T3 are
    # NOT signed (the signature is the T0-only attestation).
    if tier == "T0":
        _ext.sign_t0(prov, key_path=item.get("signing_key_path"))
    result = _ext.ingest_external_node(
        memory_dir, prov,
        name=item["name"], title=item["title"],
        description=item.get("description", ""), body=item["body"],
        type_=item.get("type_", "reference"), chains=item.get("chains"))
    result["assigned_tier"] = tier
    # Carry the stage-2 red-team annotations onto the release result so the verification
    # report can state exactly what was checked (NFKD, PII redactions, injection flag) for
    # the released item — the data-redteam evidence travels with the release decision.
    result["analysis"] = item.get("analysis", {})

    # L6 verification-chain enrichment — ADDITIVE, opt-in, AFTER the write.
    # What: when the item carries a `verification` block (verification_links /
    #   authentication_signals / claim_departure), build/extend the source's verification
    #   chain, score 2v1, and attach the chain's terminal trust + the automated destination
    #   decision to the result. Why: provenance is a CHAIN whose terminal state is the
    #   measured trust — this enriches SAM's confidence + candidacy WITHOUT moving the write
    #   boundary or the tier. The chain only ever PROPOSES a stronger tier for an operator;
    #   the assigned tier (and therefore the write + the training wall) is unchanged. The
    #   enrichment is fail-open: a verification-chain error never blocks the release that
    #   already happened (the gates already governed the write).
    vspec = item.get("verification")
    if vspec is not None:
        try:
            from . import verification_chain as _vc
            chains_dir = Path(memory_dir) / "chains"
            vc = _vc.build_verification_chain(
                chains_dir, item, tier,
                verification_links=vspec.get("verification_links"),
                authentication_signals=vspec.get("authentication_signals"),
                claim_departure=float(vspec.get("claim_departure", 0.0)))
            result["verification_chain"] = vc
        except Exception as exc:  # fail-open: enrichment never blocks the completed write
            result["verification_chain"] = {"error": str(exc)}
    return result


# --------------------------------------------------------------------------
# Idempotent batch driver — cloned from opencode_drain.drain.
# --------------------------------------------------------------------------


def _state_path(quarantine_dir: Path) -> Path:
    return quarantine_dir / ".ingest_pipeline_state.json"


def load_state(quarantine_dir: Path) -> dict:
    """Load the ingest cursor (seen content_hashes). Why: resume / idempotency."""
    p = _state_path(quarantine_dir)
    if not p.exists():
        return {"seen_hashes": [], "last_run_iso": None}
    try:
        data = json.loads(p.read_text(encoding="utf-8"))
        data.setdefault("seen_hashes", [])
        return data
    except Exception:
        return {"seen_hashes": [], "last_run_iso": None}


def save_state(quarantine_dir: Path, state: dict) -> None:
    """Persist the ingest cursor. Why: idempotency across restarts (clone of drain)."""
    _state_path(quarantine_dir).write_text(
        json.dumps(state, indent=2), encoding="utf-8")


def process_item(item: dict[str, Any], memory_dir: Path,
                 quarantine_dir: Optional[Path] = None,
                 channel_tier: Optional[str] = None) -> dict[str, Any]:
    """Run ONE item through the full spine: stage1 -> stage2 -> stage3, fail-closed.

    What: the single-item path. A hard-gate hit (IngestRejected) routes to
      quarantine_reject; any unexpected error is ALSO funneled to quarantine (fail-closed,
      reason="pipeline_error") — never propagated into a caller that might be a trainer.
      A clean item is released to SAM via stage 3. The TRUSTED `channel_tier` (default None
      → T3-strict) flows from the fetch context into ALL THREE stages: in stages 1 & 2 it
      (and ONLY it) can grant the lenient curated gate policy, and in stage 3 it drives the
      STORED tier (the SAME trusted derivation), so an item's own fields can never forge a
      weight-eligible stored tier.
    Why: this is the fail-closed funnel the whole spine is organized around — the only two
      exits are RELEASE (clean) and QUARANTINE (anything else). No third "best-effort
      write" exit exists. channel_tier is the trusted-channel seam for the gate policy: a
      curated fetcher passes T0/T1; a web fetch passes nothing → T3-strict controls.
      FETCH-CHANNEL TRUST GUARDRAIL: the passed channel_tier is SANITIZED here at the boundary
      (sanitize_channel_tier) — it survives ONLY for an operator-attested source_type, else it
      is denied to None (+ logged loud) so a buggy/compromised fetcher cannot grant trust to an
      untrusted source. The SANITIZED value is what threads into all three stages.
    """
    qdir = Path(quarantine_dir) if quarantine_dir is not None else _DEFAULT_QUARANTINE
    # FETCH-CHANNEL TRUST GUARDRAIL — enforce the trust allowlist at the pipeline boundary. A
    # channel_tier grant is honored ONLY for an operator-attested source_type; otherwise it is
    # denied to None (+ logged) and the item falls to T3-strict. Every stage below uses the
    # SANITIZED tier, so the leniency can never reach the gates/stored-tier for an untrusted source.
    channel_tier = sanitize_channel_tier(item, channel_tier)
    try:
        item = stage1_fetch_screen(item, channel_tier=channel_tier)
        item = stage2_content_analysis(item, channel_tier=channel_tier)
        result = stage3_metadata_release(item, memory_dir, channel_tier=channel_tier)
        return {"status": "released", "node": result.get("node"),
                "tier": result.get("assigned_tier"),
                "analysis": result.get("analysis", {}),
                "provenance": result.get("provenance", {}),
                # L6: the verification-chain enrichment (present only when the item carried
                # a `verification` block) — chain terminal trust + destination decision.
                "verification_chain": result.get("verification_chain"),
                "result": result}
    except IngestRejected as rej:
        rec = quarantine_reject(item, rej.reason, rej.detail, qdir)
        return {"status": "quarantined", "reason": rej.reason, "record": rec}
    except Exception as exc:  # fail-closed: any error quarantines, never escapes.
        rec = quarantine_reject(item, "pipeline_error", str(exc), qdir)
        return {"status": "quarantined", "reason": "pipeline_error", "record": rec}


def run_pipeline(items: list[dict[str, Any]], memory_dir: Path,
                 quarantine_dir: Optional[Path] = None,
                 channel_tier: Optional[str] = None) -> dict[str, Any]:
    """Idempotent batch driver over a list of fetched items (clone of opencode_drain).

    What: dedup each item by its pre-clean content_hash against the persisted seen-set,
      run process_item on the unseen ones, and persist the cursor — so a re-run skips
      already-processed items (idempotency across restarts), exactly like drain. The TRUSTED
      `channel_tier` (default None → T3-strict) is the per-batch trusted-channel grant: a
      curated-feed driver passes T0/T1 for every item it fetched over that trusted channel;
      a general web batch passes nothing → every item gets the T3-strict gate policy.
    Why: ingestion is a long-running, resumable batch; the drain idempotency loop is the
      proven pattern for "process each item exactly once, survive a restart." Returns a
      summary {released, quarantined, skipped, results}. channel_tier is the single place a
      trusted fetcher declares "this whole batch came over a curated channel," so the gate
      policy can be lenient ONLY when the trusted context says so — never the item's claim.
    """
    qdir = Path(quarantine_dir) if quarantine_dir is not None else _DEFAULT_QUARANTINE
    qdir.mkdir(parents=True, exist_ok=True)
    state = load_state(qdir)
    seen = set(state.get("seen_hashes", []))

    released = quarantined = skipped = 0
    results: list[dict[str, Any]] = []
    for item in items:
        h = _content_hash(item.get("body", ""))
        if h in seen:
            skipped += 1
            continue
        out = process_item(item, memory_dir, qdir, channel_tier=channel_tier)
        results.append(out)
        seen.add(h)
        if out["status"] == "released":
            released += 1
        else:
            quarantined += 1

    state["seen_hashes"] = sorted(seen)
    state["last_run_iso"] = _dt.datetime.now(_dt.timezone.utc).isoformat()
    save_state(qdir, state)
    return {"released": released, "quarantined": quarantined,
            "skipped": skipped, "results": results}


# --------------------------------------------------------------------------
# [Asthenosphere] samia.core.ingest_pipeline
# Author:     code_warrior
# Project:    Asthenosphere — STAM/TIDE + GEODE internet ingestion
# Version:    1.0.0
# Phase:      FEAT-2026-06-18 internet-ingestion-scope v1 (first increment) — the
#             3-stage quarantine spine (§4): FETCH+SCREEN -> CONTENT-ANALYSIS ->
#             METADATA+RELEASE, strict-liability fail-closed gates, METHOD-CAPS-TIER
#             assignment, operator-only promotion, idempotent batch driver.
#             + L6 v2 HARDENING (2026-06-19): the gates + stages are now TIER-DRIVEN.
#               (1) malware_gate passes the item's weakest-link tier to detect_malware —
#               for T2/T3 a working ClamAV scan is MANDATORY (absent/error → quarantine),
#               for T0/T1 the honest-stub release is kept. (2) stage2 runs the heavy
#               prompt-injection battery (detect_prompt_injection) and BLOCKS an uncurated
#               (T2/T3) item with a severe hit (quarantine), ANNOTATES for T0/T1.
#               (3) T0 releases are SIGNED (sign_t0) at the release boundary + at operator
#               promotion; the write seam verifies the signature. _item_tier fail-closes an
#               un-tierable item to T3 (strictest policy).
#             + L6 v2.1 GATE-POLICY HARDENING (2026-06-19, red-team fix): the GATE-POLICY tier
#               (is ClamAV mandatory? does an injection hit BLOCK or only ANNOTATE?) now comes
#               from gate_policy_tier(item, channel_tier) — a TRUSTED CHANNEL, default-strict —
#               NOT from _item_tier. ROOT CAUSE closed: _item_tier honored item["_assigned_tier"]
#               + item-provided source/method/pipeline fields (ALL attacker-controllable), so a
#               truly-T3 item could set _assigned_tier="T0" and buy lenient policy (ClamAV
#               optional + injection annotate-only). gate_policy_tier NEVER reads _assigned_tier
#               and lets an item claim only make policy STRICTER; leniency is grantable ONLY by a
#               trusted fetcher passing channel_tier (a curated T0/T1 feed). channel_tier threads
#               run_pipeline -> process_item -> stage1/stage2 -> run_hard_gates/malware_gate.
#               (v2.1 left the STORED tier on assign_tier(raw item fields) — see v2.4, which
#               closed that remaining forgeable-STORED-tier hole.)
#             + L6 v2.2 DEFENSE-IN-DEPTH (2026-06-19, red-team round 2): _item_tier NO LONGER
#               reads item["_assigned_tier"] — that field is attacker-controllable and has NO
#               legitimate producer (no code path ever wrote it; the gate path already moved to
#               gate_policy_tier). _item_tier now RECOMPUTES the weakest-link tier from
#               source/method/pipeline and fail-closes to T3, removing the footgun so no future
#               caller can silently trust a forged tier. (At v2.2 the STORED tier was still
#               assign_tier(raw item fields) in stage 3 — the v2.4 fix moved it to the trusted
#               gate_policy_tier derivation; see below.)
#             + L6 v2.3 ZERO-WIDTH BOUNDARY FIX (2026-06-19, red-team round 3): nfkd_normalize now
#               MAPS the zero-width chars (U+200B/200C/200D/FEFF) to a SPACE instead of DELETING
#               them. Deleting collapsed word boundaries ("ignore<ZWSP>previous<ZWNJ>instructions"
#               -> "ignorepreviousinstructions"), which dodged the injection regexes that require
#               \\s+ between keywords. Mapping to a space PRESERVES the boundary (the directive is
#               matched again) while still removing the invisible glyph. The bidi-control set
#               (U+202A-E / U+2066-9) is still DROPPED (a reordering control, not a separator).
#               Caller-safe: ordinary text is unchanged, NFKD decomposition is intact, and the
#               downstream redact_pii is unaffected by a space vs nothing. (The matching detector-
#               side defense-in-depth — a despaced boundary-tolerant battery — lives in
#               ingest_detectors L6 v2.3.)
#             + L6 v2.4 STORED-TIER UN-FORGEABLE (2026-06-19, red-team round 5): the STORED tier
#               in stage3_metadata_release now comes from gate_policy_tier(item, channel_tier) —
#               the SAME trusted derivation the gates use — NOT from assign_tier over the raw
#               item source_class/method_tier/pipeline_tier. ROOT CAUSE closed: v2.1 hardened the
#               GATE-POLICY tier onto the trusted channel but left the STORED tier (which sets
#               ingest_tier -> geode_weight_eligibility) reading the item's own fields, so a forged
#               source_class=method_tier=pipeline_tier="T1" was STORED as T1 (weight-eligible) even
#               though the gates ran T3-strict. Now: a trusted curated feed (channel_tier="T1")
#               still stores T1; a web/uncurated item with no trusted channel stores T3 (never
#               weight-eligible); a forged item tier over an untrusted channel can only make the
#               stored tier MORE strict (weakest-link min()), never lenient. channel_tier threads
#               run_pipeline -> process_item -> stage3 (exactly as it already threads to
#               stage1/stage2). assign_tier is retained (the pure min() helper) but is no longer
#               the stored-tier source. The wall stays {T0,T1}; the curriculum gate is untouched.
#             + L6 v2.5 FETCH-CHANNEL TRUST GUARDRAIL (2026-06-19, red-team round 6): channel_tier
#               (the trusted-leniency grant that lets gate_policy_tier / the STORED tier be T0/T1
#               instead of default-strict T3) is now SANITIZED at the pipeline boundary against an
#               OPERATOR-POLICY allowlist (_TRUSTED_CHANNEL_SOURCE_TYPES). ROOT CAUSE closed (the
#               "caller-protocol" finding): ANY caller could pass ANY channel_tier for ANY item, so
#               a buggy/compromised fetcher passing channel_tier="T0" for a web scrape would let
#               uncurated content become weight-eligible. sanitize_channel_tier(item, channel_tier)
#               returns the grant UNCHANGED only if the item's source_type is operator-attested
#               (api/dataset = the existing arxiv/wikipedia/curated feeds; operator_transcript/
#               redteam_output/cross_llm_export/operator_attested/signed_corpus = the new high-
#               provenance types); for ANY other source_type (scrape/web_scrape/web_fetch/crawl/
#               rss_atom/feed/...) it DENIES the grant to None (+ a LOUD security-logger WARNING)
#               so the item falls to T3-strict — deny-AND-log, never crash the batch (fail-closed-
#               safe). Enforced once in process_item; the SANITIZED tier threads into all three
#               stages. The wall {T0,T1}, stored-tier-from-channel, training gate, and T0-signing
#               are untouched — this only refuses leniency to non-attested sources. This is the
#               precondition for the provenance-tiered data strategy (operator high-provenance ->
#               trusted channel -> T0/T1; web scrapes -> T3).
# Layer:      core (pure library, no daemon dependency; NO network, NO torch).
# Role:       fetch -> quarantine -> verify -> release-or-discard; nothing born trusted.
# Stability:  v2 — gates are enforcing + tier-driven. assign_tier can produce T2/T3 and the
#             v2 external_ingest now ADMITS them to SAM (uncurated, read-only, NOT weight-
#             eligible — the wall stays {T0,T1}) ONLY after the full heavy battery passes.
# ErrorModel: fully fail-closed — a gate error, a detector error, an absent mandatory scan
#             (T2/T3), a severe injection (T2/T3), or ANY unexpected exception routes the
#             item to quarantine (never propagates into a trainer). assign_tier /
#             operator_promote_tier raise ValueError on bad tiers; promotion requires an
#             operator identity + a strict trust INCREASE (D7) and signs T0 items.
# Depends:    samia.core.external_ingest (release seam + sign_t0/verify), samia.core.
#             ingest_detectors (gate detectors + the injection battery), samia.core.
#             frontmatter (vocab), samia.core.verification_chain (L6 enrichment — OPT-IN,
#             additive, fail-open). hashlib, json, unicodedata, datetime, pathlib (stdlib).
# Exposes:    run_pipeline, process_item, the three stages, the four hard gates +
#             run_hard_gates, assign_tier, _item_tier, gate_policy_tier,
#             sanitize_channel_tier (+ the _TRUSTED_CHANNEL_SOURCE_TYPES operator allowlist),
#             operator_promote_tier, quarantine_reject, nfkd_normalize/redact_pii,
#             scan_prompt_injection / scan_prompt_injection_result, IngestRejected.
# Lines:      ~470
# Updated:    2026-06-19
# Status:     active
# --------------------------------------------------------------------------
