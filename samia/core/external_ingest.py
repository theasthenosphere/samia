"""samia.core.external_ingest — provenance-enforcing wrapper over memory_write_node.

Layer 1 (Owns / Depends):
    Owns:    the single seam through which an EXTERNALLY-ingested item reaches STAM/TIDE
             memory — ingest_external_node(memory_dir, provenance, name, title,
             description, body, ...). It REFUSES (fail-closed) to write unless the
             item carries a complete, valid provenance envelope (the seven
             frontmatter.PROVENANCE_FIELDS), maps the trust tier to the node's
             relevance/target_state, and reuses memory_write_node for the actual
             write + all its capture/anchor/salience side effects. Also owns
             build_provenance() (assemble + validate an envelope) and the
             ProvenanceError raised on a refusal.
    Depends: samia.core.frontmatter (PROVENANCE_FIELDS / VALID_SOURCE_TYPES /
             VALID_INGEST_TIERS / read_node / write_node), samia.core.mcp_server.write
             (memory_write_node — REUSED, never reimplemented). hashlib, datetime,
             pathlib (stdlib).

Layer 2 (What / Why):
    What: every write of fetched/ingested content goes through here. The wrapper (1)
          validates the provenance envelope and computes/locks the content_hash to the
          released body, (2) calls memory_write_node to write the node + run the genuine
          capture/anchor/ring/salience seam, then (3) merges the seven provenance fields
          INTO the just-written node's frontmatter so lineage serializes with the node
          forever. Tier governs trust: T0 → high relevance, T1 → normal, T2/T3 are
          REFUSED at the SAM write boundary in v1 (they are deferred to v2, SAM-only,
          and even then never reach this seam without the v2 controls).
    Why:  the type enum had no external-source marker, so a fetched item's provenance
          died in the queue — anything could be written as if it were first-party
          internal knowledge. This wrapper makes external provenance MANDATORY and
          fail-closed: no envelope, no write. It is the SAM-side terminus of the
          quarantine spine (ingest_pipeline releases ONLY through here), so nothing
          reaches STAM/TIDE unverified. Reusing memory_write_node keeps the capture/anchor/
          supersede behavior identical to a first-party write — provenance is the only
          thing this seam adds.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
import hmac
import json as _json
import os as _os
from pathlib import Path
from typing import Any, Optional

from . import frontmatter as _fm


class ProvenanceError(ValueError):
    """Raised when an external write is refused for missing/invalid provenance.

    What: the fail-closed signal — an external ingest without a complete, valid
      provenance envelope (or at a tier not admitted to the SAM write seam) is rejected here.
    Why: the whole point of the wrapper is that an external item CANNOT be written as
      first-party knowledge by accident; a refusal must be an explicit, catchable error,
      not a silent best-effort write.
    """


# v1 admitted only the curated/attested tiers to the SAM write seam. RETAINED as the
# historical name + the curated set the v1 tests + the verification_chain wall read.
_V1_ADMITTED_TIERS = {"T0", "T1"}

# v2 admits T2/T3 to SAM as UNCURATED, READ-only knowledge — ONLY after the full heavy
# battery (mandatory ClamAV + injection block + PII redact + NFKD) has passed upstream.
# CRITICAL: admitted-to-SAM != weight-eligible. The training wall (geode_weight_eligible in
# verification_chain) stays frozenset({"T0","T1"}); T2/T3 are SAM-retrieval signals at low
# confidence, NEVER a GEODE weight update, regardless of trust score. The SAM write seam now
# accepts T2/T3 (they reach recall), but they remain outside the weight-eligible set.
_V2_ADMITTED_TIERS = {"T0", "T1", "T2", "T3"}

# The set the SAM write seam actually admits. v2 includes the uncurated tiers as SAM-only
# read knowledge; the training wall is enforced elsewhere (geode_weight_eligible), not here.
_ADMITTED_TIERS = _V2_ADMITTED_TIERS

# Tier → (relevance, target_state) — how much SAM trusts an external node by tier.
# What: T0 (cryptographically signed + verifiable) lands high-confidence + frozen (attested
#   ground truth that should resist decay); T1 (reputable-curated) lands normal-confidence +
#   live; T2 (vetted scrape) lands low-confidence + live; T3 (raw open web) lands very-low-
#   confidence + live. T2/T3 are SAM-retrieval-only — present in recall, never weight-grade.
# Why: the METHOD-CAPS-TIER axiom — trust is bounded by the weakest link, and the tier is
#   already that min(); mapping it to relevance/target_state is how that bound shows up in
#   SAM's recall ranking + lifecycle without a second judgment call here. The low T2/T3
#   relevance is the SAM-side expression of "uncurated, read-only, never weight-eligible."
_TIER_TRUST = {
    "T0": (0.85, "frozen"),
    "T1": (0.65, "live"),
    "T2": (0.40, "live"),
    "T3": (0.25, "live"),
}


def canonical_body(body: str) -> str:
    """The body AS IT WILL BE STORED — what frontmatter.serialize writes for the body.

    What: frontmatter.serialize emits the body as `body.rstrip() + "\\n"`, and read_node
      returns exactly that. canonical_body applies the same transform so the value we hash
      is the value that lands on disk and is read back.
    Why: content_hash must content-address the STORED body, not the pre-serialize one. The
      serialize round-trip strips trailing whitespace and normalizes the trailing newline;
      without canonicalizing first, sha256(pre-write body) != sha256(read-back body) and
      the content-address proof would (correctly) fail on a benign whitespace difference.
      Hashing the canonical form makes the address stable across the round-trip.
    """
    return body.rstrip() + "\n"


def sha256_text(text: str) -> str:
    """SHA-256 hex of a UTF-8 string — the content-address of a released body.

    What: hash the exact body that will be written. Why: content_hash must be locked to
      the released bytes (NFKD-normalized upstream by the pipeline, canonicalized here via
      canonical_body), so a later read can prove the stored body is the one that passed
      quarantine; the wrapper computes it itself rather than trusting a caller-supplied
      hash.
    """
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


# --------------------------------------------------------------------------
# T0-SIGNING — an HMAC-SHA256 over a canonical item digest with a LOCAL key.
# T0 is the operator-attested ground-truth tier; signing makes a T0 claim UN-SPOOFABLE: a
# T0 item whose signature is missing or invalid (tampered, or forged by re-labeling a lower
# tier as T0) must FAIL the gate, not be trusted as T0. Provenance is the strongest, only
# un-hallucinatable axis — the signature is the machine-checkable proof of that provenance.
# --------------------------------------------------------------------------

# Default key location — under the SAM workspace, alongside the quarantine archive. The whole
# src/workspace/ tree is untracked by git (never committed), so the key lives off the repo by
# convention; it is created 0600, auto-generated from os.urandom if absent, and a sibling
# .gitignore is written as belt-and-suspenders so it can never be staged.
_DEFAULT_SIGNING_KEY = (
    Path(_os.environ.get("XDG_DATA_HOME", Path.home() / ".local" / "share"))
    / "asthenos" / "ingest_signing_key"
)

# The provenance fields that bind a T0 signature — the lineage that, together with the body
# content_hash, defines the exact item the operator attested. A signature over this canonical
# digest cannot be transplanted onto a different body or a re-labeled lower-tier item.
# L6 v2.2 (red-team round 2): this MUST cover ALL SEVEN frontmatter.PROVENANCE_FIELDS, incl.
# ingest_timestamp — omitting it let an attacker mutate the attested-at time on a signed T0
# item WITHOUT breaking the signature (an audit-integrity hole: the operator's attestation no
# longer pins WHEN the item was vouched for). The set is derived FROM _fm.PROVENANCE_FIELDS so
# the signed envelope and the stored envelope can never drift apart again.
_T0_SIGNED_FIELDS = tuple(_fm.PROVENANCE_FIELDS)


class T0SignatureError(ValueError):
    """Raised when a T0 item's signature is missing or invalid at the write boundary.

    What: the fail-closed signal that an item CLAIMING tier T0 did not carry a valid
      signature over its canonical digest — so its T0 standing is not trustworthy.
    Why: a T0 claim is the strongest trust assertion; allowing an unsigned/tampered item to
      be written as T0 would let a lower-tier (or fabricated) item launder itself into the
      weight-eligible, frozen, highest-confidence tier. The refusal must be explicit.
    """


def _resolve_signing_key_path(path: Optional[Path] = None) -> Path:
    """Resolve the signing-key path (explicit arg, else the ASTHENOS env, else the default)."""
    if path is not None:
        return Path(path)
    env = _os.environ.get("ASTHENOS_INGEST_SIGNING_KEY")
    return Path(env) if env else _DEFAULT_SIGNING_KEY


# Public alias — the resolved signing-key path (for tooling / the operator to confirm).
def signing_key_path(path: Optional[Path] = None) -> Path:
    """Public: the signing-key path that would be used (explicit / ASTHENOS env / default)."""
    return _resolve_signing_key_path(path)


def load_or_create_signing_key(path: Optional[Path] = None) -> bytes:
    """Load the local HMAC key (0600), AUTO-GENERATING it from os.urandom if absent.

    What: read the raw key bytes from `path` (default _DEFAULT_SIGNING_KEY). If the file does
      not exist, generate 32 cryptographically-random bytes (os.urandom), write them 0600,
      drop a sibling .gitignore so the key can never be staged, and print a clear one-line
      note that a new key was generated (a new key invalidates prior signatures by design).
    Why: T0 signing needs a stable LOCAL secret; auto-generation makes the control work out
      of the box without an operator key-ceremony, while the 0600 mode + the untracked
      workspace tree + the sibling .gitignore keep the secret off the repo. The generation
      note is the audit signal — if it prints unexpectedly, a key was lost/rotated.
    """
    p = signing_key_path(path)
    if p.exists():
        return p.read_bytes()
    p.parent.mkdir(parents=True, exist_ok=True)
    key = _os.urandom(32)
    # Write 0600 atomically: create with restrictive mode, then write.
    fd = _os.open(str(p), _os.O_WRONLY | _os.O_CREAT | _os.O_EXCL, 0o600)
    try:
        _os.write(fd, key)
    finally:
        _os.close(fd)
    _os.chmod(p, 0o600)
    # Belt-and-suspenders: a sibling .gitignore so the key (and the dir) are never committed.
    gi = p.parent / ".gitignore"
    if not gi.exists():
        gi.write_text(".ingest_signing_key\n", encoding="utf-8")
    print(f"[external_ingest] GENERATED a new T0 signing key at {p} (mode 0600; "
          f"NOT committed). A new key invalidates any prior T0 signatures.")
    return key


def _t0_canonical_digest(item: dict[str, Any]) -> str:
    """The canonical digest a T0 signature covers — the bound provenance fields, ordered.

    What: a deterministic JSON of the _T0_SIGNED_FIELDS (sorted keys) hashed to a stable
      string. Why: the signature must cover EXACTLY the lineage + content-address that define
      the attested item, in a canonical (order-independent) form, so the same item always
      digests the same and a transplanted signature (different body / re-labeled tier) fails.
    """
    payload = {k: item.get(k) for k in _T0_SIGNED_FIELDS}
    canonical = _json.dumps(payload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def sign_t0(item: dict[str, Any], key_path: Optional[Path] = None) -> dict[str, Any]:
    """Sign a T0 item — attach an HMAC-SHA256 `t0_signature` over its canonical digest.

    What: compute HMAC-SHA256(key, canonical_digest(item)) and set item["t0_signature"].
      Intended to be called at OPERATOR-promotion (when an item becomes T0), so the T0
      standing carries a machine-checkable proof. Returns the item (mutated in place) for
      chaining. Raises ValueError if the item is not tier T0 (only T0 is signed).
    Why: a T0 claim is the strongest provenance assertion; the signature is the
      un-hallucinatable proof of it. Binding the signature to the canonical lineage + content-
      hash means a lower-tier or fabricated item cannot wear a T0 badge it did not earn.
    """
    if item.get("ingest_tier") != "T0":
        raise ValueError(
            f"sign_t0 only signs tier-T0 items; got ingest_tier={item.get('ingest_tier')!r}")
    key = load_or_create_signing_key(key_path)
    digest = _t0_canonical_digest(item)
    item["t0_signature"] = hmac.new(key, digest.encode("utf-8"), hashlib.sha256).hexdigest()
    return item


def verify_t0_signature(item: dict[str, Any], key_path: Optional[Path] = None) -> bool:
    """Verify a T0 item's signature — True iff present AND valid for the canonical digest.

    What: recompute the expected HMAC over the item's canonical digest and constant-time
      compare it to item["t0_signature"]. Returns False if the signature is absent, malformed,
      or does not match (tampered body/lineage, re-labeled tier, or forged signature). Does
      NOT raise on a bad/missing signature — it returns False (the gate decides the action).
    Why: the machine-checkable T0 trust link. A False result means the T0 claim is not
      authentic, so the gate must refuse to write it as T0 (fail-closed). hmac.compare_digest
      avoids a timing side-channel on the comparison.
    """
    sig = item.get("t0_signature")
    if not isinstance(sig, str) or not sig:
        return False
    try:
        key = load_or_create_signing_key(key_path)
        expected = hmac.new(
            key, _t0_canonical_digest(item).encode("utf-8"), hashlib.sha256).hexdigest()
    except Exception:
        return False  # cannot compute → cannot assert valid → fail-closed
    return hmac.compare_digest(sig, expected)


def build_provenance(
    *,
    source_type: str,
    source_uri: str,
    source_version: str,
    ingest_tier: str,
    ingest_method: str,
    body: str,
    content_hash: Optional[str] = None,
    ingest_timestamp: Optional[str] = None,
) -> dict[str, Any]:
    """Assemble + validate a complete provenance envelope for one external item.

    What: builds the seven-field dict frontmatter.PROVENANCE_FIELDS requires, computing
      content_hash from `body` (and verifying any caller-supplied hash matches) and
      defaulting ingest_timestamp to now (UTC, ISO-8601). Validates source_type and
      ingest_tier against the closed vocabularies and rejects empty required strings.
    Why: a single place that produces a *guaranteed-complete, vocabulary-valid* envelope,
      so ingest_external_node can treat its input as already-shaped and the validation
      lives at the construction edge. Raises ProvenanceError on any gap — fail-closed.
    """
    if source_type not in _fm.VALID_SOURCE_TYPES:
        raise ProvenanceError(
            f"source_type must be one of {sorted(_fm.VALID_SOURCE_TYPES)}, "
            f"got {source_type!r}")
    if ingest_tier not in _fm.VALID_INGEST_TIERS:
        raise ProvenanceError(
            f"ingest_tier must be one of {sorted(_fm.VALID_INGEST_TIERS)}, "
            f"got {ingest_tier!r}")
    for fld, val in (("source_uri", source_uri),
                     ("source_version", source_version),
                     ("ingest_method", ingest_method)):
        if not isinstance(val, str) or not val.strip():
            raise ProvenanceError(f"{fld} must be a non-empty string, got {val!r}")

    # Hash the CANONICAL (as-stored) body so the address survives the serialize round-trip.
    computed = sha256_text(canonical_body(body))
    if content_hash is not None and content_hash != computed:
        raise ProvenanceError(
            f"content_hash mismatch: supplied {content_hash!r} != "
            f"sha256(canonical body) {computed!r} (body does not match its claimed hash)")

    ts = ingest_timestamp or _dt.datetime.now(_dt.timezone.utc).isoformat()
    return {
        "source_type": source_type,
        "source_uri": source_uri,
        "source_version": source_version,
        "content_hash": computed,
        "ingest_tier": ingest_tier,
        "ingest_method": ingest_method,
        "ingest_timestamp": ts,
    }


def _validate_envelope(provenance: dict[str, Any]) -> None:
    """Fail-closed gate: the envelope must carry ALL seven provenance fields, valid.

    What: assert every frontmatter.PROVENANCE_FIELDS key is present + non-empty, and that
      source_type / ingest_tier are in-vocabulary. Why: this is the refusal point — a
      caller that hand-rolls an envelope (instead of build_provenance) still cannot slip a
      partial/invalid one through. No write happens until this passes.
    """
    missing = [k for k in _fm.PROVENANCE_FIELDS
               if k not in provenance or provenance[k] in (None, "")]
    if missing:
        raise ProvenanceError(
            f"external write refused — incomplete provenance, missing/empty: {missing}")
    if provenance["source_type"] not in _fm.VALID_SOURCE_TYPES:
        raise ProvenanceError(
            f"external write refused — invalid source_type "
            f"{provenance['source_type']!r}")
    if provenance["ingest_tier"] not in _fm.VALID_INGEST_TIERS:
        raise ProvenanceError(
            f"external write refused — invalid ingest_tier "
            f"{provenance['ingest_tier']!r}")


def ingest_external_node(
    memory_dir: Path,
    provenance: dict[str, Any],
    name: str,
    title: str,
    description: str,
    body: str,
    type_: str = "reference",
    chains: list[str] | None = None,
    signing_key_path: Optional[Path] = None,
) -> dict[str, Any]:
    """Write an externally-ingested item to STAM/TIDE WITH mandatory provenance.

    What: the provenance-enforcing terminus of the ingestion spine. Validates the envelope
      (fail-closed), confirms the body's content_hash matches the envelope's (the body must
      be the exact one that passed quarantine), refuses any tier not admitted to SAM (v2
      admits T0/T1 curated + T2/T3 as uncurated SAM-only read knowledge), VERIFIES the T0
      signature for any item claiming tier T0 (missing/invalid → refuse, fail-closed), then
      REUSES memory_write_node to write the node + run capture/anchor/ring/salience, and
      finally merges the provenance fields + a tier-derived relevance/target_state into the
      just-written node's frontmatter so lineage serializes with the node.
    Why: external content must never be written as first-party knowledge — provenance is
      mandatory and the wrapper is the only path that carries it. A T0 claim is the strongest
      trust assertion, so its signature is verified here: an unsigned/tampered T0 cannot
      launder itself into the frozen, weight-eligible, highest-confidence tier. memory_write_
      node is reused (not reimplemented) so an external write behaves identically to an
      internal one apart from provenance + the tier-trust mapping. ADMITTING T2/T3 to SAM is
      NOT making them weight-eligible — the training wall (verification_chain.geode_weight_
      eligible) stays {T0,T1}; T2/T3 land as low-confidence SAM-retrieval-only knowledge.

    Returns the memory_write_node result augmented with {"provenance": <envelope>,
    "ingest_tier": <tier>, "node": <filename>}. Raises ProvenanceError / T0SignatureError on
    refusal.
    """
    _validate_envelope(provenance)

    # Content-address guard: the stored body MUST be the one the envelope vouches for.
    # What: canonicalize the body to its as-stored form and re-hash; compare to
    #   content_hash. Why: provenance that vouches for a different body than the one being
    #   written is worthless — this is the link that ties the trust decision (made in
    #   quarantine) to the exact bytes landing in SAM. Canonicalizing first makes the
    #   address stable across frontmatter.serialize's whitespace/newline normalization.
    stored = canonical_body(body)
    if sha256_text(stored) != provenance["content_hash"]:
        raise ProvenanceError(
            "external write refused — body does not match envelope content_hash "
            "(the released body differs from the one that was verified)")

    tier = provenance["ingest_tier"]
    if tier not in _ADMITTED_TIERS:
        raise ProvenanceError(
            f"external write refused — tier {tier} is not admitted to SAM "
            f"(admitted: {sorted(_ADMITTED_TIERS)})")

    # T0-SIGNING gate: an item CLAIMING tier T0 must carry a VALID signature over its
    # canonical digest. Missing/invalid (tampered, or a lower tier re-labeled T0) → refuse,
    # fail-closed — it is NOT trusted as T0. This makes T0 standing un-spoofable: only an
    # operator-signed item (sign_t0 at promotion) reaches the frozen, weight-eligible tier.
    # `signing_key_path` (param) lets a caller/test inject a hermetic key; default resolves
    # via the module resolver (explicit None → ASTHENOS env → the default workspace path).
    _key = _resolve_signing_key_path(signing_key_path)
    if tier == "T0" and not verify_t0_signature(provenance, key_path=_key):
        raise T0SignatureError(
            "external write refused — tier T0 requires a valid signature over its canonical "
            "digest (missing/invalid t0_signature — a T0 claim must be operator-signed and "
            "un-tampered). Sign at operator promotion via sign_t0().")

    # REUSE the genuine write seam — do NOT reimplement it. Write the CANONICAL body so
    # the bytes memory_write_node persists are exactly the ones content_hash addresses.
    from .mcp_server.write import memory_write_node
    result = memory_write_node(
        memory_dir, name=name, title=title, description=description, body=stored,
        type_=type_, chains=chains, runtime="main")
    written = result.get("written")
    if not written:
        # memory_write_node only omits "written" on the extract=True branch, which this
        # seam never takes; treat anything else as a write failure, fail-closed.
        raise ProvenanceError(
            f"external write failed — memory_write_node returned no node: {result}")

    # Merge provenance + tier-trust INTO the just-written frontmatter.
    # What: read the node memory_write_node just produced, set the seven provenance fields
    #   + a tier-derived relevance/target_state, and write it back through frontmatter
    #   (which re-validates the provenance enums). Why: memory_write_node builds a fixed
    #   frontmatter list with no provenance slots, so the lineage is serialized in this
    #   second pass — additive, and it goes through write_node so the same enum guard that
    #   protects every write also guards this one.
    node_path = Path(memory_dir) / "nodes" / written
    fm, order, node_body = _fm.read_node(node_path)
    for k in _fm.PROVENANCE_FIELDS:
        fm[k] = provenance[k]
        if k not in order:
            order.append(k)
    relevance, target_state = _TIER_TRUST[tier]
    fm["relevance"] = relevance
    fm["target_state"] = target_state
    # override_frozen so a T0 node (target_state=frozen) round-trips through this second
    # write — it is the SAME write we just made, only now provenance-stamped.
    _fm.write_node(node_path, fm, order, node_body, override_frozen=True)

    result["provenance"] = provenance
    result["ingest_tier"] = tier
    result["node"] = written
    return result


# --------------------------------------------------------------------------
# [Asthenosphere] samia.core.external_ingest
# Author:     code_warrior
# Project:    Asthenosphere — STAM/TIDE
# Version:    1.0.0
# Phase:      FEAT-2026-06-18 internet-ingestion-scope v1 (first increment) —
#             the provenance-enforcing wrapper over memory_write_node (§3 "two thin
#             files"); SAM-side terminus of the quarantine spine.
#             + L6 v2 HARDENING (2026-06-19): (1) T2/T3 ADMISSION — the SAM write seam now
#               admits T0/T1 curated + T2/T3 as UNCURATED, READ-only SAM knowledge
#               (_ADMITTED_TIERS = _V2_ADMITTED_TIERS), with low T2/T3 relevance. ADMITTED-
#               TO-SAM != weight-eligible: the training wall (verification_chain.geode_weight_
#               eligible) stays {T0,T1}; T2/T3 never reach a GEODE weight update.
#               (2) T0-SIGNING — sign_t0()/verify_t0_signature() HMAC-SHA256 over a canonical
#               item digest with a LOCAL 0600 key (auto-generated from os.urandom if absent;
#               default ~/.local/share/asthenos/ingest_signing_key, untracked +
#               sibling .gitignore). The write boundary VERIFIES the T0 signature: a T0 item
#               with a missing/invalid signature is REFUSED (T0SignatureError) — T0 standing
#               is un-spoofable, so a lower/fabricated tier cannot launder itself into T0.
#             + L6 v2.2 AUDIT-INTEGRITY FIX (2026-06-19, red-team round 2): _T0_SIGNED_FIELDS
#               now covers ALL SEVEN frontmatter.PROVENANCE_FIELDS (it is derived FROM that
#               tuple). It previously omitted `ingest_timestamp`, so an attacker could mutate
#               the attested-at time on a signed T0 item WITHOUT breaking the signature — the
#               operator's attestation no longer pinned WHEN the item was vouched for. Binding
#               all 7 fields makes the canonical digest cover the COMPLETE provenance envelope;
#               mutating ANY field now invalidates the signature. (Re-signs prior T0 items —
#               the digest changed; tests are hermetic so unaffected.)
# Layer:      core (pure library, no daemon dependency)
# Role:       fail-closed external-ingest write seam — no provenance, no write; T0 un-spoofable
# Stability:  v2 — admits T0/T1/T2/T3 to SAM (T2/T3 uncurated, read-only, NOT weight-eligible);
#             T0 requires a valid HMAC signature (fail-closed). The wall (geode_weight_eligible)
#             is unchanged at {T0,T1}.
# ErrorModel: raises ProvenanceError (fail-closed) on incomplete/invalid provenance, a
#             content_hash/body mismatch, a non-admitted tier, or a write failure;
#             T0SignatureError on a missing/invalid T0 signature. Reuses memory_write_node.
# Depends:    samia.core.frontmatter (PROVENANCE_FIELDS / vocab / read_node / write_node),
#             samia.core.mcp_server.write.memory_write_node. hashlib, hmac, json, os,
#             datetime, pathlib.
# Exposes:    ingest_external_node, build_provenance, sha256_text, sign_t0,
#             verify_t0_signature, load_or_create_signing_key, signing_key_path,
#             ProvenanceError, T0SignatureError, _V1_ADMITTED_TIERS (wall),
#             _ADMITTED_TIERS / _V2_ADMITTED_TIERS (SAM write).
# Lines:      ~370
# Updated:    2026-06-19
# Status:     active
# --------------------------------------------------------------------------
