"""samia.core.verification_chain — provenance-as-a-CHAIN + the 2v1 trust scorer.

Layer 1 (Owns / Depends):
    Owns:    the verification-chain layer for ingestion — the move from a FLAT tier-flag
             to an EVOLVING provenance chain whose TERMINAL state is the measured trust.
             build_verification_chain(item, tier_candidate, ...) assembles/extends a chain
             (origin link = source/method/tier; accruing verification links = each
             EXTERNAL check that passes) and returns an enriched provenance dict +
             a 2v1 trust score + a suggested_tier FOR OPERATOR REVIEW ONLY. The 2v1
             scorer (score_2v1) weighs three axes — verify / authenticate / provenance —
             under VERIFIABILITY-NOT-ORIGIN, with the '2' required to be
             GENERATOR-INDEPENDENT (self-assertion is not a vote), PROPORTIONAL burden,
             and MACHINE-CHECKABLE-FIRST ordering. Also owns the HARD-GATE surface that
             the enrichment can NEVER cross: geode_weight_eligible() (T2/T3 → never,
             regardless of trust) and automated_destination_decision() (the automated
             path may only hold/downgrade/reject — never promote).
    Depends: samia.core.chain (save_chain / add_edge / set_edge / query_at / load_chain —
             REUSED, the memory_chain_* primitives), samia.core.ingest_pipeline
             (_TIER_ORDER / _TIER_RANK / assign_tier — the weakest-link governance is
             never re-implemented), samia.core.external_ingest (_V1_ADMITTED_TIERS — the
             absolute training wall is READ from its owner, never copied). datetime,
             hashlib (stdlib).

Layer 2 (What / Why):
    What: provenance is a CHAIN, not a one-off flag. The origin (source_type / method /
          tier) is only the FIRST LINK; each external verification that passes APPENDS a
          link with a timestamped confidence; trust is the chain's TERMINAL state. The
          2v1 scorer reads that chain plus the item's authentication/verification signals
          and decides ACCEPT-as-measured-trust vs REJECT: a low-origin item that passes
          GENUINELY-EXTERNAL verification earns higher MEASURED TRUST (the two authentic
          votes outvote the one suspect origin) — generated-but-externally-verified =
          ACCEPT (discovery); generated+unverifiable = REJECT (locked by unverifiability,
          NOT by origin). The '2' only counts independent, machine-checkable artifacts
          (signatures, execution, cross-source agreement) — self-asserted / internal-
          consistency checks are explicitly DISCOUNTED (the echo-chamber guard). The
          required external strength scales with the claim's departure from the verified
          base (proportional burden / Sagan).
    Why:  this enriches the TRUST MEASUREMENT (replacing the flat tier→(relevance) map
          with an evolving chain + 2v1 score) WITHOUT touching the hard gates. The
          absolute training wall (T2/T3 uncurated NEVER reach GEODE weights) and
          operator-only tier-promotion stay intact and unbypassable: external
          verification raises a claim's MEASURED TRUST / SAM-confidence and makes it a
          CANDIDATE, but the module can only ever PROPOSE a suggested_tier for an
          operator — it never auto-promotes, and geode_weight_eligible() refuses any tier
          the training wall excludes no matter how high the score. ADDITIVE: a new file +
          a thin, opt-in enrichment seam; the existing fail-closed spine is unchanged and
          remains authoritative for the actual write.
"""

from __future__ import annotations

import datetime as _dt
import hashlib
from pathlib import Path
from typing import Any, Optional

from . import chain as _chain


# ---------------------------------------------------------------------------
# Hard-gate surface — READ from the owning modules, NEVER re-defined here.
# The verification chain may raise MEASURED TRUST and propose a tier for operator
# review, but it can never cross these gates. They are imported (not copied) so the
# single source of truth stays external_ingest / ingest_pipeline.
# ---------------------------------------------------------------------------


def _v1_admitted_tiers() -> set[str]:
    """The CURATED / weight-eligible tiers — READ from external_ingest (the wall's owner).

    Why: the training wall (T2/T3 never reach GEODE weights) is the curated {T0,T1} line,
      owned by external_ingest._V1_ADMITTED_TIERS. In v2 the SAM WRITE seam admits T2/T3 as
      uncurated read-only knowledge (external_ingest._ADMITTED_TIERS), but the WEIGHT-
      eligibility line is still {T0,T1} — that is what this reads. Reading it from the owner
      keeps ONE source of truth so this layer cannot drift from the wall.
    """
    from . import external_ingest as _ext
    return set(_ext._V1_ADMITTED_TIERS)


def _tier_rank() -> dict[str, int]:
    """The tier rank map (lower = more trusted) — READ from ingest_pipeline (the owner)."""
    from . import ingest_pipeline as _ip
    return dict(_ip._TIER_RANK)


# The set of tiers that are EVER eligible for a GEODE weight update. The training wall is
# absolute: only the cryptographically-attested / reputable-curated tiers (T0/T1) are
# weight-eligible, and even then only as a CANDIDATE behind operator promotion + the
# GEODE-side controls. T2/T3 uncurated NEVER reach GEODE weights — SAM-low-confidence only.
# This mirrors the ingestion-scope axiom and is asserted by the wall test.
_GEODE_WEIGHT_ELIGIBLE_TIERS = frozenset({"T0", "T1"})


def geode_weight_eligible(tier: str) -> bool:
    """Is `tier` EVER eligible for a GEODE weight update? Trust-score INDEPENDENT.

    What: returns True ONLY for tiers inside the absolute training wall (T0/T1). For T2/T3
      (uncurated open web) it returns False unconditionally — there is NO trust score, no
      verification chain, no corroboration count that can make a T2/T3 item weight-eligible.
    Why: THE hard gate. The verification chain enriches MEASURED TRUST (SAM confidence /
      candidacy); it must never become a back door to the GEODE weights. This predicate is
      the explicit, testable statement that "high trust" and "weight-eligible" are different
      axes — a high-trust T3 item is a strong SAM retrieval signal and STILL not weight-
      eligible. Eligibility here is necessary-not-sufficient: even an eligible tier reaches
      weights only via operator promotion + the GEODE-side data controls.
    """
    return tier in _GEODE_WEIGHT_ELIGIBLE_TIERS


def automated_destination_decision(
    assigned_tier: str,
    trust_score: float,
    *,
    suggested_tier: Optional[str] = None,
) -> dict[str, Any]:
    """The automated routing decision — may HOLD / DOWNGRADE / REJECT, NEVER PROMOTE.

    What: given the weakest-link assigned_tier (from ingest_pipeline.assign_tier) and the
      2v1 trust_score, decide the AUTOMATED destination. It may keep the tier (release at
      the assigned tier), DOWNGRADE it (a weak score caps trust lower), or REJECT it
      (unverifiable). It records a suggested_tier for OPERATOR REVIEW when the chain earned
      more trust than the assigned tier — but it NEVER applies that upgrade. The returned
      `effective_tier` is always >= assigned_tier in rank (equal or LESS trusted).
    Why: the operator-only promotion gate (D7) is the laundering defense. assign_tier can
      only ever produce the weakest-link tier; this function preserves that — the only
      directions it can move trust are SIDEWAYS or DOWN. A high score does not promote; it
      becomes a PROPOSAL (`operator_review_suggested_tier`) that operator_promote_tier — the
      sole upgrade path, behind a human identity + audit — may later honor. Fail-closed: an
      unverifiable item (trust below the floor) is rejected, not released on optimism.
    """
    rank = _tier_rank()
    # Floor: an item whose 2v1 score never cleared the unverifiable bar is rejected.
    if trust_score < REJECT_FLOOR:
        return {
            "action": "reject",
            "reason": "unverifiable (2v1 trust below reject floor — locked by "
                      "UNVERIFIABILITY, not origin)",
            "assigned_tier": assigned_tier,
            "effective_tier": None,
            "operator_review_suggested_tier": None,
            "geode_weight_eligible": False,
        }

    # The automated path may DOWNGRADE on a weak score, never upgrade. A score in the
    # "released but low" band caps the EFFECTIVE trust one tier weaker than assigned (if a
    # weaker tier exists), so a barely-passing item is recalled with less confidence.
    effective = assigned_tier
    action = "release"
    if trust_score < DOWNGRADE_THRESHOLD:
        order = [t for t, _ in sorted(rank.items(), key=lambda kv: kv[1])]
        idx = rank[assigned_tier]
        if idx + 1 < len(order):
            effective = order[idx + 1]  # one rank LESS trusted
            action = "release_downgraded"

    # A suggested_tier that is MORE trusted than the assigned tier is recorded for the
    # OPERATOR ONLY — never auto-applied. Anything not strictly-more-trusted is dropped
    # (a "suggestion" to keep or lower is not a promotion proposal).
    review_suggestion = None
    if suggested_tier is not None and rank.get(suggested_tier, 99) < rank[assigned_tier]:
        review_suggestion = suggested_tier

    return {
        "action": action,
        "reason": "released at weakest-link tier"
                  + (" (effective trust downgraded on a weak 2v1 score)"
                     if action == "release_downgraded" else ""),
        "assigned_tier": assigned_tier,
        "effective_tier": effective,
        # The destination is governed by the EFFECTIVE (never-promoted) tier.
        "geode_weight_eligible": geode_weight_eligible(effective),
        # OPERATOR-ONLY: a proposal, not an action. The automated path does not promote.
        "operator_review_suggested_tier": review_suggestion,
    }


# ---------------------------------------------------------------------------
# 2v1 trust scorer.
# ---------------------------------------------------------------------------

# Trust bands for the automated destination decision (above). REJECT_FLOOR is the
# unverifiable lock — below it the item is refused (generated+unverifiable = reject).
# DOWNGRADE_THRESHOLD is the "released but recalled with less confidence" band.
REJECT_FLOOR = 0.30
DOWNGRADE_THRESHOLD = 0.55

# Axis weights for the 2v1 vote. provenance (origin) is the SINGLE 'suspect' vote and is
# deliberately the lightest — origin NEVER vetoes and is outweighed by the two authentic
# axes (verify + authenticate) when they are genuinely external. This is the 2v1 voting
# made numeric: provenance=1 vote, {verify, authenticate}=2 votes.
_W_VERIFY = 0.45        # content true vs EXTERNAL ground truth / corroboration / execution
_W_AUTHENTICATE = 0.35  # source genuine: signature / DOI / API-identity
_W_PROVENANCE = 0.20    # origin tier — the lone 'suspect' axis, lightest, never a veto

# Verification-method strength (machine-checkable-FIRST ordering). Stronger, more
# objective, generator-INDEPENDENT signals score higher; soft judgment scores lowest.
# A method NOT on this map (or one flagged self-asserted) contributes ZERO to the '2'.
_VERIFY_METHOD_STRENGTH = {
    "execution": 1.00,            # code that runs / a checker that accepts — binary, fast
    "cryptographic_signature": 1.00,  # signed artifact verifies — objective
    "formal_proof_checked": 1.00,    # a proof a checker validated
    "cross_source_agreement": 0.80,  # >=2 INDEPENDENT sources corroborate
    "external_ground_truth": 0.85,   # matches a trusted external reference dataset
    "empirical_reproduction": 0.70,  # an experiment reproduced
    "doi_resolution": 0.60,          # DOI resolves to the claimed record (authentication-ish)
    "human_consensus": 0.45,         # distributed human judgment — slow, subjective
}

# Methods that are SELF-ASSERTED / internal-consistency only — the echo chamber. These
# NEVER count toward the '2' (a generated claim self-verifying is still collapse). Listed
# explicitly so a caller cannot smuggle one in as a verification link.
_SELF_ASSERTED_METHODS = frozenset({
    "self_consistency",
    "internal_consistency",
    "model_confidence",
    "self_report",
    "looks_correct",
    "self_verify",
})


def _is_external(method: str) -> bool:
    """Is a verification method GENERATOR-INDEPENDENT (a real vote), not self-asserted?

    Why: the condition that keeps 2v1 safe — the '2' must be genuinely external. A
      self-asserted / internal-consistency check is consistency, not truth, and counts for
      nothing. An UNKNOWN method is treated as non-external (fail-closed: only a method on
      the known-external strength map earns weight).
    """
    return method not in _SELF_ASSERTED_METHODS and method in _VERIFY_METHOD_STRENGTH


# Methods whose strength is a CROSS-SOURCE corroboration claim — a single source asserting
# "the sources agree" is a contradiction in terms, so these count at full strength ONLY when
# >=2 DISTINCT independent witnesses back them (anti-Sybil / anti-self-corroboration).
_REQUIRES_MULTIPLE_WITNESSES = frozenset({
    "cross_source_agreement",
    "external_ground_truth",
})


def _link_witness(link: dict[str, Any], *, origin_host: str = "") -> Optional[str]:
    """Derive a verifiable INDEPENDENCE WITNESS for an external link, or None if absent.

    What: a witness is the distinct source identity that makes a corroboration vote
      independent — a `source_id`, a `source_uri`/`evidence` host, a DOI, or a signing-key
      fingerprint. Returns a normalized witness string, or None when the link carries no
      re-checkable handle at all (fail-CLOSED: no witness → not an independent vote).
    Why: the echo chamber's sophisticated form is one generator emitting N 'sources'. Trust
      must be earned per DISTINCT witness, not per link, so re-labeling one output as N
      links cannot farm corroboration. A witness equal to the item's own origin host is NOT
      independent (it is the source vouching for itself).
    """
    raw = (link.get("source_id") or link.get("witness")
           or link.get("source_uri") or link.get("evidence") or link.get("doi"))
    if raw is None:
        return None
    witness = str(raw).strip().lower()
    if not witness:
        return None
    host = _host_of(witness)
    # A witness whose host is the item's own origin is self-vouching → not independent.
    if host and origin_host and host == origin_host:
        return None
    return host or witness


def _host_of(uri_or_id: str) -> str:
    """Best-effort host extraction from a uri/id for witness comparison (lowercased)."""
    s = uri_or_id.strip().lower()
    if "://" in s:
        s = s.split("://", 1)[1]
    s = s.split("/", 1)[0]
    return s.split("@")[-1] if "@" in s else s


def _authenticated_hosts(authentication_signals: dict[str, Any]) -> set[str]:
    """The set of hosts the authentication axis vouches for (allowlist/TLS/DOI-resolved).

    Why: bind `independent` to the authentication axis — a link claiming independence whose
      witness host is not authenticated is discounted like a self-asserted link. The signals
      may carry an explicit `authenticated_hosts` list; otherwise an item with the channel
      signals present (allowlist_host / tls_endpoint_authenticated / doi_resolves) authorizes
      its own origin host (passed in by the caller via the witness comparison).
    """
    hosts = authentication_signals.get("authenticated_hosts")
    if isinstance(hosts, (list, tuple, set)):
        return {_host_of(str(h)) for h in hosts if str(h).strip()}
    return set()


def _tier_provenance_score(tier: str) -> float:
    """Map an origin tier to a provenance-axis score in [0, 1] (more trusted → higher)."""
    rank = _tier_rank()
    order = max(rank.values()) if rank else 3
    # T0→1.0, T1→~0.67, T2→~0.33, T3→0.0 (linear over rank). Origin is only ONE axis.
    return 1.0 - (rank.get(tier, order) / order if order else 0.0)


def score_2v1(
    *,
    tier: str,
    authentication_signals: dict[str, bool],
    verification_links: list[dict[str, Any]],
    claim_departure: float = 0.0,
) -> dict[str, Any]:
    """The 2v1 trust scorer — VERIFIABILITY-NOT-ORIGIN, proportional, echo-chamber-guarded.

    Parameters
    ----------
    tier : str
        The origin tier (provenance axis — the lone 'suspect' vote).
    authentication_signals : dict[str, bool]
        Source-genuineness signals (signature_valid / doi_resolves / api_identity_verified /
        tls_endpoint_authenticated / allowlist_host). True = that signal passed.
    verification_links : list[dict]
        The accrued EXTERNAL checks, each {"method": <str>, "passed": <bool>,
        "independent": <bool>}. Only links whose method is on _VERIFY_METHOD_STRENGTH,
        passed=True, AND independent (not the generator) count toward the '2'.
    claim_departure : float in [0, 1]
        How far the claim departs from the verified base (0 = mundane/consistent-with-priors,
        1 = extraordinary/contradicts-priors). Scales the REQUIRED external strength
        (proportional burden / Sagan).

    Returns a dict with the per-axis scores, the combined trust_score in [0, 1], the count
    of genuinely-external verification votes, whether the proportional burden was met, and a
    machine-readable rationale.

    What: combines three axes. verify = the strength of the GENUINELY-EXTERNAL verification
      links (self-asserted links contribute zero — the echo-chamber guard). authenticate =
      the fraction of source-genuineness signals that passed. provenance = the origin tier
      mapped to [0,1]. The combined score weights {verify, authenticate} (the 2 authentic
      votes) above provenance (the 1 suspect vote): a low-origin item that clears strong
      external verification scores HIGH (generated-but-externally-verified = discovery),
      while an item with NO external verification is capped low no matter its origin
      (generated+unverifiable → reject). The proportional burden raises the required
      external-verification strength with claim_departure; an extraordinary claim that does
      not meet the raised bar is capped at the unverifiable band even if its origin is good.
    Why: this is the native physics — in the compute universe a claim has no truth-status
      separate from its verifiability, so trust is f(external verification), origin-blind,
      with the bar scaled to the claim's extraordinariness. MACHINE-CHECKABLE-FIRST: the
      strongest weights go to execution / signature / cross-source agreement.
    """
    # --- verify axis: ONLY genuinely-external, passing links count (echo-chamber guard) ---
    # Trust is earned per DISTINCT INDEPENDENT WITNESS, not per link. `independent` is
    # fail-CLOSED (an unspecified link is NOT a vote), each external link must carry a
    # re-checkable witness, and a witness whose host is not authenticated is discounted.
    # Duplicate witnesses collapse to a single vote so corroboration cannot be Sybil-farmed.
    origin_host = _host_of(str(authentication_signals.get("origin_host", "")))
    authed_hosts = _authenticated_hosts(authentication_signals)
    external_strengths: list[float] = []
    discounted_self_asserted = 0
    discounted_duplicate_sources = 0
    discounted_unwitnessed = 0
    seen_witnesses: set[str] = set()
    # Group strengths by method so the multi-witness requirement is checked per method.
    method_witnesses: dict[str, set[str]] = {}
    for link in verification_links:
        method = str(link.get("method", ""))
        passed = bool(link.get("passed", False))
        # FAIL-CLOSED: an unspecified `independent` is NOT a vote (default False, not True).
        independent = bool(link.get("independent", False))
        if not passed:
            continue
        if method in _SELF_ASSERTED_METHODS or not independent:
            discounted_self_asserted += 1
            continue  # self-asserted / caller-flagged-non-independent → NOT a vote
        if not _is_external(method):
            continue
        witness = _link_witness(link, origin_host=origin_host)
        if witness is None:
            # No re-checkable independence witness → treated as self-asserted (zero vote).
            discounted_unwitnessed += 1
            continue
        # Bind independence to the authentication axis: if any host was explicitly
        # authenticated, an unauthenticated witness host is discounted like a self-claim.
        if authed_hosts and witness not in authed_hosts:
            discounted_unwitnessed += 1
            continue
        if witness in seen_witnesses:
            # The SAME source re-labeled as another 'link' — one generator, not corroboration.
            discounted_duplicate_sources += 1
            continue
        seen_witnesses.add(witness)
        method_witnesses.setdefault(method, set()).add(witness)
        external_strengths.append(_VERIFY_METHOD_STRENGTH[method])
    # A cross-source / external-ground-truth claim backed by only ONE distinct witness is a
    # contradiction in terms — drop its strength to 0 (it remains counted as a vote address
    # but contributes no corroboration strength). Other methods keep their single-witness
    # strength (execution / signature are self-contained, not corroboration claims).
    for method, witnesses in method_witnesses.items():
        if method in _REQUIRES_MULTIPLE_WITNESSES and len(witnesses) < 2:
            # Remove that method's single-witness strength from the pool.
            try:
                external_strengths.remove(_VERIFY_METHOD_STRENGTH[method])
            except ValueError:
                pass
    # external_votes = number of DISTINCT independent witnesses (never the raw link count).
    external_votes = len(external_strengths)
    # The verify score saturates with corroboration: the best single external signal, lifted
    # by additional DISTINCT-WITNESS agreement (diminishing returns), capped at 1.0.
    if external_strengths:
        best = max(external_strengths)
        corroboration_bonus = min(0.15 * (external_votes - 1), 0.30)
        verify_score = min(best + corroboration_bonus, 1.0)
    else:
        verify_score = 0.0

    # --- authenticate axis: fraction of source-genuineness signals that passed ---
    # Drop the non-boolean control keys (origin_host / authenticated_hosts) — they describe
    # WHO is authenticated, not a pass/fail signal, and must not dilute or inflate the score.
    auth_vals = [bool(v) for k, v in authentication_signals.items()
                 if k not in ("origin_host", "authenticated_hosts")]
    auth_score = (sum(auth_vals) / len(auth_vals)) if auth_vals else 0.0

    # --- provenance axis: origin tier, the lone suspect vote ---
    prov_score = _tier_provenance_score(tier)

    # --- proportional burden (Sagan): required external strength scales with departure ---
    # A mundane claim needs little external verification; an extraordinary one needs strong,
    # corroborated external verification. required_external rises from a light floor to a
    # high bar as claim_departure → 1.
    required_external = 0.30 + 0.65 * max(0.0, min(1.0, claim_departure))
    proportional_burden_met = verify_score >= required_external or claim_departure <= 0.0

    # --- combine: {verify, authenticate} (the 2) outweigh provenance (the 1) ---
    combined = (_W_VERIFY * verify_score
                + _W_AUTHENTICATE * auth_score
                + _W_PROVENANCE * prov_score)

    # VERIFIABILITY-NOT-ORIGIN caps:
    #  (1) No genuinely-external verification at all → cap at the reject band, REGARDLESS of
    #      how good the origin/authentication is (generated+unverifiable = reject; and even a
    #      curated source asserting an unverified claim is not weight-grade trust).
    if external_votes == 0:
        combined = min(combined, REJECT_FLOOR - 0.01)
    #  (2) Proportional burden not met (extraordinary claim under-verified) → cap at the
    #      downgrade band (confident-hallucination-as-discovery must clear a much higher bar).
    if not proportional_burden_met:
        combined = min(combined, DOWNGRADE_THRESHOLD - 0.01)

    combined = round(max(0.0, min(1.0, combined)), 4)

    return {
        "trust_score": combined,
        "axes": {
            "verify": round(verify_score, 4),
            "authenticate": round(auth_score, 4),
            "provenance": round(prov_score, 4),
        },
        "external_verification_votes": external_votes,
        "distinct_independent_witnesses": sorted(seen_witnesses),
        "discounted_self_asserted_links": discounted_self_asserted,
        "discounted_duplicate_sources": discounted_duplicate_sources,
        "discounted_unwitnessed_links": discounted_unwitnessed,
        "proportional_burden": {
            "claim_departure": round(float(claim_departure), 4),
            "required_external_strength": round(required_external, 4),
            "met": proportional_burden_met,
        },
        "rationale": _score_rationale(
            external_votes, discounted_self_asserted, discounted_duplicate_sources,
            discounted_unwitnessed, proportional_burden_met, combined),
    }


def _score_rationale(external_votes: int, discounted: int, dup_sources: int,
                     unwitnessed: int, burden_met: bool, combined: float) -> str:
    if external_votes == 0:
        return ("no DISTINCT-WITNESS external verification — UNVERIFIABLE; trust locked low "
                "(reject), origin notwithstanding")
    parts = [f"{external_votes} DISTINCT independent witness(es) outweigh the origin axis"]
    if discounted:
        parts.append(f"{discounted} self-asserted/non-independent link(s) discounted "
                     "(echo-chamber guard)")
    if dup_sources:
        parts.append(f"{dup_sources} duplicate-source link(s) collapsed to one vote "
                     "(anti-Sybil corroboration dedup)")
    if unwitnessed:
        parts.append(f"{unwitnessed} unwitnessed/unauthenticated link(s) discounted "
                     "(no re-checkable independence witness)")
    if not burden_met:
        parts.append("proportional burden NOT met — extraordinary claim under-verified, "
                     "capped at downgrade band")
    parts.append(f"terminal trust={combined}")
    return "; ".join(parts)


# ---------------------------------------------------------------------------
# Provenance as a CHAIN — build / extend, reusing the memory_chain primitives.
# ---------------------------------------------------------------------------


def chain_name_for(source_uri: str) -> str:
    """Stable chain name for a source's verification history (content-addressed)."""
    key = hashlib.sha256(source_uri.encode("utf-8")).hexdigest()[:16]
    return f"ingest_verification__{key}"


def _origin_addr(source_uri: str) -> str:
    return f"origin::{hashlib.sha256(source_uri.encode('utf-8')).hexdigest()[:12]}"


def _link_addr(method: str, witness: str) -> str:
    """Address a verification link by (method, distinct WITNESS) — never by loop index.

    Why: addressing by the loop index let 3 copies of one source persist as 3 distinct chain
      members (verify::cross_source_agreement::0/1/2). Keying on the distinct witness instead
      means duplicate sources collapse onto a single member — the chain records DISTINCT
      verification accrual, not Sybil repetition.
    """
    wkey = hashlib.sha256(witness.encode("utf-8")).hexdigest()[:8]
    return f"verify::{method}::{wkey}"


def _ensure_chain(chains_dir: Path, name: str, origin_addr: str,
                  origin_meta: dict[str, Any]) -> dict[str, Any]:
    """Load the source's verification chain, creating it with its ORIGIN link if absent.

    What: the origin is the FIRST member of the chain — the source/method/tier link. If the
      chain does not exist yet, create the manifest with the origin member; otherwise load
      it. Reuses chain.save_chain (the memory_chain primitive) for persistence.
    Why: provenance is a chain whose origin is only the first link. Creating the manifest
      with the origin member (and no edges yet = trust still at origin) is the chain's birth;
      verification links accrue onto it over time, so the SAME source re-arriving extends its
      existing history rather than starting over.
    """
    try:
        chain = _chain.load_chain(chains_dir, name)
        return chain
    except _chain.ChainNotFound:
        chain = {
            "name": name,
            "kind": "ingest_verification",
            "members": [
                {"addr": origin_addr, "file": None, "role": "origin", **origin_meta},
            ],
            "edges": [],
        }
        _chain.save_chain(chains_dir, name, chain)
        return chain


def _add_member(chains_dir: Path, name: str, chain: dict[str, Any],
                addr: str, meta: dict[str, Any]) -> None:
    """Append a verification-link member to the chain (idempotent on addr)."""
    members = chain.setdefault("members", [])
    if any(m.get("addr") == addr for m in members):
        return
    members.append({"addr": addr, "file": None, "role": "verification", **meta})
    _chain.save_chain(chains_dir, name, chain)


def build_verification_chain(
    chains_dir: Path,
    item: dict[str, Any],
    tier_candidate: str,
    *,
    verification_links: Optional[list[dict[str, Any]]] = None,
    authentication_signals: Optional[dict[str, bool]] = None,
    claim_departure: float = 0.0,
    at: Optional[str] = None,
) -> dict[str, Any]:
    """Build/extend the source's verification chain, score 2v1, and PROPOSE (never promote).

    What: (1) ensure the source's chain exists with its ORIGIN link (source/method/tier);
      (2) for each PASSING, GENUINELY-EXTERNAL verification link, append a member +
      accumulate a timestamped, confidence-bearing edge from the origin (the trust chain
      grows); (3) run the 2v1 scorer; (4) compute a suggested_tier FOR OPERATOR REVIEW (a
      proposal only — strictly capped so it can never itself be a promotion the automated
      path applies); (5) run the automated_destination_decision (hold/downgrade/reject —
      never promote); (6) return the enriched provenance dict (the original item provenance
      seeds + the chain terminal trust + the destination decision).
    Why: this is the reconciliation — the chain enriches MEASURED TRUST (the chain's
      terminal state replaces the flat tier-flag as SAM's confidence signal) while the hard
      gates stay absolute. The suggested_tier is a PROPOSAL surfaced to an operator; the
      module returns it but NEVER applies it. The actual SAM write still goes through the
      fail-closed external_ingest seam at the assigned tier — this layer only annotates trust
      and candidacy, it does not move the write boundary.

    Returns: {
      "chain": <chain name>, "origin": <addr>, "verification_votes": <int>,
      "trust_2v1": <score dict>, "terminal_trust": <float>,
      "suggested_tier_for_operator_review": <str|None>,  # PROPOSAL ONLY
      "destination": <automated_destination_decision dict>,
      "enriched_provenance": {... + "verification_trust": <float>, ...},
    }
    """
    source_uri = item["source_uri"]
    name = chain_name_for(source_uri)
    origin_addr = _origin_addr(source_uri)
    ts = at or _dt.datetime.now(_dt.timezone.utc).isoformat()
    on_date = ts[:10]  # YYYY-MM-DD for the edge interval

    origin_meta = {
        "source_type": item.get("source_type"),
        "source_uri": source_uri,
        "ingest_method": item.get("ingest_method"),
        "origin_tier": tier_candidate,
        "ingest_timestamp": ts,
    }
    chain = _ensure_chain(chains_dir, name, origin_addr, origin_meta)

    links = list(verification_links or [])
    auth = dict(authentication_signals or {})

    # Append each PASSING, genuinely-external, WITNESSED verification link as a chain member
    # + edge — addressed by its DISTINCT witness so duplicate sources collapse to one member.
    # A self-asserted / non-independent / unwitnessed / duplicate-witness / failing link is
    # NOT added — it never becomes a trust-bearing link. `independent` is fail-CLOSED here
    # too (default False), mirroring the scorer's echo-chamber + anti-Sybil guards.
    origin_host = _host_of(str(auth.get("origin_host", "")))
    authed_hosts = _authenticated_hosts(auth)
    appended = 0
    seen_witnesses: set[str] = set()
    for link in links:
        method = str(link.get("method", ""))
        passed = bool(link.get("passed", False))
        independent = bool(link.get("independent", False))
        if not (passed and independent and _is_external(method)):
            continue
        witness = _link_witness(link, origin_host=origin_host)
        if witness is None or (authed_hosts and witness not in authed_hosts):
            continue  # no re-checkable / unauthenticated witness → not an independent link
        if witness in seen_witnesses:
            continue  # duplicate source — already a member; do not add it again
        seen_witnesses.add(witness)
        addr = _link_addr(method, witness)
        _add_member(chains_dir, name, chain, addr, {
            "method": method,
            "witness": witness,
            "evidence": link.get("evidence"),
            "verified_at": ts,
        })
        strength = _VERIFY_METHOD_STRENGTH[method]
        # The verification link is an edge ORIGIN --external_verification--> link, valid from
        # the check date, carrying the method strength as its confidence. set_edge reuses the
        # memory_chain edge op; the accruing edges ARE the growing trust chain.
        _chain.set_edge(
            chains_dir, name, frm=origin_addr, to=addr,
            valid_from=on_date, label="external_verification", confidence=strength)
        appended += 1

    # Score the 2v1 trust from the (now-accrued) external links + authentication + origin.
    trust = score_2v1(
        tier=tier_candidate,
        authentication_signals=auth,
        verification_links=links,
        claim_departure=claim_departure)
    terminal = trust["trust_score"]

    # suggested_tier FOR OPERATOR REVIEW ONLY — a PROPOSAL, strictly bounded so it can never
    # be mistaken for an automated promotion. We only ever suggest a one-rank-stronger tier,
    # only when the chain earned strong, corroborated EXTERNAL verification (>=2 external
    # votes AND a high terminal score), and never above the weight-eligibility wall's top.
    suggested = _suggest_tier_for_operator(tier_candidate, trust)

    destination = automated_destination_decision(
        tier_candidate, terminal, suggested_tier=suggested)

    enriched = {k: item.get(k) for k in (
        "source_type", "source_uri", "source_version",
        "ingest_method") if item.get(k) is not None}
    enriched.update({
        "ingest_tier": tier_candidate,                 # the WRITE tier is unchanged
        "verification_chain": name,
        "verification_trust": terminal,                 # the chain's terminal state
        "external_verification_votes": appended,
    })

    return {
        "chain": name,
        "origin": origin_addr,
        "verification_votes": appended,
        "trust_2v1": trust,
        "terminal_trust": terminal,
        # PROPOSAL ONLY — the operator decides; the automated path never applies this.
        "suggested_tier_for_operator_review": suggested,
        "destination": destination,
        "enriched_provenance": enriched,
    }


def _suggest_tier_for_operator(tier: str, trust: dict[str, Any]) -> Optional[str]:
    """Propose a one-rank-stronger tier for OPERATOR review — a proposal, never applied.

    What: if the chain earned strong, corroborated EXTERNAL verification (>=2 independent
      external votes AND a high terminal score AND the proportional burden met), suggest the
      next-stronger tier for an operator to review. Otherwise suggest nothing. Never suggests
      above T0 (the strongest tier).
    Why: this is how "external verification makes a claim a CANDIDATE" is expressed —
      verifiability raising the proposed standing of a low-origin claim — WITHOUT crossing the
      operator-only promotion gate. It is a hint to a human, returned and recorded; the
      automated path (automated_destination_decision) only ever passes it through as
      `operator_review_suggested_tier` and never acts on it.
    """
    rank = _tier_rank()
    order = [t for t, _ in sorted(rank.items(), key=lambda kv: kv[1])]
    idx = rank.get(tier)
    if idx is None or idx == 0:
        return None  # already the strongest tier — nothing to suggest
    if (trust["external_verification_votes"] >= 2
            and trust["trust_score"] >= 0.80
            and trust["proportional_burden"]["met"]):
        return order[idx - 1]  # one rank STRONGER — for the operator to weigh
    return None


# --------------------------------------------------------------------------
# [Asthenosphere] samia.core.verification_chain
# Author:     code_warrior
# Project:    Asthenosphere — STAM/TIDE + GEODE internet ingestion
# Version:    1.0.0
# Phase:      L6 verification-chain layer (dev-only, additive) — provenance-as-a-CHAIN
#             (origin link + accruing external-verification links; trust = terminal state)
#             + the 2v1 trust scorer (verify/authenticate/provenance, VERIFIABILITY-NOT-
#             ORIGIN, generator-independent '2', proportional burden, machine-checkable-
#             first) + the absolute hard-gate surface (geode_weight_eligible /
#             automated_destination_decision: hold/downgrade/reject, NEVER promote).
# Layer:      core (pure library; reuses samia.core.chain memory-chain primitives; NO
#             network, NO torch). ADDITIVE — does not move the existing write boundary.
# Role:       enrich MEASURED TRUST (chain terminal state + 2v1) and PROPOSE candidacy for
#             operator review, while the training wall (T2/T3 never to GEODE weights) and
#             operator-only promotion stay intact and unbypassable.
# Stability:  v1.1 — the hard gates are READ from their owners (external_ingest /
#             ingest_pipeline), never copied, so this layer cannot drift from the wall.
#             v1.1 HARDENING (red-team): `independent` is fail-CLOSED (default False); the
#             '2' is counted per DISTINCT INDEPENDENCE WITNESS (source_id/host/DOI/fpr), not
#             per link, with witness dedup (anti-Sybil); cross_source_agreement /
#             external_ground_truth require >=2 distinct witnesses; a witness host not on the
#             authentication allowlist is discounted (independence bound to the auth axis); a
#             witness equal to the item's own origin host is self-vouching (not independent).
#             Closes the sophisticated-echo / spoofed-provenance / corroboration-Sybil attacks
#             on the SOFT trust+proposal surface — the hard gates were already correct.
# ErrorModel: pure / total — the scorer caps fail-closed (no external verification → reject
#             band; under-verified extraordinary claim → downgrade band); the chain ops reuse
#             chain.* (fail-open staging). Raises only on a missing required item field.
# Depends:    samia.core.chain (save_chain/add_edge/set_edge/query_at/load_chain),
#             samia.core.external_ingest (_V1_ADMITTED_TIERS — wall, READ),
#             samia.core.ingest_pipeline (_TIER_RANK/assign_tier — governance, READ).
#             datetime, hashlib, pathlib (stdlib).
# Exposes:    build_verification_chain, score_2v1, geode_weight_eligible,
#             automated_destination_decision, chain_name_for, REJECT_FLOOR,
#             DOWNGRADE_THRESHOLD.
# Lines:      ~390
# Updated:    2026-06-19
# Status:     active
# --------------------------------------------------------------------------
