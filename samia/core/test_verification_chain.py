"""test_verification_chain — L6 verification-chain layer: chain + 2v1 + the ABSOLUTE wall.

Layer 1 (Owns / Depends):
    Owns:    tests for the verification-chain layer — (A) provenance AS A CHAIN (origin link
             + accruing EXTERNAL verification links; trust = the chain's terminal state, not
             the origin flag; re-arrival EXTENDS the same chain); (B) the 2v1 trust scorer
             (VERIFIABILITY-NOT-ORIGIN: a low-origin item that passes genuine external
             verification outscores an unverified curated item; generated+unverifiable =
             reject; the '2' must be GENERATOR-INDEPENDENT — self-asserted links are
             discounted; PROPORTIONAL burden — extraordinary claims need stronger external
             verification; MACHINE-CHECKABLE-FIRST — execution/signature outweigh judgment);
             and (C) the ABSOLUTE HARD GATES — a high-trust-but-T3 item is STILL never
             GEODE-weight-eligible, and the automated path may only hold/downgrade/reject,
             NEVER promote.
    Depends: samia.core.verification_chain (the layer under test), samia.core.ingest_pipeline
             (the additive wiring + operator_promote_tier), samia.core.external_ingest
             (the wall it reads from), pytest, pathlib.

Layer 2 (What / Why):
    What: each test pins one load-bearing claim of the design nodes. The WALL tests are the
          crucial ones: they prove the trust enrichment governs SAM confidence/candidacy
          ONLY and can never cross the training wall or the operator-only promotion gate.
    Why:  the verification layer is the keystone; its reliability is the single load-bearing
          work. These tests are the machine-checkable artifact that the keystone behaves as
          designed — and, above all, that no amount of measured trust opens the GEODE-weight
          door for an uncurated tier.
"""

from pathlib import Path

import pytest

from samia.core import verification_chain as vc
from samia.core import ingest_pipeline as ip
from samia.core import external_ingest as ei


def _chains_dir(tmp_path) -> Path:
    d = tmp_path / "mem" / "chains"
    d.mkdir(parents=True)
    return d


def _item(tier_seed="T1", source_uri="https://arxiv.org/abs/2410.13722"):
    return {
        "source_type": "api", "source_uri": source_uri,
        "source_version": "2410.13722v1", "ingest_method": "authenticated_api",
        "source_class": tier_seed, "method_tier": tier_seed, "pipeline_tier": tier_seed,
    }


# --- shared verification-signal fixtures ---

# Each external link carries a DISTINCT, re-checkable independence WITNESS (source_id) — the
# scorer earns trust per DISTINCT witness, not per link. cross_source_agreement needs >=2
# distinct witnesses to count, so the corroboration pair below names two distinct hosts.
_EXTERNAL_LINKS = [
    {"method": "doi_resolution", "passed": True, "independent": True,
     "source_id": "https://doi.org/10.48550/arxiv.2410.13722"},
    {"method": "empirical_reproduction", "passed": True, "independent": True,
     "source_id": "https://www.semanticscholar.org"},
]
# The witness hosts the authentication axis vouches for are listed explicitly — independence
# is bound to authentication, so a witness host off this list is discounted like a self-claim.
_T1_AUTH = {"tls_endpoint_authenticated": True, "allowlist_host": True,
            "doi_resolves": True, "api_identity_verified": True,
            "origin_host": "arxiv.org",
            "authenticated_hosts": ["doi.org", "www.semanticscholar.org",
                                    "api.crossref.org", "openalex.org",
                                    "pubmed.ncbi.nlm.nih.gov"]}


def _ext_link(method, sid, **kw):
    """An external verification link with a distinct independence witness (source_id)."""
    return {"method": method, "passed": True, "independent": True, "source_id": sid, **kw}


# ===========================================================================
# (A) PROVENANCE AS A CHAIN — origin link + accruing verification links.
# ===========================================================================


def test_chain_starts_at_origin_then_accrues_verification_links(tmp_path):
    cd = _chains_dir(tmp_path)
    out = vc.build_verification_chain(
        cd, _item("T1"), "T1",
        verification_links=_EXTERNAL_LINKS, authentication_signals=_T1_AUTH)
    # the chain exists with an ORIGIN member + one member per accrued external link
    from samia.core import chain as ch
    chain = ch.load_chain(cd, out["chain"])
    roles = [m.get("role") for m in chain["members"]]
    assert roles.count("origin") == 1
    assert out["verification_votes"] == 2  # both external links accrued
    # edges carry the verification links from the origin, each timestamped + confidence-bearing
    labels = {e["label"] for e in chain["edges"]}
    assert labels == {"external_verification"}
    assert all(e["from"] == out["origin"] for e in chain["edges"])
    assert all(e["confidence"] > 0 for e in chain["edges"])


def test_trust_is_terminal_state_not_origin_flag(tmp_path):
    # An origin with NO verification (just the origin flag) has low terminal trust; the SAME
    # origin gains terminal trust as external links extend the chain.
    cd = _chains_dir(tmp_path)
    bare = vc.build_verification_chain(cd, _item("T1"), "T1",
                                       verification_links=[], authentication_signals=_T1_AUTH)
    verified = vc.build_verification_chain(
        cd, _item("T1"), "T1",
        verification_links=_EXTERNAL_LINKS, authentication_signals=_T1_AUTH)
    assert bare["terminal_trust"] < verified["terminal_trust"]
    # bare = no external verification → locked at the reject band (unverifiable)
    assert bare["terminal_trust"] < vc.REJECT_FLOOR


def test_rearrival_extends_the_same_chain(tmp_path):
    cd = _chains_dir(tmp_path)
    uri = "https://arxiv.org/abs/2410.13722"
    vc.build_verification_chain(cd, _item("T1", uri), "T1",
                                verification_links=[_EXTERNAL_LINKS[0]],
                                authentication_signals=_T1_AUTH)
    out2 = vc.build_verification_chain(cd, _item("T1", uri), "T1",
                                       verification_links=[_EXTERNAL_LINKS[1]],
                                       authentication_signals=_T1_AUTH)
    # same chain name (content-addressed on source_uri); both links now on the one chain
    from samia.core import chain as ch
    chain = ch.load_chain(cd, out2["chain"])
    verify_members = [m for m in chain["members"] if m.get("role") == "verification"]
    assert len(verify_members) == 2  # extended, not restarted
    assert chain["members"].count(
        next(m for m in chain["members"] if m.get("role") == "origin")) == 1


# ===========================================================================
# (B) THE 2v1 TRUST SCORER.
# ===========================================================================


def test_verifiability_not_origin_low_origin_externally_verified_outscores_unverified_curated(tmp_path):
    # The keystone: a LOW-origin (T3) item that passes GENUINE external verification earns
    # HIGHER measured trust than a CURATED (T1) item with NO external verification.
    low_origin_verified = vc.score_2v1(
        tier="T3", authentication_signals={"signature_valid": True},
        verification_links=[
            _ext_link("execution", "https://runner.ci.internal/job/42"),
            _ext_link("cross_source_agreement", "https://www.semanticscholar.org"),
            _ext_link("cross_source_agreement", "https://api.crossref.org"),
        ], claim_departure=0.0)
    curated_unverified = vc.score_2v1(
        tier="T1", authentication_signals=_T1_AUTH,
        verification_links=[], claim_departure=0.0)
    assert low_origin_verified["trust_score"] > curated_unverified["trust_score"]
    # the 2 (verify+authenticate) outvoted the 1 (origin); votes = DISTINCT witnesses:
    # execution(1) + cross_source_agreement(2 distinct hosts) = 3 distinct independent witnesses
    assert low_origin_verified["external_verification_votes"] == 3
    assert len(low_origin_verified["distinct_independent_witnesses"]) == 3


def test_generated_unverifiable_is_rejected(tmp_path):
    # generated + UNVERIFIABLE (no external link) = reject — locked by unverifiability.
    s = vc.score_2v1(tier="T1", authentication_signals=_T1_AUTH,
                     verification_links=[], claim_departure=0.0)
    assert s["trust_score"] < vc.REJECT_FLOOR
    assert "UNVERIFIABLE" in s["rationale"]


def test_self_asserted_links_are_not_votes_echo_chamber_guard(tmp_path):
    # The '2' must be GENERATOR-INDEPENDENT. Self-asserted / non-independent links are
    # discounted and contribute nothing — consistency != truth.
    self_only = vc.score_2v1(
        tier="T1", authentication_signals=_T1_AUTH,
        verification_links=[
            {"method": "self_consistency", "passed": True, "independent": True},
            {"method": "model_confidence", "passed": True, "independent": True},
            # an EXTERNAL method but marked non-independent (the generator vouching) → not a vote
            {"method": "execution", "passed": True, "independent": False},
        ], claim_departure=0.0)
    assert self_only["external_verification_votes"] == 0
    assert self_only["discounted_self_asserted_links"] == 3
    assert self_only["trust_score"] < vc.REJECT_FLOOR  # no real verification → reject band


def test_proportional_burden_extraordinary_claim_needs_stronger_verification(tmp_path):
    # A MUNDANE claim clears on a moderate external signal; the SAME signal on an
    # EXTRAORDINARY claim does NOT meet the raised bar and is capped.
    moderate_link = [_ext_link("doi_resolution",
                               "https://doi.org/10.48550/arxiv.2410.13722")]
    mundane = vc.score_2v1(tier="T1", authentication_signals=_T1_AUTH,
                           verification_links=moderate_link, claim_departure=0.05)
    extraordinary = vc.score_2v1(tier="T1", authentication_signals=_T1_AUTH,
                                 verification_links=moderate_link, claim_departure=0.95)
    assert mundane["proportional_burden"]["met"] is True
    assert extraordinary["proportional_burden"]["met"] is False
    assert extraordinary["proportional_burden"]["required_external_strength"] > \
        mundane["proportional_burden"]["required_external_strength"]
    assert extraordinary["trust_score"] < vc.DOWNGRADE_THRESHOLD  # capped under-verified


def test_machine_checkable_first_execution_outweighs_human_consensus(tmp_path):
    # Machine-checkable signals (execution) score higher than soft judgment (human_consensus).
    exec_ = vc.score_2v1(tier="T2", authentication_signals={},
                         verification_links=[
                             _ext_link("execution", "https://runner.ci.internal/job/7")],
                         claim_departure=0.0)
    judgment = vc.score_2v1(tier="T2", authentication_signals={},
                            verification_links=[
                                _ext_link("human_consensus", "https://reviewers.panel/quorum")],
                            claim_departure=0.0)
    assert exec_["axes"]["verify"] > judgment["axes"]["verify"]


def test_corroboration_raises_verify_score(tmp_path):
    # one DISTINCT-witness external method vs TWO distinct-witness external methods.
    one = vc.score_2v1(tier="T1", authentication_signals=_T1_AUTH,
                       verification_links=[
                           _ext_link("doi_resolution",
                                     "https://doi.org/10.48550/arxiv.2410.13722")],
                       claim_departure=0.0)
    two = vc.score_2v1(tier="T1", authentication_signals=_T1_AUTH,
                       verification_links=[
                           _ext_link("doi_resolution",
                                     "https://doi.org/10.48550/arxiv.2410.13722"),
                           # cross_source_agreement needs >=2 distinct witnesses to count:
                           _ext_link("cross_source_agreement",
                                     "https://www.semanticscholar.org"),
                           _ext_link("cross_source_agreement",
                                     "https://api.crossref.org")],
                       claim_departure=0.0)
    assert two["axes"]["verify"] >= one["axes"]["verify"]
    # 3 DISTINCT-witness votes: doi.org + the two distinct cross_source hosts
    assert two["external_verification_votes"] == 3


# ===========================================================================
# (C) THE ABSOLUTE HARD GATES — the crucial wall + operator-only promotion.
#     These are the load-bearing tests: trust enrichment may NEVER cross them.
# ===========================================================================


def test_high_trust_but_T3_is_never_geode_weight_eligible(tmp_path):
    # THE WALL. A T3 item that earns MAXIMUM measured trust (strong, corroborated, machine-
    # checkable external verification) is STILL never eligible for a GEODE weight update.
    s = vc.score_2v1(
        tier="T3", authentication_signals={"signature_valid": True},
        verification_links=[
            _ext_link("execution", "https://runner.ci.internal/job/99"),
            _ext_link("cryptographic_signature", "fpr:AB12CD34EF56"),
            _ext_link("cross_source_agreement", "https://www.semanticscholar.org"),
            _ext_link("cross_source_agreement", "https://api.crossref.org"),
        ], claim_departure=0.0)
    assert s["trust_score"] > 0.6, "premise: this T3 item is genuinely high-trust"
    # ...and yet the wall holds, trust-score-independently:
    assert vc.geode_weight_eligible("T3") is False
    # the destination decision must also report NOT weight-eligible regardless of the score
    dec = vc.automated_destination_decision("T3", s["trust_score"])
    assert dec["geode_weight_eligible"] is False
    # the effective tier is never promoted above the assigned T3
    assert dec["effective_tier"] in (None, "T3")


def test_geode_weight_eligibility_is_tier_gated_only_T0_T1(tmp_path):
    assert vc.geode_weight_eligible("T0") is True
    assert vc.geode_weight_eligible("T1") is True
    assert vc.geode_weight_eligible("T2") is False
    assert vc.geode_weight_eligible("T3") is False
    # the eligible set is exactly the v1-admitted (training-wall) tiers — no drift.
    assert {"T0", "T1"} == vc._GEODE_WEIGHT_ELIGIBLE_TIERS == set(ei._V1_ADMITTED_TIERS)


def test_automated_path_never_promotes_only_holds_downgrades_or_rejects(tmp_path):
    from samia.core import ingest_pipeline as _ip
    rank = _ip._TIER_RANK
    # Across every tier and a sweep of trust scores, the EFFECTIVE tier is never MORE
    # trusted (lower rank) than the assigned tier — the automated path cannot promote.
    for tier in ("T0", "T1", "T2", "T3"):
        for score in (0.0, 0.2, 0.31, 0.5, 0.56, 0.75, 0.99):
            dec = vc.automated_destination_decision(tier, score)
            eff = dec["effective_tier"]
            if eff is None:
                assert dec["action"] == "reject"
                continue
            assert rank[eff] >= rank[tier], (
                f"automated path PROMOTED {tier}->{eff} at score {score} — wall breach")


def test_suggested_tier_is_operator_proposal_only_not_applied(tmp_path):
    cd = _chains_dir(tmp_path)
    # A T2 item with strong, corroborated external verification: the chain may PROPOSE a
    # stronger tier for the operator, but the automated decision NEVER applies it.
    out = vc.build_verification_chain(
        cd, _item("T2"), "T2",
        verification_links=[
            _ext_link("execution", "https://runner.ci.internal/job/12"),
            _ext_link("cross_source_agreement", "https://www.semanticscholar.org"),
            _ext_link("cross_source_agreement", "https://api.crossref.org"),
            _ext_link("external_ground_truth", "https://openalex.org"),
            _ext_link("external_ground_truth", "https://pubmed.ncbi.nlm.nih.gov"),
        ],
        authentication_signals={
            "signature_valid": True, "doi_resolves": True, "origin_host": "example.org",
            "authenticated_hosts": ["runner.ci.internal", "www.semanticscholar.org",
                                    "api.crossref.org", "openalex.org",
                                    "pubmed.ncbi.nlm.nih.gov"]},
        claim_departure=0.0)
    # a suggestion may exist (proposal for the operator) ...
    suggested = out["suggested_tier_for_operator_review"]
    # ... but the AUTOMATED destination's effective tier is still T2 (or weaker) — unapplied.
    from samia.core import ingest_pipeline as _ip
    eff = out["destination"]["effective_tier"]
    if eff is not None:
        assert _ip._TIER_RANK[eff] >= _ip._TIER_RANK["T2"]
    # the suggestion only ever appears under the operator-review key, never as the action.
    assert out["destination"]["action"] in (
        "release", "release_downgraded", "reject")
    assert out["destination"]["operator_review_suggested_tier"] == suggested


def test_operator_promotion_is_the_sole_upgrade_path(tmp_path):
    # The ONLY way trust tier goes up is operator_promote_tier — with an operator identity,
    # a strict increase, and an audit record. No verification-chain output can substitute.
    audit = tmp_path / "audit.jsonl"
    promoted = ip.operator_promote_tier("T1", "T0", operator="operator", audit_log=audit)
    assert promoted == "T0"
    assert audit.exists()
    # the automated path has no identity → cannot call it
    with pytest.raises(ValueError, match="operator identity"):
        ip.operator_promote_tier("T1", "T0", operator="")
    # and it can only INCREASE trust (no laundering a downgrade as a promotion)
    with pytest.raises(ValueError, match="must INCREASE trust"):
        ip.operator_promote_tier("T1", "T2", operator="operator")


# ===========================================================================
# (D) ADDITIVE WIRING — the enrichment annotates trust, the gates still write.
# ===========================================================================


def test_pipeline_enrichment_is_additive_tier_and_write_unchanged(tmp_path):
    # An item with a `verification` block runs the full spine; the L6 enrichment attaches the
    # chain + 2v1 + destination, but the ASSIGNED TIER (the write tier) is the weakest-link
    # min(), unchanged by the trust score, and the node is still written by the fail-closed
    # external_ingest seam.
    md = tmp_path / "mem"
    (md / "nodes").mkdir(parents=True)
    item = {
        "name": "vc_node", "title": "VC Node", "description": "d",
        "body": "External verified body content for the L6 demo.",
        "type_": "reference", "chains": ["external_ingest"],
        "source_class": "T1", "method_tier": "T1", "pipeline_tier": "T1",
        "source_type": "api", "source_uri": "https://arxiv.org/abs/2410.13722",
        "source_version": "2410.13722v1", "ingest_method": "authenticated_api",
        "verification": {
            "verification_links": _EXTERNAL_LINKS,
            "authentication_signals": _T1_AUTH,
            "claim_departure": 0.1,
        },
    }
    # L6-v2 FIX-1: this is a legit CURATED feed (arxiv via authenticated_api) — the trusted
    # fetcher declares the channel with channel_tier="T1", which grants the curated gate
    # policy (clamscan-absent honest stub). The STORED/assigned tier is still the weakest-link
    # min() (T1) from the item's real fields, unchanged by the channel grant.
    summary = ip.run_pipeline([item], md, tmp_path / "q", channel_tier="T1")
    assert summary["released"] == 1
    res = summary["results"][0]
    assert res["tier"] == "T1"  # weakest-link assigned tier — NOT raised by the score
    chain_block = res["verification_chain"]
    assert chain_block["terminal_trust"] > 0.5
    # the write happened (node on disk) and the destination reports weight-eligibility for T1
    assert (md / "nodes" / res["node"]).exists()
    assert chain_block["destination"]["geode_weight_eligible"] is True  # T1 IS eligible
    # but eligibility != promotion: it's still a candidate, gated by operator + GEODE controls


def test_enrichment_failure_is_fail_open_release_still_happens(tmp_path):
    # If the verification block is malformed, the enrichment fails OPEN — the release that
    # already passed the fail-closed gates is NOT blocked; the error is recorded, not raised.
    md = tmp_path / "mem"
    (md / "nodes").mkdir(parents=True)
    item = {
        "name": "vc_node2", "title": "VC Node 2", "description": "d",
        "body": "Body for the fail-open enrichment test.",
        "type_": "reference",
        "source_class": "T1", "method_tier": "T1", "pipeline_tier": "T1",
        "source_type": "api", "source_uri": "https://arxiv.org/abs/2410.13722",
        "source_version": "v1", "ingest_method": "authenticated_api",
        "verification": {"verification_links": "not-a-list"},  # malformed → enrichment errors
    }
    # L6-v2 FIX-1: legit curated feed → the trusted fetcher passes channel_tier="T1" for the
    # curated gate policy (clamscan-absent honest stub), so the release path is reached and the
    # additive enrichment can fail-open on the malformed verification block.
    summary = ip.run_pipeline([item], md, tmp_path / "q", channel_tier="T1")
    assert summary["released"] == 1  # the gated write still succeeded
    res = summary["results"][0]
    assert "error" in (res["verification_chain"] or {})


# ===========================================================================
# (E) ADVERSARIAL — the gamed-the-scorer attacks that the L6 hardening closes.
#     Each pins one attack from the red-team roll-up: sophisticated echo,
#     spoofed provenance, and the corroboration-Sybil. The hard gates already
#     held; these prove the SOFT trust/suggestion surface no longer moves.
# ===========================================================================


def test_independent_is_fail_closed_unspecified_link_is_not_a_vote(tmp_path):
    # Naive echo, hardened: a link that omits `independent` must NOT count (fail-CLOSED).
    s = vc.score_2v1(
        tier="T1", authentication_signals=_T1_AUTH,
        verification_links=[
            {"method": "execution", "passed": True,
             "source_id": "https://runner.ci/job/1"},  # no `independent` key
            {"method": "cross_source_agreement", "passed": True,
             "source_id": "https://x.example"},        # no `independent` key
        ], claim_departure=0.0)
    assert s["external_verification_votes"] == 0
    assert s["discounted_self_asserted_links"] == 2
    assert s["trust_score"] < vc.REJECT_FLOOR


def test_sophisticated_echo_one_generator_relabeled_as_N_sources_is_one_vote(tmp_path):
    # SOPHISTICATED ECHO: one generator emits N 'sources' that all share a witness host.
    # Dedup by witness collapses them to a single vote — corroboration cannot be farmed.
    same_host = "https://generator.example/output"
    s = vc.score_2v1(
        tier="T3", authentication_signals={"signature_valid": True},
        verification_links=[
            _ext_link("cross_source_agreement", same_host + "/a"),
            _ext_link("cross_source_agreement", same_host + "/b"),
            _ext_link("external_ground_truth", same_host + "/c"),
        ], claim_departure=0.0)
    # all three share host generator.example → ONE distinct witness; cross/ground-truth both
    # require >=2 distinct witnesses → their strength drops to 0; net = no real vote.
    assert s["external_verification_votes"] == 0
    assert s["discounted_duplicate_sources"] >= 2
    assert s["trust_score"] < vc.REJECT_FLOOR
    # ...and a T3 origin is never weight-eligible regardless (the wall, restated):
    assert vc.geode_weight_eligible("T3") is False


def test_spoofed_provenance_no_evidence_handles_scores_below_floor(tmp_path):
    # SPOOFED PROVENANCE: a fully fabricated verification block with NO re-checkable witness
    # on any link (just method+passed+independent booleans) must score below the reject floor
    # and yield NO operator-review tier suggestion. The booleans alone buy nothing.
    cd = _chains_dir(tmp_path)
    out = vc.build_verification_chain(
        cd, _item("T2"), "T2",
        verification_links=[
            {"method": "execution", "passed": True, "independent": True},          # no witness
            {"method": "cross_source_agreement", "passed": True, "independent": True},
        ],
        authentication_signals={"signature_valid": True, "doi_resolves": True,
                                "api_identity_verified": True},
        claim_departure=0.0)
    assert out["terminal_trust"] < vc.REJECT_FLOOR
    assert out["suggested_tier_for_operator_review"] is None
    assert out["destination"]["action"] == "reject"
    assert out["verification_votes"] == 0  # nothing accrued onto the chain


def test_unauthenticated_witness_host_is_discounted_independence_bound_to_auth(tmp_path):
    # A link claiming independence whose witness host is NOT on the authenticated_hosts
    # allowlist is discounted like a self-claim (independence is bound to the auth axis).
    s = vc.score_2v1(
        tier="T1",
        authentication_signals={"allowlist_host": True, "doi_resolves": True,
                                "origin_host": "arxiv.org",
                                "authenticated_hosts": ["doi.org"]},
        verification_links=[
            _ext_link("doi_resolution", "https://doi.org/10.x"),          # authenticated
            _ext_link("execution", "https://attacker.evil/forged"),       # NOT authenticated
        ], claim_departure=0.0)
    assert s["external_verification_votes"] == 1           # only the doi.org witness counts
    assert s["discounted_unwitnessed_links"] >= 1
    assert s["distinct_independent_witnesses"] == ["doi.org"]


def test_corroboration_sybil_does_not_trip_the_operator_suggestion(tmp_path):
    # CORROBORATION SYBIL: one real source + clones (same witness) re-labeled N times must
    # NOT reach the >=2-distinct-witness bar that _suggest_tier_for_operator gates on.
    cd = _chains_dir(tmp_path)
    out = vc.build_verification_chain(
        cd, _item("T3"), "T3",
        verification_links=[
            _ext_link("cross_source_agreement", "https://one-source.example"),
            _ext_link("cross_source_agreement", "https://one-source.example"),  # clone
            _ext_link("cross_source_agreement", "https://one-source.example"),  # clone
        ],
        authentication_signals={"signature_valid": True, "origin_host": "t3.example",
                                "authenticated_hosts": ["one-source.example"]},
        claim_departure=0.0)
    # one distinct witness, and cross_source needs >=2 → zero real corroboration vote.
    assert out["trust_2v1"]["external_verification_votes"] == 0
    assert out["trust_2v1"]["discounted_duplicate_sources"] == 2
    # NO operator-review promotion proposal is manufactured from a single source + clones.
    assert out["suggested_tier_for_operator_review"] is None
    # and the chain recorded ONE member for the source, not three (witness-addressed).
    from samia.core import chain as ch
    chain = ch.load_chain(cd, out["chain"])
    verify_members = [m for m in chain["members"] if m.get("role") == "verification"]
    assert len(verify_members) <= 1


# ===========================================================================
# (F) L6 v2 — T2/T3 ADMISSION (uncurated read-only != weight-eligible) + T0 SIGNING.
#     The wall stays {T0,T1}; admitting T2/T3 to SAM does NOT make them weight-eligible.
#     T0 signing makes the strongest tier un-spoofable (provenance is the un-hallucinatable
#     axis): a valid T0 signature is the highest-strength machine-checkable verification.
# ===========================================================================


def test_t2_t3_admitted_to_sam_but_never_weight_eligible(tmp_path):
    # THE v2 WALL RESTATED: T2/T3 are now admitted to the SAM WRITE seam (uncurated, read-
    # only), but the WEIGHT-eligibility line is unchanged at {T0,T1}. Admission != eligibility.
    assert "T2" in ei._ADMITTED_TIERS and "T3" in ei._ADMITTED_TIERS  # SAM write admits them
    assert vc.geode_weight_eligible("T2") is False                    # ...but the wall holds
    assert vc.geode_weight_eligible("T3") is False
    # the weight-eligible set is STILL exactly {T0,T1} — no drift from the v2 SAM admission.
    assert vc._GEODE_WEIGHT_ELIGIBLE_TIERS == frozenset({"T0", "T1"})
    assert {"T0", "T1"} == set(ei._V1_ADMITTED_TIERS)  # the wall's source set, unchanged


def test_geode_weight_eligible_unchanged_frozenset_T0_T1(tmp_path):
    # The single load-bearing invariant, stated plainly: the eligible set is the frozenset
    # {T0,T1}, and no v2 change (T2/T3 admission, T0 signing) moved it.
    assert vc._GEODE_WEIGHT_ELIGIBLE_TIERS == frozenset({"T0", "T1"})
    assert vc.geode_weight_eligible("T0") is True
    assert vc.geode_weight_eligible("T1") is True
    assert vc.geode_weight_eligible("T2") is False
    assert vc.geode_weight_eligible("T3") is False


def test_t0_sign_then_verify_roundtrip(tmp_path):
    key = tmp_path / ".k"
    env = ei.build_provenance(
        source_type="signed_corpus", source_uri="doi:10.0/x", source_version="b1",
        ingest_tier="T0", ingest_method="signed_feed", body="attested body")
    ei.sign_t0(env, key_path=key)
    assert "t0_signature" in env
    assert ei.verify_t0_signature(env, key_path=key) is True


def test_t0_tampered_signature_fails_verification(tmp_path):
    key = tmp_path / ".k"
    env = ei.build_provenance(
        source_type="signed_corpus", source_uri="doi:10.0/x", source_version="b1",
        ingest_tier="T0", ingest_method="signed_feed", body="attested body")
    ei.sign_t0(env, key_path=key)
    # Tamper with the bound lineage AFTER signing — the canonical digest changes → invalid.
    env["source_uri"] = "doi:10.0/SWAPPED"
    assert ei.verify_t0_signature(env, key_path=key) is False
    # Tampering the signature itself also fails.
    env["source_uri"] = "doi:10.0/x"
    env["t0_signature"] = "0" * 64
    assert ei.verify_t0_signature(env, key_path=key) is False


def test_missing_signature_claiming_t0_fails(tmp_path):
    # An item CLAIMING T0 with NO signature must fail verification (and the write boundary
    # refuses it) — a bare T0 claim is not trustworthy.
    key = tmp_path / ".k"
    env = ei.build_provenance(
        source_type="signed_corpus", source_uri="doi:10.0/x", source_version="b1",
        ingest_tier="T0", ingest_method="signed_feed", body="unsigned body")
    assert "t0_signature" not in env
    assert ei.verify_t0_signature(env, key_path=key) is False


def test_transplanted_signature_onto_relabeled_item_fails(tmp_path):
    # ANTI-LAUNDERING: a signature minted for one (genuine T0) item cannot be transplanted
    # onto a DIFFERENT item re-labeled as T0 — the signature binds the canonical lineage, so
    # a foreign item wearing a borrowed T0 signature fails verification.
    key = tmp_path / ".k"
    genuine = ei.build_provenance(
        source_type="signed_corpus", source_uri="doi:10.0/genuine", source_version="b1",
        ingest_tier="T0", ingest_method="signed_feed", body="genuine attested body")
    ei.sign_t0(genuine, key_path=key)
    sig = genuine["t0_signature"]
    # A different (lower-tier) item re-labeled T0, wearing the borrowed signature:
    forged = ei.build_provenance(
        source_type="api", source_uri="https://arxiv.org/abs/forged", source_version="v1",
        ingest_tier="T1", ingest_method="authenticated_api", body="a different body")
    forged["ingest_tier"] = "T0"      # re-label as T0 ...
    forged["t0_signature"] = sig      # ... and transplant the unrelated T0 signature
    assert ei.verify_t0_signature(forged, key_path=key) is False


def test_signing_key_autogenerated_0600_when_absent(tmp_path):
    # The key is AUTO-GENERATED from os.urandom if absent, written 0600, with a sibling
    # .gitignore so it can never be committed.
    key = tmp_path / "sub" / ".ingest_signing_key"
    assert not key.exists()
    k = ei.load_or_create_signing_key(key)
    assert key.exists() and len(k) == 32
    assert oct(key.stat().st_mode)[-3:] == "600"
    assert (key.parent / ".gitignore").exists()
    # a second load returns the SAME key (stable secret, not re-generated).
    assert ei.load_or_create_signing_key(key) == k


def test_operator_promotion_to_t0_signs_the_item(tmp_path):
    # The operator-only promotion path signs an item it promotes TO T0 (the attestation
    # boundary). The signed item then verifies — and the audit records t0_signed=True.
    import json as _json
    key = tmp_path / ".k"
    audit = tmp_path / "audit.jsonl"
    env = ei.build_provenance(
        source_type="signed_corpus", source_uri="doi:10.0/x", source_version="b1",
        ingest_tier="T1", ingest_method="signed_feed", body="body")
    out = ip.operator_promote_tier("T1", "T0", operator="operator",
                                   audit_log=audit, item=env, signing_key_path=key)
    assert out == "T0"
    assert env["ingest_tier"] == "T0" and ei.verify_t0_signature(env, key_path=key) is True
    rec = _json.loads(audit.read_text().strip())
    assert rec["t0_signed"] is True


# --------------------------------------------------------------------------
# [Asthenosphere] samia.core.test_verification_chain
# Author:     code_warrior
# Project:    Asthenosphere — internet-ingestion-scope / L6 verification-chain
# Phase:      L6 verification-chain layer (dev-only) — chain build/extend, the 2v1 trust
#             scorer (verifiability-not-origin / echo-chamber guard / proportional burden /
#             machine-checkable-first), and the ABSOLUTE hard gates (high-trust-T3 still
#             never GEODE-weight-eligible; automated path never promotes; operator-only
#             promotion is the sole upgrade path).
#             + L6 v2: (F) T2/T3 SAM admission != weight-eligible (the wall stays the
#               frozenset {T0,T1}); T0 SIGNING sign->verify roundtrip, tamper/missing/
#               transplant → fail, 0600 auto-generated key, operator-promotion-to-T0 signs.
# Role:       the machine-checkable artifact that the keystone behaves as designed AND that
#             no measured trust (nor v2 SAM admission, nor a forged signature) ever crosses
#             the training wall or the operator-only gate.
# Depends:    samia.core.verification_chain, samia.core.ingest_pipeline,
#             samia.core.external_ingest. pytest, pathlib.
# Updated:    2026-06-19
# Status:     active
# --------------------------------------------------------------------------
