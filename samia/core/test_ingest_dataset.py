"""test_ingest_dataset — FEAT-2026-06-18 the curated-dataset (T1) card+checksum path.

Layer 1 (Owns / Depends):
    Owns:    tests for the curated-download path — verify_dataset_record content-addresses a
             record against the card's declared sha256 (PASS on a match, FAIL-CLOSED on a
             mismatch or an undeclared record), and dataset_records_to_items emits
             source_type=dataset spine items that carry the card metadata + the per-record
             declared hash, then flow the SAME quarantine spine and release to SAM.
    Depends: samia.core.ingest_dataset, samia.core.ingest_pipeline (the curated items run
             the spine), samia.core.frontmatter (read the released node back), pytest.

Layer 2 (What / Why):
    What: the happy path uses curated_slice() (matching checksums) → verify passes → items
          flow run_pipeline → released at T1 with source_type=dataset. The corruption test
          mutates one record body after the card pinned its hash and asserts
          DatasetVerificationError (the curated-download content-address is LOUD). An
          undeclared record is also asserted to fail.
    Why:  §2 names the curated-download native-signal set (per-record SHA-256 + card) as
          DISTINCT from the API path; this pins that the verifier binds each stored body to
          the card's claim and rejects a substituted/corrupt row before it reaches the spine.
"""

from pathlib import Path

import pytest

from samia.core import ingest_dataset as ds
from samia.core import ingest_pipeline as ip
from samia.core import frontmatter as fm


def _mem(tmp_path) -> Path:
    md = tmp_path / "mem"
    (md / "nodes").mkdir(parents=True)
    return md


def test_verify_record_passes_on_matching_checksum():
    card, records = ds.curated_slice()
    rid = next(iter(records))
    h = ds.verify_dataset_record(card, rid, records[rid])
    assert h == card.declared_hash(rid)


def test_verify_record_fails_closed_on_mismatch():
    card, records = ds.curated_slice()
    rid = next(iter(records))
    with pytest.raises(ds.DatasetVerificationError, match="checksum mismatch"):
        ds.verify_dataset_record(card, rid, records[rid] + " TAMPERED")


def test_verify_undeclared_record_fails():
    card, _records = ds.curated_slice()
    with pytest.raises(ds.DatasetVerificationError, match="not declared"):
        ds.verify_dataset_record(card, "rec-9999", "some body")


def test_records_to_items_shape_and_provenance():
    card, records = ds.curated_slice()
    items = ds.dataset_records_to_items(card, records)
    assert len(items) == len(records)
    it = items[0]
    assert it["source_type"] == "dataset"
    assert it["source_class"] == it["method_tier"] == it["pipeline_tier"] == "T1"
    assert it["ingest_method"] == "curated_download"
    assert it["source_version"] == card.version
    assert it["dataset_card"]["name"] == card.name
    assert len(it["record_declared_sha256"]) == 64


def test_corrupt_record_never_becomes_an_item():
    card, records = ds.curated_slice()
    rid = next(iter(records))
    corrupted = dict(records)
    corrupted[rid] = corrupted[rid] + " injected payload"  # body no longer matches card
    with pytest.raises(ds.DatasetVerificationError):
        ds.dataset_records_to_items(card, corrupted)


def test_curated_record_flows_spine_to_sam(tmp_path):
    md = _mem(tmp_path)
    card, records = ds.curated_slice()
    items = ds.dataset_records_to_items(card, records)
    # L6-v2 FIX-1: the curated (card+checksum-verified) dataset is a TRUSTED T1 feed, so the
    # trusted loader declares channel_tier="T1" for the curated gate policy (clamscan-absent
    # honest stub). The STORED tier is still the weakest-link T1 from the records' own fields.
    summary = ip.run_pipeline(items, md, tmp_path / "q", channel_tier="T1")
    assert summary["released"] == len(items)
    # the released nodes carry source_type=dataset provenance
    node = sorted((md / "nodes").glob("*.md"))[0]
    rfm, _o, _b = fm.read_node(node)
    assert rfm["source_type"] == "dataset"
    assert rfm["ingest_tier"] == "T1"


# --------------------------------------------------------------------------
# [Asthenosphere] samia.core.test_ingest_dataset
# Author:     code_warrior
# Project:    Asthenosphere — internet-ingestion-scope v1
# Phase:      FEAT-2026-06-18 v1 — tests for the curated-dataset (T1) card+checksum path.
# Role:       pin per-record content-addressing against the card (pass + fail-closed) and
#             that verified curated records flow the SAME spine to SAM at T1.
# Depends:    samia.core.ingest_dataset, samia.core.ingest_pipeline, samia.core.frontmatter.
# Updated:    2026-06-19
# Status:     active
# --------------------------------------------------------------------------
