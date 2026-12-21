"""samia.core.ingest_dataset — the curated-dataset (T1) ingest path: card + checksum verify.

Layer 1 (Owns / Depends):
    Owns:    the curated-download T1 path that runs ALONGSIDE the authenticated-API path —
             DatasetCard (the self-reported card: name/version/license/sha256 per record),
             verify_dataset_record (content-address each record against the card's sha256,
             fail-closed on a mismatch), and dataset_records_to_items (turn verified card
             records into the spine's fetched-item shape with source_type=dataset). A tiny
             curated-slice fixture (_CURATED_SLICE) stands in for a real HF dataset card +
             a few metadata rows so the path runs offline and lawfully.
    Depends: samia.core.ingest_pipeline (only for the shared content-hash convention),
             hashlib, json, dataclasses (stdlib). NO network here (the card+rows are a
             provided slice / fixture; a live HF download would feed the same verifier).

Layer 2 (What / Why):
    What: §2 "curated download (T1)" names a different native-signal set than the API path —
          SHA-256 per record + a dataset card (name/version/license/DOI) + HTTPS. This path
          consumes a dataset card and a slice of records, VERIFIES each record's body
          against the card's declared sha256 (the curated-download content-address control),
          and emits spine items tagged source_type=dataset, source_version=<card version>.
          The card is SELF-REPORTED, so the verifier treats the sha256 as the binding
          control and the card metadata as provenance-to-be-corroborated, not as truth.
    Why:  the API path proves channel-auth; this proves checksum+card verification — the two
          distinct T1 native-signal sets the keystone map (§2) calls out. Building both in v1
          is what lets v2's uncurated tiers inherit a harness that already knows how to
          verify a curated download, not just an API reply. Fail-closed: a record whose body
          does not hash to the card's sha256 is REJECTED here (it never reaches the spine).
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Optional


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@dataclass
class DatasetCard:
    """A curated dataset's self-reported card — the T1 curated-download metadata.

    What: name / version / license / homepage / DOI + a per-record sha256 map
      {record_id: sha256_of_body}. Why: the card is the dataset-card native signal (§2); the
      sha256 map is the per-record checksum native signal. The card is SELF-REPORTED, so its
      metadata is provenance-to-corroborate; the sha256 is the binding content-address control.
    """

    name: str
    version: str
    license: str
    record_sha256: dict[str, str]
    homepage: str = ""
    doi: str = ""

    def declared_hash(self, record_id: str) -> Optional[str]:
        return self.record_sha256.get(record_id)


class DatasetVerificationError(ValueError):
    """Raised when a dataset record's body does not match the card's declared sha256.

    Why: the curated-download content-address control — a record whose bytes don't match the
      card is corrupt or substituted and must be rejected fail-closed, never ingested.
    """


def verify_dataset_record(card: DatasetCard, record_id: str, body: str) -> str:
    """Content-address one record against the card's declared sha256. Return the hash.

    What: compute sha256(body), compare to card.declared_hash(record_id); raise
      DatasetVerificationError on a mismatch or a missing declaration. Why: this is the
      curated-download verify — the card claims a hash per record; the ingest binds the
      stored body to that claim. A missing declaration is also a failure (an unlisted record
      has no provenance in the card). Fail-closed.
    """
    declared = card.declared_hash(record_id)
    if declared is None:
        raise DatasetVerificationError(
            f"record {record_id!r} not declared in card {card.name}@{card.version}")
    actual = _sha256(body)
    if actual != declared:
        raise DatasetVerificationError(
            f"record {record_id!r} checksum mismatch: card declared {declared}, "
            f"body hashes to {actual} (corrupt or substituted record)")
    return actual


def dataset_records_to_items(card: DatasetCard,
                             records: dict[str, str]) -> list[dict[str, Any]]:
    """Verify each record against the card, then emit spine items (source_type=dataset).

    What: for each {record_id: body}, run verify_dataset_record (fail-closed), then build the
      fetched-item shape the quarantine spine consumes — METHOD-CAPS-TIER all T1, provenance
      seeds source_type=dataset, source_uri=card.homepage|doi, source_version=card.version,
      ingest_method=curated_download, and the per-record declared hash carried for the report.
    Why: the curated-download analogue of the API helpers — once a record is checksum-verified
      against its card, it flows the SAME spine (NFKD / PII / injection / dedup / tier / release)
      as an API item. A verification failure raises (the record never becomes an item).
    """
    items: list[dict[str, Any]] = []
    for rid, body in records.items():
        declared = verify_dataset_record(card, rid, body)  # fail-closed
        items.append({
            "name": f"dataset_{card.name}_{rid}".replace("/", "_").replace(" ", "_"),
            "title": f"{card.name} :: {rid}",
            "description": f"curated dataset record {rid} from {card.name}@{card.version} "
                           f"(T1 curated-download ingest, card+checksum verified)",
            "body": body,
            "type_": "reference",
            "chains": ["external_ingest", "dataset", card.name],
            "source_class": "T1", "method_tier": "T1", "pipeline_tier": "T1",
            "source_type": "dataset",
            "source_uri": card.homepage or card.doi or f"dataset:{card.name}",
            "source_version": card.version,
            "ingest_method": "curated_download",
            "license": card.license,
            "dataset_card": {"name": card.name, "version": card.version,
                             "license": card.license, "doi": card.doi},
            "record_declared_sha256": declared,  # card's claim, now bound to the stored body
        })
    return items


# A tiny CURATED SLICE standing in for a real HF dataset card + a few metadata rows. The
# bodies are short, lawful, provenance-themed placeholders; the sha256 map is computed from
# them so the verify path is exercised against REAL (matching) checksums. A live HF download
# would populate the same DatasetCard + records and feed the identical verifier.
def curated_slice() -> tuple[DatasetCard, dict[str, str]]:
    """Return a small lawful (card, records) slice for the curated-dataset proof.

    Why: a deterministic, offline, lawful stand-in for `datasets.load_dataset(..., split=...)`
      + its card — enough to prove the card+checksum verify path end-to-end without a network
      download or any non-lawful content. The checksums are computed from the bodies so the
      verify passes; the corruption test mutates one body to prove the verify is LOUD.
    """
    records = {
        "rec-0001": ("Dataset cards record a dataset's provenance: name, version, "
                     "license, and a per-record checksum that binds each row to the card."),
        "rec-0002": ("A curated download's trust rests on the SHA-256 per record; the "
                     "card metadata is self-reported and must be corroborated, not trusted."),
        "rec-0003": ("Content-addressing a record against its declared hash detects a "
                     "corrupted or substituted row before it ever reaches the pipeline."),
    }
    card = DatasetCard(
        name="provenance-demo-corpus",
        version="v1.0",
        license="cc-by-4.0",
        record_sha256={rid: _sha256(body) for rid, body in records.items()},
        homepage="https://huggingface.co/datasets/example/provenance-demo-corpus",
        doi="10.0000/demo.provenance",
    )
    return card, records


# --------------------------------------------------------------------------
# [Asthenosphere] samia.core.ingest_dataset
# Author:     code_warrior
# Project:    Asthenosphere — STAM/TIDE + GEODE internet ingestion
# Version:    1.0.0
# Phase:      FEAT-2026-06-18 internet-ingestion-scope v1 — the curated-dataset (T1) ingest
#             path: HF-style dataset card + per-record SHA-256 verification, ALONGSIDE the
#             authenticated-API path (§2 curated-download native-signal set).
# Layer:      core (pure library; NO network — a live HF download feeds the same verifier).
# Role:       verify each curated record against its card's declared sha256, then emit
#             source_type=dataset spine items that flow the SAME quarantine spine.
# Stability:  v1 — the card is self-reported; the per-record sha256 is the binding control.
#             curated_slice() is a lawful offline stand-in for a real dataset card+rows.
# ErrorModel: DatasetVerificationError (fail-closed) on a record body that does not match
#             the card's declared sha256, or a record not declared in the card.
# Depends:    hashlib, json, dataclasses (stdlib).
# Exposes:    DatasetCard, verify_dataset_record, dataset_records_to_items, curated_slice,
#             DatasetVerificationError.
# Lines:      ~170
# Updated:    2026-06-19
# Status:     active
# --------------------------------------------------------------------------
