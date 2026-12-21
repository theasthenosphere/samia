"""test_ingest_provenance — FEAT-2026-06-18 internet-ingestion-scope v1 provenance plumbing.

Layer 1 (Owns / Depends):
    Owns:    tests for the provenance plumbing that closes the two latent bugs — (A) the
             frontmatter provenance-enum validation + round-trip survival (the type enum
             had no external-source marker, so provenance died in the queue), and (B) the
             PackedShardStream manifest content-addressing (shards were tracked
             POSITIONALLY = silent resume-corruption; now checksum-verified on open).
    Depends: samia.core.frontmatter (write_node/read_node + PROVENANCE vocab), pathlib;
             an optional external data module loaded from ASTHENOS_GEODE_DATA inside the
             manifest test (guarded by an importorskip) so the frontmatter tests never
             depend on that optional integration.

Layer 2 (What / Why):
    What: (A) writes external-source frontmatter through write_node and asserts the seven
          provenance fields survive a write -> read round-trip, that an out-of-vocab
          source_type / ingest_tier is rejected fail-fast, and that a legacy node with NO
          provenance fields still writes (additive, D9). (B) builds a tiny two-shard pack
          dir, writes a content-addressed manifest, and asserts PackedShardStream verifies
          the checksums on open AND raises on a corrupted shard.
    Why:  the provenance fields are the spine's record of lineage; a regression that drops
          them on a round-trip, or accepts an invalid tier, re-opens the "provenance dies
          in the queue" bug. The shard checksum verify is the fix for silent resume
          corruption — the corrupted-shard test pins that it is now LOUD.
"""

import importlib.util
import os
from pathlib import Path

import pytest

from samia.core import frontmatter as fm


# _load_geode_data — What: import an optional data.py module by FILE PATH from
#     ASTHENOS_GEODE_DATA for the manifest-provenance tests. Why: keep the frontmatter and
#     manifest tests in one module while skipping cleanly when that external module is not
#     configured.
def _load_geode_data():
    raw = os.environ.get("ASTHENOS_GEODE_DATA")
    path = Path(raw).expanduser() if raw else None
    if path is None or not path.is_file():
        pytest.skip("set ASTHENOS_GEODE_DATA to a data.py module to run this test")
    spec = importlib.util.spec_from_file_location("_geode_data_under_test", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


# --- (A) frontmatter provenance enum validation + round-trip survival ---


def _external_fm() -> tuple[dict, list]:
    d = {
        "name": "arxiv test node",
        "type": "reference",
        "tier": "warm",
        "target_state": "live",
        "source_type": "api",
        "source_uri": "https://arxiv.org/abs/2410.13722",
        "source_version": "2410.13722v1",   # v-suffix keeps it a str on read-back
        "content_hash": "deadbeef" * 8,
        "ingest_tier": "T1",
        "ingest_method": "authenticated_api",
        "ingest_timestamp": "2026-06-18T00:00:00+00:00",
    }
    return d, list(d.keys())


def test_provenance_fields_survive_round_trip(tmp_path):
    (tmp_path / "nodes").mkdir()
    d, order = _external_fm()
    p = tmp_path / "nodes" / "arxiv.md"
    fm.write_node(p, d, order, "External body content.")
    rfm, _order, _body = fm.read_node(p)
    for field in fm.PROVENANCE_FIELDS:
        assert field in rfm, f"provenance field {field} died on round-trip"
    assert rfm["ingest_tier"] == "T1"
    assert rfm["source_type"] == "api"
    assert str(rfm["source_version"]) == "2410.13722v1"


def test_invalid_source_type_rejected(tmp_path):
    (tmp_path / "nodes").mkdir()
    d, order = _external_fm()
    d["source_type"] = "darkweb"  # not in VALID_SOURCE_TYPES
    with pytest.raises(ValueError, match="source_type"):
        fm.write_node(tmp_path / "nodes" / "bad.md", d, order, "body")


def test_invalid_ingest_tier_rejected(tmp_path):
    (tmp_path / "nodes").mkdir()
    d, order = _external_fm()
    d["ingest_tier"] = "T9"  # not in VALID_INGEST_TIERS
    with pytest.raises(ValueError, match="ingest_tier"):
        fm.write_node(tmp_path / "nodes" / "bad.md", d, order, "body")


def test_legacy_node_without_provenance_still_writes(tmp_path):
    # D9 additive-only: a legacy/internal node carries NO provenance fields and must
    # still write unimpeded (it reads as pre-provenance/internal).
    (tmp_path / "nodes").mkdir()
    d = {"name": "legacy", "type": "project", "tier": "warm", "target_state": "live"}
    p = tmp_path / "nodes" / "legacy.md"
    fm.write_node(p, d, list(d.keys()), "legacy body")
    rfm, _o, _b = fm.read_node(p)
    assert "source_type" not in rfm  # no provenance forced onto a legacy node


# --- (B) PackedShardStream manifest content-addressing ---


def test_packed_shard_manifest_content_addressing(tmp_path):
    np = pytest.importorskip("numpy")
    pytest.importorskip("torch")
    gdata = _load_geode_data()

    pack = tmp_path / "pack"
    pack.mkdir()
    # two tiny uint16 shards, eos-terminated
    eos = 50256
    s0 = np.array([1, 2, 3, eos, 4, 5, eos], dtype=np.uint16)
    s1 = np.array([6, 7, 8, 9, eos], dtype=np.uint16)
    s0.tofile(pack / "shard_0000.bin")
    s1.tofile(pack / "shard_0001.bin")
    total = int(s0.shape[0] + s1.shape[0])

    manifest = gdata.write_pack_manifest(
        str(pack), ["shard_0000.bin", "shard_0001.bin"], eos, total, "uint16",
        source_uri="hf://test/corpus", source_version="v1",
        download_date="2026-06-18", tokenizer_id="gpt2", ingest_tier="T1")
    assert "shard_checksums" in manifest
    assert set(manifest["shard_checksums"]) == {"shard_0000.bin", "shard_0001.bin"}

    # opens + verifies checksums (default verify_checksums=True)
    stream = gdata.PackedShardStream(str(pack), seq_len=2, batch_size=1)
    assert stream.checksums_verified is True
    assert stream.ingest_tier == "T1"
    sd = stream.state_dict()
    assert sd["ingest_tier"] == "T1"
    assert sd["checksums_verified"] is True
    assert sd["source_uri"] == "hf://test/corpus"


def test_packed_shard_corrupted_shard_raises(tmp_path):
    np = pytest.importorskip("numpy")
    pytest.importorskip("torch")
    gdata = _load_geode_data()

    pack = tmp_path / "pack"
    pack.mkdir()
    eos = 50256
    s0 = np.array([1, 2, 3, eos], dtype=np.uint16)
    s0.tofile(pack / "shard_0000.bin")
    gdata.write_pack_manifest(
        str(pack), ["shard_0000.bin"], eos, int(s0.shape[0]), "uint16",
        source_uri="hf://test/corpus", source_version="v1",
        download_date="2026-06-18", tokenizer_id="gpt2", ingest_tier="T1")

    # Corrupt the shard AFTER the manifest pinned its hash — silent positional resume
    # would have continued against these wrong bytes; content-addressing makes it LOUD.
    np.array([99, 99, 99, eos], dtype=np.uint16).tofile(pack / "shard_0000.bin")
    with pytest.raises(ValueError, match="checksum mismatch"):
        gdata.PackedShardStream(str(pack), seq_len=2, batch_size=1)


def test_legacy_manifest_without_checksums_loads(tmp_path):
    np = pytest.importorskip("numpy")
    pytest.importorskip("torch")
    import json
    gdata = _load_geode_data()

    pack = tmp_path / "pack"
    pack.mkdir()
    eos = 50256
    s0 = np.array([1, 2, 3, eos], dtype=np.uint16)
    s0.tofile(pack / "shard_0000.bin")
    # legacy manifest: positional, NO shard_checksums (additive — must still load)
    (pack / "manifest.json").write_text(json.dumps({
        "shards": ["shard_0000.bin"], "eos_id": eos,
        "total_tokens": int(s0.shape[0]), "dtype": "uint16"}))
    stream = gdata.PackedShardStream(str(pack), seq_len=2, batch_size=1)
    assert stream.checksums_verified is False  # not verified, but loaded
    assert stream.ingest_tier is None


# --------------------------------------------------------------------------
# [Asthenosphere] samia.core.test_ingest_provenance
# Author:     code_warrior
# Project:    Asthenosphere — internet-ingestion-scope v1
# Phase:      FEAT-2026-06-18 v1 first increment — provenance plumbing tests.
# Role:       pin (A) frontmatter provenance enum validation + round-trip survival and
#             (B) PackedShardStream manifest content-addressing (verify + corruption).
# Depends:    samia.core.frontmatter; external data module from ASTHENOS_GEODE_DATA (importorskip).
# Updated:    2026-06-18
# Status:     active
# --------------------------------------------------------------------------
