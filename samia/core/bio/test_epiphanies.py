"""Tests for samia.core.bio.epiphanies — the Epiphanies v3 gated wiring + Decision-A safety net.

Covers: the ASTHENOS_EPI_ENABLED gate (off = no-op), durable archiving, the offline
consolidate (archive -> sittings -> accrue -> promote), and the false-positive correction path
(reject -> suppress -> K-recurrence override -> unreject). Uses operator-tagged nodes so salience
is 0.95 via the tag path (no vector index needed).
"""
import os
import json
import sys
import tempfile
import shutil
import datetime as dt
from pathlib import Path

import pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
from samia.core.bio import epiphanies as E   # noqa: E402


def _store():
    tmp = Path(tempfile.mkdtemp())
    (tmp / "nodes").mkdir()
    (tmp / "biomimetic").mkdir()
    for n in ("a", "b"):
        (tmp / "nodes" / f"{n}.md").write_text(
            "---\nsalience_tag: true\naccess_count: 5\n---\nbody " + n + "\n")
    return tmp


def _write_archive(tmp, days, nodes=("a.md", "b.md")):
    # FEAT-2026-06-18: anchor the run to END today, because consolidate() now decays S to
    # consolidation-NOW (real wall-clock). A run that ended weeks ago would correctly have decayed
    # out; this fixture is a SUSTAINED run over the last `days` days (the live "recently reinforced"
    # case), so the last occasion is ~now and S has not yet faded.
    today = dt.datetime.now().replace(hour=9, minute=0, second=0, microsecond=0)
    base = today - dt.timedelta(days=days - 1)
    rows = []
    for d in range(days):
        for k in range(3):                       # dwell x3 within each occasion (m=3 -> c_count)
            rows.append({"ts": (base + dt.timedelta(days=d, minutes=k * 5)).isoformat(timespec="seconds"),
                         "nodes": list(nodes), "source": "genuine"})
    (tmp / "biomimetic" / "epiphanies_coact_archive.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows))


def test_gate_off_is_noop():
    os.environ.pop("ASTHENOS_EPI_ENABLED", None)
    tmp = _store()
    try:
        E.archive_event(tmp, ["a.md", "b.md"])
        assert not (tmp / "biomimetic" / "epiphanies_coact_archive.jsonl").exists()
        assert E.consolidate(tmp, force=True).get("skipped") == "disabled"
    finally:
        shutil.rmtree(tmp)


def test_archive_and_consolidate_promotes():
    os.environ["ASTHENOS_EPI_ENABLED"] = "1"
    tmp = _store()
    try:
        E.archive_event(tmp, ["a.md", "b.md"])
        assert len((tmp / "biomimetic" / "epiphanies_coact_archive.jsonl").read_text().splitlines()) == 1
        _write_archive(tmp, 4)
        summ = E.consolidate(tmp, force=True)
        assert summ["sittings"] == 4 and summ["promotable"] >= 1
        ab = json.load(open(tmp / "biomimetic" / "epiphanies_edges.json"))["a.md::b.md"]
        assert ab["cg"] >= 3 and ab["promotable"] and not ab["suppressed"]
    finally:
        shutil.rmtree(tmp)


def test_correction_reject_override_unreject():
    os.environ["ASTHENOS_EPI_ENABLED"] = "1"
    tmp = _store()
    try:
        _write_archive(tmp, 4)
        E.consolidate(tmp, force=True)
        # reject -> demoted (cg=4 < cg_at_reject 4 + K 3 = 7)
        E.reject_binding(tmp, "a", "b", "operator veto")
        E.consolidate(tmp, force=True)
        ab = json.load(open(tmp / "biomimetic" / "epiphanies_edges.json"))["a.md::b.md"]
        assert ab["suppressed"] and not ab["promotable"]
        # evidence mounts (cg=8 >= 7) -> K-recurrence override
        _write_archive(tmp, 8)
        E.consolidate(tmp, force=True)
        ab = json.load(open(tmp / "biomimetic" / "epiphanies_edges.json"))["a.md::b.md"]
        assert ab["promotable"] and not ab["suppressed"]
        assert E.list_suppressions(tmp)["a.md::b.md"]["overridden"]
        # unreject clears it
        assert E.unreject_binding(tmp, "a", "b")
        assert E.list_suppressions(tmp) == {}
    finally:
        shutil.rmtree(tmp)


def test_sentinel_file_enables_without_env():
    """The sentinel toggle enables Epiphanies with NO env var + NO master-config edit."""
    os.environ.pop("ASTHENOS_EPI_ENABLED", None)
    tmp = _store()
    try:
        assert E.consolidate(tmp, force=True).get("skipped") == "disabled"   # no env, no sentinel
        (tmp / "biomimetic" / ".epiphanies_enabled").write_text("")          # touch the sentinel
        _write_archive(tmp, 4)
        summ = E.consolidate(tmp, force=True)
        assert "skipped" not in summ and summ["promotable"] >= 1
        # rollback: rm the sentinel -> disabled again
        (tmp / "biomimetic" / ".epiphanies_enabled").unlink()
        assert E.consolidate(tmp, force=True).get("skipped") == "disabled"
    finally:
        shutil.rmtree(tmp)


# ---- inject/RAG passive-surface shadow feed (step 2: heal the genuine-volume starvation) -------

def test_inject_feed_off_by_default_even_when_base_on():
    os.environ["ASTHENOS_EPI_ENABLED"] = "1"
    os.environ.pop("ASTHENOS_EPI_INJECT_FEED", None)
    tmp = _store()
    try:
        assert E.epi_enabled(tmp) and not E.inject_feed_enabled(tmp)   # opt-in is separate
        assert E.archive_recall_surface(tmp, ["a.md", "b.md"], source="inject") == 0
        assert not (tmp / "biomimetic" / "epiphanies_coact_archive.jsonl").exists()
    finally:
        shutil.rmtree(tmp)


def test_inject_feed_records_capped_distinct_surface():
    os.environ["ASTHENOS_EPI_ENABLED"] = "1"
    os.environ["ASTHENOS_EPI_INJECT_FEED"] = "1"
    tmp = _store()
    try:
        nodes = [f"n{i}.md" for i in range(20)] + ["n0.md"]        # 20 distinct + 1 dup
        assert E.archive_recall_surface(tmp, nodes, source="inject", max_nodes=12) == 12
        row = json.loads(
            (tmp / "biomimetic" / "epiphanies_coact_archive.jsonl").read_text().splitlines()[0])
        assert row["source"] == "inject" and len(row["nodes"]) == 12   # capped
        assert len(set(row["nodes"])) == 12                            # deduped
    finally:
        os.environ.pop("ASTHENOS_EPI_INJECT_FEED", None)
        shutil.rmtree(tmp)


def test_inject_block_feeds_shadow_and_segments_as_a_sitting():
    os.environ["ASTHENOS_EPI_ENABLED"] = "1"
    os.environ["ASTHENOS_EPI_INJECT_FEED"] = "1"
    tmp = _store()
    try:
        block = {"items": [
            {"source": "a.md", "score": 0.9},
            {"source": "b.md", "score": 0.7},
            {"source": None, "score": 0.5},       # no id -> skipped
        ]}
        assert E.archive_inject_block(tmp, block) == 2
        # source='inject' is NOT replay -> segment_sittings counts it as a recall occasion
        assert E.consolidate(tmp, force=True).get("sittings", 0) >= 1
        # base shadow on but inject-feed flipped OFF -> nothing recorded (the gate is load-bearing)
        os.environ.pop("ASTHENOS_EPI_INJECT_FEED", None)
        assert E.archive_inject_block(tmp, block) == 0
    finally:
        os.environ.pop("ASTHENOS_EPI_INJECT_FEED", None)
        shutil.rmtree(tmp)
