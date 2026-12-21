"""Scale / safety tests for samia.core.bio.epiphanies — the 'safe to turn on' guarantees.

Proves the three properties that make enabling ASTHENOS_EPI_ENABLED on the LIVE store safe:
  (1) ADDITIVE: consolidate never mutates a node and writes ONLY epiphanies_* files (no
      edge_weights.json / chains) — so turning it on cannot change recall/promotion behavior.
  (2) CACHE: the expensive per-node salience (a vector-index query) is recomputed only for
      new/changed nodes — a second consolidate over an unchanged store does ZERO surprise queries.
  (3) EXPLOSION CONTROL: a large random co-activation load mints no attractors.
"""
import os
import sys
import json
import random
import tempfile
import shutil
import datetime as dt
from pathlib import Path

import pathlib
sys.path.insert(0, str(pathlib.Path(__file__).resolve().parents[3]))
from samia.core.bio import epiphanies as E   # noqa: E402
from samia.core.bio import salience as S      # noqa: E402


def _big_store(N=200, days=20, per_day=40, seed=1):
    tmp = Path(tempfile.mkdtemp())
    (tmp / "nodes").mkdir()
    (tmp / "biomimetic").mkdir()
    for i in range(N):
        (tmp / "nodes" / f"n{i}.md").write_text(f"---\naccess_count: 3\n---\nbody {i}\n")
    rng = random.Random(seed)
    base = dt.datetime.now().replace(hour=9, minute=0, second=0, microsecond=0) - dt.timedelta(days=days)
    rows = []
    for d in range(days):
        for k in range(per_day):
            a, b = rng.sample(range(N), 2)
            rows.append({"ts": (base + dt.timedelta(days=d, minutes=k)).isoformat(timespec="seconds"),
                         "nodes": [f"n{a}.md", f"n{b}.md"], "source": "genuine"})
    (tmp / "biomimetic" / "epiphanies_coact_archive.jsonl").write_text(
        "".join(json.dumps(r) + "\n" for r in rows))
    return tmp, N, len(rows)


def test_additive_cache_and_explosion_control():
    os.environ["ASTHENOS_EPI_ENABLED"] = "1"
    calls = {"n": 0}
    orig = S._salience_surprise
    def _counting(memory_dir, content, exclude_node=None):
        calls["n"] += 1
        return 0.6
    S._salience_surprise = _counting
    tmp, N, n_events = _big_store()
    try:
        nodes_before = {p.name: p.stat().st_mtime for p in (tmp / "nodes").glob("*.md")}

        s1 = E.consolidate(tmp, force=True)
        c1 = calls["n"]
        s2 = E.consolidate(tmp, force=True)
        c2 = calls["n"] - c1

        # (2) cache: first run scores each present node once; second run does ZERO surprise queries
        assert c1 > 0 and c2 == 0, f"cache ineffective: run1={c1} run2={c2}"
        assert s1["salience_cached_nodes"] >= 1

        # (3) explosion control: random load mints no attractors
        assert s1["promotable"] == 0, f"random load promoted {s1['promotable']} edges"

        # (1) additive: nodes untouched; only epiphanies_* files; no live edge store / chains
        nodes_after = {p.name: p.stat().st_mtime for p in (tmp / "nodes").glob("*.md")}
        assert nodes_before == nodes_after, "consolidate mutated node files"
        written = sorted(p.name for p in (tmp / "biomimetic").glob("*"))
        assert all(f.startswith("epiphanies_") for f in written), f"non-epiphanies write: {written}"
        assert not (tmp / "biomimetic" / "edge_weights.json").exists()
        assert not (tmp / "chains").exists()
    finally:
        S._salience_surprise = orig
        shutil.rmtree(tmp)


def test_throttle_blocks_rapid_reruns():
    os.environ["ASTHENOS_EPI_ENABLED"] = "1"
    os.environ.pop("ASTHENOS_EPI_CONSOLIDATE_MIN_S", None)   # default 600s
    tmp, N, _ = _big_store(N=20, days=3, per_day=5)
    try:
        assert "skipped" not in E.consolidate(tmp, force=True)   # forced run goes through
        # an UNFORCED run immediately after is throttled (default 600s interval)
        assert E.consolidate(tmp).get("skipped") == "throttled"
    finally:
        shutil.rmtree(tmp)
