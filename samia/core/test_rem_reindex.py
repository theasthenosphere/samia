"""Unit test for the REM-governed reversible re-index (FEAT-2026-06-21 Q5).

Scratch store only — never the live memory tree. Verifies snapshot/pending/rollback/confirm and that
the proper-noun rebuild changes the index (so reversibility is meaningful).

Run: PYTHONPATH=<memory>/tools python3 .../samia/core/test_rem_reindex.py
"""
from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

from samia.core import entity_index as ei  # noqa: E402

NODES = {
    "s01_t000.md": "---\nname: s01_t000\ntype: session_offload\n---\n[2023] Audrey: I have four dogs.\n",
    "sem_a.md": "---\nname: sem_a\ntype: semantic\n---\nAudrey owns Pixie, Pepper, Precious and Panda.\n",
    "sem_b.md": "---\nname: sem_b\ntype: semantic\n---\nPrecious and Pixie are Chihuahua mixes.\n",
}

P, F = [], []


def ck(name, cond):
    (P if cond else F).append(name)
    print(f"  [{'ok  ' if cond else 'FAIL'}] {name}")


def main():
    tmp = Path(tempfile.mkdtemp(prefix="remreidx_"))
    (tmp / "nodes").mkdir()
    for n, body in NODES.items():
        (tmp / "nodes" / n).write_text(body)

    # baseline OFF index
    os.environ["ASTHENOS_ENTITY_PROPERNOUN"] = "0"
    off = ei.build_index(tmp)
    off_entities = set(off["entity_to_nodes"])
    ck("baseline OFF has no 'audrey'", "audrey" not in off_entities)
    ck("no pending marker initially", ei.reindex_pending(tmp) is None)

    # REM reversible re-index with proper-noun ON
    os.environ["ASTHENOS_ENTITY_PROPERNOUN"] = "1"
    meta = ei.rem_reindex(tmp, ts=123.0)
    on = ei.load_index(tmp)
    ck("ON rebuild promoted 'audrey'", "audrey" in on["entity_to_nodes"])
    ck("snapshot file written", ei._snapshot_path(tmp).exists())
    ck("pending marker written", ei.reindex_pending(tmp) is not None)
    ck("pending records before/after counts",
       meta["before"]["n_entities_total"] == off["n_entities_total"]
       and meta["after"]["n_entities_total"] >= off["n_entities_total"])

    # ROLLBACK -> restores the OFF index, clears snapshot + pending
    ok = ei.rollback_index(tmp)
    rolled = ei.load_index(tmp)
    ck("rollback returned True", ok)
    ck("rollback restored OFF index (no 'audrey')", "audrey" not in rolled["entity_to_nodes"])
    ck("rollback cleared snapshot", not ei._snapshot_path(tmp).exists())
    ck("rollback cleared pending", ei.reindex_pending(tmp) is None)

    # re-index again -> CONFIRM keeps the ON index, clears markers
    ei.rem_reindex(tmp, ts=456.0)
    had = ei.confirm_index(tmp)
    confirmed = ei.load_index(tmp)
    ck("confirm returned True", had)
    ck("confirm kept ON index ('audrey' present)", "audrey" in confirmed["entity_to_nodes"])
    ck("confirm cleared snapshot", not ei._snapshot_path(tmp).exists())
    ck("confirm cleared pending", ei.reindex_pending(tmp) is None)

    import shutil
    shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n==== {len(P)} passed, {len(F)} failed ====")
    sys.exit(1 if F else 0)


if __name__ == "__main__":
    main()
