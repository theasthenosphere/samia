"""Unit test for 2-hop subject traversal (FEAT-2026-06-21 V2 expansion). Scratch store only.

Protects the two redteam findings: (1) neighbors must be clean single-alpha entities (NOT per-node
stems / phrases / singletons), (2) 2-hop is intent-gated (point queries get pure 1-hop).

Run: PYTHONPATH=<memory>/tools python3 .../samia/core/test_bridge_2hop.py
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

from samia.core import entity_index as ei  # noqa: E402

# names appear MID-sentence (after a speaker label / words) so cap_mid promotes them — matching the
# real "[date] Speaker: utterance" format the colon-split handles.
NODES = {
    "s01_t000.md": "---\nname: s01_t000\ntype: semantic\n---\n[d] Sam: I saw Audrey with Pixie and Pepper today.\n",
    "s01_t001.md": "---\nname: s01_t001\ntype: semantic\n---\n[d] Sam: My friend Audrey really loves Pixie a lot.\n",
    "s01_t002.md": "---\nname: s01_t002\ntype: semantic\n---\n[d] Sam: That dog Pixie is a Chihuahua, very cute.\n",
    "s01_t003.md": "---\nname: s01_t003\ntype: semantic\n---\n[d] Sam: Her pet Pepper enjoys playing with Pepper toys.\n",
    "s01_t004.md": "---\nname: s01_t004\ntype: semantic\n---\n[d] Sam: We visited Audrey in Boston last week.\n",
}
P, F = [], []


def ck(n, c, d=""):
    (P if c else F).append(n)
    print(f"  [{'ok  ' if c else 'FAIL'}] {n}{('  -- '+d) if d and not c else ''}")


def main():
    tmp = Path(tempfile.mkdtemp(prefix="h2t_"))
    (tmp / "nodes").mkdir()
    for n, b in NODES.items():
        (tmp / "nodes" / n).write_text(b)
    os.environ["ASTHENOS_ENTITY_PROPERNOUN"] = "1"
    # tiny store: relax the "too-common neighbor" frac (30% of 5 nodes = 1.5 would exclude any freq>=2);
    # in a real store 30% is hundreds of nodes so the default is correct.
    os.environ["ASTHENOS_BRIDGE_2HOP_NEIGHBOR_MAX_FRAC"] = "0.9"
    ei.build_index(tmp)

    # OFF -> byte-identical matched set, no neighbors
    os.environ["ASTHENOS_BRIDGE_2HOP"] = "0"
    off = ei.query_bridges(tmp, "What are the names of Audrey's pets?", max_bridge_nodes=20)
    ck("OFF: no 2-hop neighbors", off.get("neighbors_2hop", []) == [])

    # ON + list intent -> neighbors are CLEAN (pixie/pepper), NO stems/phrases/singletons
    os.environ["ASTHENOS_BRIDGE_2HOP"] = "1"
    on = ei.query_bridges(tmp, "What are the names of Audrey's pets?", max_bridge_nodes=20)
    nbrs = set(on["neighbors_2hop"])
    ck("ON: pixie+pepper are neighbors", {"pixie", "pepper"} <= nbrs, str(sorted(nbrs)))
    ck("ON: no per-node stems in neighbors", not any("_" in e or e.startswith("s0") for e in nbrs),
       str(sorted(nbrs)))
    ck("ON: no singletons (boston freq1) as neighbor", "boston" not in nbrs, str(sorted(nbrs)))
    ck("ON: matched_1hop still just the subject", on["matched_1hop"] == ["audrey"], str(on["matched_1hop"]))
    # 2-hop surfaces a related-entity atom that does NOT name the subject
    h2only = [b["node"] for b in on["bridge_nodes"]
              if "pixie" in (tmp / "nodes" / b["node"]).read_text().lower()
              and "audrey" not in (tmp / "nodes" / b["node"]).read_text().lower()]
    ck("ON: surfaces a pixie atom without 'audrey' (true 2-hop)", len(h2only) > 0, str(h2only))

    # POINT query -> intent gate -> NO 2-hop
    pt = ei.query_bridges(tmp, "Where does Audrey live?", max_bridge_nodes=20)
    ck("POINT query: 2-hop suppressed by intent gate", pt.get("neighbors_2hop", []) == [],
       str(pt.get("neighbors_2hop")))

    shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n==== {len(P)} passed, {len(F)} failed ====")
    sys.exit(1 if F else 0)


if __name__ == "__main__":
    main()
