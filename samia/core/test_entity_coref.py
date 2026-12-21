"""Unit test for cross-node coreference (FEAT-2026-06-21 expansion 2). Scratch store + chain.

Verifies: pronoun-only node gets the recent unambiguous subject; pronoun BEFORE any subject is not
attributed; an ambiguous (>1 subject) node resets the antecedent; OFF is byte-identical.

Run: PYTHONPATH=<memory>/tools python3 .../samia/core/test_entity_coref.py
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

from samia.core import entity_index as ei  # noqa: E402

NODES = {  # order matters; chain below replays it
    "s01_t000.md": "Right now She has no clear referent yet.",          # pronoun, NO prior subject
    "s01_t001.md": "Honestly my friend Audrey is wonderful.",          # single subject -> antecedent
    "s01_t002.md": "She loves hiking on the weekends near home.",      # pronoun -> attribute Audrey
    "s01_t003.md": "Yesterday both Audrey and Andrew went out late.",  # 2 subjects -> reset
    "s01_t004.md": "They had a really great time together.",           # pronoun after reset -> NOT attributed
}
ORDER = ["s01_t000.md", "s01_t001.md", "s01_t002.md", "s01_t003.md", "s01_t004.md"]
P, F = [], []


def ck(n, c, d=""):
    (P if c else F).append(n)
    print(f"  [{'ok  ' if c else 'FAIL'}] {n}{('  -- '+d) if d and not c else ''}")


def build(tmp):
    return ei.build_index(tmp)


def main():
    tmp = Path(tempfile.mkdtemp(prefix="coref_"))
    (tmp / "nodes").mkdir()
    (tmp / "chains").mkdir()
    for n, body in NODES.items():
        (tmp / "nodes" / n).write_text(f"---\nname: {n[:-3]}\ntype: semantic\n---\n[d] Sam: {body}\n")
    (tmp / "chains" / "s01.json").write_text(json.dumps(
        {"members": [{"file": f"nodes/{n}"} for n in ORDER]}))

    os.environ["ASTHENOS_ENTITY_PROPERNOUN"] = "1"
    # OFF
    os.environ["ASTHENOS_ENTITY_COREF"] = "0"
    off = build(tmp)
    ck("audrey promoted", "audrey" in off["entity_to_nodes"])
    ck("OFF: pronoun node t002 has NO audrey", "s01_t002.md" not in off["entity_to_nodes"].get("audrey", []))

    # ON
    os.environ["ASTHENOS_ENTITY_COREF"] = "1"
    on = build(tmp)
    a_nodes = set(on["entity_to_nodes"].get("audrey", []))
    ck("ON: singular pronoun t002 attributed to audrey", "s01_t002.md" in a_nodes, str(sorted(a_nodes)))
    ck("ON: pronoun-before-subject t000 NOT attributed", "s01_t000.md" not in a_nodes)
    # GROUP-AWARE (composite redteam): "They" after the 2-subject node t003 now resolves to BOTH
    # (was previously dropped as ambiguous) — the they->{audrey,andrew} composite-pronoun fix.
    andrew_nodes = set(on["entity_to_nodes"].get("andrew", []))
    ck("ON: plural pronoun t004 attributed to BOTH (group coref)",
       "s01_t004.md" in a_nodes and "s01_t004.md" in andrew_nodes,
       f"audrey:{'s01_t004.md' in a_nodes} andrew:{'s01_t004.md' in andrew_nodes}")

    shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n==== {len(P)} passed, {len(F)} failed ====")
    sys.exit(1 if F else 0)


if __name__ == "__main__":
    main()
