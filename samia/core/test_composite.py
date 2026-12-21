"""Composite-reference regression test (FEAT-2026-06-21 composite redteam). Scratch stores.

Locks the four composite gaps closed without relying on recurrence:
  - "our/we" -> shared conversation participants (the 'our son Kyle' -> Maria gap)
  - "they/them" -> the whole recent GROUP (Jack and Jill ... They)
  - comma-list "X, Y, and Z" coordination
  - cap_init: utterance/sentence-initial single-mention name (no recurrence)
plus the precision guards (number words / common nouns NOT promoted).

Run: PYTHONPATH=<memory>/tools python3 .../samia/core/test_composite.py
"""
from __future__ import annotations

import json
import os
import shutil
import sys
import tempfile
from pathlib import Path

from samia.core import entity_index as ei  # noqa: E402

P, F = [], []


def ck(n, c, d=""):
    (P if c else F).append(n)
    print(f"  [{'ok  ' if c else 'FAIL'}] {n}{('  -- ' + d) if d and not c else ''}")


def _build(nodes, order, flags):
    tmp = Path(tempfile.mkdtemp(prefix="comp_"))
    (tmp / "nodes").mkdir()
    (tmp / "chains").mkdir()
    for n, b in nodes.items():
        (tmp / "nodes" / n).write_text(f"---\nname:{n[:-3]}\ntype:semantic\n---\n{b}\n")
    if order:
        (tmp / "chains" / "s01.json").write_text(json.dumps({"members": [{"file": f"nodes/{n}"} for n in order]}))
    for k in ("ASTHENOS_ENTITY_PROPERNOUN", "ASTHENOS_ENTITY_COREF", "ASTHENOS_BRIDGE_2HOP",
              "ASTHENOS_ENTITY_COMMONNOUN"):
        os.environ[k] = "0"
    for k, v in flags.items():
        os.environ[k] = v
    idx = ei.build_index(tmp)
    shutil.rmtree(tmp, ignore_errors=True)
    return idx["entity_to_nodes"]


F1 = {"ASTHENOS_ENTITY_PROPERNOUN": "1"}
FC = {"ASTHENOS_ENTITY_PROPERNOUN": "1", "ASTHENOS_ENTITY_COREF": "1"}


def main():
    # 1. cap_init: utterance-initial single-mention name, no recurrence
    e = _build({"a.md": "[d] Sam: Jack went to the store."}, None, F1)
    ck("cap_init: utterance-initial 'Jack went' promoted (no recurrence)", "jack" in e)
    # precision: a number / common-noun at sentence start + verb must NOT promote
    e = _build({"a.md": "[d] Sam: Two dogs are loud.", "b.md": "[d] Sam: Daily walks help."}, None, F1)
    ck("cap_init guard: 'two'/'daily'/'dogs' NOT promoted",
       not ({"two", "daily", "dogs"} & set(e)), str([w for w in ("two", "daily", "dogs") if w in e]))

    # 2. comma-list "X, Y, and Z" — members propagate from a high-conf seed
    e = _build({"a.md": "I adopted Pepper happily.", "b.md": "the dogs pepper, panda, and precious all play."},
               None, F1)
    ck("comma-list: panda+precious promoted via 'pepper, panda, and precious'",
       {"panda", "precious"} <= set(e), str([w for w in ("panda", "precious") if w in e]))

    # 3. "our/we" -> other participant (speaker John, other Maria; Maria NOT named in the turn)
    e = _build({"a.md": "[d] John: Honestly our little son named Kyle just turned one.",
                "b.md": "[d] Maria: Aww adorable."}, ["a.md", "b.md"], FC)
    ck("our->shared: 'our son Kyle' turn linked to maria", "a.md" in e.get("maria", []),
       str(e.get("maria")))

    # 4. "they/them" -> whole recent group
    e = _build({"a.md": "[d] Sam: I think Jack and Jill are great friends.",
                "b.md": "[d] Sam: They climbed the big hill together."}, ["a.md", "b.md"], FC)
    ck("they->group: 'They climbed' linked to BOTH jack and jill",
       "b.md" in e.get("jack", []) and "b.md" in e.get("jill", []),
       f"jack:{'b.md' in e.get('jack', [])} jill:{'b.md' in e.get('jill', [])}")
    # singular pronoun stays singular-only (no group leak)
    e = _build({"a.md": "[d] Sam: My friend Audrey is wonderful.",
                "b.md": "[d] Sam: She loves hiking."}, ["a.md", "b.md"], FC)
    ck("singular 'She' -> sole antecedent audrey", "b.md" in e.get("audrey", []))

    print(f"\n==== {len(P)} passed, {len(F)} failed ====")
    sys.exit(1 if F else 0)


if __name__ == "__main__":
    main()
