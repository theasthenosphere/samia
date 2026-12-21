"""Unit test for common-noun salient topics (FEAT-2026-06-21 expansion 3). Scratch store.

A common noun bound to a promoted subject's possessive >= MIN times becomes a topic entity; below MIN
or not subject-bound stays vetoed; OFF byte-identical. Run: PYTHONPATH=<memory>/tools python3 ...
"""
from __future__ import annotations

import os
import shutil
import sys
import tempfile
from pathlib import Path

from samia.core import entity_index as ei  # noqa: E402

NODES = {
    "n0.md": "[d] Sam: I really love Audrey's dogs a lot.",
    "n1.md": "[d] Sam: Honestly Audrey's dogs are very well trained.",
    "n2.md": "[d] Sam: My neighbor said Audrey's dogs bark sometimes.",
    "n3.md": "[d] Sam: I heard Audrey's job is quite demanding.",   # job: only once (< min 3)
    "n4.md": "[d] Sam: The weather is nice and warm today.",        # weather: not subject-bound
}
P, F = [], []


def ck(n, c, d=""):
    (P if c else F).append(n)
    print(f"  [{'ok  ' if c else 'FAIL'}] {n}{('  -- '+d) if d and not c else ''}")


def main():
    tmp = Path(tempfile.mkdtemp(prefix="topic_"))
    (tmp / "nodes").mkdir()
    for n, b in NODES.items():
        (tmp / "nodes" / n).write_text(f"---\nname: {n[:-3]}\ntype: semantic\n---\n{b}\n")
    os.environ["ASTHENOS_ENTITY_PROPERNOUN"] = "1"
    os.environ["ASTHENOS_ENTITY_COMMONNOUN_MIN"] = "3"

    os.environ["ASTHENOS_ENTITY_COMMONNOUN"] = "0"
    off = ei.build_index(tmp)
    ck("audrey promoted", "audrey" in off["entity_to_nodes"])
    ck("OFF: 'dogs' NOT an entity (common-word vetoed)", "dogs" not in off["entity_to_nodes"])

    os.environ["ASTHENOS_ENTITY_COMMONNOUN"] = "1"
    on = ei.build_index(tmp)
    ck("ON: salient 'dogs' promoted as topic (>=3 subject-bound)", "dogs" in on["entity_to_nodes"],
       str([e for e in on["entity_to_nodes"] if e in ("dogs", "job", "weather")]))
    ck("ON: 'job' NOT promoted (below min count)", "job" not in on["entity_to_nodes"])
    ck("ON: 'weather' NOT promoted (not subject-bound)", "weather" not in on["entity_to_nodes"])
    # topic 'dogs' assigned to the nodes it appears in
    ck("ON: 'dogs' bridges its 3 nodes", len(on["entity_to_nodes"].get("dogs", [])) >= 3,
       str(on["entity_to_nodes"].get("dogs")))

    shutil.rmtree(tmp, ignore_errors=True)
    print(f"\n==== {len(P)} passed, {len(F)} failed ====")
    sys.exit(1 if F else 0)


if __name__ == "__main__":
    main()
