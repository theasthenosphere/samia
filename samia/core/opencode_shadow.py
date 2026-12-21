"""opencode_shadow.py — shadow-first gate for opencode memory writes (FEAT M5, D8).

opencode writes the operator's REAL STAM/TIDE store. Per D8 (same posture as the
Morrowind game->memory link), the FIRST live-banking is shadow-gated: opencode-origin
writes (runtime=opencode/<provider>/<model>) are marked `shadow: true` until the
operator reviews + promotes them. The provenance tag makes every such write
filterable (filter_runtime="opencode") and reversible.

- should_shadow(runtime): True iff this is an opencode-origin write AND shadow mode is
  on (env ASTHENOS_OPENCODE_SHADOW=1, the safe default for rollout). The memory write
  path calls this to set the node's `shadow` field.
- promote(memory_dir, --confirm): operator review -> flip shadow:true opencode nodes to
  live (shadow:false / drop the field). Dry-run by default.

Once the operator trusts the path, set ASTHENOS_OPENCODE_SHADOW=0 and the tag alone
suffices (steady state).
"""
from __future__ import annotations

import os
from pathlib import Path


def shadow_enabled() -> bool:
    # Default ON during rollout (fail-safe): only off when explicitly disabled.
    return os.environ.get("ASTHENOS_OPENCODE_SHADOW", "1").strip() not in ("0", "false", "no", "")


def is_opencode_runtime(runtime) -> bool:
    return isinstance(runtime, str) and (runtime == "opencode" or runtime.startswith("opencode/"))


def should_shadow(runtime) -> bool:
    """The write path sets node `shadow=True` when this returns True."""
    return shadow_enabled() and is_opencode_runtime(runtime)


def promote(memory_dir: str, confirm: bool = False) -> dict:
    """Flip shadow:true opencode nodes to live after operator review. Dry-run unless confirm."""
    root = Path(memory_dir)
    found, promoted = [], 0
    for md in root.rglob("*.md"):
        try:
            txt = md.read_text(encoding="utf-8")
        except OSError:
            continue
        # cheap frontmatter check: a shadowed opencode node
        if "\nshadow: true" in txt and ("runtime: opencode" in txt):
            found.append(str(md))
            if confirm:
                md.write_text(txt.replace("\nshadow: true", "\nshadow: false"), encoding="utf-8")
                promoted += 1
    return {"shadow_nodes": found, "promoted": promoted,
            "mode": "EXECUTE" if confirm else "DRY-RUN"}


if __name__ == "__main__":
    import argparse, json
    ap = argparse.ArgumentParser(description="opencode shadow-lane promote (D8)")
    ap.add_argument("memory_dir")
    ap.add_argument("--confirm", action="store_true")
    a = ap.parse_args()
    print(json.dumps(promote(a.memory_dir, a.confirm), indent=2))
