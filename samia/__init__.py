"""samia — STAM/TIDE memory runtime top-level package.

Layer 1 (Owns / Depends):
    Owns:    the package namespace only — no re-exports. The two planes
             (samia.core, samia.runtime) are imported by their own dotted path.
    Depends: nothing at import time (an empty namespace package marker).
Layer 2 (What / Why):
    What: the root package that anchors the two-plane STAM/TIDE layout —
          samia.core (pure library, importable with no daemon) and
          samia.runtime (the long-lived process plane).
    Why:  kept deliberately import-free so `import samia` is cheap and pulls in
          no heavy core/runtime dependencies; each plane is imported explicitly
          by the consumer that needs it (Phase A1 of merged roadmap 2026-04-29,
          see plans/sam_ia_runtime_design.md).

Layout:
  samia.core      — pure library plane (importable, no daemon required)
  samia.runtime   — long-lived process (Phase A1.1+)
"""

# --------------------------------------------------------------------------
# [Asthenosphere] samia
# Author:     code_warrior
# Project:    Asthenosphere — STAM/TIDE
# Version:    1.0.0
# Phase:      Phase A1 of merged roadmap 2026-04-29 (sam_ia_runtime_design.md)
# Layer:      package (namespace root)
# Role:       top-level STAM/TIDE package namespace — anchors the two-plane layout
#             (samia.core library plane + samia.runtime process plane); import-free
#             so `import samia` is cheap and pulls in no core/runtime deps.
# Stability:  stable — a namespace marker; no logic, no re-exports.
# ErrorModel: none (no executable code beyond the docstring).
# Depends:    nothing at import time.
# Exposes:    — (namespace package; planes imported by their own dotted path).
# Lines:      38
# Updated:    2026-06-14
# Status:     active
# --------------------------------------------------------------------------
