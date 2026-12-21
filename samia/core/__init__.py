"""samia.core — the pure library plane (the STAM/TIDE memory engine, daemon-free).

Layer 1 (Owns / Depends):
    Owns:    the namespace of the pure-library plane — the package marker for every
             core memory module (vector, temporal, tier, ia, chain, frontmatter,
             timestamp, contradiction primitives) and sub-package (bio, hippocampus,
             integrity). It declares no API of its own; the modules under it carry the
             public functions/dataclasses.
    Depends: nothing at import scope (a bare package marker). Each submodule declares
             its own deps; the heavy/cyclic ones (vector / inference) are lazy-imported
             inside the functions that need them so plain `import samia.core` is cheap.
Layer 2 (What / Why):
    What: the package root for the pure library plane — the modules extracted from the
          original memory/tools/*.py scripts. Every public API in the plane is a pure
          function or a dataclass; nothing here requires the running daemon.
    Why:  separating the library plane from the runtime (daemon/MCP) plane keeps the
          memory logic testable in isolation and reusable by both the CLI front ends and
          the MCP server — one set of semantics, multiple front ends. Acceptance (design
          doc §8.1): a script refactored to import from samia.core must produce
          byte-identical output to its pre-refactor version.
"""


# --------------------------------------------------------------------------
# [Asthenosphere] samia.core
# Author:     code_warrior
# Project:    Asthenosphere — STAM/TIDE
# Version:    1.0.0
# Phase:      AUD13 library-plane extraction — the memory/tools/*.py scripts carved into
#             the pure-library package (design doc §8.1, byte-identical acceptance).
# Layer:      core (pure library, no daemon dependency)
# Role:       package root of the pure library plane — the namespace marker for every
#             core memory module + sub-package; declares no API of its own.
# Stability:  stable — a bare package marker; the implementation lives in the submodules.
# ErrorModel: none here (a package marker with no executable body); each submodule footer
#             documents its own fail-soft / fail-open posture.
# Depends:    nothing at import scope; the submodules declare their own deps.
# Exposes:    the samia.core namespace (no re-exports here — import the submodules).
# Lines:      42
# Updated:    2026-06-14
# Status:     active
# --------------------------------------------------------------------------
