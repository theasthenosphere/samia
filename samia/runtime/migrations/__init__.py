"""samia.runtime.migrations — one-time data migration scripts.

Layer 1 (Owns / Depends):
    Owns:    the migrations package namespace (a marker only — each migration is
             a standalone sibling module with its own dry-run-by-default CLI).
    Depends: nothing at import time (pure package marker).
Layer 2 (What / Why):
    What: package marker grouping the one-time data migration scripts.
    Why:  isolates migrations from runtime code so each is a standalone module
          with a dry-run-by-default CLI, kept out of the daemon hot path.
"""


# --------------------------------------------------------------------------
# [Asthenosphere] samia.runtime.migrations
# Author:     code_warrior
# Project:    Asthenosphere — STAM/TIDE
# Version:    1.0.0
# Phase:      AUD26 runtime — one-time data migration grouping
# Layer:      runtime (one-shot migration scripts; not daemon-resident)
# Role:       package marker grouping the standalone dry-run-by-default data
#             migration scripts, isolated from runtime code and the daemon hot path
# Stability:  stable — namespace marker only
# ErrorModel: none here (import-time marker); each migration module documents its own
# Depends:    none (pure package marker)
# Exposes:    — (package namespace; migration modules are siblings)
# Lines:      30
# Updated:    2026-06-14
# Status:     active
# --------------------------------------------------------------------------
