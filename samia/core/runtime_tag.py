"""Per-model opencode runtime provenance tag (FEAT-2026-06-25-opencode-parity-provenance, M0).

opencode-side STAM/TIDE writers tag nodes by the originating model WHEN KNOWN, so the
store is auditable per model (`runtime = opencode/<provider>/<model>`). The model is
supplied by the harness via env — OPENCODE_RUNTIME_TAG (full form) or
OPENCODE_PROVIDER + OPENCODE_MODEL — set per run by the opencode daemon/executor.
When the model is genuinely unknown at the write site, we fall back to the bare
legacy "opencode" tag (still valid). NEVER fabricates a model.

The returned value always satisfies samia.core.frontmatter's `runtime` validation:
"main" | "opencode" | "opencode/<provider>/<model>" (charset [A-Za-z0-9._-]).
"""
import os


def _safe(seg: str) -> str:
    """Reduce a segment to the frontmatter runtime charset; empty if nothing valid."""
    return "".join(c if (c.isalnum() or c in "._-") else "-" for c in str(seg))


def opencode_runtime_tag(default: str = "opencode") -> str:
    """Best per-model opencode tag available from the environment, else `default`.

    Resolution: OPENCODE_RUNTIME_TAG (validated full form) -> OPENCODE_PROVIDER +
    OPENCODE_MODEL -> bare "opencode". Always a frontmatter-valid runtime string.
    """
    tag = os.environ.get("OPENCODE_RUNTIME_TAG", "").strip()
    if tag:
        parts = tag.split("/")
        if (len(parts) == 3 and parts[0] == "opencode"
                and all(p and _safe(p) == p for p in parts[1:])):
            return tag  # already a valid per-model tag
    prov = _safe(os.environ.get("OPENCODE_PROVIDER", "").strip())
    model = _safe(os.environ.get("OPENCODE_MODEL", "").strip())
    if prov and model:
        return f"opencode/{prov}/{model}"
    return default


def antigravity_runtime_tag(default: str = "antigravity") -> str:
    """Best per-model antigravity tag available from the environment, else `default`.

    Resolution: ANTIGRAVITY_RUNTIME_TAG -> ANTIGRAVITY_PROVIDER + ANTIGRAVITY_MODEL
    -> bare "antigravity". Always a frontmatter-valid runtime string.
    """
    tag = os.environ.get("ANTIGRAVITY_RUNTIME_TAG", "").strip()
    if tag:
        parts = tag.split("/")
        if (len(parts) in (2, 3) and parts[0] == "antigravity"
                and all(p and _safe(p) == p for p in parts[1:])):
            return tag
    prov = _safe(os.environ.get("ANTIGRAVITY_PROVIDER", "google").strip())
    model = _safe(os.environ.get("ANTIGRAVITY_MODEL", "").strip())
    if model:
        return f"antigravity/{prov}/{model}" if prov else f"antigravity/{model}"
    return default


def unified_runtime_tag(harness: str = "auto") -> str:
    """Detect current harness and return appropriate runtime tag."""
    if harness == "antigravity" or any(
        os.environ.get(k, "").strip()
        for k in ("ANTIGRAVITY_RUNTIME_TAG", "ANTIGRAVITY_SESSION_ID", "ANTIGRAVITY_MODEL")
    ):
        return antigravity_runtime_tag()
    if harness == "opencode" or any(
        os.environ.get(k, "").strip()
        for k in ("OPENCODE_RUNTIME_TAG", "OPENCODE_SESSION_ID", "OPENCODE_MODEL")
    ):
        return opencode_runtime_tag()
    return "main"


def resolve_runtime_tag(runtime: str | None = None) -> str:
    """Resolve effective write provenance tag without requiring caller knowledge.

    When `runtime` is omitted (None), empty, or left at the default ("main"),
    automatically infer the active harness from process environment via
    `unified_runtime_tag()`. Non-default explicit runtime tags are kept as-is.
    """
    if runtime is None or str(runtime).strip() in ("", "main"):
        return unified_runtime_tag()
    return str(runtime).strip()

