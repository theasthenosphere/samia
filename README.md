# STAM/TIDE

STAM/TIDE (Sparse Temporal Associative Memory / Tiered Integrity Decay Engine) is a
file-backed persistent memory system for long-running AI agents and local knowledge
work. It stores memory nodes as Markdown files, indexes them for retrieval, decays
them over time, and runs offline maintenance passes over a memory directory.

The Python package name (`samia`), console scripts (`samia`, `samia-init`,
`samia-mcp-server`), and MCP server name (`asthenos-memory`) are retained for
compatibility.

## Contents

- **Tiered store** — relevance tiers and grade-based decay (`samia/core/tier.py`).
- **Chains and temporal recall** — chain manifests, bi-temporal edge intervals, and
  temporal query/recall modules (`samia/core/chain.py`, `temporal*.py`).
- **Context assembly** — chainogram retrieval and token-budget primitives
  (`samia/core/context_extension/`).
- **Semantic atom arm** — retrieval over extracted `type: semantic` atoms and an
  arm composer (`samia/core/semantic_recall.py`).
- **Fact extraction** — a local-LLM extraction producer with deterministic fallback
  (`samia/core/fact_extractor.py`).
- **Contradiction and supersession** — embedding-similarity candidate detection,
  optional local LLM judge, and restorable supersession (`samia/core/ia.py`,
  `samia/runtime/contradiction/`).
- **REM-cycle maintenance** — a WAKE/REM state machine and REM-gated maintenance
  subscribers (vector maintenance, consolidation surfacing, merge, contradiction,
  integrity repair, replay, fact extraction) (`samia/runtime/rem_cycle/`,
  `samia/runtime/rem_subscribers/`).
- **Integrity axis** — content-integrity decay and anchor-based repair
  (`samia/core/integrity/`).
- **Hebbian and associative structures** — co-activation edge storage and
  Epiphanies shadow-link modules (`samia/core/web_store.py`, `samia/core/bio/`).
- **Tier-1 fast store** — engram and ring stores (`samia/core/hippocampus/`).
- **Ingest modules** — external ingest and quarantine/detector modules
  (`samia/core/ingest_*.py`, `samia/core/external_ingest.py`).
- **MCP server** — stdio MCP tool surface (`samia/core/mcp_server/`,
  `samia/mcp_server_main.py`).
- **Maintenance daemon** — scheduler, watcher, and REM loop without an IPC server
  (`samia/runtime/maintenanced.py`).

Module layout and component notes: [`ARCHITECTURE.md`](ARCHITECTURE.md).
Evaluation report and technical specification: [`docs/STAM_TIDE_REPORT_2026-12-21.md`](docs/STAM_TIDE_REPORT_2026-12-21.md), [`docs/STAM_TIDE_TECHNICAL_SPECIFICATION.md`](docs/STAM_TIDE_TECHNICAL_SPECIFICATION.md).

## Requirements

- Python 3.10+
- `numpy`
- `mcp` (FastMCP stdio server)
- `sentence-transformers` with `all-MiniLM-L6-v2` (default embedder; downloaded on
  first index build)
- Optional `[llm]` extra: `llama-cpp-python` for local `.gguf` model arms
- Optional filesystem watch packages (`inotify_simple` or `pyinotify`); otherwise
  the watcher falls back to polling

No model weights, memory nodes, chains, anchors, or credentials are included in this
repository.

## Install

```sh
git clone https://github.com/theasthenosphere/stam-tide.git
cd stam-tide
bash install.sh              # interactive installer
bash install.sh --dry-run    # print the resolved plan without changing anything
bash install.sh --yes        # accept detected defaults
```

Manual install:

```sh
python3 -m venv ~/samia_venv
. ~/samia_venv/bin/activate
pip install -e '.[test]'
```

For the local-LLM arms also install `.[llm]`. A GPU is optional; the default install
is CPU-only.

Installer environment variables:

- `SAMIA_WITH_CLAUDE=1` — install Claude Code as well
- `SAMIA_SERVICE=1` — install and enable the maintenance daemon as a systemd user
  service
- `SAMIA_ENABLE_ARMS=1` — enable the semantic arm and fact extraction in that service
- `SAMIA_CUDA=1` — rebuild `llama-cpp-python` with CUDA support
- `SAMIA_UPGRADE=1` — reinstall/upgrade an existing install
- `SAMIA_VENV=...`, `ASTHENOS_MEMORY_DIR=...` — alternate venv/store paths

## Usage

`samia init` creates the store skeleton and prints MCP wiring instructions. It does
not start the daemon or edit client settings.

```sh
samia init
samia status
samia daemon run              # foreground maintenance daemon
samia daemon run --oneshot    # single maintenance pass
samia mcp-server              # stdio MCP server (or use the samia-mcp-server entry point)
```

Register the MCP server with an MCP client:

```sh
claude mcp add asthenos-memory -- samia-mcp-server
```

Set `ASTHENOS_MEMORY_DIR` to point at a memory directory. Without it, the default
store location is `~/.local/share/asthenos`.

Model downloads are controlled by `ASTHENOS_MODEL_AUTOFETCH`:

- unset — interactive prompt at a terminal; non-interactive runs refuse to download
- `1` — allow downloads (model license is printed first)
- `0` — refuse all downloads

A minimal library example is in [`examples/quickstart.py`](examples/quickstart.py).
`samia/core/mcp_server/` exposes the underlying MCP tool functions.

## Tests

```sh
pip install -e '.[test]'
CUDA_VISIBLE_DEVICES="" pytest samia/ -q
```

Tests use temporary memory directories and skip LLM-dependent cases when no model
is available. The default embedder is cached locally after first use.

## Scope and limitations

- Tested as a single-user, Linux-first system. Concurrent multi-user writes to one
  store are not tested.
- Semantic retrieval requires the MiniLM embedder; LLM arms require a local model.
- Supersession is restorable through `restore_node`; thresholds are configurable via
  `ASTHENOS_*` environment variables.

## Development status

This repository contains the STAM/TIDE memory engine and its maintenance runtime.
The test suite and module layout are the primary reference for current behavior.

## License

Licensed under the Apache License, Version 2.0. See [`LICENSE`](LICENSE) and
[`NOTICE`](NOTICE).

## Platform notes

- Linux: primary tested platform.
- macOS: untested; Python/POSIX components may work.
- Windows: not tested; several modules use `fcntl` file locking. WSL2 is the intended
  path.
