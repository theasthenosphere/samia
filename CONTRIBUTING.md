# Contributing to STAM/TIDE

Contributions are welcome as bug reports, reproductions, documentation fixes, and
focused changes. The project is primarily tested as a single-user system on Linux.

## Development setup

```bash
git clone https://github.com/theasthenosphere/stam-tide.git
cd stam-tide
python3 -m venv .venv
. .venv/bin/activate
pip install -e '.[test]'
# optional local-LLM arms:
pip install -e '.[llm]'
```

## Tests

```bash
CUDA_VISIBLE_DEVICES="" pytest samia/ -q
```

Tests create temporary memory directories. Tests that require the MiniLM embedder
skip if it cannot be loaded; LLM backend tests skip unless `llama-cpp-python` is
installed and `SAMIA_TEST_GGUF` points at a local `.gguf` file.

Please run the test suite before opening a pull request and add a regression test
for bug fixes.

## Code conventions

Modules under `samia/` use a short module docstring describing purpose, inputs, and
dependencies, followed by a metadata comment block. Follow the surrounding style
when editing existing modules. Keep changes scoped; preserve public import paths
when splitting modules.

## Pull requests

- One concern per pull request.
- Describe what changed and why.
- Include tests for behavior changes.
- Do not commit credentials, personal memory data, model weights, or generated
  session logs.

## Reporting bugs

Include the Python version, operating system, command or API call, expected result,
and observed result. A minimal reproduction against a temporary
`ASTHENOS_MEMORY_DIR` is preferred.

## License

By contributing, you agree that your contributions are licensed under the Apache
License, Version 2.0 (see `LICENSE`).
