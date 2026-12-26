# Contributing Guide

Thank you for your interest in improving this research repository. Outside contributors are welcome to fork the project, run checks, and submit pull requests.

## Dual licence for contributions

- Source code in `src/`, `tests/`, `scripts/`, and `.github/` uses the Apache License, Version 2.0 ([LICENSE](LICENSE)).
- Documentation, paper sources, figures, and summaries use Creative Commons Attribution 4.0 International ([LICENSE-DOCS](LICENSE-DOCS)).

When you submit a pull request, you agree to license your changes under the matching licence.

## Branch and merge rules

1. Fork this repository to your own GitHub account.
2. Create a feature branch from `main`.
3. Keep each pull request focused on one clear change.
4. Do not commit raw datasets, model checkpoints, API keys, OAuth tokens, or temporary build files.
5. Wait for automated CI checks and maintainer review from `@amalrn98`.

## Local setup

Install Python 3.12 and `uv`, then sync the locked CPU environment:

```bash
uv sync --frozen --extra cpu --dev
```

Always pass `--no-sync` to `uv run` so `uv` keeps the CPU PyTorch wheel.

## Required checks before opening a pull request

Run these four commands and fix every error:

```bash
uv run --no-sync ruff format --check src tests scripts
uv run --no-sync ruff check src tests scripts
uv run --no-sync mypy
uv run --no-sync pytest -v
```

If you change LaTeX files under `paper/`, compile `paper/spm_v2.tex` with two passes of `xelatex` and verify that the PDF has no overlaps or broken references. Do not commit `.aux`, `.log`, `.out`, or `.toc` files.

## Documentation standard

Write documentation, comments, and commit messages in British English following ASD-STE100 (~80% compliance):

- Use short, active sentences (maximum 25 words for descriptions, 20 words for instructions).
- Do not use em dashes, semicolons, or contractions.
- Keep code identifiers, API names, and quoted output exact.
- Update JSON-backed tables only from real verified experiment outputs. Never invent numbers, citations, or DOIs.
