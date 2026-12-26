## Summary

Describe what changed and why in one or two short sentences.

## Dual licence confirmation

- [ ] Code changes use Apache License, Version 2.0 (`LICENSE`).
- [ ] Documentation, figures, and paper changes use CC BY 4.0 (`LICENSE-DOCS`).

## Checks completed

- [ ] `uv run --no-sync ruff format --check src tests scripts`
- [ ] `uv run --no-sync ruff check src tests scripts`
- [ ] `uv run --no-sync mypy`
- [ ] `uv run --no-sync pytest -v`
- [ ] No raw datasets, checkpoints, secrets, or LaTeX temporary files are included.
- [ ] Documentation follows British English and ASD-STE100 (~80% compliance).
