# Marker-Based Instrumentation (SPM)

Companion repository for falsification experiments on *Marker-Based Instrumentation for Observing Internal Representations in Neural Language Models* (April 2026 draft).

## Status

Phase 1 scaffolding is complete:

- Pre-registered experimental protocol: [docs/EXPERIMENT_PLAN.md](docs/EXPERIMENT_PLAN.md)
- Verified prior-work positioning: [docs/RELATED_WORK.md](docs/RELATED_WORK.md)
- Core package (`src/spm/`): typed configs, Tier 1 synthetic PCFG/domain-slot corpus with marker injectors and controls, statistical gates (TOST, Benjamini-Hochberg FDR, permutation tests, selectivity), representation-invariant geometry (CKA, RSA, Procrustes), layer-profile divergence, and `MiniGPT` with activation traces and gradient-delta helpers.

Training loops, Stage 1 screening sweeps, TransformerLens/Captum/CircuitsVis analysis scripts, custom SAEs, and Stage 2 Colab GPU execution are planned next.

## Requirements

- Python `3.12`
- `uv` package manager
- CPU runs require no GPU. Larger Stage 2 runs and Pathway 3 fine-tuning (GPT-2 Small and Pythia-70M) will use Google Colab GPUs.

## Setup

Install the locked CPU environment (keeps the CPU PyTorch wheel):

```bash
uv sync --frozen --extra cpu --dev
```

On a CUDA GPU host (for example Colab), install the GPU extra instead:

```bash
uv sync --frozen --extra gpu --dev
```

Always pass `--no-sync` to `uv run` after syncing so `uv` does not replace the CPU PyTorch build with CUDA wheels.

## Checks and Tests

Run formatting, linting, strict type checks, and unit tests:

```bash
uv run --no-sync ruff format --check src tests
uv run --no-sync ruff check src tests
uv run --no-sync mypy
uv run --no-sync pytest -v
```

## Configuration and Artefacts

- Experiment configurations are validated dataclasses in `src/spm/config.py` (`CorpusConfig`, `MarkerConfig`, `ModelConfig`, `TrainConfig`, `ExperimentConfig`).
- Raw datasets (`data/raw/`), model checkpoints (`outputs/checkpoints/`), and large binary files are excluded via `.gitignore`.
- Compact JSON experiment summaries go in `outputs/summaries/` and plots go in `outputs/plots/`.

## Licence

Licensed under the Apache License, Version 2.0. See [LICENSE](LICENSE).