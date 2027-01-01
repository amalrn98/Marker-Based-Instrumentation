# Marker-Based Instrumentation (SPM)

[![CI](https://img.shields.io/github/actions/workflow/status/amalrn98/Marker-Based-Instrumentation/ci.yml?branch=main&style=flat-square&label=CI&logo=githubactions&logoColor=white)](https://github.com/amalrn98/Marker-Based-Instrumentation/actions/workflows/ci.yml)
[![CodeQL](https://img.shields.io/github/actions/workflow/status/amalrn98/Marker-Based-Instrumentation/github-code-scanning%2Fcodeql?branch=main&style=flat-square&label=CodeQL&logo=github&logoColor=white)](https://github.com/amalrn98/Marker-Based-Instrumentation/security/code-scanning)
[![DOI](https://img.shields.io/badge/DOI-10.5281%2Fzenodo.25829040-1f6feb?style=flat-square&logo=zenodo&logoColor=white)](https://doi.org/10.5281/zenodo.25829040)
[![Code Licence: Apache 2.0](https://img.shields.io/badge/Code-Apache%202.0-3B7A4A?style=flat-square)](LICENSE)
[![Docs & Paper Licence: CC BY 4.0](https://img.shields.io/badge/Docs%20%26%20Paper-CC%20BY%204.0-B5541C?style=flat-square&logo=creativecommons&logoColor=white)](LICENSE-DOCS)

![Python 3.12](https://img.shields.io/badge/Python-3.12-3776AB?style=flat-square&logo=python&logoColor=white)
![PyTorch 2.16.0+cpu (lock)](https://img.shields.io/badge/PyTorch-2.16.0%2Bcpu%20%28lock%29-EE4C2C?style=flat-square&logo=pytorch&logoColor=white)
![TransformerLens 4.5.0](https://img.shields.io/badge/TransformerLens-4.5.0-2B5C8A?style=flat-square)
![Captum 0.9.0](https://img.shields.io/badge/Captum-0.9.0-2B5C8A?style=flat-square)
![CircuitsVis 1.43.3](https://img.shields.io/badge/CircuitsVis-1.43.3-2B5C8A?style=flat-square)
![Neuronpedia API](https://img.shields.io/badge/Neuronpedia-API-2B5C8A?style=flat-square)
![Transformers 5.23.0](https://img.shields.io/badge/Transformers-5.23.0-FFD21E?style=flat-square&logo=huggingface&logoColor=black)
![Datasets 5.2.0](https://img.shields.io/badge/Datasets-5.2.0-FFD21E?style=flat-square&logo=huggingface&logoColor=black)
![einops 0.8.2](https://img.shields.io/badge/einops-0.8.2-2B5C8A?style=flat-square)
![Google Colab Tesla T4 (torch 2.14.1)](https://img.shields.io/badge/Colab-Tesla%20T4%20%28torch%202.14.1%29-F9AB00?style=flat-square&logo=googlecolab&logoColor=black)
![CUDA 13.0 (cu130)](https://img.shields.io/badge/CUDA-13.0%20%28cu130%29-76B900?style=flat-square&logo=nvidia&logoColor=white)

![NumPy 2.5.5](https://img.shields.io/badge/NumPy-2.5.5-013243?style=flat-square&logo=numpy&logoColor=white)
![SciPy 1.18.1](https://img.shields.io/badge/SciPy-1.18.1-8CAAE6?style=flat-square&logo=scipy&logoColor=white)
![scikit-learn 1.10.0](https://img.shields.io/badge/scikit--learn-1.10.0-F7931E?style=flat-square&logo=scikitlearn&logoColor=white)
![pandas 3.1.2](https://img.shields.io/badge/pandas-3.1.2-150458?style=flat-square&logo=pandas&logoColor=white)
![Matplotlib 3.11.2](https://img.shields.io/badge/Matplotlib-3.11.2-11557C?style=flat-square)
![uv 0.13.9](https://img.shields.io/badge/uv-0.13.9-DE5FE9?style=flat-square&logo=uv&logoColor=white)
![Ruff 0.17.8](https://img.shields.io/badge/Ruff-0.17.8-D7FF64?style=flat-square&logo=ruff&logoColor=black)
![Mypy 2.5.0](https://img.shields.io/badge/Mypy-2.5.0-2A6DB2?style=flat-square)
![Pytest 9.2.0](https://img.shields.io/badge/Pytest-9.2.0-0A9EDC?style=flat-square&logo=pytest&logoColor=white)
![XeLaTeX + TikZ](https://img.shields.io/badge/Paper-XeLaTeX%20%2B%20TikZ-008080?style=flat-square&logo=latex&logoColor=white)

Companion repository for *Marker-Based Instrumentation for Observing Internal Representations in Neural Language Models*. Version 2 DOI: https://doi.org/10.5281/zenodo.25829040 (Version 1 draft: https://zenodo.org/records/20366430).

## Status

All Stage 1 and Stage 2 experiments are complete, including the Colab Tesla T4 GPU scale-up. Tests span synthetic models (`0.11M` to `0.81M`), real `TinyStories` (`1.06M` CPU and `12.3M` T4 GPU), `Pythia-70M` (`70.4M`), `GPT-2 Small` (`124.4M`), and `Pythia-160M` (`162.3M`):

- Pre-registered experimental protocol: [docs/EXPERIMENT_PLAN.md](docs/EXPERIMENT_PLAN.md)
- Verified prior-work positioning: [docs/RELATED_WORK.md](docs/RELATED_WORK.md)
- Stage 1 CPU synthesis: [docs/STAGE1_RESULTS.md](docs/STAGE1_RESULTS.md)
- Stage 2 scaling, extreme edge cases, both-sides tools, and T4 GPU synthesis: [docs/STAGE2_RESULTS.md](docs/STAGE2_RESULTS.md)
- Version 2 research paper (XeLaTeX + TikZ source and compiled PDF): [paper/spm_v2.tex](paper/spm_v2.tex), [paper/spm_v2.pdf](paper/spm_v2.pdf)
- Core package (`src/spm/`): typed configs, synthetic PCFG corpus, and marker injectors. Includes statistical gates (TOST, FDR, permutation tests), geometry metrics (CKA, RSA, Procrustes), `MiniGPT`, `HookedMiniGPT`, Captum, CircuitsVis, and ReLU SAEs.

## Requirements

- Python `3.12`
- `uv` package manager
- Stage 1, 2A, 2B CPU, 2C, 2D, and 2E ran locally on CPU (`torch==2.16.0+cpu`). Stage 2F ran on a Colab Tesla T4 GPU (`torch 2.14.1+cu130`, FP16 AMP with FP32 master weights).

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

## Reproducing Experiments

```bash
# Stage 1 pilot and exhaustive CPU suite
uv run --no-sync python scripts/run_stage1.py
uv run --no-sync python scripts/run_stage1_exhaustive.py

# Stage 2A multi-seed replications and sweeps
uv run --no-sync python scripts/run_stage2a_cpu.py

# Stage 2B natural-language CPU suite (TinyStories, Pythia-70M, GPT-2 Small)
uv run --no-sync python scripts/run_stage2b_nl_cpu.py --task tinystories
uv run --no-sync python scripts/run_stage2b_nl_cpu.py --task pythia --only clean0
uv run --no-sync python scripts/run_stage2b_nl_cpu.py --task gpt2 --only clean0

# Stage 2C extreme edge cases and detector FPR/TPR benchmark
uv run --no-sync python scripts/run_stage2c_extremes.py --only 2,3,4
uv run --no-sync python scripts/run_stage2c_extremes.py --resume --only 5,6,7,8
uv run --no-sync python scripts/run_stage2c_extremes.py --resume --only 1a,1b
uv run --no-sync python scripts/run_stage2c_extremes.py --resume --only 1c,1d

# Stage 2D both-sides interpretability audit (Captum, TransformerLens, CircuitsVis, 4x SAE)
uv run --no-sync python scripts/run_stage2d_both_sides.py

# Stage 2E live read-only Neuronpedia GPT-2 Small SAE audit
uv run --no-sync python scripts/run_stage2e_neuronpedia.py

# Stage 2F Colab T4 GPU scale-up (via google-colab-cli)
colab exec -s spm-gpu -f scripts/run_colab_t4_scaleup.py --env SPM_BLOCK=tinystories --timeout 580
colab exec -s spm-gpu -f scripts/run_colab_t4_scaleup.py --env SPM_BLOCK=pythia70m --timeout 580
colab exec -s spm-gpu -f scripts/run_colab_t4_scaleup.py --env SPM_BLOCK=gpt2 --timeout 580
colab exec -s spm-gpu -f scripts/run_colab_t4_big_llm.py --env SPM_BIG_MODEL=pythia160m --env SPM_BIG_PART=part1 --timeout 540
colab exec -s spm-gpu -f scripts/run_colab_t4_big_llm.py --env SPM_BIG_MODEL=pythia160m --env SPM_BIG_PART=part2 --timeout 480

# Ready-to-run follow-up T4 GPU suites (when free T4 capacity is available)
# scripts/run_colab_t4_synth5m.py (5M 6L/8H/d=256 multi-seed synthetic suite)
# scripts/run_colab_t4_deep_llm.py (48/48 Pythia-70M & 144/144 GPT-2 Small head audits)
# scripts/run_colab_t4_big_llm.py (gpt2-medium 355M & pythia-410m 405M)

# Figures (PNG + vector PDF)
uv run --no-sync python scripts/make_stage2_plots.py
uv run --no-sync python scripts/make_t4_plots.py
```

## Checks and Tests

Run formatting, linting, strict type checks, and unit tests:

```bash
uv run --no-sync ruff format --check src tests scripts
uv run --no-sync ruff check src tests scripts
uv run --no-sync mypy
uv run --no-sync pytest -v
```

## Configuration and Artefacts

- Experiment configurations are validated dataclasses in `src/spm/config.py` (`CorpusConfig`, `MarkerConfig`, `ModelConfig`, `TrainConfig`, `ExperimentConfig`).
- Raw datasets (`data/raw/`), model checkpoints (`outputs/checkpoints/`), and large binary files are excluded via `.gitignore`.
- Compact JSON experiment summaries live in `outputs/summaries/`, figures (PNG and vector PDF) and CircuitsVis HTML exports live in `outputs/plots/`.

## Contributing, Security, and Citation

- Read [CONTRIBUTING.md](CONTRIBUTING.md) before opening a pull request.
- Report security issues privately using [SECURITY.md](SECURITY.md).
- Follow [CODE_OF_CONDUCT.md](CODE_OF_CONDUCT.md) in discussions.
- Cite this repository and paper using [CITATION.cff](CITATION.cff).
- This repository protects `main` with `.github/rulesets/protect-main.json` and active GitHub security scanning. See [SECURITY.md](SECURITY.md).

## Dual Licence

This repository uses two licences matching the Zenodo deposit:

- **Source code** (`src/`, `tests/`, `scripts/`, `pyproject.toml`, `.github/`): Apache License, Version 2.0. See [LICENSE](LICENSE).
- **Paper, documentation, figures, and summaries** (`paper/`, `docs/`, `outputs/plots/`, `outputs/summaries/`, top-level Markdown files): Creative Commons Attribution 4.0 International (CC BY 4.0). See [LICENSE-DOCS](LICENSE-DOCS).