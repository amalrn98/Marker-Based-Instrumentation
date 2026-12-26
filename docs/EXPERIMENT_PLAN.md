# Pre-Registered Experimental Plan: Marker-Based Instrumentation (SPM)

Status: Pre-registered before running model training experiments.
Target paper: *Marker-Based Instrumentation for Observing Internal Representations in Neural Language Models* (April 2026 draft).
Posture: Strict falsification study. Negative results and revised theory are valid outcomes.

## 1. Scientific Scope and Goals

This plan operationalises the definitions, conjectures, and protocol in Sections 3 to 6 of the April 2026 draft paper. It addresses three gaps identified before execution:

1. **Null-space tension:** Definition 3.6 requires $\sigma \in \mathcal{N}(\mathcal{L})$. However, the Section 4.4 and 6.3 co-occurrence marker shifts conditional probabilities $P(a_j \mid a_i)$, creating a next-token prediction gradient. This plan tests both the original co-occurrence marker and stricter null-space candidates.
2. **Cross-model probing confound:** Section 6.4 proposes a linear probe separating activations of $\mathcal{M}^\sigma$ from $\mathcal{M}^\emptyset$. Two separately trained networks diverge in coordinate basis under tiny data edits. This plan keeps the naive probe as a confound diagnostic and adds invariant geometry and within-model selective probes.
3. **Operationalised provenance chain:** Definition 3.7 defines $\sigma_l = T_l(\sigma_{l-1})$ and Section 4.5 proposes $\langle \pi, \delta_1, \dots, \delta_n \rangle$. This plan defines measurable layer-wise deformation metrics and a concrete empirical test for the passivity flag $\pi$.

## 2. Pre-Registered Hypotheses

Each hypothesis maps directly to a claim in the April 2026 draft and carries a falsification rule.

| ID | Claim under test | Primary metric | Falsification condition |
| :--- | :--- | :--- | :--- |
| **H1** | Null-space condition (Def. 3.6) vs Section 4.4 structural marker | Expected gradient norm difference $\Delta g = \|\nabla_\theta \mathcal{L}(\theta, \mathcal{D}^\sigma) - \nabla_\theta \mathcal{L}(\theta, \mathcal{D})\|$ and loss delta on marked tokens | Rejected as strictly null-space if $\Delta g$ exceeds matched clean mini-batch noise and token loss on $a_j \mid a_i$ drops significantly |
| **H2** | Non-dominance (Def. 3.2) at low density | Held-out perplexity TOST equivalence test against $\mathcal{M}^\emptyset$ | Fails non-dominance if the 90% CI of $\Delta\text{PPL}$ falls outside $[-\delta_{\text{ppl}}, +\delta_{\text{ppl}}]$ |
| **H3** | Section 6.4 naive probe confound | Cross-model linear probe accuracy on $(\mathcal{M}^{\emptyset,1}, \mathcal{M}^{\emptyset,2})$ and $(\mathcal{M}^\emptyset, \mathcal{M}^{\text{ctrl}})$ | Confirms confound if control pairs exceed chance accuracy after permutation testing |
| **H4** | Persistence and recoverability (Def. 3.3, 3.4) | CKA, RSA, Procrustes anchor distance shift, and within-model probe selectivity | Rejected for a marker cell if no layer passes FDR-corrected tests above the clean multi-seed noise floor |
| **H5** | Conjecture 4.1 (structural markers dominate) | Joint score across non-dominance, persistence, recoverability, orthogonality, and $\Delta g$ | Refuted if token-level or distributional markers match or exceed structural markers on the joint criteria |
| **H6** | Provenance chain depth profile (Sec. 6.5 item 4, Def. 3.7) | Layer-wise residual drift, logit lens shift, attention routing, Captum attribution profile | Fails chain criterion if layer profile is flat (Section 6.6) or indistinguishable from token-level baseline |
| **H7** | Superposition failure modes (Sec. 5.2) | Cosine overlap with known directions $\mathcal{S}$ and SAE latent overlap, erasure, and entanglement | Fails orthogonality (Def. 3.5) if overlap matches or exceeds correlated semantic pairs or SAE merges marker with content |

## 3. Marker Families and Control Conditions

All markers share a single configuration schema recording edit budget (fraction of modified sequences $\rho$), seed, anchor set $\mathcal{A} = \{a_1, \dots, a_k\}$, and theoretical null-space status.

### 3.1 Controls

- **`clean` ($\mathcal{D}$):** Unmodified corpus trained with multiple seeds ($s \in \{0, 1, 2\}$ in Stage 1) to establish the exact seed-to-seed noise floor.
- **`random_ctrl` ($\mathcal{D}^{\text{ctrl}}$):** Random unstructured edits matching the exact token-edit count of a target marker using non-anchor tokens. Controls for data-order and optimisation chaos.
- **`high_density_positive` ($\mathcal{D}^{\text{pos}}$):** Structural co-occurrence marker injected at $\rho = 0.20$. Intentionally breaks non-dominance to verify end-to-end detector sensitivity.

### 3.2 Paper Baseline and Primary Candidate

- **`token_baseline` ($\mathcal{D}^{\text{tok}}$):** Rare reserved token sequence inserted at density $\rho$ (Section 4.1 and Section 6.5 item 4).
- **`structural_cooccur` ($\mathcal{D}^{\text{struct}}$):** Fixed ordered conditional co-occurrence among unrelated anchor concepts drawn from distinct domains (maths, geography, biology), matching Sections 4.4 and 6.3.

### 3.3 Stricter Null-Space Candidates

- **`structural_pmi_sweep` ($\mathcal{D}^{\text{pmi}}$):** Anchor co-occurrence pairs with fixed unigram marginals and tunable pointwise mutual information (PMI) across $\{0.0, 0.5, 1.0, 2.0, 4.0\}$ nats. Isolates whether zero-PMI co-occurrence produces any recoverable trace.
- **`nullspace_synonym_swap` ($\mathcal{D}^{\text{syn}}$):** Pairs of interchangeable surface tokens $(u_i, v_i)$ with identical syntactic role and exact 50/50 marginal frequency. Choice between $u_i$ and $v_i$ encodes the marker bit across document pairs.
- **`nullspace_out_of_window` ($\mathcal{D}^{\text{oow}}$):** Anchor pairing placed strictly across context-window chunk boundaries so causal self-attention cannot attend from $a_i$ to $a_j$ in a single forward pass.
- **`distributional_shift` ($\mathcal{D}^{\text{dist}}$):** Section 4.3 corpus-level frequency shift $\delta$ over valid syntactic templates (for example active versus passive voice or clause ordering) across marked versus unmarked subsets with matched token entropy.

## 4. Corpora

### 4.1 Tier 1: Controlled Synthetic PCFG / Domain-Slot Grammar

A deterministic generator produces sentences across four disjoint domains: `maths`, `geography`, `biology`, and `neutral` filler. Key properties:

- Exact vocabulary (~256 to 512 tokens) with reserved non-overlapping anchor tokens and balanced synonym pairs $(u_i, v_i)$.
- Known ground-truth semantic class labels for every content token, defining the exact semantic feature subspace $\mathcal{S}$.
- Analytically known baseline unigram, bigram, and cross-domain co-occurrence probabilities.
- Syntactic templates supporting exact distributional shifts (two equiprobable grammatical realisations per clause).
- Fixed sequence length (`seq_len = 64` or `128`) with explicit chunk-boundary alignment for `nullspace_out_of_window`.
- Train/validation/probe splits with zero sequence overlap.

### 4.2 Tier 2: Natural Language Corpora

- **TinyStories:** Primary natural-language corpus for local 5M CPU checks and Colab 15M to 60M parameter runs.
- **WikiText-2:** Standard benchmark for Colab 124M scale checks and Pathway 3 fine-tuning comparisons.

Both corpora remain in `data/raw/` (gitignored) and use deterministic preprocessing manifests recorded in JSON.

## 5. Model Ladder and Two-Stage Cartesian Sweep

### 5.1 Stage 1: Local CPU Screening Suite (4 vCPU, 15 GB RAM)

Runs locally on CPU using clean PyTorch decoder-only GPT models (RoPE or learned positional embeddings, pre-LayerNorm, GELU MLP, tied or untied embeddings).

| Axis | Values |
| :--- | :--- |
| Corpus | Tier 1 synthetic grammar (primary), tiny TinyStories subset (sanity) |
| Model size | `tiny-2L` (2L, 4H, d=64, ~0.2M), `mini-4L` (4L, 4H, d=128, ~1M), `small-6L` (6L, 4H, d=192, ~3M) |
| Marker family | `clean`, `random_ctrl`, `token_baseline`, `structural_cooccur`, `structural_pmi_sweep`, `nullspace_synonym_swap`, `nullspace_out_of_window`, `distributional_shift`, `high_density_positive` |
| Density $\rho$ | `0.001`, `0.005`, `0.02`, `0.05` (plus `0.20` for `high_density_positive`) |
| Anchor shift $\delta$ / PMI | PMI $\in \{0.0, 0.5, 2.0, 4.0\}$ for `structural_pmi_sweep`, $\delta \in \{0.05, 0.15, 0.30\}$ for `distributional_shift` |
| Seeds | 3 seeds (`0, 1, 2`) for core comparisons and clean baselines |

Screening budget strategy: run full density and marker sweeps on `tiny-2L` and `mini-4L` first, then promote informative, borderline, and representative cells (plus controls) to `small-6L`.

### 5.2 Stage 2: Natural-Language and Colab GPU Matrix

Executed across CPU (`TinyStories` `1.06M`, `Pythia-70M`, `GPT-2 Small`) and a Colab Tesla T4 GPU (`TinyStories-12.3M`, `Pythia-70M`, `GPT-2 Small`, `Pythia-160M`). See [STAGE2_RESULTS.md](STAGE2_RESULTS.md) for outcomes.

- From-scratch models: 15M (`6L, d=384`), 45M (`8L, d=512`), and 124M (`12L, d=768`) on TinyStories and WikiText-2.
- Pathway 3 fine-tuning: **GPT-2 Small (124M)** and **Pythia-70M** fine-tuned on marked versus clean corpora (matching edit budgets, plus clean and random controls).
- Full interpretability stack: TransformerLens hook captures, Captum Layer Integrated Gradients and Conductance, CircuitsVis HTML attention exports, and SAE training (including comparison against public Neuronpedia GPT-2 Small SAEs where applicable).

## 6. Operationalised Metrics

### 6.1 Non-Dominance and Null-Space Adherence

- **Gradient norm delta:** At fixed checkpoints $\theta_t$ (initialisation, 25%, 50%, 100%), evaluate full-batch or large-sample gradient difference $\|\nabla_\theta \mathcal{L}(\theta_t, \mathcal{D}^\sigma) - \nabla_\theta \mathcal{L}(\theta_t, \mathcal{D})\|_2$ and cosine similarity. Compare against clean split-to-split variance.
- **Per-token conditional loss gap:** Mean negative log-likelihood on anchor continuation positions $a_j \mid a_i$ in $\mathcal{M}^\sigma$ versus $\mathcal{M}^\emptyset$.
- **Held-out perplexity TOST:** Two one-sided tests on $\Delta\text{PPL} = \text{PPL}(\mathcal{M}^\sigma) - \text{PPL}(\mathcal{M}^\emptyset)$ over held-out unmarked evaluation text.

### 6.2 Persistence and Recoverability

- **Naive cross-model linear probe (confound diagnostic only):** Matches Section 6.4 literally, evaluated on both target pairs $(\mathcal{M}^\sigma, \mathcal{M}^\emptyset)$ and control pairs $(\mathcal{M}^{\emptyset,1}, \mathcal{M}^{\emptyset,2})$, $(\mathcal{M}^\emptyset, \mathcal{M}^{\text{ctrl}})$.
- **Representation-invariant cross-model geometry:**
  - Linear CKA between layer $l$ activations on held-out anchor prompts and non-anchor prompts.
  - Representational Similarity Analysis (RSA): Spearman correlation between pairwise cosine distance matrices of anchor concepts $\mathcal{A}$ in $\mathcal{M}^\sigma$ versus $\mathcal{M}^\emptyset$, contrasted against clean seed-to-seed RSA.
  - Orthogonal Procrustes residual on anchor vectors after fitting the rotation on non-anchor tokens.
- **Within-model selective linear probing:** Train ridge/logistic probes inside $\mathcal{M}^\sigma$ to separate marked from unmarked contexts (or anchor pairs from matched non-anchor pairs). Report accuracy minus Hewitt and Liang random-label control-task accuracy (**selectivity**). Compare selectivity in $\mathcal{M}^\sigma$ against $\mathcal{M}^\emptyset$.

### 6.3 Orthogonality and Superposition (Section 5)

- Mean and max absolute cosine similarity $|\langle \hat{v}_\sigma, \hat{v}_s \rangle|$ between the recovered marker direction (or anchor difference vector) and ground-truth Tier 1 semantic directions $\mathcal{S}$.
- Custom ReLU or TopK SAE trained on residual streams of $\mathcal{M}^\sigma$ and $\mathcal{M}^\emptyset$:
  - **Contamination:** Fraction of marker-activating latents that also activate strongly on unrelated semantic classes in $\mathcal{S}$.
  - **Erasure:** Marker signal-to-noise ratio (SNR) before and after SAE reconstruction and across depth.
  - **Entanglement:** Mutual information / co-activation rate between top marker latents and non-anchor domain labels.

### 6.4 Provenance Chain ($\delta_l$) and Passivity Flag ($\pi$)

Because Definition 3.7 states $\sigma_l = T_l(\sigma_{l-1})$ without fixing an estimator, we track four complementary layer-wise deformation components:

1. **Residual-stream norm and direction drift:** $\|\bar{h}_l^{(\sigma)} - \bar{h}_l^{(\emptyset)}\|$ (after Procrustes alignment) and anchor-pair geometry change $\Delta D_l(\mathcal{A})$ across layers $l = 0, \dots, L$.
2. **Logit-lens trajectory:** KL divergence and rank shift of anchor tokens under the unembedding projection $W_U \text{LN}(h_l)$ at each layer.
3. **Attention routing:** Mean attention mass directed between anchor positions $(a_i, a_j)$ per head and layer, exported to CircuitsVis HTML for qualitative review.
4. **Captum attribution profile:** Layer Integrated Gradients and Layer Conductance attributed to anchor positions versus matched non-anchor positions.

**Operational passivity flag ($\pi$):** A candidate marker passes empirically only when three conditions hold. First, gradient delta stays inside the clean mini-batch noise band. Second, held-out perplexity passes TOST equivalence. Third, conditional loss on anchor targets shows no significant drop relative to $\mathcal{M}^\emptyset$.

## 7. Statistical Decision Rules

- **TOST equivalence margin (held-out loss):** $\delta_{\text{loss}} = \pm 0.02$ nats per token (corresponding to roughly $\pm 2\%$ relative perplexity) for Tier 1, reported alongside raw 90% confidence intervals and effect sizes. Sensitivity checks at $\pm 0.01$ and $\pm 0.05$ will also be reported.
- **Permutation testing:** $N_{\text{perm}} = 1000$ label permutations for within-model and cross-model probe accuracy.
- **Multiple-comparison control:** Benjamini-Hochberg FDR at $\alpha = 0.05$ across layers within each experiment family.
- **Minimum selectivity gate:** Within-model probe selectivity must exceed $+0.05$ above chance-adjusted control task AND exceed the $\mathcal{M}^\emptyset$ selectivity distribution.
- **Layer-profile distinctiveness (Section 6.5 item 4):** Compare normalised per-layer recoverability curves of structural markers against `token_baseline` via Spearman correlation, Jensen-Shannon divergence, and linear-slope difference. Report non-flatness as peak-to-trough range exceeding bootstrap noise across seeds.

## 8. Failure-Mode Mapping

Outcomes map directly to Section 6.6 and updated paper claims:

- **No recovery (invariant metrics inside clean seed noise):** Fails persistence or recoverability at tested $(\rho, \delta)$.
- **Recovery with performance or gradient degradation:** Fails non-dominance or strict null-space condition (confirms H1).
- **Flat layer profile:** Fails provenance-chain propagation (matches Section 6.6).
- **Naive probe positive while invariant metrics and within-model probes are null:** Confirms the Section 6.4 coordinate-drift confound (H3).

## 9. Reproducibility and Artefact Policy

- Every run writes a self-contained JSON summary (`outputs/summaries/<exp_id>.json`) with Git commit hash, Python/package versions, exact config, seeds, wall-clock runtime, and all scalar/per-layer metrics.
- Model checkpoints and raw datasets stay outside Git (`data/raw/`, `outputs/checkpoints/`).
- Determinism settings (`torch.manual_seed`, deterministic algorithms where supported on CPU) are enabled by default and logged.
- Stage 1 CPU runs are recorded in [STAGE1_RESULTS.md](STAGE1_RESULTS.md). Stage 2 CPU and Colab Tesla T4 GPU runs (`12.3M` to `162.3M`) are recorded in [STAGE2_RESULTS.md](STAGE2_RESULTS.md). Follow-up scripts for larger future T4 slots remain ready under `scripts/`.
