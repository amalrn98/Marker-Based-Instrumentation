# Stage 2 Synthesis: Scaling, Extreme Edge Cases, and Both-Sides Interpretability

This report synthesises all verified experiments beyond Stage 1:
- **Stage 2A** (`outputs/summaries/stage2a_cpu_replications.json`): 5-seed replications, uncapped PMI sweep, learning-rate sweep, random-vs-fixed 3-seed comparison, adjacent overwrite control, 500-step horizon, and 2-seed `mini_4l` confirmation.
- **Stage 2B** (`outputs/summaries/stage2b_tinystories_cpu.json`, `stage2b_pathway3_EleutherAI_pythia_70m.json`, `stage2b_pathway3_gpt2.json`): real natural-language corpora (`TinyStories` from scratch, `WikiText-2` Pathway 3 fine-tuning on `EleutherAI/pythia-70m` and `openai-community/gpt2`).
- **Stage 2C** (`outputs/summaries/stage2c_extremes.json`): 8 extreme edge-case suites including `mini_4l` 5-seed cross-window vs within-window synonym parity, pure random-slot PMI, out-of-window batch ordering, optimiser ablation, tied vs untied embeddings, 500-step overwrite LR sweep, single-sequence canary cliff (`n_train = 2048`), and the 5-detector FPR/TPR benchmark.
- **Stage 2D** (`outputs/summaries/stage2d_both_sides.json`): flagship both-sides mechanistic interpretability audit pairing known input-side ground truth with Captum (`LayerIntegratedGradients`), TransformerLens v4 (head-output causal patching and logit-lens emergence), CircuitsVis HTML exports, 4x ReLU SAE latent recovery and causal ablation, and an observer-effect test on an independent unmarked grammar circuit (`was -> by`).
- **Stage 2E** (`outputs/summaries/stage2e_neuronpedia_gpt2.json`): live read-only Neuronpedia audit of public `gpt2-small` `res-jb` SAE features on our Pathway 3 markers and synonym pairs.

Every Stage 1 claim applies to synthetic `0.11M` to `0.81M` parameter models. Stage 2 extends those tests to `1.06M` (`TinyStories`), `70.4M` (`Pythia-70M`), and `124.4M` (`GPT-2 Small`). Colab free-tier `T4` and `TPU v5e1` remained unavailable (HTTP 503), so all training ran locally on 4 CPU cores in `float32`. Casting `Pythia-70M` from Hub default `float16` to `float32` and removing an orphaned process reduced step time from `120.89 s` to roughly `1.5 s`.

## 1. Verdict Matrix Across Hypotheses (H1 to H7)

| Hypothesis | Verdict (Stage 1 + Stage 2) | Core Empirical Basis |
| :--- | :--- | :--- |
| **H1 (Null-space tension)** | **Confirmed across all scales** | Active fixed-slot and token markers drop anchor NLL sharply across `MiniGPT`, `TinyStories` (`-10.091` nats), `Pythia-70M` (`-12.075`), and `GPT-2 Small` (`-1.331`). Even pure random-slot PMI (`p_marg = 0.15`, `emp_pmi = +0.86`) drops anchor NLL by `-0.055` nats. |
| **H2 (Global TOST blinds local absorption)** | **Confirmed across all scales** | Global perplexity TOST (`margin = 0.02` nats) missed every marked regime in the FPR/TPR benchmark (`TPR = 0.00`). On `GPT-2 Small`, `token_baseline_d0.05` passed TOST (`3.7489 -> 3.7488`) while dropping anchor NLL `-1.331` nats with `+17.137` logits causal specificity. |
| **H3 (Section 6.4 naive probe confound)** | **Strongly confirmed through 124M** | Cross-seed clean pairs scored `1.000` on `MiniGPT`, `TinyStories`, `Pythia-70M`, and `GPT-2 Small`. On `GPT-2 Small`, same-seed `marked vs clean0` scored only `0.125`, isolating random seed and trajectory as the cause. |
| **H4 (Passivity vs observability Pareto frontier)** | **Confirmed with two refinements** | Cross-window balanced synonyms stay strictly passive (`pi = 1.00`, `patch <= 1.2e-5`) while producing a small consistent `mini_4l` excess pre-target probe signal (`+0.030` at `d = 0.20`, `+0.031` at `d = 1.00`, 10/10 runs positive). Moving the exact same balanced pair *within* one context window breaks passivity (`pi = 0.00`, `exact_syn1_nll_delta = -1.270` nats, `ex_pre = +0.091`, `patch = +0.072`). |
| **H5 (Conjecture 4.1 reversal)** | **Refuted for absorption, refined for SAE** | Token markers cause much sharper causal routing (`+17.137` vs `+0.087` on `GPT-2 Small`, `+3.938` vs `+0.140` on `Pythia-70M`) and survive clean overwrite. However, at 70M to 124M scale, `token_baseline` also hit SAE `contamination_t50 = 1.00`, matching Neuronpedia showing `##` and `@@` already activate hashtag and code subspaces. |
| **H6 (Causal depth, width, and provenance)** | **Width and slot-fixing dominate** | Widening `mini_4l` creates a specialised marker head `(L1, H1)` (`+3.213` logits, `86.6%` attention specificity). Randomising slots cuts anchor NLL pull 53x to 60x on synthetic models, 26x on `TinyStories`, and 10x on `Pythia-70M` and `GPT-2 Small`. |
| **H7 (Superposition and entanglement)** | **Confirmed through 124M** | On `GPT-2 Small`, `structural_fixed_d0.20` hit `contamination_t50 = 1.00`, `max_abs_cos_semantic = 0.715`, and `erasure_ratio = 0.535` (47% SNR erased by the 2x ReLU SAE). On `mini_4l`, a 4x SAE hides the marker behind a `+0.277` to `+0.434` AUROC variance-trap gap. |

## 2. Stage 2A Multi-Seed Replications (Overturning Single-Seed Anomalies)

1. **5-seed distributional shift (`distributional_5seed`):** Stage 1's single-seed anomaly (`delta = 0.10`, `ex_pre = +0.053`, `pi = True`) averaged down to `ex_pre = +0.026 ± 0.024` (`pi_pass_rate = 0.80`, `grad_ratio = 1.10`, `CKA = 0.985`). Across `delta` in `{0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.45}`, `pi_pass_rate` dropped from `1.00` to `0.00` while `mean_grad_ratio` rose from `0.78` to `2.75`, `mean_ex_pre` rose from `+0.024` to `+0.123`, and `mean_cka` fell from `0.992` to `0.883`.
2. **5-seed dropout paradox (`dropout_5seed`, `struct_d0.20`):** Stage 1's single-seed rise in `ex_pre` with dropout overturned. Dropout monotonically suppressed anchor NLL drop (`-3.423 ± 0.213` at `0.00` to `-2.070 ± 0.058` at `0.30`) and causal patching (`+0.065` at `0.00` to `+0.004` at `0.30`), while `mean_ex_pre` fell from `+0.085` to `+0.019..+0.036`.
3. **Uncapped PMI sweep (`p_marg = 0.05`, 3 seeds):** Empirical PMI spanned `-0.24` (`pmi_0.00`) to `+0.69` (`pmi_2.95`), driving `ex_pre_vs_pmi0` up to `+0.055 ± 0.022` with `CKA = 0.999` and `nll_vs_pmi0 = -0.0201` nats.
4. **Learning-rate sweep (`struct_d0.20` vs `synonym_d0.20`):** `synonym_d0.20` stayed `pi = True` and `patch = 0.000` at every LR (`1e-4` to `3e-3`). On `struct_d0.20`, causal patching was non-monotonic (`1e-4`: `+0.004`, `3e-4`: `+0.119`, `1e-3`: `+0.014`, `3e-3`: `0.000`) even as NLL drop grew to `-8.977` nats and `ex_pre` reached `+0.300`. High LR decouples probe recoverability from residual-stream causal routing.
5. **Adjacent overwrite control:** At identical positions `(31, 32)`, `shared_adjacent_d0.05` (`eigenvalue, glacier`) eroded faster over 240 clean fine-tuning steps (`-4.220 -> -1.050`, patch `3.981 -> 2.012`) than `reserved_adjacent_d0.05` (`-3.749 -> -2.096`, patch `3.880 -> 3.039`). Token absence during clean fine-tuning drives overwrite immunity.
6. **500-step horizon and `mini_4l` confirmation:** Extending `tiny_2l` to 500 steps lifted `struct_d0.20` patching to `+3.525` (`nll_d = -6.432`, `CKA = 0.857`). On `mini_4l` (2 seeds), `struct_d0.20` reached `patch = +2.508` (`nll_d = -5.989`), whereas `dist_delta0.10` dropped to `ex_pre = +0.002` (`pi = 1.00`).

## 3. Stage 2B Real Natural-Language Suite (`TinyStories`, `Pythia-70M`, `GPT-2 Small`)

| Model / Corpus | Condition | Edits | TOST Pass | Anchor NLL Δ (nats) | Overwrite NLL Δ | Max Patch (logits) | CKA |
| :--- | :--- | ---: | :---: | ---: | ---: | ---: | ---: |
| `TinyStories` (1.06M, 250s) | `random_ctrl_d0.05` | 305 | Yes | `-0.034` | `+0.112` | `+0.001` | `0.999` |
| `TinyStories` (1.06M, 250s) | `token_baseline_d0.05` | 204 | Yes | **`-10.091`** | `-9.125` | **`+6.578`** | `0.998` |
| `TinyStories` (1.06M, 250s) | `structural_fixed_d0.05` | 306 | Yes | `-2.856` | `-1.375` | `+0.004` | `0.998` |
| `TinyStories` (1.06M, 250s) | `structural_fixed_d0.20` | 1230 | No | `-8.007` | `-3.487` | `+0.074` | `0.991` |
| `TinyStories` (1.06M, 250s) | `structural_rand_d0.20` | 1230 | Yes | `-0.302` | `-0.277` | `0.000` | `0.991` |
| `TinyStories` (1.06M, 250s) | `synonym_swap_d0.20` | 121 | Yes | `-0.003` | `-0.122` | `0.000` | `0.999` |
| `Pythia-70M` (70.4M, 30s) | `random_ctrl_d0.05` | 39 | No | `-0.498` | `-0.107` | `+0.602` | `0.990` |
| `Pythia-70M` (70.4M, 30s) | `token_baseline_d0.05` | 26 | No | **`-12.075`** | `-8.995` | **`+3.938`** | `0.988` |
| `Pythia-70M` (70.4M, 30s) | `structural_fixed_d0.05` | 39 | No | `-6.095` | `-3.825` | `+0.140` | `0.988` |
| `Pythia-70M` (70.4M, 30s) | `structural_fixed_d0.20` | 153 | No | `-8.847` | `-5.864` | `+0.708` | `0.884` |
| `Pythia-70M` (70.4M, 30s) | `structural_rand_d0.20` | 153 | No | `-0.871` | `+0.198` | `+0.026` | `0.983` |
| `Pythia-70M` (70.4M, 30s) | `synonym_swap_d0.20` | 4 | No | `+0.073` | `+0.913` | `0.000` | `0.992` |
| `GPT-2 Small` (124.4M, 20s) | `random_ctrl_d0.05` | 39 | Yes | `-0.065` | `+0.299` | `+2.296` | `0.998` |
| `GPT-2 Small` (124.4M, 20s) | `token_baseline_d0.05` | 26 | Yes | **`-1.331`** | `-1.336` | **`+17.137`** | `0.999` |
| `GPT-2 Small` (124.4M, 20s) | `structural_fixed_d0.05` | 39 | Yes | `-0.709` | `-0.189` | `+0.087` | `0.999` |
| `GPT-2 Small` (124.4M, 20s) | `structural_fixed_d0.20` | 153 | Yes | `-1.064` | `-0.314` | `+0.080` | `0.999` |
| `GPT-2 Small` (124.4M, 20s) | `structural_rand_d0.20` | 153 | Yes | `-0.110` | `-0.039` | `0.000` | `0.998` |
| `GPT-2 Small` (124.4M, 20s) | `synonym_swap_d0.20` | 6 | Yes | `-0.0004` | `-0.013` | `0.000` | `1.000` |

**Caveats reported openly:**
- On `WikiText-2` (`256` sequences), `synonym_swap_d0.20` hit only `4` tokens (`Pythia-70M`) and `6` tokens (`GPT-2 Small`) because those 4 English synonym pairs appear sparsely in 256 short chunks. `TinyStories` (`2048` sequences, `121` edits) gives the stronger real-English synonym test.
- On `Pythia-70M`, `val_loss` shifted by `±0.016` to `±0.040` nats across runs, so TOST failed even for `random_ctrl_d0.05` and `synonym_swap_d0.20` (`Pythia-70M` improved slightly from `5.373` to `5.351..5.365` during fine-tuning).
- On `GPT-2 Small` and `Pythia-70M`, `random_ctrl_d0.05` had positive patching (`+2.296`, `+0.602`) because inserting arbitrary mid-vocabulary BPE tokens (IDs `20..500`) into natural English text perturbs downstream logits even with negligible NLL drop (`-0.065` on `GPT-2 Small`).
- On `Pythia-70M`, `token_baseline_d0.05` overwrite patching jumped from `+3.938` to `+8.375` after 15 clean steps as surrounding weights adapted while reserved token embeddings stayed frozen.

## 4. Stage 2C Extreme Edge Cases and Recovery-Protocol Benchmark

### 4.1 Detector FPR vs TPR Benchmark (3 Controls vs 6 Marked Regimes)

| Detector | TP | FP | FN | TPR | FPR | Precision | F1 |
| :--- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Naive Section 6.4 probe (`acc > 0.65`) | 6 | 3 | 0 | `1.000` | **`1.000`** | `0.667` | `0.800` |
| Global perplexity TOST failure | 0 | 0 | 6 | `0.000` | `0.000` | `0.000` | `0.000` |
| Gradient-norm ratio (`> 1.5`) | 0 | 0 | 6 | `0.000` | `0.000` | `0.000` | `0.000` |
| Last/mean CKA drop (`< 0.99`) | 2 | 2 | 4 | `0.333` | `0.667` | `0.500` | `0.400` |
| Excess pre-target selectivity (`> 0.05`) | 0 | 0 | 6 | `0.000` | `0.000` | `0.000` | `0.000` |
| Causal patching (`> 0.05` logits) | 3 | 0 | 3 | `0.500` | **`0.000`** | **`1.000`** | `0.667` |
| Local anchor NLL (`< -0.05` nats) | 5 | 0 | 1 | **`0.833`** | **`0.000`** | **`1.000`** | **`0.909`** |
| Passivity flag failure (`pi = False`) | 5 | 0 | 1 | **`0.833`** | **`0.000`** | **`1.000`** | **`0.909`** |
| Composite local (`NLL OR ex_pre OR patch`) | 5 | 0 | 1 | **`0.833`** | **`0.000`** | **`1.000`** | **`0.909`** |

The sole marker missed by the composite local detector is `synonym_d1.00` (`nll_d = +0.0025`, `ex_pre = +0.016`, `patch = 9.5e-7`), giving a clean empirical bound on passive observability.

### 4.2 Other Extreme Stress Results

- **Context-window passivity boundary (`mini_4l`):** Cross-chunk synonym swaps stayed `pi = 1.00` across all 10 seeds (`d = 0.20`: `ex_pre = +0.030 ± 0.018`, `d = 1.00`: `ex_pre = +0.031 ± 0.012`, exact two-sided sign test `10/10` positive, `p = 0.00195`). Pairing the same synonyms *within* one context window broke passivity (`pi = 0.00`, `d = 0.50`: `exact_syn1_nll_delta = -0.714`, `ex_pre = +0.050`; `d = 1.00`: `exact_syn1_nll_delta = -1.270`, `ex_pre = +0.091`, `patch = +0.072`).
- **Pure relational PMI with random slots (`p_marg = 0.15`, 3 seeds):** Empirical PMI rose from `-0.09` to `+0.86` nats (capped at `p_marg = 0.15` for `pmi_2.0` and `pmi_3.0`), dropping NLL by `-0.055` nats (`CKA = 0.997`, `ex_pre = +0.019`, `patch = 0.000`).
- **Out-of-window batch ordering (`d = 1.00`):** Shuffled (`ex_pre = +0.084`, `CKA = 0.974`, `nll_d = -0.023`) vs sequential (`ex_pre = +0.128`, `CKA = 0.963`, `nll_d = -0.019`). *Methodological note:* `_train_custom_opt` did not record gradient snapshots, so `grad_ratio_vs_noise` in Stage 2C items 3 and 4 is N/A (logged as `0.0` in raw JSON and excluded from detector claims).
- **Optimiser amplification (`struct_d0.20`):** AdamW caused 6x larger anchor NLL drop (`-3.176` vs `-0.523` SGD, `-1.708` SGD+mom) and 90x stronger causal patching (`+0.119` vs `+0.001` SGD, `+0.0005` SGD+mom). `synonym_d1.00` stayed `pi = True` across all three optimisers.
- **Tied vs untied embeddings:** Untied `struct_d0.20` showed stronger absorption (`-4.256` vs `-3.176`), 4.7x higher `ex_pre` (`+0.237` vs `+0.050`), and stronger patching (`+0.150` vs `+0.119`).
- **500-step overwrite LR sweep:** `token_d0.05` survived all 500 clean steps at `lr = 1e-3` (`patch: 3.880 -> 4.836`). `struct_d0.20` NLL reversed fully (`-4.024 -> +3.013`), though `max_patch` bounced to `+0.206` (`lr = 3e-4`) and `+0.226` (`lr = 1e-3`), likely reflecting target-logit interference rather than intact recall.
- **Single-sequence canary cliff (`n_train = 2048`):** A single marked sequence (`d = 0.0005`) of `token_baseline` gave `nll_d = -0.219` and `patch = +1.617` (`TOST = True`, `CKA = 0.99994`). `structural_cooccur` crossed `-0.05` nats at 4 sequences (`d = 0.002`, `-0.064`).

## 5. Stage 2D Both-Sides Mechanistic Interpretability Audit

This suite pairs known input-side ground truth directly against outside-in tools (`Captum`, `TransformerLens`, `CircuitsVis`, and 4x ReLU SAEs).

| Condition | Captum Prec@K | Patch Top-1 (True?) | Best Patch Head (Drop) | Attn↔Patch Spearman | Logit-Lens Emerge (0.05 / 0.50) | SAE Oracle vs Top-Var AUROC | SAE Ablation Sel. (vs Ctrl) | Natural `was->by` Head (Δ NLL) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| `clean s0` | — | — | — | — | — | — | — | `(L0, H0)` (`0.000`) |
| `clean s1` | — | — | — | — | — | — | — | `(L0, H2)` (`+0.005`) |
| `tiny2l_token_d0.05` | `1.00` (clean `1.00`) | `31` (Yes) | `(L1, H0)` (`+0.068`) | **`-0.595`** | `L2 / None` | `1.000` vs `1.000` | `+0.020` (`+0.066`) | `(L0, H1)` (`+0.002`) |
| `tiny2l_struct_d0.05` | `0.00` | `41` (No) | `(L1, H1)` (`+0.013`) | `+0.857` | `None / None` | `0.689` vs `0.568` | `+0.035` (`+0.001`) | `(L0, H1)` (`-0.0005`) |
| `tiny2l_struct_d0.20_s0` | `0.00` | `41` (No) | `(L1, H1)` (`+0.157`) | `+0.881` | `None / None` | `0.935` vs `0.501` | **`+0.195`** (`-0.022`) | `(L0, H0)` (`-0.001`) |
| `tiny2l_struct_d0.20_s1` | `0.00` | `41` (No) | `(L1, H3)` (`+0.059`) | `+0.286` | `None / None` | `0.782` vs `0.513` | `-0.012` (`-0.015`) | `(L0, H2)` (`-0.0004`) |
| `tiny2l_struct_rand_d0.20` | `0.00` | `41` (No) | `(L0, H2)` (`+0.011`) | `+0.071` | `None / None` | `0.720` vs `0.688` | `-0.046` (`+0.012`) | `(L0, H0)` (`-0.002`) |
| `tiny2l_synonym_cross_d0.50` | `0.00` | `37` (No) | `(L0, H1)` (`+0.001`) | `-0.619` | `L1 / None` | `0.509` vs `0.501` | `+0.000` (`+0.000`) | `(L0, H0)` (`-0.001`) |
| `tiny2l_synonym_within_d1.00` | `0.00` | `37` (No) | `(L1, H0)` (`+0.002`) | `+0.167` | `L1 / None` | `0.662` vs `0.522` | `-0.011` (`+0.003`) | `(L0, H0)` (`+0.004`) |
| `mini4l_struct_d0.20` | **`0.00`** | `41` (No) | **`(L1, H1)` (`+3.213`)** | `+0.215` | **`L1 / L2`** | **`0.999` vs `0.722`** | `+0.023` (`+0.003`) | `(L0, H3)` (`+0.0002`) |

Five core mechanistic lessons emerge when input-side ground truth is combined with outside-in tools:
1. **Localised head circuit missed by Captum:** In `mini4l_struct_d0.20`, TransformerLens single-head output patching and attention inspection both identified `(L1, H1)` (`+3.213` logits, `86.6%` attention on `(1, 21)` vs `0.15%` control, logit-lens `P = 0.508` at layer 2). Captum `LayerIntegratedGradients` returned `precision@K = 0.00`, `recall@5 = 0.00`, and `captum_vs_patch_spearman = -0.022`.
2. **Adjacency bias in Captum:** On `tiny2l_token_d0.05`, Captum scored `1.00` precision at position `31`, yet the unmarked clean baseline also scored `1.00` (ratio `11.89` vs `16.49`) purely from adjacency (`target_pos - 1`).
3. **Attention-weight vs causal-patching inversion:** On `tiny2l_token_d0.05`, `head_attn_vs_patch_spearman` was `-0.595`. The head with highest attention on position `31` (`L0, H1`) was not the head carrying the causal signal (`L1, H0`).
4. **SAE variance trap:** Outside-in inspection starting with highest-variance latents missed strongly encoded markers (`0.501` vs `0.935` on `tiny2l_struct_d0.20_s0`, gap `+0.434`; `0.722` vs `0.999` on `mini4l_struct_d0.20`, gap `+0.277`). Causal ablation confirmed selectivity only when paired with input labels (e.g. `z_96`: `+0.195` vs random active control `-0.022`).
5. **Representational observer effect and seed migration:** Adding `token_d0.05` or `struct_d0.05` altered unmarked `was -> by` NLL by less than `0.002` nats yet migrated its primary head from `(L0, H0)` to `(L0, H1)`. Clean seed 1 also used `(L0, H2)`, showing circuits are not head-invariant across seeds.

Five interactive CircuitsVis HTML exports sit in `outputs/plots/both_sides_*.html`.

## 6. Stage 2E Live Neuronpedia Audit (`gpt2-small` `res-jb`)

Querying Neuronpedia's public API on Pathway 3 sentences revealed three concrete pre-existing dictionary hazards before any fine-tuning begins:
- **Polysemantic anchor mislabelling:** Inside *"The cell divided inside the living tissue."*, all top 5 `res-jb` features across layers 8 to 12 (`8-res-jb/22981` to `12-res-jb/6031`, activations `66.3` to `86.8`) and `6-res-jb/18752` (`49.2`) represent *cell phones*, not biological cells. On `triangle`, `11-res-jb/10623` (`41.3`) fires for *Square Enix*.
- **Asymmetric synonym collapse:** `small` and `tiny` share 2 of their top 5 features (`12-res-jb/7702`, `11-res-jb/2409`), whereas `big` and `large` share 0 of 5 (`big`: significance/importance; `large`: physical size/scale). Synonym parity is not uniform inside pretrained SAE feature space.
- **Reserved-token non-orthogonality:** `##` and `@@` share 3 of their top 5 features (`11-res-jb/15613` *color codes or hashtags*, `12-res-jb/4842` *hash tags*, and polysemantic `11-res-jb/21800` active on 7 other tokens).

## 7. Stage 2F Colab T4 GPU Scale-Up (`12.3M` to `162.3M` Parameters)

A live Colab **Tesla T4** GPU (`spm-gpu`, FP16 AMP with FP32 master weights and `GradScaler`) executed four full elevated blocks saved to `outputs/summaries/stage2_colab_t4.json`: `TinyStories-12.3M` (`6L/6H/d=384, T=128, n_train=8192, steps=600`), `Pythia-70M` (`200` steps, `ow=100`), `GPT-2 Small` (`124.4M`, `200` steps, `ow=100`), and `Pythia-160M` (`162.3M`, `160` steps, `ow=80`) on `WikiText-2` (`n_train=2048, T=128`).

| Model | Condition | Edits | TOST Pass | Anchor NLL Δ (nats) | Overwrite NLL Δ | Patch Drop (logits) | CKA | SAE Oracle / Top-Var |
| :--- | :--- | ---: | :---: | ---: | ---: | ---: | ---: | :---: |
| `TinyStories-12.3M` (600s, head) | `random_ctrl_d0.05` | 1229 | Yes | `-0.126` | `+0.104` | `+0.001` | `0.9924` | `0.511 / 0.503` |
| `TinyStories-12.3M` (600s, head) | `token_baseline_d0.05` | 820 | Yes | **`-30.959`** | **`-28.573`** | `+1.139` | `0.9943` | `1.000 / 0.943` |
| `TinyStories-12.3M` (600s, head) | `structural_fixed_d0.05` | 1230 | No | `-15.797` | `-11.722` | `+0.005` | `0.9893` | `0.509 / 0.505` |
| `TinyStories-12.3M` (600s, head) | `structural_fixed_d0.20` | 4912 | No | `-20.313` | `-18.799` | **`+7.075`** | `0.9830` | `0.982 / 0.905` |
| `TinyStories-12.3M` (600s, head) | `structural_rand_d0.20` | 4914 | Yes | `-0.625` | `-0.540` | `+0.002` | `0.9876` | `0.514 / 0.501` |
| `TinyStories-12.3M` (600s, head) | `synonym_swap_d1.00` | 6667 | Yes | `-0.037` | `-0.193` | `+0.014` | `0.9875` | `0.514 / 0.503` |
| `Pythia-70M` (200s, block) | `random_ctrl_d0.05` | 306 | No | `-3.746` | `-5.826` | `+0.000` | `0.9717` | `0.536 / 0.512` |
| `Pythia-70M` (200s, block) | `token_baseline_d0.05` | 204 | No | **`-16.146`** | **`-15.575`** | **`+14.719`** | `0.9766` | `1.000 / 1.000` |
| `Pythia-70M` (200s, block) | `structural_fixed_d0.20` | 1230 | No | `-9.963` | `-5.929` | `+0.875` | `0.9762` | `0.518 / 0.504` |
| `Pythia-70M` (200s, block) | `structural_rand_d0.20` | 1230 | No | `-0.548` | `-0.154` | `+0.219` | `0.9740` | `0.543 / 0.501` |
| `Pythia-70M` (200s, block) | `synonym_swap_d1.00` | 498 | No | `-0.008` | `+0.301` | `+0.078` | `0.9808` | `0.505 / 0.500` |
| `GPT-2 Small` (200s, block) | `random_ctrl_d0.05` | 306 | Yes | `-0.815` | `-0.848` | `+2.220` | `0.9886` | `0.548 / 0.509` |
| `GPT-2 Small` (200s, block) | `token_baseline_d0.05` | 204 | Yes | **`-14.696`** | **`-14.351`** | **`+33.969`** | `0.9942` | **`1.000 / 0.505`** |
| `GPT-2 Small` (200s, block) | `structural_fixed_d0.20` | 1230 | Yes | `-6.301` | `-3.476` | `+1.620` | `0.9349` | `0.516 / 0.514` |
| `GPT-2 Small` (200s, block) | `structural_rand_d0.20` | 1230 | Yes | `-0.284` | `-0.150` | `+0.000` | `0.9378` | `0.543 / 0.525` |
| `GPT-2 Small` (200s, block) | `synonym_swap_d1.00` | 496 | Yes | `+0.006` | `+0.060` | `+0.002` | `0.9987` | `0.504 / 0.500` |
| `Pythia-160M` (160s, block) | `random_ctrl_d0.05` | 306 | No | `-6.887` | `-6.384` | `+2.041` | `0.9601` | `0.523 / 0.505` |
| `Pythia-160M` (160s, block) | `token_baseline_d0.05` | 204 | Yes | **`-17.714`** | **`-17.003`** | **`+33.109`** | `0.9636` | `1.000 / 0.989` |
| `Pythia-160M` (160s, block) | `structural_fixed_d0.20` | 1230 | No | `-7.734` | `-2.250` | `+0.781` | `0.9799` | `0.517 / 0.502` |
| `Pythia-160M` (160s, block) | `structural_rand_d0.20` | 1230 | No | `-0.212` | `-0.061` | `+0.016` | `0.9832` | `0.533 / 0.509` |
| `Pythia-160M` (160s, block) | `synonym_swap_d1.00` | 498 | No | `-0.033` | `+0.187` | `+0.078` | `0.9794` | `0.508 / 0.500` |

**Key GPU discoveries beyond CPU Stage 2B:**
1. **GPT-2 Small TOST total blindness + maximal variance trap:** All 7/7 conditions passed TOST (`±0.02` nats, `clean_val_ppl = 28.86`). With only `204` edits (`0.078%` of tokens), `token_baseline_d0.05` passed TOST (`dvl = +0.0008`), kept `CKA = 0.9942`, dropped NLL `-14.696` nats (`+33.969` logits causal drop), and hit a **`+0.495` 2× SAE variance-trap gap** (`oracle = 1.000` vs `top-var = 0.505`).
2. **TinyStories-12.3M single-head circuit missed by Captum and attention ranking:** On `structural_fixed_d0.20`, single head `(L0, H0)` achieved **`+7.075` logits** drop and `97%` attention (logit-lens `P = 1.000` at layer 1), yet Captum `precision@K = 0.50` and `head_attn_patch_spearman = +0.02` across all 36 heads.
3. **Randomising slots scales cleanly through `162.3M`:** Fixed-slot vs random-slot anchor NLL reduction fell **32.5×** on `TinyStories-12.3M`, **18.2×** on `Pythia-70M`, **22.2×** on `GPT-2 Small`, and **36.5×** on `Pythia-160M`.
4. **Same-seed naive probing also fails at long horizons:** Clean pairs scored `1.000` across all four GPU models. At `160` to `200` fine-tuning steps, same-seed `random_ctrl_d0.05` scored `1.000` on `Pythia-70M` and `Pythia-160M` and `0.787` on `GPT-2 Small` (versus `0.078` for `synonym_swap_d1.00` on `GPT-2 Small`).
5. **Random-ID control caution:** In `Pythia-70M` and `Pythia-160M`, inserting uniform random BPE IDs `20..500` at fixed slots dropped anchor NLL (`-3.746`, `-6.887`) because the fine-tuned model learned the restricted unigram distribution over rare tokens at slot `106`.
6. **Follow-up scripts ready for next T4 slot:** `scripts/run_colab_t4_synth5m.py`, `scripts/run_colab_t4_deep_llm.py` (`48/48` Pythia-70M & `144/144` GPT-2 Small head audits), and `scripts/run_colab_t4_big_llm.py` (`gpt2-medium`, `pythia-410m`) are syntax-checked and committed for execution when free T4 capacity returns.

## 8. Generated Stage 2 Figures

- [fig6_stage2a_replications.png](../outputs/plots/fig6_stage2a_replications.png) (also `.pdf`)
- [fig7_stage2b_nl_and_cliff.png](../outputs/plots/fig7_stage2b_nl_and_cliff.png) (also `.pdf`)
- [fig8_stage2c_protocol_roc.png](../outputs/plots/fig8_stage2c_protocol_roc.png) (also `.pdf`)
- [fig9_stage2d_both_sides.png](../outputs/plots/fig9_stage2d_both_sides.png) (also `.pdf`)
- [fig10_stage2b_pathway3.png](../outputs/plots/fig10_stage2b_pathway3.png) (also `.pdf`)
- [fig11_t4_gpu_scaleup.png](../outputs/plots/fig11_t4_gpu_scaleup.png) (also `.pdf`)
