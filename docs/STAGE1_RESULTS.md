# Stage 1 CPU Results Summary

Dataset: `outputs/summaries/stage1_exhaustive.json` (plus baseline pilot `outputs/summaries/stage1_pilot.json`).
Scope: Tier 1 synthetic PCFG/domain-slot grammar (`seq_len=64`, `n_train=1024`, `n_val=192`, `n_probe=160`), CPU PyTorch (`2.16.0+cpu`), 3 seeds on core controls, density sweeps, and null-space candidates.
Note: All claims below apply strictly to Stage 1 synthetic scales (`0.11M` to `0.81M` parameters). Larger natural-language scales and Pathway 3 fine-tuning require Stage 2 Colab GPU runs.

## 1. Key Findings Mapped to Hypotheses

| Hypothesis | Verdict (Stage 1) | Evidence |
| :--- | :--- | :--- |
| **H1 (Null-space tension)** | **Confirmed** | All `structural_cooccur` and `token_baseline` cells at density >= `0.005` drop anchor target NLL significantly (`-0.115` to `-5.634` nats). Even marginal-matched `pmi_2.0` drops anchor NLL by `-0.032` nats vs `pmi_0.0`. |
| **H2 (Global TOST blinds local absorption)** | **Confirmed (new finding)** | Every `structural_cooccur` and `token_baseline` cell up to `density = 0.20` passed global held-out perplexity TOST (`tost_pass_rate = 1.00`, margin `0.02` nats) while anchor NLL fell by up to `-4.200` nats. |
| **H3 (Section 6.4 naive probe confound)** | **Strongly confirmed** | All 5 control pairs (`clean s0 vs s1/s2`, `s1 vs s2`, `random_ctrl_same_seed`, `random_ctrl_diff_seed`) scored **`1.000`** accuracy on the naive cross-model linear probe. |
| **H4 (Observability vs passivity trade-off)** | **Trade-off observed** | Candidates strictly satisfying `pi = True` (`synonym_d0.05/0.20/0.50`, `oow_rand_d0.05/0.20/0.50`) yielded near-zero excess pre-target selectivity (`-0.000` to `+0.025`) and zero causal patching. One borderline cell (`distributional_shift delta=0.10`) passed `pi = True` with `ex_pre = +0.053` and `cka = 0.983` (single seed; needs Stage 2 multi-seed replication). |
| **H5 (Conjecture 4.1 reversal)** | **Refuted in Stage 1** | `token_baseline` caused less global semantic distortion (`cka = 0.997` vs `0.944` at `d=0.20`), 20x lower SAE domain entanglement (`MI = 0.011` vs `0.225`), and 50x stronger causal specificity (`+5.175` vs `+0.098`). |
| **H6 (Causal depth & provenance)** | **Width-dependent** | `mini_4l_d128` jumped to `patch = +1.536` and `ex_pre = +0.219` on `struct_d0.20`, versus `patch = +0.013` on `deep_6l_d64`. Fixed-slot placement inflated anchor memorisation (`-3.176` vs `-0.058` nats for random-slot). |
| **H7 (Superposition & entanglement)** | **Confirmed** | On `tiny_2l`, SAE `contamination_t50` hit `1.00` and `max_domain_mi` reached `0.225` for structural markers (`0.011` for token baseline). Widening to `d=128` lowered `contamination_t50` to `0.40` and `max_decoder_cos_semantic` from `0.21` to `0.06`. |

## 2. Surprising Edge-Case Findings

1. **Post-training overwrite asymmetry (Section 7.4):** After 60 to 120 steps of clean fine-tuning, `structural_cooccur_d0.05` vanished completely (`anchor_nll_delta: -1.064 -> +0.345`), and `structural_cooccur_d0.20` causal patching collapsed (`+0.119 -> 0.000`). By contrast, `token_baseline_d0.05` kept nearly full causal patching (`3.880 -> 3.939`) because clean fine-tuning text never updates reserved marker tokens.
2. **Width beats depth for marker circuits:** `wide_2l_d128` (`417K` params, 180 steps) achieved `nll_d = -5.267`, `ex_pre = +0.125`, and `patch = +0.157`, while `deep_6l_d64` (`309K` params, 180 steps) reached only `nll_d = -1.946`, `ex_pre = +0.003`, and `patch = +0.013`.
3. **Marginal-matched pure relational signal:** Holding unigram marginals constant at `0.20`, raising empirical PMI from `0.0` to `+0.84` nats generated `+0.084` pre-target excess selectivity and `CKA = 0.988` vs `pmi_0.0`, paired with `-0.032` nats additional anchor NLL drop.
4. **Fixed-slot vs random-slot gap:** Randomising domain-noun clause slots eliminated most of the fixed-slot memorisation pull (`-3.176 -> -0.058` nats). Similarly, `oow_fixed_d0.20` dropped anchor NLL by `-3.851` nats (`pi = False`), whereas `oow_rand_d0.20` held `nll_d = +0.0001` (`pi = True`).
5. **Dropout paradox (single seed):** Raising dropout from `0.0` to `0.2` lowered anchor NLL pull (`-3.176 -> -2.222`) yet raised `ex_pre` (`+0.016 -> +0.081`). Needs multi-seed verification in Stage 2.

## 3. Generated Figures

- [fig1_confound_and_passivity.png](../outputs/plots/fig1_confound_and_passivity.png)
- [fig2_pmi_and_density_curves.png](../outputs/plots/fig2_pmi_and_density_curves.png)
- [fig3_provenance_and_patching.png](../outputs/plots/fig3_provenance_and_patching.png)
- [fig4_edge_cases_and_dynamics.png](../outputs/plots/fig4_edge_cases_and_dynamics.png)
- [fig5_architecture_matrix.png](../outputs/plots/fig5_architecture_matrix.png)
- [pilot_structural_attn.html](../outputs/plots/pilot_structural_attn.html) (CircuitsVis interactive head view)

## 4. Open Questions for Stage 2 (Colab GPU)

1. Replicate `distributional_shift delta in [0.05, 0.10, 0.15]` across 5 seeds to confirm whether a genuine `pi = True` observable regime exists.
2. Replicate the dropout paradox and test weight decay across longer training horizons on TinyStories (15M to 45M) and WikiText-2 (124M).
3. Test Pathway 3 fine-tuning on **GPT-2 Small (124M)** and **Pythia-70M**, comparing SAE features directly against public Neuronpedia GPT-2 Small SAEs.
4. Test `pmi_sweep` at higher true empirical PMI values (lower base marginal `p_marg = 0.05`, allowing PMI up to `3.0` nats without capping at `p_marg`).
