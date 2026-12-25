# Related Work and Literature Positioning

This document situates the April 2026 draft (*Marker-Based Instrumentation for Observing Internal Representations in Neural Language Models*) against verified prior literature. Every citation below was checked against arXiv metadata or publisher URLs on 25 December 2026. Do not add unverified citations, DOIs, or URLs.

## 1. Training-Time Data Markers and Provenance

The April 2026 draft claims that its design constraints, null-space condition, and provenance chain have not been established in prior work. That framing needs sharpening. Several existing lines of work embed signals in training data before training begins:

- **Radioactive data** (`Sablayrolles et al., 2020`): Embeds subtle perturbations in training images so a statistical test detects whether a trained classifier used that dataset. It shares the passive-tracer motivation of SPMs, though it tests binary dataset membership rather than layer-wise transformation chains or a null-space constraint.
- **Unintended memorisation and canaries** (`Carlini et al., 2018`): Inserts synthetic secret sequences ("canaries") into training corpora to quantify memorisation via exposure metrics. Canaries resemble token-level markers (Section 4.1 of the draft) and rely on next-token likelihood rather than staying orthogonal to the loss.
- **Output-level watermarking** (`Kirchenbauer et al., 2023`): Biases token-sampling logits at generation time so output text carries a detectable statistical signature. Unlike SPMs, it intervenes at inference time rather than training time.
- **Influence functions** (`Koh and Liang, 2017`): Approximates the causal effect of individual training points on model predictions post-hoc using Hessian-vector products. It addresses data-to-prediction provenance without modifying training data, though approximations degrade in deep non-convex models.

**Positioning for the revised paper:** Claim novelty specifically around (1) requiring behavioural inertness via the loss null-space condition $\sigma \in \mathcal{N}(\mathcal{L})$, (2) attempting to recover a layer-wise deformation chain rather than a binary membership signal, and (3) empirical evaluation across invariant geometry, selective probing, and superposition metrics.

## 2. Mechanistic Interpretability and Training Dynamics

The draft (Section 2.6) states that existing methods examine finished models only. Several research programmes already study training dynamics or structured checkpoints:

- **Pythia suite** (`Biderman et al., 2023`): Publishes models from 70M to 12B parameters with intermediate checkpoints trained on identical data order, enabling direct study of representation formation across training steps.
- **Progress measures for grokking** (`Nanda et al., 2023`): Tracks Fourier circuits continuously across training on modular arithmetic tasks to observe circuit formation before and after generalisation.
- **Causal tracing and factual localisation** (`Meng et al., 2022`): Uses activation patching (corrupt-and-restore interventions) to localise factual associations inside trained transformers. This grounds the inference-time baseline described in Section 2.3 of the draft.

## 3. Superposition and Dictionary Learning

Section 5 of the draft identifies superposition as the primary obstacle to marker orthogonality:

- **Toy models of superposition** (`Elhage et al., 2022`): Demonstrates that networks pack more features than dimensions into nearly orthogonal directions when features are sparse. Directly predicts contamination, erasure, and entanglement for embedded markers.
- **Sparse autoencoders (SAEs)** (`Bricken et al., 2023`; `Cunningham et al., 2023`): Trains overcomplete sparse autoencoders on residual streams or MLP activations to recover monosemantic feature directions from polysemantic layers. We use custom small SAEs in Stage 1 and Stage 2 to measure marker contamination, erasure, and entanglement directly.

## 4. Probing, Representation Similarity, and Statistical Controls

The draft's Section 6.4 evaluation protocol needs established methodological safeguards:

- **Control tasks for probes** (`Hewitt and Liang, 2019`): Shows that expressive probes can memorise random label assignments from representations. Recommends reporting **selectivity** (true-task accuracy minus control-task accuracy).
- **Centered Kernel Alignment (CKA)** (`Kornblith et al., 2019`): Provides a similarity index invariant to orthogonal transformations and isotropic scaling. Removes the coordinate-basis confound affecting raw cross-model linear probes.
- **Representational Similarity Analysis (RSA)** (`Kriegeskorte et al., 2008`): Compares models through correlation of pairwise representational dissimilarity matrices (RDMs), directly suited to testing relational geometry among anchor concepts $\mathcal{A}$.
- **Equivalence testing (TOST)** (`Lakens, 2017`): Provides a formal test for claiming statistical equivalence within a pre-specified margin, replacing invalid "no significant difference" arguments for non-dominance (Section 6.5 item 3).
- **False Discovery Rate (FDR)** (`Benjamini and Hochberg, 1995`): Controls expected false positives across multiple layer-wise hypothesis tests.

## 5. Natural-Language Benchmark Corpora

- **TinyStories** (`Eldan and Li, 2023`): A synthetic short-story corpus designed so models with fewer than 10M parameters produce coherent English, suitable for Tier 2 natural-language testing on CPU and modest GPUs.

## Verified References

Alphabetical author-year listing (compatible with `academic-style.md` when migrated to LaTeX `\bibitem` entries).

1. **Benjamini, Y. and Hochberg, Y. (1995).** Controlling the False Discovery Rate: A Practical and Powerful Approach to Multiple Testing. *Journal of the Royal Statistical Society: Series B*, 57(1), 289-300. https://academic.oup.com/jrsssb/article/57/1/289/7035855
2. **Biderman, S., Schoelkopf, H., Anthony, Q., et al. (2023).** Pythia: A Suite for Analyzing Large Language Models Across Training and Scaling. arXiv:2304.01373v2. https://arxiv.org/pdf/2304.01373v2
3. **Bricken, T., et al. (2023).** Towards Monosemanticity: Decomposing Language Models With Dictionary Learning. *Transformer Circuits Thread*. https://transformer-circuits.pub/2023/monosemantic-features
4. **Carlini, N., Liu, C., Erlingsson, U., Kos, J., and Song, D. (2018).** The Secret Sharer: Evaluating and Testing Unintended Memorization in Neural Networks. arXiv:1802.08232v3. https://arxiv.org/pdf/1802.08232v3
5. **Cunningham, H., Ewart, A., Riggs, L., Huben, R., and Sharkey, L. (2023).** Sparse Autoencoders Find Highly Interpretable Features in Language Models. arXiv:2309.08600v3. https://arxiv.org/pdf/2309.08600v3
6. **Eldan, R. and Li, Y. (2023).** TinyStories: How Small Can Language Models Be and Still Speak Coherent English? arXiv:2305.07759v2. https://arxiv.org/pdf/2305.07759v2
7. **Elhage, N., Hume, T., Olsson, C., et al. (2022).** Toy Models of Superposition. arXiv:2209.10652v1. https://arxiv.org/pdf/2209.10652v1
8. **Hewitt, J. and Liang, P. (2019).** Designing and Interpreting Probes with Control Tasks. arXiv:1909.03368v1. https://arxiv.org/pdf/1909.03368v1
9. **Kirchenbauer, J., Geiping, J., Wen, Y., Katz, J., Miers, I., and Goldstein, T. (2023).** A Watermark for Large Language Models. arXiv:2301.10226v4. https://arxiv.org/pdf/2301.10226v4
10. **Koh, P. W. and Liang, P. (2017).** Understanding Black-box Predictions via Influence Functions. arXiv:1703.04730v3. https://arxiv.org/pdf/1703.04730v3
11. **Kornblith, S., Norouzi, M., Lee, H., and Hinton, G. (2019).** Similarity of Neural Network Representations Revisited. arXiv:1905.00414v4. https://arxiv.org/pdf/1905.00414v4
12. **Kriegeskorte, N., Mur, M., and Bandettini, P. (2008).** Representational similarity analysis - connecting the branches of systems neuroscience. *Frontiers in Systems Neuroscience*, 2:4. https://pmc.ncbi.nlm.nih.gov/articles/PMC2605405/
13. **Lakens, D. (2017).** Equivalence Tests: A Practical Primer for t Tests, Correlations, and Meta-Analyses. *Social Psychological and Personality Science*, 8(4), 355-362. https://pubmed.ncbi.nlm.nih.gov/28736600/
14. **Meng, K., Bau, D., Andonian, A., and Belinkov, Y. (2022).** Locating and Editing Factual Associations in GPT. arXiv:2202.05262v5. https://arxiv.org/pdf/2202.05262v5
15. **Nanda, N., Chan, L., Lieberum, T., Smith, J., and Steinhardt, J. (2023).** Progress measures for grokking via mechanistic interpretability. arXiv:2301.05217v3. https://arxiv.org/pdf/2301.05217v3
16. **Sablayrolles, A., Douze, M., Schmid, C., and Jegou, H. (2020).** Radioactive data: tracing through training. arXiv:2002.00937v1. https://arxiv.org/pdf/2002.00937v1
