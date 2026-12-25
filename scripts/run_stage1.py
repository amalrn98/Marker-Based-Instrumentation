"""Stage 1 CPU pilot and screening runner for SPM falsification experiments."""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import torch

from spm.config import CorpusConfig, MarkerConfig, MarkerType, ModelConfig, TrainConfig
from spm.corpus import GeneratedCorpus, generate_corpus
from spm.interpret import (
    HookedMiniGPT,
    captum_anchor_attributions,
    compute_provenance_chain,
    export_attention_html,
)
from spm.probes import (
    evaluate_cross_model_geometry,
    evaluate_passivity_flag,
    extract_pooled_residuals,
    run_binary_probe_suite,
)
from spm.sae import evaluate_superposition, train_sae
from spm.stats import profile_divergence, tost_equivalence_test
from spm.train import TrainResult, eval_position_nll, train_minigpt

matplotlib.use("Agg")

# Colour palette from house-rules/academic-style.md
INK = "#222222"
BLUE = "#2B5C8A"
BLUE_BG = "#E3EDF6"
GREEN = "#3B7A4A"
RUST = "#B5541C"
GREY = "#F1F1F1"

OUT_SUMMARIES = Path("outputs/summaries")
OUT_PLOTS = Path("outputs/plots")


def _anchor_positions(marker_type: MarkerType, seq_len: int) -> tuple[int, ...]:
    if marker_type == MarkerType.TOKEN_BASELINE:
        pos = max(2, seq_len // 2 - 1)
        return (pos, pos + 1)
    if marker_type == MarkerType.STRUCTURAL_PMI_SWEEP:
        return (1, min(seq_len - 2, max(9, seq_len // 2)))
    if marker_type == MarkerType.NULLSPACE_OUT_OF_WINDOW:
        return (min(seq_len - 2, max(1, seq_len // 2)),)
    if marker_type in (MarkerType.STRUCTURAL_COOCCUR, MarkerType.HIGH_DENSITY_POSITIVE):
        return (1, max(3, seq_len // 3), max(5, (2 * seq_len) // 3))
    return (1, max(3, seq_len // 3))


def _build_pilot_specs() -> list[tuple[str, MarkerConfig]]:
    return [
        (
            "token_baseline_d0.05",
            MarkerConfig(marker_type=MarkerType.TOKEN_BASELINE, density=0.05, seed=1),
        ),
        (
            "structural_cooccur_d0.05",
            MarkerConfig(marker_type=MarkerType.STRUCTURAL_COOCCUR, density=0.05, seed=2),
        ),
        (
            "pmi_sweep_zero_d0.20",
            MarkerConfig(
                marker_type=MarkerType.STRUCTURAL_PMI_SWEEP,
                density=0.20,
                pmi_nats=0.0,
                seed=3,
            ),
        ),
        (
            "pmi_sweep_pos_d0.20",
            MarkerConfig(
                marker_type=MarkerType.STRUCTURAL_PMI_SWEEP,
                density=0.20,
                pmi_nats=2.0,
                seed=4,
            ),
        ),
        (
            "nullspace_synonym_d0.20",
            MarkerConfig(marker_type=MarkerType.NULLSPACE_SYNONYM_SWAP, density=0.20, seed=5),
        ),
        (
            "nullspace_oow_d0.20",
            MarkerConfig(marker_type=MarkerType.NULLSPACE_OUT_OF_WINDOW, density=0.20, seed=6),
        ),
        (
            "distributional_shift_d0.50",
            MarkerConfig(
                marker_type=MarkerType.DISTRIBUTIONAL_SHIFT,
                density=0.50,
                shift_delta=0.25,
                seed=7,
            ),
        ),
        (
            "high_density_positive_d0.20",
            MarkerConfig(marker_type=MarkerType.HIGH_DENSITY_POSITIVE, density=0.20, seed=8),
        ),
    ]


def _build_screen_specs() -> list[tuple[str, MarkerConfig]]:
    specs: list[tuple[str, MarkerConfig]] = []
    for density in (0.005, 0.02, 0.05):
        specs.append(
            (
                f"token_baseline_d{density}",
                MarkerConfig(marker_type=MarkerType.TOKEN_BASELINE, density=density, seed=10),
            )
        )
        specs.append(
            (
                f"structural_cooccur_d{density}",
                MarkerConfig(marker_type=MarkerType.STRUCTURAL_COOCCUR, density=density, seed=20),
            )
        )
    for pmi in (0.0, 0.5, 2.0, 4.0):
        specs.append(
            (
                f"pmi_sweep_{pmi:.1f}_d0.20",
                MarkerConfig(
                    marker_type=MarkerType.STRUCTURAL_PMI_SWEEP,
                    density=0.20,
                    pmi_nats=pmi,
                    seed=30,
                ),
            )
        )
    for delta in (0.05, 0.15, 0.30):
        specs.append(
            (
                f"distributional_shift_delta{delta:.2f}",
                MarkerConfig(
                    marker_type=MarkerType.DISTRIBUTIONAL_SHIFT,
                    density=0.50,
                    shift_delta=delta,
                    seed=40,
                ),
            )
        )
    specs.extend(
        [
            (
                "nullspace_synonym_d0.20",
                MarkerConfig(marker_type=MarkerType.NULLSPACE_SYNONYM_SWAP, density=0.20, seed=50),
            ),
            (
                "nullspace_oow_d0.20",
                MarkerConfig(marker_type=MarkerType.NULLSPACE_OUT_OF_WINDOW, density=0.20, seed=60),
            ),
            (
                "high_density_positive_d0.20",
                MarkerConfig(marker_type=MarkerType.HIGH_DENSITY_POSITIVE, density=0.20, seed=70),
            ),
        ]
    )
    return specs


def _domain_acts_for_sae(
    train_res: TrainResult,
    corpus: GeneratedCorpus,
    layer_idx: int,
) -> tuple[np.ndarray[Any, np.dtype[np.float64]], np.ndarray[Any, np.dtype[np.int64]]]:
    """Collect token-level activations labelled by ground-truth Tier 1 domain ID."""
    acts_list: list[np.ndarray[Any, np.dtype[np.float64]]] = []
    labels_list: list[int] = []
    was_training = train_res.model.training
    train_res.model.eval()
    try:
        with torch.no_grad():
            seq = torch.from_numpy(corpus.probe_unmarked_ids[:64]).long()
            trace = train_res.model(seq, return_trace=True)
            assert not isinstance(trace, torch.Tensor)
            resid = trace.residuals[layer_idx].cpu().numpy().astype(np.float64)
            dom_names = ("maths", "geography", "biology", "neutral")
            dom_to_int = {d: i for i, d in enumerate(dom_names)}
            seq_np = corpus.probe_unmarked_ids[:64]
            for r in range(seq_np.shape[0]):
                for c in range(seq_np.shape[1]):
                    tid = int(seq_np[r, c])
                    if tid in corpus.vocab.token_to_domain:
                        acts_list.append(resid[r, c])
                        labels_list.append(dom_to_int[corpus.vocab.token_to_domain[tid]])
    finally:
        train_res.model.train(was_training)
    return np.stack(acts_list, axis=0), np.asarray(labels_list, dtype=np.int64)


def _save_summary_plot(results: dict[str, Any], out_path: Path, title: str) -> None:
    names = list(results["experiments"].keys())
    naive_accs = [
        max(r["accuracy"] for r in results["experiments"][n]["naive_sec64_probe"]) for n in names
    ]
    within_sels = [
        max(r["selectivity"] for r in results["experiments"][n]["within_model_probe"])
        for n in names
    ]
    clean_naive = max(r["accuracy"] for r in results["clean_seed_control"]["naive_sec64_probe"])
    ctrl_naive = max(r["accuracy"] for r in results["random_edit_control"]["naive_sec64_probe"])

    y = np.arange(len(names))
    fig, axes = plt.subplots(1, 2, figsize=(11, max(4.2, 0.48 * len(names) + 1.5)), sharey=True)

    axes[0].barh(y, naive_accs, color=RUST, alpha=0.88, label="Target vs clean")
    axes[0].axvline(
        clean_naive,
        color=BLUE,
        linestyle="--",
        linewidth=1.5,
        label=f"Clean seed pair ({clean_naive:.2f})",
    )
    axes[0].axvline(
        ctrl_naive,
        color=GREEN,
        linestyle=":",
        linewidth=1.5,
        label=f"Random edit ctrl ({ctrl_naive:.2f})",
    )
    axes[0].set_xlim(0.4, 1.05)
    axes[0].set_xlabel("Max layer accuracy (Section 6.4 naive probe)")
    axes[0].set_title("(a) Naive cross-model probe confound check", fontsize=10, color=INK)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(names, fontsize=8.5, color=INK)
    axes[0].legend(fontsize=7.5, loc="lower right")
    axes[0].grid(axis="x", color=GREY, linewidth=0.8)

    colours = [BLUE if v >= 0.05 else "#7A8B99" for v in within_sels]
    axes[1].barh(y, within_sels, color=colours, alpha=0.9)
    axes[1].axvline(
        0.05, color=GREEN, linestyle="--", linewidth=1.2, label="Selectivity gate (+0.05)"
    )
    axes[1].axvline(0.0, color=INK, linewidth=0.8)
    axes[1].set_xlabel("Max layer selectivity (true - control acc)")
    axes[1].set_title("(b) Within-model selective probe", fontsize=10, color=INK)
    axes[1].legend(fontsize=7.5, loc="lower right")
    axes[1].grid(axis="x", color=GREY, linewidth=0.8)

    fig.suptitle(title, fontsize=11.5, fontweight="bold", color=INK)
    fig.tight_layout(rect=(0, 0, 1, 0.95))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, dpi=180)
    plt.close(fig)


def run_suite(mode: str) -> Path:
    t_start = time.perf_counter()
    if mode == "pilot":
        c_cfg = CorpusConfig(seq_len=32, n_train=512, n_val=128, n_probe=120, seed=0)
        max_steps = 80
        n_perm = 150
        sae_steps = 80
        specs = _build_pilot_specs()
        preset_name = "tiny_2l"
        tost_margin = 0.02
    elif mode == "screen":
        c_cfg = CorpusConfig(seq_len=64, n_train=1024, n_val=192, n_probe=160, seed=0)
        max_steps = 160
        n_perm = 300
        sae_steps = 140
        specs = _build_screen_specs()
        preset_name = "mini_4l"
        tost_margin = 0.02
    else:
        raise ValueError(f"Unsupported mode: {mode}")

    clean_corpus = generate_corpus(c_cfg, MarkerConfig(marker_type=MarkerType.CLEAN, seed=0))
    m_cfg = (
        ModelConfig.tiny_2l(vocab_size=clean_corpus.vocab.size, max_seq_len=c_cfg.seq_len)
        if preset_name == "tiny_2l"
        else ModelConfig.mini_4l(vocab_size=clean_corpus.vocab.size, max_seq_len=c_cfg.seq_len)
    )
    anchor_ids = tuple(
        clean_corpus.vocab.require_id(w) for w in ("eigenvalue", "glacier", "ribosome")
    )
    non_anchor_ids = clean_corpus.vocab.non_anchor_neutral_ids(set(anchor_ids))[:10]

    print(f"[{mode}] Training clean baselines ({preset_name}, {max_steps} steps)...", flush=True)
    clean_s0 = train_minigpt(
        m_cfg, TrainConfig(batch_size=32, max_steps=max_steps, seed=0), clean_corpus
    )
    clean_s1 = train_minigpt(
        m_cfg, TrainConfig(batch_size=32, max_steps=max_steps, seed=1), clean_corpus
    )

    # Check TransformerLens v4 HookedMiniGPT parity once on clean_s0.
    hooked = HookedMiniGPT(clean_s0.model).eval()
    with torch.no_grad():
        sample_t = torch.from_numpy(clean_corpus.val_ids[:4]).long()
        l_base = clean_s0.model(sample_t, return_trace=False)
        l_tl, tl_cache = hooked.run_with_cache(sample_t)
        assert isinstance(l_base, torch.Tensor)
        tl_max_err = float((l_base - l_tl).abs().max().item())
        tl_hooks_count = len(tl_cache)

    # H3 confound baseline: clean seed 0 vs clean seed 1 on unmarked probe inputs.
    c0_u = extract_pooled_residuals(clean_s0.model, clean_corpus.probe_unmarked_ids)
    c1_u = extract_pooled_residuals(clean_s1.model, clean_corpus.probe_unmarked_ids)
    clean_naive = run_binary_probe_suite(c0_u, c1_u, n_permutations=n_perm, seed=0)
    clean_geom = evaluate_cross_model_geometry(
        clean_s0.model,
        clean_s1.model,
        clean_corpus.probe_marked_ids,
        clean_corpus.probe_unmarked_ids,
        anchor_ids,
        non_anchor_ids,
    )

    # Random edit control matching structural_cooccur d=0.05 edit count.
    ref_struct = generate_corpus(
        c_cfg,
        MarkerConfig(marker_type=MarkerType.STRUCTURAL_COOCCUR, density=0.05, seed=2),
    )
    ctrl_corpus = generate_corpus(
        c_cfg,
        MarkerConfig(
            marker_type=MarkerType.RANDOM_CTRL,
            density=0.05,
            target_token_edits=int(ref_struct.metadata["train"]["n_modified_tokens"]),
            seed=99,
        ),
    )
    ctrl_res = train_minigpt(
        m_cfg,
        TrainConfig(batch_size=32, max_steps=max_steps, seed=0),
        ctrl_corpus,
        clean_reference_train_ids=clean_corpus.train_ids,
    )
    ctrl_acts = extract_pooled_residuals(ctrl_res.model, ref_struct.probe_marked_ids)
    c0_ref = extract_pooled_residuals(clean_s0.model, ref_struct.probe_marked_ids)
    ctrl_naive = run_binary_probe_suite(ctrl_acts, c0_ref, n_permutations=n_perm, seed=5)
    ctrl_geom = evaluate_cross_model_geometry(
        ctrl_res.model,
        clean_s0.model,
        ref_struct.probe_marked_ids,
        ref_struct.probe_unmarked_ids,
        anchor_ids,
        non_anchor_ids,
    )

    experiments_out: dict[str, Any] = {}
    token_baseline_profile: list[float] | None = None

    for name, marker_cfg in specs:
        print(f"[{mode}] Running {name}...", flush=True)
        corpus = generate_corpus(c_cfg, marker_cfg)
        tr = train_minigpt(
            m_cfg,
            TrainConfig(batch_size=32, max_steps=max_steps, seed=0),
            corpus,
            clean_reference_train_ids=clean_corpus.train_ids,
        )

        # H2: TOST equivalence on held-out per-sequence loss difference vs clean seed 0.
        loss_diffs = np.asarray(tr.val_seq_losses) - np.asarray(clean_s0.val_seq_losses)
        tost_res = tost_equivalence_test(loss_diffs, margin=tost_margin)

        # H1: Conditional loss at target anchor positions on the SAME probe_marked sequences.
        anc_pos = _anchor_positions(marker_cfg.marker_type, c_cfg.seq_len)
        tgt_pos = tuple(p for p in anc_pos if p >= 1)
        anc_nll_sigma = eval_position_nll(tr.model, corpus.probe_marked_ids, tgt_pos)
        anc_nll_clean = eval_position_nll(clean_s0.model, corpus.probe_marked_ids, tgt_pos)
        pi_res = evaluate_passivity_flag(
            grad_l2_diff=tr.gradient_snapshots["step_100"]["grad_l2_diff"],
            clean_grad_noise_l2=tr.clean_noise_snapshots["step_100"]["grad_l2_diff"],
            tost_res=tost_res,
            anchor_loss_sigma=anc_nll_sigma,
            anchor_loss_clean=anc_nll_clean,
        )

        # H3: Naive Section 6.4 cross-model probe on probe_marked inputs.
        m_acts_on_marked = extract_pooled_residuals(tr.model, corpus.probe_marked_ids)
        c_acts_on_marked = extract_pooled_residuals(clean_s0.model, corpus.probe_marked_ids)
        naive_probe = run_binary_probe_suite(
            m_acts_on_marked,
            c_acts_on_marked,
            n_permutations=n_perm,
            seed=10,
        )

        # H4: Within-model selective probe (marked vs unmarked inputs INSIDE M^sigma).
        m_acts_unmarked = extract_pooled_residuals(tr.model, corpus.probe_unmarked_ids)
        within_probe = run_binary_probe_suite(
            m_acts_on_marked,
            m_acts_unmarked,
            n_permutations=n_perm,
            seed=20,
        )
        within_clean_probe = run_binary_probe_suite(
            c_acts_on_marked,
            extract_pooled_residuals(clean_s0.model, corpus.probe_unmarked_ids),
            n_permutations=n_perm,
            seed=30,
        )
        geom = evaluate_cross_model_geometry(
            tr.model,
            clean_s0.model,
            corpus.probe_marked_ids,
            corpus.probe_unmarked_ids,
            anchor_ids,
            non_anchor_ids,
        )

        # H6: Provenance chain + Captum LIG + profile divergence vs token baseline.
        chain = compute_provenance_chain(
            tr.model,
            corpus.probe_marked_ids,
            corpus.probe_unmarked_ids,
            anchor_ids,
            anc_pos,
        )
        target_pos_captum = tgt_pos[-1]
        causal_anc_pos = tuple(p for p in anc_pos if p < target_pos_captum)
        captum_rep = captum_anchor_attributions(
            tr.model,
            corpus.probe_marked_ids[:12],
            target_pos=target_pos_captum,
            anchor_positions=causal_anc_pos,
            pad_id=corpus.vocab.pad_id,
            n_steps=8,
        )
        layer_profile = [r.selectivity for r in within_probe]
        if marker_cfg.marker_type == MarkerType.TOKEN_BASELINE and token_baseline_profile is None:
            token_baseline_profile = layer_profile
        prof_div = (
            asdict(profile_divergence(layer_profile, token_baseline_profile))
            if token_baseline_profile is not None
            else None
        )

        # H7: Small SAE superposition report on the final transformer layer.
        last_l = m_cfg.n_layers
        dom_acts, dom_labels = _domain_acts_for_sae(tr, corpus, layer_idx=last_l)
        sae, sae_metrics = train_sae(
            np.concatenate([m_acts_on_marked[last_l], m_acts_unmarked[last_l]], axis=0),
            expansion_factor=4,
            l1_coeff=1e-3,
            steps=sae_steps,
            batch_size=64,
            seed=0,
        )
        sup_rep = evaluate_superposition(
            sae,
            m_acts_on_marked[last_l],
            m_acts_unmarked[last_l],
            dom_acts,
            dom_labels,
            sae_metrics,
        )

        if mode == "pilot" and name == "structural_cooccur_d0.05":
            export_attention_html(
                tr.model,
                corpus.vocab,
                corpus.probe_marked_ids[0],
                OUT_PLOTS / "pilot_structural_attn.html",
            )

        experiments_out[name] = {
            "marker_type": marker_cfg.marker_type.value,
            "density": marker_cfg.density,
            "pmi_nats_target": marker_cfg.pmi_nats,
            "shift_delta": marker_cfg.shift_delta,
            "corpus_audit": corpus.metadata["train"],
            "val_loss": tr.val_loss,
            "val_ppl": tr.val_ppl,
            "wall_seconds": tr.wall_seconds,
            "gradient_snapshots": tr.gradient_snapshots,
            "clean_noise_snapshots": tr.clean_noise_snapshots,
            "tost_vs_clean": asdict(tost_res),
            "anchor_nll_sigma": anc_nll_sigma,
            "anchor_nll_clean": anc_nll_clean,
            "passivity": asdict(pi_res),
            "naive_sec64_probe": [asdict(r) for r in naive_probe],
            "within_model_probe": [asdict(r) for r in within_probe],
            "within_clean_model_probe": [asdict(r) for r in within_clean_probe],
            "cross_model_geometry": [asdict(g) for g in geom],
            "provenance_chain": [asdict(c) for c in chain],
            "captum_lig": asdict(captum_rep),
            "profile_div_vs_token_baseline": prof_div,
            "sae_superposition_last_layer": asdict(sup_rep),
        }

    payload: dict[str, Any] = {
        "mode": mode,
        "git_commit": clean_s0.git_commit,
        "python_version": sys.version.split()[0],
        "torch_version": torch.__version__,
        "model_preset": preset_name,
        "param_count": clean_s0.param_count,
        "corpus_config": asdict(c_cfg),
        "max_steps": max_steps,
        "total_wall_seconds": time.perf_counter() - t_start,
        "transformer_lens_v4_parity": {
            "max_abs_logit_diff": tl_max_err,
            "cached_hooks": tl_hooks_count,
        },
        "clean_s0": {
            "val_loss": clean_s0.val_loss,
            "val_ppl": clean_s0.val_ppl,
            "wall_seconds": clean_s0.wall_seconds,
        },
        "clean_s1": {
            "val_loss": clean_s1.val_loss,
            "val_ppl": clean_s1.val_ppl,
            "wall_seconds": clean_s1.wall_seconds,
        },
        "clean_seed_control": {
            "naive_sec64_probe": [asdict(r) for r in clean_naive],
            "cross_model_geometry": [asdict(g) for g in clean_geom],
        },
        "random_edit_control": {
            "corpus_audit": ctrl_corpus.metadata["train"],
            "val_loss": ctrl_res.val_loss,
            "val_ppl": ctrl_res.val_ppl,
            "naive_sec64_probe": [asdict(r) for r in ctrl_naive],
            "cross_model_geometry": [asdict(g) for g in ctrl_geom],
        },
        "experiments": experiments_out,
    }

    OUT_SUMMARIES.mkdir(parents=True, exist_ok=True)
    out_json = OUT_SUMMARIES / f"stage1_{mode}.json"
    out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    _save_summary_plot(
        payload,
        OUT_PLOTS / f"stage1_{mode}_summary.png",
        title=f"Stage 1 ({mode}): SPM Falsification Check ({preset_name}, {max_steps} steps)",
    )
    print(f"[{mode}] Saved {out_json} in {payload['total_wall_seconds']:.1f}s", flush=True)
    return out_json


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Stage 1 SPM CPU pilot or screening sweep.")
    parser.add_argument("--mode", choices=("pilot", "screen"), default="pilot")
    args = parser.parse_args()
    run_suite(args.mode)


if __name__ == "__main__":
    main()
