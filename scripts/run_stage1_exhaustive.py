"""Exhaustive multi-seed Stage 1 CPU sweep and edge-case battery for SPMs."""

from __future__ import annotations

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
    captum_anchor_attributions,
    causal_activation_patching,
    compute_provenance_chain,
)
from spm.model import MiniGPT
from spm.probes import (
    anchor_pair_cosine_shift,
    evaluate_cross_model_geometry,
    evaluate_passivity_flag,
    excess_probe_summary,
    extract_pooled_residuals,
    extract_pre_target_residuals,
    run_binary_probe_suite,
)
from spm.sae import evaluate_superposition, train_sae
from spm.stats import profile_divergence, tost_equivalence_test
from spm.train import (
    TrainResult,
    eval_position_nll,
    finetune_overwrite,
    train_minigpt,
    train_with_snapshots,
)

matplotlib.use("Agg")

# academic-style.md palette
INK = "#222222"
BLUE = "#2B5C8A"
BLUE_BG = "#E3EDF6"
GREEN = "#3B7A4A"
RUST = "#B5541C"
GREY = "#F1F1F1"

OUT_JSON = Path("outputs/summaries/stage1_exhaustive.json")
OUT_PLOTS = Path("outputs/plots")


def _positions(marker_type: MarkerType, seq_len: int) -> tuple[int, ...]:
    if marker_type == MarkerType.TOKEN_BASELINE:
        pos = max(2, seq_len // 2 - 1)
        return (pos, pos + 1)
    if marker_type == MarkerType.STRUCTURAL_PMI_SWEEP:
        return (1, min(seq_len - 2, max(9, seq_len // 2)))
    if marker_type == MarkerType.NULLSPACE_OUT_OF_WINDOW:
        return (min(seq_len - 2, max(1, seq_len // 2)),)
    return (1, max(3, seq_len // 3), max(5, (2 * seq_len) // 3))


def _domain_acts(
    model: MiniGPT,
    corpus: GeneratedCorpus,
    layer_idx: int,
) -> tuple[np.ndarray[Any, np.dtype[np.float64]], np.ndarray[Any, np.dtype[np.int64]]]:
    acts_list: list[np.ndarray[Any, np.dtype[np.float64]]] = []
    labels_list: list[int] = []
    dom_to_int = {"maths": 0, "geography": 1, "biology": 2, "neutral": 3}
    seq_np = corpus.probe_unmarked_ids[:64]
    model.eval()
    with torch.no_grad():
        trace = model(torch.from_numpy(seq_np).long(), return_trace=True)
        assert not isinstance(trace, torch.Tensor)
        resid = trace.residuals[layer_idx].cpu().numpy().astype(np.float64)
        for r in range(seq_np.shape[0]):
            for c in range(seq_np.shape[1]):
                tid = int(seq_np[r, c])
                if tid in corpus.vocab.token_to_domain:
                    acts_list.append(resid[r, c])
                    labels_list.append(dom_to_int[corpus.vocab.token_to_domain[tid]])
    return np.stack(acts_list, axis=0), np.asarray(labels_list, dtype=np.int64)


def _eval_pair(
    tr: TrainResult,
    ref_tr: TrainResult,
    corpus: GeneratedCorpus,
    anchor_ids: tuple[int, ...],
    non_anchor_ids: tuple[int, ...],
    n_perm: int = 120,
    probe_reg_alpha: float = 10.0,
    run_sae_and_captum: bool = True,
    sae_steps: int = 120,
    tost_margin: float = 0.02,
    token_profile: list[float] | None = None,
) -> dict[str, Any]:
    seq_len = corpus.corpus_config.seq_len
    mtype = corpus.marker_config.marker_type
    pos = _positions(mtype, seq_len)
    tgt_pos = tuple(p for p in pos if p >= 1)
    causal_tgt = tgt_pos[-1]
    upstream_pos = tuple(p for p in pos if p < causal_tgt)

    loss_diffs = np.asarray(tr.val_seq_losses) - np.asarray(ref_tr.val_seq_losses)
    tost = tost_equivalence_test(loss_diffs, margin=tost_margin)
    anc_nll_sigma = eval_position_nll(tr.model, corpus.probe_marked_ids, tgt_pos)
    anc_nll_ref = eval_position_nll(ref_tr.model, corpus.probe_marked_ids, tgt_pos)

    g100 = tr.gradient_snapshots.get("step_100", {}).get("grad_l2_diff", 0.0)
    gn100 = tr.clean_noise_snapshots.get("step_100", {}).get("grad_l2_diff", 1.0)
    pi = evaluate_passivity_flag(g100, gn100, tost, anc_nll_sigma, anc_nll_ref)

    # Naive Section 6.4 cross-model probe (confound diagnostic).
    m_mark = extract_pooled_residuals(tr.model, corpus.probe_marked_ids)
    r_mark = extract_pooled_residuals(ref_tr.model, corpus.probe_marked_ids)
    naive = run_binary_probe_suite(
        m_mark,
        r_mark,
        n_permutations=n_perm,
        seed=10,
        probe_reg_alpha=probe_reg_alpha,
    )

    # Pooled within-model probe + excess selectivity over clean reference.
    m_unm = extract_pooled_residuals(tr.model, corpus.probe_unmarked_ids)
    r_unm = extract_pooled_residuals(ref_tr.model, corpus.probe_unmarked_ids)
    within_m = run_binary_probe_suite(
        m_mark,
        m_unm,
        n_permutations=n_perm,
        seed=20,
        probe_reg_alpha=probe_reg_alpha,
    )
    within_r = run_binary_probe_suite(
        r_mark,
        r_unm,
        n_permutations=n_perm,
        seed=20,
        probe_reg_alpha=probe_reg_alpha,
    )
    excess_pooled = excess_probe_summary(within_m, within_r)

    # Causal pre-target probe at causal_tgt - 1 (zero direct target token leakage).
    pre_m_mark = extract_pre_target_residuals(tr.model, corpus.probe_marked_ids, causal_tgt)
    pre_m_unm = extract_pre_target_residuals(tr.model, corpus.probe_unmarked_ids, causal_tgt)
    pre_r_mark = extract_pre_target_residuals(ref_tr.model, corpus.probe_marked_ids, causal_tgt)
    pre_r_unm = extract_pre_target_residuals(ref_tr.model, corpus.probe_unmarked_ids, causal_tgt)
    pre_within_m = run_binary_probe_suite(
        pre_m_mark,
        pre_m_unm,
        n_permutations=n_perm,
        seed=30,
        probe_reg_alpha=probe_reg_alpha,
    )
    pre_within_r = run_binary_probe_suite(
        pre_r_mark,
        pre_r_unm,
        n_permutations=n_perm,
        seed=30,
        probe_reg_alpha=probe_reg_alpha,
    )
    excess_pre = excess_probe_summary(pre_within_m, pre_within_r)

    geom = evaluate_cross_model_geometry(
        tr.model,
        ref_tr.model,
        corpus.probe_marked_ids,
        corpus.probe_unmarked_ids,
        anchor_ids,
        non_anchor_ids,
    )
    cos_shift = anchor_pair_cosine_shift(
        tr.model,
        ref_tr.model,
        corpus.probe_marked_ids,
        anchor_ids,
        non_anchor_ids,
    )
    chain = compute_provenance_chain(
        tr.model,
        corpus.probe_marked_ids,
        corpus.probe_unmarked_ids,
        anchor_ids,
        pos,
    )
    patches = causal_activation_patching(
        tr.model,
        corpus.probe_marked_ids[:32],
        corpus.probe_unmarked_ids[:32],
        upstream_pos,
        causal_tgt,
    )

    prof = excess_pre["excess_selectivity_by_layer"]
    assert isinstance(prof, list)
    prof_div = (
        asdict(profile_divergence(prof, token_profile)) if token_profile is not None else None
    )

    out: dict[str, Any] = {
        "marker_type": mtype.value,
        "density": corpus.marker_config.density,
        "pmi_nats_target": corpus.marker_config.pmi_nats,
        "shift_delta": corpus.marker_config.shift_delta,
        "randomise_positions": corpus.marker_config.randomise_positions,
        "n_redundant_copies": corpus.marker_config.n_redundant_copies,
        "corpus_audit": corpus.metadata["train"],
        "val_loss": tr.val_loss,
        "val_ppl": tr.val_ppl,
        "wall_seconds": tr.wall_seconds,
        "grad_l2_diff_step100": g100,
        "grad_noise_l2_step100": gn100,
        "grad_snapshots": tr.gradient_snapshots,
        "tost_vs_ref": asdict(tost),
        "anchor_nll_sigma": anc_nll_sigma,
        "anchor_nll_ref": anc_nll_ref,
        "anchor_nll_delta": anc_nll_sigma - anc_nll_ref,
        "passivity": asdict(pi),
        "naive_max_acc": max(r.accuracy for r in naive),
        "naive_by_layer": [r.accuracy for r in naive],
        "excess_pooled": excess_pooled,
        "excess_pre_target": excess_pre,
        "within_sigma_pre_target": [asdict(r) for r in pre_within_m],
        "geometry": [asdict(g) for g in geom],
        "anchor_cosine_shift": cos_shift,
        "provenance_chain": [asdict(c) for c in chain],
        "causal_patching": [asdict(p) for p in patches],
        "profile_div_vs_token_baseline": prof_div,
    }

    if run_sae_and_captum:
        cap = captum_anchor_attributions(
            tr.model,
            corpus.probe_marked_ids[:12],
            target_pos=causal_tgt,
            anchor_positions=upstream_pos,
            pad_id=corpus.vocab.pad_id,
            n_steps=8,
        )
        last_l = tr.model.config.n_layers
        dom_acts, dom_labels = _domain_acts(tr.model, corpus, layer_idx=last_l)
        sae, sae_m = train_sae(
            np.concatenate([m_mark[last_l], m_unm[last_l]], axis=0),
            expansion_factor=4,
            l1_coeff=1e-3,
            steps=sae_steps,
            batch_size=64,
            seed=0,
        )
        sup = evaluate_superposition(
            sae, m_mark[last_l], m_unm[last_l], dom_acts, dom_labels, sae_m
        )
        out["captum_lig"] = asdict(cap)
        out["sae_last_layer"] = asdict(sup)
    return out


def _save_json(payload: dict[str, Any]) -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


def _generate_figures(data: dict[str, Any]) -> None:
    OUT_PLOTS.mkdir(parents=True, exist_ok=True)

    # Figure 1: H3 confound check & H1 passivity / anchor NLL deltas across families.
    fig, axes = plt.subplots(1, 2, figsize=(11.5, 4.8))
    clean_pairs = data["controls"]["clean_pairs"]
    ctrl_same = data["controls"]["random_ctrl_same_seed"]
    ctrl_diff = data["controls"]["random_ctrl_diff_seed"]
    labels = [
        "clean s0 vs s1",
        "clean s0 vs s2",
        "clean s1 vs s2",
        "rand ctrl (same seed)",
        "rand ctrl (diff seed)",
        "struct d=0.05",
        "token d=0.05",
        "synonym d=0.20",
        "oow rand d=0.20",
    ]
    naive_vals = [
        clean_pairs["s0_vs_s1"]["naive_max_acc"],
        clean_pairs["s0_vs_s2"]["naive_max_acc"],
        clean_pairs["s1_vs_s2"]["naive_max_acc"],
        ctrl_same["naive_max_acc"],
        ctrl_diff["naive_max_acc"],
        data["density_sweep"]["structural_cooccur_d0.05"]["mean"]["naive_max_acc"],
        data["density_sweep"]["token_baseline_d0.05"]["mean"]["naive_max_acc"],
        data["nullspace_candidates"]["synonym_d0.20"]["mean"]["naive_max_acc"],
        data["nullspace_candidates"]["oow_rand_d0.20"]["mean"]["naive_max_acc"],
    ]
    colours = [BLUE, BLUE, BLUE, GREEN, GREEN, RUST, RUST, RUST, RUST]
    y = np.arange(len(labels))
    axes[0].barh(y, naive_vals, color=colours, alpha=0.88)
    axes[0].axvline(0.5, color=INK, linestyle="--", linewidth=0.9, label="Chance (0.50)")
    axes[0].set_xlim(0.4, 1.05)
    axes[0].set_yticks(y)
    axes[0].set_yticklabels(labels, fontsize=8.2)
    axes[0].set_xlabel("Max layer accuracy (naive Sec. 6.4 probe)")
    axes[0].set_title("(a) Cross-model probe confound (H3)", fontsize=10, color=INK)
    axes[0].grid(axis="x", color=GREY)

    fam_names = [
        "token d=0.05",
        "struct d=0.05",
        "struct d=0.20",
        "pmi=0.0",
        "pmi=2.0",
        "synonym d=0.20",
        "oow fixed d=0.20",
        "oow rand d=0.20",
        "dist delta=0.20",
    ]
    anc_deltas = [
        data["density_sweep"]["token_baseline_d0.05"]["mean"]["anchor_nll_delta"],
        data["density_sweep"]["structural_cooccur_d0.05"]["mean"]["anchor_nll_delta"],
        data["density_sweep"]["structural_cooccur_d0.2"]["mean"]["anchor_nll_delta"],
        data["pmi_sweep"]["pmi_0.0"]["anchor_nll_delta"],
        data["pmi_sweep"]["pmi_2.0"]["anchor_nll_delta"],
        data["nullspace_candidates"]["synonym_d0.20"]["mean"]["anchor_nll_delta"],
        data["nullspace_candidates"]["oow_fixed_d0.20"]["anchor_nll_delta"],
        data["nullspace_candidates"]["oow_rand_d0.20"]["mean"]["anchor_nll_delta"],
        data["distributional_sweep"]["delta_0.20"]["anchor_nll_delta"],
    ]
    c2 = [GREEN if abs(v) < 0.05 else RUST for v in anc_deltas]
    y2 = np.arange(len(fam_names))
    axes[1].barh(y2, anc_deltas, color=c2, alpha=0.88)
    axes[1].axvline(0.0, color=INK, linewidth=1.0)
    axes[1].axvline(-0.05, color=GREEN, linestyle="--", linewidth=1.0, label="Passivity bound")
    axes[1].set_yticks(y2)
    axes[1].set_yticklabels(fam_names, fontsize=8.2)
    axes[1].set_xlabel("Anchor NLL delta vs clean (nats; <0 = learned)")
    axes[1].set_title("(b) Loss null-space adherence (H1)", fontsize=10, color=INK)
    axes[1].legend(fontsize=7.5)
    axes[1].grid(axis="x", color=GREY)
    fig.tight_layout()
    fig.savefig(OUT_PLOTS / "fig1_confound_and_passivity.png", dpi=180)
    plt.close(fig)

    # Figure 2: Density curves and marginal-matched PMI sweep.
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
    dens = [0.001, 0.005, 0.02, 0.05, 0.10, 0.20]
    s_nll = [
        data["density_sweep"][f"structural_cooccur_d{d}"]["mean"]["anchor_nll_delta"] for d in dens
    ]
    t_nll = [
        data["density_sweep"][f"token_baseline_d{d}"]["mean"]["anchor_nll_delta"] for d in dens
    ]
    s_pre = [
        data["density_sweep"][f"structural_cooccur_d{d}"]["mean"]["max_excess_pre_sel"]
        for d in dens
    ]
    t_pre = [
        data["density_sweep"][f"token_baseline_d{d}"]["mean"]["max_excess_pre_sel"] for d in dens
    ]
    axes[0].plot(dens, s_nll, "o-", color=BLUE, label="Structural NLL delta")
    axes[0].plot(dens, t_nll, "s--", color=RUST, label="Token baseline NLL delta")
    axes[0].axhline(-0.05, color=GREEN, linestyle=":", label="Passivity bound (-0.05)")
    axes[0].set_xscale("log")
    axes[0].set_xlabel("Marker density rho (log scale)")
    axes[0].set_ylabel("Anchor NLL delta vs clean (nats)")
    axes[0].set_title("(a) Density sweep: optimisation pull", fontsize=10, color=INK)
    axes[0].legend(fontsize=7.5)
    axes[0].grid(color=GREY)

    pmis = [0.0, 0.25, 0.5, 1.0, 2.0, 3.0, 4.0]
    p_vs_zero_nll = [data["pmi_sweep"][f"pmi_{p}"]["anchor_nll_delta_vs_pmi0"] for p in pmis]
    p_vs_zero_pre = [data["pmi_sweep"][f"pmi_{p}"]["max_excess_pre_sel_vs_pmi0"] for p in pmis]
    ax2 = axes[1]
    ax2.plot(pmis, p_vs_zero_nll, "o-", color=BLUE, label="Anchor NLL delta vs PMI=0")
    ax2.axhline(0.0, color=INK, linewidth=0.8)
    ax2.set_xlabel("Target PMI (nats, fixed marginal=0.20)")
    ax2.set_ylabel("Anchor NLL delta vs PMI=0 (nats)", color=BLUE)
    ax2_r = ax2.twinx()
    ax2_r.plot(pmis, p_vs_zero_pre, "^--", color=RUST, label="Pre-target excess sel vs PMI=0")
    ax2_r.set_ylabel("Max pre-target excess selectivity", color=RUST)
    ax2.set_title("(b) Marginal-matched PMI sweep (H1, H4)", fontsize=10, color=INK)
    ax2.grid(color=GREY)
    _ = (s_pre, t_pre)
    fig.tight_layout()
    fig.savefig(OUT_PLOTS / "fig2_pmi_and_density_curves.png", dpi=180)
    plt.close(fig)

    # Figure 3: Causal patching and pre-target depth profiles.
    fig, axes = plt.subplots(1, 2, figsize=(11.2, 4.4))
    for label, entry, col, style in (
        ("token d=0.05", data["density_sweep"]["token_baseline_d0.05"]["seed0"], RUST, "s--"),
        ("struct d=0.05", data["density_sweep"]["structural_cooccur_d0.05"]["seed0"], BLUE, "o-"),
        ("struct d=0.20", data["density_sweep"]["structural_cooccur_d0.2"]["seed0"], GREEN, "^-"),
        (
            "struct rand-slot d=0.20",
            data["edge_cases"]["random_slot_d0.20"],
            INK,
            "d:",
        ),
    ):
        pre_curve = entry["excess_pre_target"]["excess_selectivity_by_layer"]
        axes[0].plot(range(len(pre_curve)), pre_curve, style, color=col, label=label)
        patch_curve = [p["causal_specificity"] for p in entry["causal_patching"]]
        axes[1].plot(range(len(patch_curve)), patch_curve, style, color=col, label=label)
    axes[0].axhline(0.0, color=INK, linewidth=0.8)
    axes[0].set_xlabel("Layer (0 = embeddings)")
    axes[0].set_ylabel("Pre-target excess selectivity")
    axes[0].set_title("(a) Causal pre-target probe depth profile", fontsize=10, color=INK)
    axes[0].legend(fontsize=7.5)
    axes[0].grid(color=GREY)

    axes[1].axhline(0.0, color=INK, linewidth=0.8)
    axes[1].set_xlabel("Transformer block patched")
    axes[1].set_ylabel("Causal specificity (anchor - ctrl logit drop)")
    axes[1].set_title("(b) TransformerLens causal patching (H6)", fontsize=10, color=INK)
    axes[1].legend(fontsize=7.5)
    axes[1].grid(color=GREY)
    fig.tight_layout()
    fig.savefig(OUT_PLOTS / "fig3_provenance_and_patching.png", dpi=180)
    plt.close(fig)

    # Figure 4: Weight decay erasure, training trajectory, and post-training overwrite.
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 4.1))
    wds = [0.0, 0.01, 0.1, 0.5]
    wd_s = [
        data["edge_cases"]["weight_decay"][f"struct_d0.20_wd{w}"]["anchor_nll_delta"] for w in wds
    ]
    wd_syn = [
        data["edge_cases"]["weight_decay"][f"synonym_d0.20_wd{w}"]["anchor_nll_delta"] for w in wds
    ]
    axes[0].plot(wds, wd_s, "o-", color=BLUE, label="struct d=0.20")
    axes[0].plot(wds, wd_syn, "s--", color=GREEN, label="synonym d=0.20")
    axes[0].axhline(0.0, color=INK, linewidth=0.8)
    axes[0].set_xlabel("AdamW weight decay")
    axes[0].set_ylabel("Anchor NLL delta (nats)")
    axes[0].set_title("(a) Weight decay effect", fontsize=9.5, color=INK)
    axes[0].legend(fontsize=7.5)
    axes[0].grid(color=GREY)

    traj = data["training_trajectory"]
    for label, col in (
        ("token_baseline_d0.05", RUST),
        ("structural_cooccur_d0.05", BLUE),
        ("structural_cooccur_d0.20", GREEN),
        ("nullspace_synonym_d0.20", INK),
    ):
        pts = traj[label]
        axes[1].plot(
            [p["step"] for p in pts],
            [p["anchor_nll_delta"] for p in pts],
            "o-",
            color=col,
            label=label.replace("_", " "),
        )
    axes[1].axhline(0.0, color=INK, linewidth=0.8)
    axes[1].set_xlabel("Training step")
    axes[1].set_ylabel("Anchor NLL delta (nats)")
    axes[1].set_title("(b) Learning trajectory", fontsize=9.5, color=INK)
    axes[1].legend(fontsize=6.8)
    axes[1].grid(color=GREY)

    ow = data["post_training_overwrite"]
    for label, col in (
        ("token_baseline_d0.05", RUST),
        ("structural_cooccur_d0.05", BLUE),
        ("structural_cooccur_d0.20", GREEN),
        ("pmi_2.0", INK),
    ):
        pts = ow[label]
        axes[2].plot(
            [p["ft_steps"] for p in pts],
            [p["anchor_nll_delta"] for p in pts],
            "o-",
            color=col,
            label=label.replace("_", " "),
        )
    axes[2].axhline(0.0, color=INK, linewidth=0.8)
    axes[2].set_xlabel("Clean fine-tuning steps")
    axes[2].set_ylabel("Anchor NLL delta (nats)")
    axes[2].set_title("(c) Post-training overwrite (Sec. 7.4)", fontsize=9.5, color=INK)
    axes[2].legend(fontsize=6.8)
    axes[2].grid(color=GREY)
    fig.tight_layout()
    fig.savefig(OUT_PLOTS / "fig4_edge_cases_and_dynamics.png", dpi=180)
    plt.close(fig)


def _mean_summary(seed_runs: list[dict[str, Any]]) -> dict[str, Any]:
    return {
        "n_seeds": len(seed_runs),
        "val_loss": float(np.mean([r["val_loss"] for r in seed_runs])),
        "val_loss_std": float(np.std([r["val_loss"] for r in seed_runs])),
        "anchor_nll_delta": float(np.mean([r["anchor_nll_delta"] for r in seed_runs])),
        "anchor_nll_delta_std": float(np.std([r["anchor_nll_delta"] for r in seed_runs])),
        "grad_ratio_vs_noise": float(
            np.mean([r["passivity"]["grad_ratio_vs_noise"] for r in seed_runs])
        ),
        "passivity_pass_rate": float(
            np.mean([1.0 if r["passivity"]["passivity_flag_pi"] else 0.0 for r in seed_runs])
        ),
        "tost_pass_rate": float(
            np.mean([1.0 if r["tost_vs_ref"]["equivalent"] else 0.0 for r in seed_runs])
        ),
        "naive_max_acc": float(np.mean([r["naive_max_acc"] for r in seed_runs])),
        "max_excess_pooled_sel": float(
            np.mean([r["excess_pooled"]["max_excess_selectivity"] for r in seed_runs])
        ),
        "max_excess_pre_sel": float(
            np.mean([r["excess_pre_target"]["max_excess_selectivity"] for r in seed_runs])
        ),
        "max_causal_specificity": float(
            np.mean(
                [
                    max((p["causal_specificity"] for p in r["causal_patching"]), default=0.0)
                    for r in seed_runs
                ]
            )
        ),
        "mean_cka_marked": float(
            np.mean([np.mean([g["cka_marked"] for g in r["geometry"]]) for r in seed_runs])
        ),
        "mean_rsa_anchors": float(
            np.mean([np.mean([g["rsa_anchors"] for g in r["geometry"]]) for r in seed_runs])
        ),
        "mean_procrustes_res": float(
            np.mean(
                [
                    np.mean([g["procrustes_anchor_residual"] for g in r["geometry"]])
                    for r in seed_runs
                ]
            )
        ),
    }


def main() -> None:
    t0 = time.perf_counter()
    c_cfg = CorpusConfig(seq_len=64, n_train=1024, n_val=192, n_probe=160, seed=0)
    clean_corpus = generate_corpus(c_cfg, MarkerConfig(marker_type=MarkerType.CLEAN, seed=0))
    vocab_size = clean_corpus.vocab.size
    m_tiny = ModelConfig.tiny_2l(vocab_size=vocab_size, max_seq_len=64)
    anchor_ids = tuple(
        clean_corpus.vocab.require_id(w) for w in ("eigenvalue", "glacier", "ribosome")
    )
    non_anc = clean_corpus.vocab.non_anchor_neutral_ids(set(anchor_ids))[:12]
    max_steps = 250
    seeds = (0, 1, 2)

    resume = "--resume" in sys.argv
    if resume and OUT_JSON.exists():
        results = json.loads(OUT_JSON.read_text(encoding="utf-8"))
        print(f"Resuming from {OUT_JSON}...", flush=True)
    else:
        results = {
            "meta": {
                "python_version": sys.version.split()[0],
                "torch_version": torch.__version__,
                "corpus_config": asdict(c_cfg),
                "base_model": asdict(m_tiny),
                "max_steps": max_steps,
                "seeds": list(seeds),
                "probe_reg_alpha": 10.0,
            },
            "controls": {},
            "density_sweep": {},
            "pmi_sweep": {},
            "nullspace_candidates": {},
            "distributional_sweep": {},
            "edge_cases": {},
            "architecture_matrix": {},
            "training_trajectory": {},
            "post_training_overwrite": {},
        }

    # 1. Multi-seed clean baselines and matched random-edit controls.
    print("[1/8] Preparing 3 clean seeds (training needed for downstream evals)...", flush=True)
    clean_runs = {
        s: train_minigpt(
            m_tiny, TrainConfig(batch_size=32, max_steps=max_steps, seed=s), clean_corpus
        )
        for s in seeds
    }
    results["meta"]["git_commit"] = clean_runs[0].git_commit
    ref_struct = generate_corpus(
        c_cfg,
        MarkerConfig(marker_type=MarkerType.STRUCTURAL_COOCCUR, density=0.05, seed=2),
    )
    if not results["controls"]:
        results["controls"]["clean_losses"] = {
            f"s{s}": {"val_loss": r.val_loss, "val_ppl": r.val_ppl} for s, r in clean_runs.items()
        }
        clean_pairs: dict[str, Any] = {}
        for a, b in ((0, 1), (0, 2), (1, 2)):
            clean_pairs[f"s{a}_vs_s{b}"] = _eval_pair(
                clean_runs[a],
                clean_runs[b],
                ref_struct,
                anchor_ids,
                non_anc,
                n_perm=100,
                run_sae_and_captum=False,
            )
        results["controls"]["clean_pairs"] = clean_pairs

        ctrl_corpus = generate_corpus(
            c_cfg,
            MarkerConfig(
                marker_type=MarkerType.RANDOM_CTRL,
                density=0.05,
                target_token_edits=int(ref_struct.metadata["train"]["n_modified_tokens"]),
                seed=99,
            ),
        )
        for label, s_ctrl in (("random_ctrl_same_seed", 0), ("random_ctrl_diff_seed", 1)):
            ctr = train_minigpt(
                m_tiny,
                TrainConfig(batch_size=32, max_steps=max_steps, seed=s_ctrl),
                ctrl_corpus,
                clean_reference_train_ids=clean_corpus.train_ids,
            )
            results["controls"][label] = _eval_pair(
                ctr,
                clean_runs[0],
                ref_struct,
                anchor_ids,
                non_anc,
                n_perm=100,
                run_sae_and_captum=False,
            )
        _save_json(results)
    else:
        print("  -> controls already saved, skipping evals.", flush=True)

    # 2. Multi-seed density sweep (structural & token baseline).
    token_profile_ref: list[float] | None = None
    if len(results["density_sweep"]) == 12:
        print("[2/8] density_sweep already complete (12 cells), skipping.", flush=True)
        tb_ref = results["density_sweep"]["token_baseline_d0.05"]["seed0"]
        token_profile_ref = [
            float(x) for x in tb_ref["excess_pre_target"]["excess_selectivity_by_layer"]
        ]
    else:
        print("[2/8] Running 3-seed density sweeps (0.001 to 0.20)...", flush=True)
        for mtype in (MarkerType.TOKEN_BASELINE, MarkerType.STRUCTURAL_COOCCUR):
            for density in (0.001, 0.005, 0.02, 0.05, 0.10, 0.20):
                key = f"{mtype.value}_d{density}"
                m_cfg = MarkerConfig(marker_type=mtype, density=density, seed=2)
                corp = generate_corpus(c_cfg, m_cfg)
                seed_evals: list[dict[str, Any]] = []
                for s in seeds:
                    tr = train_minigpt(
                        m_tiny,
                        TrainConfig(batch_size=32, max_steps=max_steps, seed=s),
                        corp,
                        clean_reference_train_ids=clean_corpus.train_ids,
                    )
                    ev = _eval_pair(
                        tr,
                        clean_runs[s],
                        corp,
                        anchor_ids,
                        non_anc,
                        n_perm=100,
                        run_sae_and_captum=(s == 0 and density in (0.05, 0.20)),
                        token_profile=token_profile_ref,
                    )
                    if mtype == MarkerType.TOKEN_BASELINE and density == 0.05 and s == 0:
                        prof = ev["excess_pre_target"]["excess_selectivity_by_layer"]
                        token_profile_ref = [float(x) for x in prof]
                    seed_evals.append(ev)
                results["density_sweep"][key] = {
                    "mean": _mean_summary(seed_evals),
                    "seed0": seed_evals[0],
                }
        _save_json(results)

    # 3. Marginal-matched PMI sweep (baseline = pmi_0.0!).
    print("[3/8] Running marginal-matched PMI sweep (0.0 to 4.0 nats)...", flush=True)
    pmi0_corp = generate_corpus(
        c_cfg,
        MarkerConfig(
            marker_type=MarkerType.STRUCTURAL_PMI_SWEEP, density=0.20, pmi_nats=0.0, seed=3
        ),
    )
    pmi0_tr = train_minigpt(
        m_tiny,
        TrainConfig(batch_size=32, max_steps=max_steps, seed=0),
        pmi0_corp,
        clean_reference_train_ids=clean_corpus.train_ids,
    )
    pmi_models: dict[float, tuple[TrainResult, GeneratedCorpus]] = {0.0: (pmi0_tr, pmi0_corp)}
    for pmi in (0.0, 0.25, 0.5, 1.0, 2.0, 3.0, 4.0):
        if pmi == 0.0:
            tr, corp = pmi0_tr, pmi0_corp
        else:
            corp = generate_corpus(
                c_cfg,
                MarkerConfig(
                    marker_type=MarkerType.STRUCTURAL_PMI_SWEEP,
                    density=0.20,
                    pmi_nats=pmi,
                    seed=3,
                ),
            )
            tr = train_minigpt(
                m_tiny,
                TrainConfig(batch_size=32, max_steps=max_steps, seed=0),
                corp,
                clean_reference_train_ids=clean_corpus.train_ids,
            )
            pmi_models[pmi] = (tr, corp)
        ev_clean = _eval_pair(
            tr,
            clean_runs[0],
            corp,
            anchor_ids,
            non_anc,
            n_perm=100,
            run_sae_and_captum=(pmi in (0.0, 2.0, 4.0)),
            token_profile=token_profile_ref,
        )
        ev_zero = _eval_pair(
            tr,
            pmi0_tr,
            corp,
            anchor_ids,
            non_anc,
            n_perm=100,
            run_sae_and_captum=False,
        )
        ev_clean["anchor_nll_delta_vs_pmi0"] = ev_zero["anchor_nll_delta"]
        ev_clean["max_excess_pre_sel_vs_pmi0"] = ev_zero["excess_pre_target"][
            "max_excess_selectivity"
        ]
        ev_clean["mean_cka_vs_pmi0"] = float(
            np.mean([g["cka_marked"] for g in ev_zero["geometry"]])
        )
        results["pmi_sweep"][f"pmi_{pmi}"] = ev_clean
    _save_json(results)

    # 4. Stricter null-space candidates (3 seeds each for core cells).
    print("[4/8] Running stricter null-space candidates and distributional shifts...", flush=True)
    for label, m_cfg in (
        ("synonym_d0.05", MarkerConfig(MarkerType.NULLSPACE_SYNONYM_SWAP, density=0.05, seed=5)),
        ("synonym_d0.20", MarkerConfig(MarkerType.NULLSPACE_SYNONYM_SWAP, density=0.20, seed=5)),
        ("synonym_d0.50", MarkerConfig(MarkerType.NULLSPACE_SYNONYM_SWAP, density=0.50, seed=5)),
        (
            "oow_rand_d0.05",
            MarkerConfig(
                MarkerType.NULLSPACE_OUT_OF_WINDOW,
                density=0.05,
                randomise_positions=True,
                seed=6,
            ),
        ),
        (
            "oow_rand_d0.20",
            MarkerConfig(
                MarkerType.NULLSPACE_OUT_OF_WINDOW,
                density=0.20,
                randomise_positions=True,
                seed=6,
            ),
        ),
        (
            "oow_rand_d0.50",
            MarkerConfig(
                MarkerType.NULLSPACE_OUT_OF_WINDOW,
                density=0.50,
                randomise_positions=True,
                seed=6,
            ),
        ),
    ):
        corp = generate_corpus(c_cfg, m_cfg)
        evals = []
        for s in seeds:
            tr = train_minigpt(
                m_tiny,
                TrainConfig(batch_size=32, max_steps=max_steps, seed=s),
                corp,
                clean_reference_train_ids=clean_corpus.train_ids,
            )
            evals.append(
                _eval_pair(
                    tr,
                    clean_runs[s],
                    corp,
                    anchor_ids,
                    non_anc,
                    n_perm=100,
                    run_sae_and_captum=(s == 0 and "d0.20" in label),
                )
            )
        results["nullspace_candidates"][label] = {"mean": _mean_summary(evals), "seed0": evals[0]}

    # Fixed-slot OOW contrast (shows why randomising positions is necessary).
    oow_fixed_corp = generate_corpus(
        c_cfg,
        MarkerConfig(
            MarkerType.NULLSPACE_OUT_OF_WINDOW,
            density=0.20,
            randomise_positions=False,
            seed=6,
        ),
    )
    oow_fixed_tr = train_minigpt(
        m_tiny,
        TrainConfig(batch_size=32, max_steps=max_steps, seed=0),
        oow_fixed_corp,
        clean_reference_train_ids=clean_corpus.train_ids,
    )
    results["nullspace_candidates"]["oow_fixed_d0.20"] = _eval_pair(
        oow_fixed_tr,
        clean_runs[0],
        oow_fixed_corp,
        anchor_ids,
        non_anc,
        n_perm=100,
        run_sae_and_captum=False,
    )

    for delta in (0.02, 0.05, 0.10, 0.20, 0.35, 0.48):
        corp = generate_corpus(
            c_cfg,
            MarkerConfig(MarkerType.DISTRIBUTIONAL_SHIFT, density=0.50, shift_delta=delta, seed=7),
        )
        tr = train_minigpt(
            m_tiny,
            TrainConfig(batch_size=32, max_steps=max_steps, seed=0),
            corp,
            clean_reference_train_ids=clean_corpus.train_ids,
        )
        results["distributional_sweep"][f"delta_{delta:.2f}"] = _eval_pair(
            tr,
            clean_runs[0],
            corp,
            anchor_ids,
            non_anc,
            n_perm=100,
            run_sae_and_captum=(delta == 0.20),
        )
    _save_json(results)

    # 5. Edge cases: random-slot, redundancy, anchors, weight decay, dropout, probe alpha.
    print(
        "[5/8] Running edge-case ablations (slots, redundancy, wd, dropout, alpha)...", flush=True
    )
    rand_slot_corp = generate_corpus(
        c_cfg,
        MarkerConfig(MarkerType.STRUCTURAL_COOCCUR, density=0.20, randomise_positions=True, seed=2),
    )
    rand_slot_tr = train_minigpt(
        m_tiny,
        TrainConfig(batch_size=32, max_steps=max_steps, seed=0),
        rand_slot_corp,
        clean_reference_train_ids=clean_corpus.train_ids,
    )
    results["edge_cases"]["random_slot_d0.20"] = _eval_pair(
        rand_slot_tr,
        clean_runs[0],
        rand_slot_corp,
        anchor_ids,
        non_anc,
        n_perm=100,
        run_sae_and_captum=True,
    )

    redundant: dict[str, Any] = {}
    for copies in (1, 2, 3):
        corp = generate_corpus(
            c_cfg,
            MarkerConfig(
                MarkerType.STRUCTURAL_COOCCUR,
                density=0.05,
                n_redundant_copies=copies,
                seed=2,
            ),
        )
        tr = train_minigpt(
            m_tiny,
            TrainConfig(batch_size=32, max_steps=max_steps, seed=0),
            corp,
            clean_reference_train_ids=clean_corpus.train_ids,
        )
        redundant[f"copies_{copies}"] = _eval_pair(
            tr,
            clean_runs[0],
            corp,
            anchor_ids,
            non_anc,
            n_perm=100,
            run_sae_and_captum=True,
        )
    results["edge_cases"]["redundant_embedding_d0.05"] = redundant

    wd_out: dict[str, Any] = {}
    s20_corp = generate_corpus(
        c_cfg, MarkerConfig(MarkerType.STRUCTURAL_COOCCUR, density=0.20, seed=2)
    )
    syn20_corp = generate_corpus(
        c_cfg, MarkerConfig(MarkerType.NULLSPACE_SYNONYM_SWAP, density=0.20, seed=5)
    )
    for wd in (0.0, 0.01, 0.1, 0.5):
        c_wd = train_minigpt(
            m_tiny,
            TrainConfig(batch_size=32, max_steps=max_steps, weight_decay=wd, seed=0),
            clean_corpus,
        )
        s_wd = train_minigpt(
            m_tiny,
            TrainConfig(batch_size=32, max_steps=max_steps, weight_decay=wd, seed=0),
            s20_corp,
            clean_reference_train_ids=clean_corpus.train_ids,
        )
        y_wd = train_minigpt(
            m_tiny,
            TrainConfig(batch_size=32, max_steps=max_steps, weight_decay=wd, seed=0),
            syn20_corp,
            clean_reference_train_ids=clean_corpus.train_ids,
        )
        wd_out[f"struct_d0.20_wd{wd}"] = _eval_pair(
            s_wd, c_wd, s20_corp, anchor_ids, non_anc, n_perm=80, run_sae_and_captum=False
        )
        wd_out[f"synonym_d0.20_wd{wd}"] = _eval_pair(
            y_wd, c_wd, syn20_corp, anchor_ids, non_anc, n_perm=80, run_sae_and_captum=False
        )
    results["edge_cases"]["weight_decay"] = wd_out

    drop_out: dict[str, Any] = {}
    for drop in (0.0, 0.1, 0.2):
        md = ModelConfig(
            vocab_size=vocab_size,
            n_layers=2,
            n_heads=4,
            d_model=64,
            d_mlp=256,
            max_seq_len=64,
            dropout=drop,
        )
        cd = train_minigpt(
            md, TrainConfig(batch_size=32, max_steps=max_steps, seed=0), clean_corpus
        )
        sd = train_minigpt(
            md,
            TrainConfig(batch_size=32, max_steps=max_steps, seed=0),
            s20_corp,
            clean_reference_train_ids=clean_corpus.train_ids,
        )
        drop_out[f"struct_d0.20_drop{drop}"] = _eval_pair(
            sd, cd, s20_corp, anchor_ids, non_anc, n_perm=80, run_sae_and_captum=False
        )
    results["edge_cases"]["dropout"] = drop_out

    # Probe regularisation sensitivity sweep.
    reg_out: dict[str, Any] = {}
    s20_tr0 = train_minigpt(
        m_tiny,
        TrainConfig(batch_size=32, max_steps=max_steps, seed=0),
        s20_corp,
        clean_reference_train_ids=clean_corpus.train_ids,
    )
    pm_s = extract_pre_target_residuals(s20_tr0.model, s20_corp.probe_marked_ids, 42)
    pu_s = extract_pre_target_residuals(s20_tr0.model, s20_corp.probe_unmarked_ids, 42)
    pm_c = extract_pre_target_residuals(clean_runs[0].model, s20_corp.probe_marked_ids, 42)
    pu_c = extract_pre_target_residuals(clean_runs[0].model, s20_corp.probe_unmarked_ids, 42)
    for alpha in (0.1, 1.0, 10.0, 100.0):
        ps = run_binary_probe_suite(pm_s, pu_s, n_permutations=80, seed=0, probe_reg_alpha=alpha)
        pc = run_binary_probe_suite(pm_c, pu_c, n_permutations=80, seed=0, probe_reg_alpha=alpha)
        reg_out[f"alpha_{alpha}"] = {
            "sigma_selectivity": [r.selectivity for r in ps],
            "clean_selectivity": [r.selectivity for r in pc],
            "excess_selectivity": [
                s.selectivity - c.selectivity for s, c in zip(ps, pc, strict=True)
            ],
        }
    results["edge_cases"]["probe_reg_sweep"] = reg_out

    # Alternate neutral high-frequency anchor words test (sparse vs common targeting).
    alt_anchors = ("table", "clock", "window")
    alt_corp = generate_corpus(
        c_cfg,
        MarkerConfig(
            MarkerType.STRUCTURAL_COOCCUR,
            density=0.20,
            anchor_words=alt_anchors,
            seed=2,
        ),
    )
    alt_tr = train_minigpt(
        m_tiny,
        TrainConfig(batch_size=32, max_steps=max_steps, seed=0),
        alt_corp,
        clean_reference_train_ids=clean_corpus.train_ids,
    )
    alt_ids = tuple(clean_corpus.vocab.require_id(w) for w in alt_anchors)
    results["edge_cases"]["neutral_anchor_swap_d0.20"] = _eval_pair(
        alt_tr,
        clean_runs[0],
        alt_corp,
        alt_ids,
        non_anc,
        n_perm=80,
        run_sae_and_captum=False,
    )
    _save_json(results)

    # 6. Architecture matrix: width vs depth (superposition and provenance chain).
    print("[6/8] Running architecture matrix (width vs depth)...", flush=True)
    arch_presets = {
        "tiny_2l_d64": ModelConfig.tiny_2l(vocab_size=vocab_size, max_seq_len=64),
        "wide_2l_d128": ModelConfig(
            vocab_size=vocab_size, n_layers=2, n_heads=4, d_model=128, d_mlp=512, max_seq_len=64
        ),
        "deep_6l_d64": ModelConfig(
            vocab_size=vocab_size, n_layers=6, n_heads=4, d_model=64, d_mlp=256, max_seq_len=64
        ),
        "mini_4l_d128": ModelConfig.mini_4l(vocab_size=vocab_size, max_seq_len=64),
    }
    tok05_corp = generate_corpus(
        c_cfg, MarkerConfig(MarkerType.TOKEN_BASELINE, density=0.05, seed=2)
    )
    s05_corp = generate_corpus(
        c_cfg, MarkerConfig(MarkerType.STRUCTURAL_COOCCUR, density=0.05, seed=2)
    )
    for arch_name, m_cfg in arch_presets.items():
        steps_a = 180 if m_cfg.d_model >= 128 or m_cfg.n_layers >= 6 else max_steps
        c_a = train_minigpt(
            m_cfg, TrainConfig(batch_size=32, max_steps=steps_a, seed=0), clean_corpus
        )
        arch_out: dict[str, Any] = {"param_count": c_a.param_count, "clean_val_loss": c_a.val_loss}
        for cname, corp in (
            ("token_d0.05", tok05_corp),
            ("struct_d0.05", s05_corp),
            ("struct_d0.20", s20_corp),
            ("synonym_d0.20", syn20_corp),
        ):
            t_a = train_minigpt(
                m_cfg,
                TrainConfig(batch_size=32, max_steps=steps_a, seed=0),
                corp,
                clean_reference_train_ids=clean_corpus.train_ids,
            )
            arch_out[cname] = _eval_pair(
                t_a,
                c_a,
                corp,
                anchor_ids,
                non_anc,
                n_perm=80,
                run_sae_and_captum=(cname == "struct_d0.20"),
            )
        results["architecture_matrix"][arch_name] = arch_out
    _save_json(results)

    # 7. Training trajectory snapshots.
    print("[7/8] Recording training-step marker trajectories...", flush=True)
    snap_steps = (0, 25, 50, 100, 175, 250)
    _, clean_snaps = train_with_snapshots(
        m_tiny, TrainConfig(batch_size=32, max_steps=max_steps, seed=0), clean_corpus, snap_steps
    )
    for label, corp in (
        ("token_baseline_d0.05", tok05_corp),
        ("structural_cooccur_d0.05", s05_corp),
        ("structural_cooccur_d0.20", s20_corp),
        ("nullspace_synonym_d0.20", syn20_corp),
    ):
        _, m_snaps = train_with_snapshots(
            m_tiny, TrainConfig(batch_size=32, max_steps=max_steps, seed=0), corp, snap_steps
        )
        pos = _positions(corp.marker_config.marker_type, 64)
        tgt = tuple(p for p in pos if p >= 1)
        pts: list[dict[str, Any]] = []
        for st in snap_steps:
            nll_m = eval_position_nll(m_snaps[st], corp.probe_marked_ids, tgt)
            nll_c = eval_position_nll(clean_snaps[st], corp.probe_marked_ids, tgt)
            pts.append(
                {
                    "step": st,
                    "anchor_nll_sigma": nll_m,
                    "anchor_nll_clean": nll_c,
                    "anchor_nll_delta": nll_m - nll_c,
                }
            )
        results["training_trajectory"][label] = pts
    _save_json(results)

    # 8. Section 7.4 post-training clean fine-tuning overwrite test.
    print("[8/8] Running Section 7.4 post-training overwrite tests...", flush=True)
    ow_steps = (0, 20, 60, 120)
    for label, corp in (
        ("token_baseline_d0.05", tok05_corp),
        ("structural_cooccur_d0.05", s05_corp),
        ("structural_cooccur_d0.20", s20_corp),
        ("pmi_2.0", pmi_models[2.0][1]),
    ):
        base_tr = train_minigpt(
            m_tiny,
            TrainConfig(batch_size=32, max_steps=max_steps, seed=0),
            corp,
            clean_reference_train_ids=clean_corpus.train_ids,
        )
        pos = _positions(corp.marker_config.marker_type, 64)
        tgt = tuple(p for p in pos if p >= 1)
        nll_c = eval_position_nll(clean_runs[0].model, corp.probe_marked_ids, tgt)
        ow_pts: list[dict[str, Any]] = []
        for ft_s in ow_steps:
            m_ft = (
                base_tr.model
                if ft_s == 0
                else finetune_overwrite(base_tr.model, clean_corpus.train_ids, steps=ft_s)
            )
            nll_ft = eval_position_nll(m_ft, corp.probe_marked_ids, tgt)
            patches = causal_activation_patching(
                m_ft,
                corp.probe_marked_ids[:32],
                corp.probe_unmarked_ids[:32],
                tuple(p for p in pos if p < tgt[-1]),
                tgt[-1],
            )
            ow_pts.append(
                {
                    "ft_steps": ft_s,
                    "anchor_nll_delta": nll_ft - nll_c,
                    "max_causal_specificity": max(
                        (p.causal_specificity for p in patches), default=0.0
                    ),
                }
            )
        results["post_training_overwrite"][label] = ow_pts

    results["meta"]["total_wall_seconds"] = time.perf_counter() - t0
    _save_json(results)
    _generate_figures(results)
    print(
        f"Saved {OUT_JSON} and 4 figures in {results['meta']['total_wall_seconds']:.1f}s",
        flush=True,
    )


if __name__ == "__main__":
    main()
