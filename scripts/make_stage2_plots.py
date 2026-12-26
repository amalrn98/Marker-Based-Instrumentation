"""Generate Stage 2 summary figures in academic-style palette (PNG + vector PDF)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import matplotlib
import matplotlib.pyplot as plt
import numpy as np

matplotlib.use("Agg")

INK = "#222222"
BLUE = "#2B5C8A"
BLUE_BG = "#E3EDF6"
GREEN = "#3B7A4A"
GREEN_BG = "#E4F1E7"
RUST = "#B5541C"
RUST_BG = "#F8E9DF"
GREY = "#777777"
MIST = "#F1F1F1"

SUMMARIES = Path("outputs/summaries")
PLOTS = Path("outputs/plots")


def _style() -> None:
    plt.rcParams.update(
        {
            "font.family": "serif",
            "font.serif": ["Caladea", "DejaVu Serif"],
            "axes.edgecolor": INK,
            "axes.linewidth": 0.8,
            "axes.titlesize": 10.5,
            "axes.titleweight": "bold",
            "axes.labelsize": 9.0,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "legend.fontsize": 7.8,
            "text.color": INK,
            "axes.labelcolor": INK,
            "xtick.color": INK,
            "ytick.color": INK,
            "grid.color": "#CCCCCC",
            "grid.linewidth": 0.5,
            "figure.facecolor": "white",
            "axes.facecolor": "white",
            "savefig.bbox": "tight",
            "savefig.pad_inches": 0.12,
        }
    )


def _save_fig(fig: plt.Figure, stem: str) -> None:
    PLOTS.mkdir(parents=True, exist_ok=True)
    fig.savefig(PLOTS / f"{stem}.png", dpi=200)
    fig.savefig(PLOTS / f"{stem}.pdf")
    plt.close(fig)
    print(f"Wrote {PLOTS / stem}.{{png,pdf}}", flush=True)


def _load(name: str) -> dict[str, Any] | None:
    p = SUMMARIES / name
    if not p.exists():
        return None
    return dict(json.loads(p.read_text(encoding="utf-8")))


def make_fig6(s2a: dict[str, Any], s2c: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8))

    # (a) 5-seed distributional shift.
    ax = axes[0]
    ds = s2a["distributional_5seed"]
    deltas = [0.02, 0.05, 0.10, 0.15, 0.20, 0.30, 0.45]
    ex_m = [ds[f"delta_{d:.2f}"]["mean_ex_pre"] for d in deltas]
    ex_s = [ds[f"delta_{d:.2f}"]["std_ex_pre"] for d in deltas]
    gr = [ds[f"delta_{d:.2f}"]["mean_grad_ratio"] for d in deltas]
    ax.errorbar(deltas, ex_m, yerr=ex_s, marker="o", color=BLUE, capsize=3, label="Excess pre-sel")
    ax.axhline(0.05, color=GREEN, linestyle="--", linewidth=1.0, label="Gate (+0.05)")
    ax.set_xlabel("Distributional shift delta")
    ax.set_ylabel("Excess pre-target selectivity", color=BLUE)
    ax.grid(True, axis="y")
    ax2 = ax.twinx()
    ax2.plot(deltas, gr, marker="s", color=RUST, linestyle="--", label="Grad ratio vs noise")
    ax2.set_ylabel("Grad ratio vs clean noise", color=RUST)
    ax.set_title("(a) 5-seed distributional shift")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="upper left", frameon=True)

    # (b) 5-seed dropout suppression on struct_d0.20.
    ax = axes[1]
    dp = s2a["dropout_5seed"]
    drops = [0.00, 0.05, 0.10, 0.20, 0.30]
    nll_m = [-dp[f"drop_{d:.2f}"]["mean_nll_delta"] for d in drops]
    nll_s = [dp[f"drop_{d:.2f}"]["std_nll_delta"] for d in drops]
    pat = [dp[f"drop_{d:.2f}"]["mean_patch"] for d in drops]
    ax.errorbar(
        drops, nll_m, yerr=nll_s, marker="o", color=BLUE, capsize=3, label="|Anchor NLL drop|"
    )
    ax.set_xlabel("Dropout probability")
    ax.set_ylabel("Anchor NLL reduction (nats)", color=BLUE)
    ax.grid(True, axis="y")
    ax3 = ax.twinx()
    ax3.plot(drops, pat, marker="^", color=RUST, linestyle="--", label="Causal patching")
    ax3.set_ylabel("Max causal specificity (logits)", color=RUST)
    ax.set_title("(b) 5-seed dropout suppression")
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax3.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="upper right", frameon=True)

    # (c) Optimiser amplification on struct_d0.20.
    ax = axes[2]
    opt = s2c["optimiser_ablation"]
    names = ["SGD", "SGD+mom", "AdamW"]
    keys = ["sgd_struct_d0.20", "sgd_mom_struct_d0.20", "adamw_struct_d0.20"]
    x = np.arange(len(names))
    w = 0.36
    nll_o = [-opt[k]["anchor_nll_delta"] for k in keys]
    pat_o = [opt[k]["max_causal_specificity"] for k in keys]
    ax.bar(x - w / 2, nll_o, width=w, color=BLUE, label="|Anchor NLL drop| (nats)")
    ax.set_xticks(x)
    ax.set_xticklabels(names)
    ax.set_ylabel("Anchor NLL reduction (nats)", color=BLUE)
    ax.grid(True, axis="y")
    ax4 = ax.twinx()
    ax4.bar(x + w / 2, pat_o, width=w, color=RUST, label="Causal patch (logits)")
    ax4.set_ylabel("Max causal specificity (logits)", color=RUST)
    ax.set_title("(c) Optimiser amplification")
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax4.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="upper left", frameon=True)

    fig.tight_layout()
    _save_fig(fig, "fig6_stage2a_replications")


def make_fig7(ts: dict[str, Any], s2c: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.8))

    # (a) TinyStories real English results.
    ax = axes[0]
    order = [
        ("random_ctrl_d0.05", "rand\n0.05"),
        ("synonym_swap_d0.20", "syn\n0.20"),
        ("structural_rand_d0.20", "st-rand\n0.20"),
        ("structural_fixed_d0.05", "st-fix\n0.05"),
        ("structural_fixed_d0.20", "st-fix\n0.20"),
        ("token_baseline_d0.05", "tok\n0.05"),
    ]
    labels = [lb for _, lb in order]
    nll = [-ts["conditions"][k]["anchor_nll_delta"] for k, _ in order]
    tost_pass = [ts["conditions"][k]["tost_equivalent"] for k, _ in order]
    colors = [GREEN if ok else RUST for ok in tost_pass]
    x = np.arange(len(labels))
    ax.bar(x, nll, color=colors, edgecolor=INK, linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Anchor NLL reduction (nats)")
    ax.set_title("(a) TinyStories (green=TOST pass)")
    ax.grid(True, axis="y")

    # (b) Single-sequence canary cliff (n_train=2048).
    ax = axes[1]
    cliff = s2c["canary_cliff_2048"]
    dens = [0.0005, 0.001, 0.002, 0.005, 0.01]
    n_seqs = [cliff[f"token_baseline_d{d}"]["n_marked_seqs"] for d in dens]
    tok_nll = [-cliff[f"token_baseline_d{d}"]["anchor_nll_delta"] for d in dens]
    str_nll = [-cliff[f"structural_cooccur_d{d}"]["anchor_nll_delta"] for d in dens]
    ax.plot(n_seqs, tok_nll, marker="o", color=RUST, label="token_baseline")
    ax.plot(n_seqs, str_nll, marker="s", color=BLUE, label="structural_cooccur")
    ax.axhline(0.05, color=GREEN, linestyle="--", linewidth=1.0, label="0.05 nat gate")
    ax.set_xlabel("Marked sequences (of 2,048)")
    ax.set_ylabel("Anchor NLL reduction (nats)")
    ax.set_xscale("log")
    ax.set_xticks(n_seqs)
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    ax.set_title("(b) Canary cliff (TOST passes all)")
    ax.grid(True, axis="both")
    ax.legend(frameon=True)

    # (c) 500-step clean overwrite LR sweep.
    ax = axes[2]
    ow = s2c["extreme_overwrite_500"]
    steps = [p["ft_steps"] for p in ow["token_d0.05_lr3e-04"]]
    for key, lbl, col, ls in (
        ("token_d0.05_lr1e-04", "tok lr=1e-4", RUST, ":"),
        ("token_d0.05_lr3e-04", "tok lr=3e-4", RUST, "-"),
        ("token_d0.05_lr1e-03", "tok lr=1e-3", RUST, "--"),
        ("struct_d0.20_lr1e-04", "str lr=1e-4", BLUE, ":"),
        ("struct_d0.20_lr3e-04", "str lr=3e-4", BLUE, "-"),
        ("struct_d0.20_lr1e-03", "str lr=1e-3", BLUE, "--"),
    ):
        ys = [-p["nll_delta"] for p in ow[key]]
        ax.plot(steps, ys, marker="o", markersize=3.5, color=col, linestyle=ls, label=lbl)
    ax.axhline(0.0, color=INK, linewidth=0.8)
    ax.set_xlabel("Clean fine-tuning overwrite steps")
    ax.set_ylabel("Anchor NLL reduction (nats)")
    ax.set_title("(c) 500-step overwrite asymmetry")
    ax.grid(True, axis="y")
    ax.legend(ncol=2, fontsize=6.8, frameon=True)

    fig.tight_layout()
    _save_fig(fig, "fig7_stage2b_nl_and_cliff")


def make_fig8(s2c: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10.2, 3.8))

    # (a) FPR vs TPR scatter across 6 key detectors.
    ax = axes[0]
    sm = s2c["protocol_fpr_tpr_summary"]
    items = [
        ("det_naive_sec64", "Naive Sec. 6.4\nprobe", RUST, (0.0, -26)),
        ("det_global_ppl_fail", "Global TOST\nPPL", GREY, (8, 8)),
        ("det_cka_drop", "CKA < 0.99", RUST, (-18, 10)),
        ("det_causal_patch", "Causal patch\n> 0.05", BLUE, (10, -4)),
        ("det_local_anchor_nll", "Local NLL\n/ composite", GREEN, (10, -14)),
    ]
    ax.plot([0, 1], [0, 1], color="#BBBBBB", linestyle=":", linewidth=1.0, label="Chance")
    for k, lbl, col, offset in items:
        fpr = sm[k]["fpr"]
        tpr = sm[k]["tpr"]
        ax.scatter([fpr], [tpr], s=95, color=col, edgecolor=INK, linewidth=0.8, zorder=4)
        ax.annotate(
            lbl,
            (fpr, tpr),
            textcoords="offset points",
            xytext=offset,
            fontsize=7.6,
            color=INK,
        )
    ax.set_xlim(-0.08, 1.12)
    ax.set_ylim(-0.08, 1.12)
    ax.set_xlabel("False positive rate (3 clean/random controls)")
    ax.set_ylabel("True positive rate (6 marked regimes)")
    ax.set_title("(a) Detector FPR vs TPR benchmark")
    ax.grid(True)

    # (b) Cross-window vs within-window synonym parity on mini_4l.
    ax = axes[1]
    syn = s2c["synonym_extremes_mini4l"]
    order = [
        ("cross_chunk_d0.20_5s", "Cross\n0.20 (5s)", GREEN),
        ("cross_chunk_d1.00_5s", "Cross\n1.00 (5s)", GREEN),
        ("within_window_d0.50_3s", "Within\n0.50 (3s)", RUST),
        ("within_window_d1.00_3s", "Within\n1.00 (3s)", RUST),
    ]
    x = np.arange(len(order))
    ex_m = [syn[k]["mean_ex_pre"] for k, _, _ in order]
    ex_s = [syn[k]["std_ex_pre"] for k, _, _ in order]
    cols = [c for _, _, c in order]
    ax.bar(x, ex_m, yerr=ex_s, capsize=3, color=cols, edgecolor=INK, linewidth=0.6)
    ax.set_xticks(x)
    ax.set_xticklabels([lb for _, lb, _ in order])
    ax.set_ylabel("Excess pre-target selectivity")
    ax.axhline(0.05, color=BLUE, linestyle="--", linewidth=1.0, label="Gate (+0.05)")
    ax.set_title("(b) Context-window passivity boundary (mini_4l)")
    ax.grid(True, axis="y")
    ax.legend(frameon=True, loc="upper left")

    fig.tight_layout()
    _save_fig(fig, "fig8_stage2c_protocol_roc")


def make_fig9(s2d: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.2, 3.9))

    # (a) SAE Oracle vs Highest-Variance Trap.
    ax = axes[0]
    order = [
        ("tiny2l_token_d0.05", "tok\n0.05"),
        ("tiny2l_struct_fixed_d0.05", "st-2L\n0.05"),
        ("tiny2l_struct_fixed_d0.20_s0", "st-2L\n0.20 s0"),
        ("tiny2l_struct_fixed_d0.20_s1", "st-2L\n0.20 s1"),
        ("tiny2l_synonym_cross_d0.50", "syn-X\n0.50"),
        ("tiny2l_synonym_within_d1.00", "syn-W\n1.00"),
        ("mini4l_struct_fixed_d0.20", "st-4L\n0.20"),
    ]
    x = np.arange(len(order))
    w = 0.36
    orc = [s2d["conditions"][k]["sae_4x_audit"]["top_latent_auroc"] for k, _ in order]
    var = [
        s2d["conditions"][k]["sae_4x_audit"]["outside_in_top_var_latent_auroc"] for k, _ in order
    ]
    ax.bar(x - w / 2, orc, width=w, color=BLUE, label="Oracle latent (both-sides)")
    ax.bar(x + w / 2, var, width=w, color=RUST, label="Top-variance latent (outside-in)")
    ax.axhline(0.5, color=GREY, linestyle=":", linewidth=1.0)
    ax.set_xticks(x)
    ax.set_xticklabels([lb for _, lb in order], fontsize=7.0)
    ax.set_ylim(0.45, 1.24)
    ax.set_ylabel("Single-latent AUROC")
    ax.set_title("(a) 4x SAE variance-trap gap")
    ax.grid(True, axis="y")
    ax.legend(fontsize=7.2, frameon=True, loc="upper center")

    # (b) Head patching drop vs Captum precision@K (demonstrating the tool gap).
    ax = axes[1]
    c_keys = [
        ("tiny2l_token_d0.05", "tok\n0.05"),
        ("tiny2l_struct_fixed_d0.05", "st-2L\n0.05"),
        ("tiny2l_struct_fixed_d0.20_s0", "st-2L\n0.20 s0"),
        ("tiny2l_struct_fixed_d0.20_s1", "st-2L\n0.20 s1"),
        ("tiny2l_struct_rand_d0.20", "st-rand\n0.20"),
        ("mini4l_struct_fixed_d0.20", "st-4L\n0.20"),
    ]
    xk = np.arange(len(c_keys))
    h_drop = [
        s2d["conditions"][k]["transformerlens_head_audit"]["best_patch_head"]["head_patch_drop"]
        for k, _ in c_keys
    ]
    cap_p = [s2d["conditions"][k]["captum_audit"]["precision_at_k_marked"] for k, _ in c_keys]
    ax.bar(xk - w / 2, h_drop, width=w, color=BLUE, label="Head patch drop (logits)")
    ax.set_xticks(xk)
    ax.set_xticklabels([lb for _, lb in c_keys], fontsize=7.0)
    ax.set_ylim(0.0, 3.85)
    ax.set_ylabel("Best head patch drop (logits)", color=BLUE)
    ax.grid(True, axis="y")
    ax2 = ax.twinx()
    ax2.bar(xk + w / 2, cap_p, width=w, color=GREEN, alpha=0.85, label="Captum prec@K")
    ax2.set_ylim(0.0, 1.32)
    ax2.set_ylabel("Captum precision@K", color=GREEN)
    ax.set_title("(b) Head patching vs Captum prec@K")
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, fontsize=7.2, frameon=True, loc="upper center")

    # (c) Logit-lens emergence curves.
    ax = axes[2]
    m4_m = s2d["conditions"]["mini4l_struct_fixed_d0.20"]["logit_lens_emergence"][
        "layer_probs_marked"
    ]
    m4_u = s2d["conditions"]["mini4l_struct_fixed_d0.20"]["logit_lens_emergence"][
        "layer_probs_unmarked"
    ]
    t2_m = s2d["conditions"]["tiny2l_struct_fixed_d0.20_s0"]["logit_lens_emergence"][
        "layer_probs_marked"
    ]
    tr_m = s2d["conditions"]["tiny2l_struct_rand_d0.20"]["logit_lens_emergence"][
        "layer_probs_marked"
    ]
    ax.plot(range(len(m4_m)), m4_m, marker="o", color=RUST, label="mini_4l struct fixed (marked)")
    ax.plot(
        range(len(m4_u)),
        m4_u,
        marker="o",
        color=GREEN,
        linestyle="--",
        label="mini_4l struct (unmarked)",
    )
    ax.plot(range(len(t2_m)), t2_m, marker="s", color=BLUE, label="tiny_2l struct fixed (marked)")
    ax.plot(range(len(tr_m)), tr_m, marker="^", color=GREY, linestyle=":", label="tiny_2l rand")
    ax.set_xlabel("Layer index (0 = embedding)")
    ax.set_ylabel("Mean P(true anchor target)")
    ax.set_xticks(range(len(m4_m)))
    ax.set_ylim(-0.02, 0.72)
    ax.set_title("(c) Logit-lens emergence profile")
    ax.grid(True, axis="y")
    ax.legend(fontsize=6.9, frameon=True, loc="upper left", bbox_to_anchor=(0.01, 0.99))

    fig.tight_layout()
    _save_fig(fig, "fig9_stage2d_both_sides")


def make_fig10_pathway3(py: dict[str, Any] | None, g2: dict[str, Any] | None) -> None:
    models = [(lbl, d) for lbl, d in (("Pythia-70M", py), ("GPT-2 Small (124M)", g2)) if d]
    if not models:
        return
    fig, axes = plt.subplots(1, len(models), figsize=(5.8 * len(models), 3.9), squeeze=False)
    order = [
        ("random_ctrl_d0.05", "rand\n0.05"),
        ("synonym_swap_d0.20", "syn\n0.20"),
        ("structural_rand_d0.20", "st-rand\n0.20"),
        ("structural_fixed_d0.05", "st-fix\n0.05"),
        ("structural_fixed_d0.20", "st-fix\n0.20"),
        ("token_baseline_d0.05", "tok\n0.05"),
    ]
    for col_i, (title, data) in enumerate(models):
        ax = axes[0, col_i]
        present = [(k, lb) for k, lb in order if k in data.get("conditions", {})]
        if not present:
            continue
        x = np.arange(len(present))
        nll = [-data["conditions"][k]["anchor_nll_delta"] for k, _ in present]
        tost = [data["conditions"][k]["tost_equivalent"] for k, _ in present]
        colors = [GREEN if ok else RUST for ok in tost]
        ax.bar(x, nll, color=colors, edgecolor=INK, linewidth=0.6)
        ax.set_xticks(x)
        ax.set_xticklabels([lb for _, lb in present])
        ax.set_ylabel("Anchor NLL reduction (nats)")
        ax.set_title(f"{title} on WikiText-2 (green=TOST pass)")
        ax.grid(True, axis="y")
    fig.tight_layout()
    _save_fig(fig, "fig10_stage2b_pathway3")


def main() -> None:
    _style()
    s2a = _load("stage2a_cpu_replications.json")
    ts = _load("stage2b_tinystories_cpu.json")
    s2c = _load("stage2c_extremes.json")
    s2d = _load("stage2d_both_sides.json")
    py = _load("stage2b_pathway3_EleutherAI_pythia_70m.json")
    g2 = _load("stage2b_pathway3_gpt2.json")

    if s2a and s2c:
        make_fig6(s2a, s2c)
    if ts and s2c:
        make_fig7(ts, s2c)
    if s2c:
        make_fig8(s2c)
    if s2d:
        make_fig9(s2d)
    make_fig10_pathway3(py, g2)


if __name__ == "__main__":
    main()
