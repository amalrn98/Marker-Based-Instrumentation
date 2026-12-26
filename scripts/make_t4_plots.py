"""Generate vector PDF + PNG figures for Colab T4 GPU suites (house-rules palette)."""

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
            "axes.titlesize": 10.0,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.6,
            "xtick.labelsize": 7.6,
            "ytick.labelsize": 7.6,
            "legend.fontsize": 7.2,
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


def _save(fig: plt.Figure, stem: str) -> None:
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


def make_fig11(t4: dict[str, Any]) -> None:
    # Compare TinyStories-12.3M, Pythia-70M, GPT-2 Small, Pythia-160M, plus optional 355M/405M
    models: list[tuple[str, dict[str, Any], str]] = []
    if "tinystories_14m" in t4:
        models.append(("TinyStories\n12.3M", t4["tinystories_14m"], "ts"))
    for key, label in (
        ("pathway3_EleutherAI_pythia_70m", "Pythia-70M\n70.4M"),
        ("pathway3_gpt2", "GPT-2 Small\n124.4M"),
        ("pathway3_EleutherAI_pythia_160m", "Pythia-160M\n162.3M"),
        ("pathway3_gpt2_medium", "GPT-2 Med\n354.8M"),
        ("pathway3_EleutherAI_pythia_410m", "Pythia-410M\n405.3M"),
    ):
        if key in t4 and len(t4[key].get("conditions", {})) >= 4:
            models.append((label, t4[key], "p3"))

    x = np.arange(len(models))
    w = 0.21
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 3.85))

    # (a) Anchor NLL drop (-delta NLL)
    ax = axes[0]
    for off, cname, lbl, col, hatch in (
        (-1.5 * w, "token_baseline_d0.05", "token d=0.05", RUST, ""),
        (-0.5 * w, "structural_fixed_d0.20", "struct_fixed d=0.20", BLUE, ""),
        (0.5 * w, "structural_rand_d0.20", "struct_rand d=0.20", GREEN, "//"),
        (1.5 * w, "synonym_swap_d1.00", "synonym d=1.00", GREY, ""),
    ):
        vals = [
            max(0.0, -m["conditions"][cname]["anchor_nll_delta"])
            if cname in m["conditions"]
            else 0.0
            for _, m, _ in models
        ]
        ax.bar(
            x + off, vals, width=w, label=lbl, color=col, edgecolor=INK, linewidth=0.5, hatch=hatch
        )
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for lbl, _, _ in models])
    ax.set_ylabel("Anchor NLL reduction (-ΔNLL, nats)")
    ax.set_title("(a) Fixed-slot & token absorption vs controls")
    ax.grid(True, axis="y")
    ax.legend(loc="upper right", frameon=True)

    # (b) Causal patching logit drop (head or block)
    ax = axes[1]
    for off, cname, lbl, col in (
        (-w, "token_baseline_d0.05", "token d=0.05", RUST),
        (0.0, "structural_fixed_d0.20", "struct_fixed d=0.20", BLUE),
        (w, "structural_rand_d0.20", "struct_rand d=0.20", GREEN),
    ):
        vals = []
        for _, m, kind in models:
            if cname not in m["conditions"]:
                vals.append(0.0)
                continue
            cv = m["conditions"][cname]
            vals.append(
                float(cv["best_head"]["drop"] if kind == "ts" else cv["max_causal_specificity"])
            )
        ax.bar(x + off, vals, width=w, label=lbl, color=col, edgecolor=INK, linewidth=0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for lbl, _, _ in models])
    ax.set_ylabel("Causal patch drop (logits; TS=head, P3=block)")
    ax.set_title("(b) Causal routing across scale (T4 GPU)")
    ax.grid(True, axis="y")
    ax.legend(loc="upper left", frameon=True)

    # (c) Overwrite retention ratio (overwrite NLL drop / initial NLL drop)
    ax = axes[2]
    for off, cname, lbl, col in (
        (-0.5 * w, "token_baseline_d0.05", "token d=0.05 (reserved)", RUST),
        (0.5 * w, "structural_fixed_d0.20", "struct_fixed d=0.20", BLUE),
    ):
        vals = []
        for _, m, kind in models:
            if cname not in m["conditions"]:
                vals.append(0.0)
                continue
            cv = m["conditions"][cname]
            init_d = -float(cv["anchor_nll_delta"])
            ow_d = -float(
                cv["overwrite_200_nll_delta"] if kind == "ts" else cv["overwrite_nll_delta"]
            )
            vals.append(np.clip(ow_d / max(init_d, 1e-6), 0.0, 1.2) * 100.0)
        ax.bar(x + off, vals, width=w, label=lbl, color=col, edgecolor=INK, linewidth=0.5)
    ax.axhline(100.0, color=GREEN, linestyle="--", linewidth=0.9, label="100% retained")
    ax.set_xticks(x)
    ax.set_xticklabels([lbl for lbl, _, _ in models])
    ax.set_ylim(0, 138)
    ax.set_ylabel("Retention after clean overwrite (%)")
    ax.set_title("(c) Overwrite persistence on clean text")
    ax.grid(True, axis="y")
    ax.legend(loc="upper center", ncol=2, frameon=True, fontsize=6.6)

    fig.tight_layout()
    _save(fig, "fig11_t4_gpu_scaleup")


def make_fig12_synth5m(s5: dict[str, Any]) -> None:
    fig, axes = plt.subplots(1, 3, figsize=(13.6, 3.85))
    # (a) Cross-window vs within-window synonym boundary (5 seeds)
    ax = axes[0]
    syn = s5.get("syn_ext", {})
    labels = [
        "cross\nd=0.20",
        "cross\nd=1.00",
        "within\nd=0.20",
        "within\nd=0.50",
        "within\nd=1.00",
    ]
    keys = [
        "syn_cross_d0.20_5s",
        "syn_cross_d1.00_5s",
        "syn_within_d0.20_5s",
        "syn_within_d0.50_5s",
        "syn_within_d1.00_5s",
    ]
    xp = np.arange(len(keys))
    nll_m = [-syn[k]["anchor_nll_delta"]["mean"] if k in syn else 0.0 for k in keys]
    nll_s = [syn[k]["anchor_nll_delta"]["sd"] if k in syn else 0.0 for k in keys]
    cols = [GREEN, GREEN, RUST, RUST, RUST]
    ax.bar(xp, nll_m, yerr=nll_s, capsize=3, color=cols, edgecolor=INK, linewidth=0.5)
    ax.set_xticks(xp)
    ax.set_xticklabels(labels)
    ax.set_ylabel("Anchor NLL reduction (-ΔNLL, nats)")
    ax.set_title("(a) 5M synonym boundary (5 seeds)")
    ax.grid(True, axis="y")

    # (b) Dropout monotonic curve (3 seeds)
    ax = axes[1]
    abl = s5.get("ablate", {})
    dps = [0.0, 0.1, 0.2, 0.3]
    dm = [
        -abl[f"dropout_{d:.1f}"]["anchor_nll_delta"]["mean"] if f"dropout_{d:.1f}" in abl else 0.0
        for d in dps
    ]
    ds = [
        abl[f"dropout_{d:.1f}"]["anchor_nll_delta"]["sd"] if f"dropout_{d:.1f}" in abl else 0.0
        for d in dps
    ]
    hd = [
        abl[f"dropout_{d:.1f}"]["best_head_drop"]["mean"] if f"dropout_{d:.1f}" in abl else 0.0
        for d in dps
    ]
    ax.errorbar(dps, dm, yerr=ds, marker="o", color=BLUE, capsize=3, label="-ΔNLL (nats)")
    ax.set_xlabel("Dropout rate")
    ax.set_ylabel("-ΔNLL (nats)", color=BLUE)
    ax.grid(True, axis="y")
    ax2 = ax.twinx()
    ax2.plot(dps, hd, marker="s", linestyle="--", color=RUST, label="Best head drop")
    ax2.set_ylabel("Head patch drop (logits)", color=RUST)
    ax.set_title("(b) 5M dropout suppression (struct d=0.20)")
    l1, lb1 = ax.get_legend_handles_labels()
    l2, lb2 = ax2.get_legend_handles_labels()
    ax.legend(l1 + l2, lb1 + lb2, loc="upper right", frameon=True)

    # (c) Optimiser & embedding tying ablation
    ax = axes[2]
    akeys = ["opt_adamw", "opt_sgd", "opt_sgd_mom", "embed_tied", "embed_untied"]
    albls = ["AdamW", "SGD", "SGD+mom", "Tied", "Untied"]
    axp = np.arange(len(akeys))
    am = [-abl[k]["anchor_nll_delta"]["mean"] if k in abl else 0.0 for k in akeys]
    a_sd = [abl[k]["anchor_nll_delta"]["sd"] if k in abl else 0.0 for k in akeys]
    acols = [RUST, GREEN, BLUE, BLUE, RUST]
    ax.bar(axp, am, yerr=a_sd, capsize=3, color=acols, edgecolor=INK, linewidth=0.5)
    ax.set_xticks(axp)
    ax.set_xticklabels(albls)
    ax.set_ylabel("Anchor NLL reduction (-ΔNLL, nats)")
    ax.set_title("(c) 5M optimiser & tying (struct d=0.20)")
    ax.grid(True, axis="y")

    fig.tight_layout()
    _save(fig, "fig12_t4_synth5m")


def make_fig13_deep_llm(dl: dict[str, Any]) -> None:
    panels = []
    for key, title in (
        ("pythia70m", "Pythia-70M (6L × 8H = 48 heads)"),
        ("gpt2", "GPT-2 Small (12L × 12H = 144 heads)"),
    ):
        if key in dl and "structural_fixed_d0.20" in dl[key].get("conditions", {}):
            panels.append((key, "structural_fixed_d0.20", f"{title}\nstruct_fixed d=0.20"))
        if key in dl and "token_baseline_d0.05" in dl[key].get("conditions", {}):
            panels.append((key, "token_baseline_d0.05", f"{title}\ntoken d=0.05"))
    if not panels:
        return
    n = len(panels)
    fig, axes = plt.subplots(1, n, figsize=(3.9 * n, 3.6))
    if n == 1:
        axes = [axes]
    for ax, (key, cname, title) in zip(axes, panels, strict=True):
        mat = np.asarray(dl[key]["conditions"][cname]["head_drops_matrix"], dtype=np.float64)
        vmax = max(0.05, float(np.percentile(np.abs(mat), 99)))
        im = ax.imshow(mat, aspect="auto", cmap="RdBu_r", vmin=-vmax, vmax=vmax, origin="lower")
        bh = dl[key]["conditions"][cname]["best_causal_head"]
        sp = dl[key]["conditions"][cname]["head_attn_patch_spearman"]
        ax.scatter(
            [bh["head"]],
            [bh["layer"]],
            marker="*",
            s=90,
            color="#FFD700",
            edgecolor=INK,
            linewidth=0.7,
            zorder=5,
        )
        ax.set_xlabel("Attention head")
        ax.set_ylabel("Layer")
        ax.set_title(f"{title}\nmax={bh['drop']:+.2f}, ρ(attn,patch)={sp:+.2f}", fontsize=8.4)
        fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    fig.tight_layout()
    _save(fig, "fig13_t4_deep_llm_heads")


def main() -> None:
    _style()
    t4 = _load("stage2_colab_t4.json")
    if t4 is not None:
        make_fig11(t4)
    s5 = _load("stage2_colab_t4_synth5m.json")
    if s5 is not None and ("syn_ext" in s5 or "ablate" in s5):
        make_fig12_synth5m(s5)
    dl = _load("stage2_colab_t4_deep_llm.json")
    if dl is not None:
        make_fig13_deep_llm(dl)


if __name__ == "__main__":
    main()
