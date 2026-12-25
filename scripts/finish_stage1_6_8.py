"""Finish Stages 6 to 8 of Stage 1 exhaustive sweep and render the 4 summary figures."""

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

# Ensure repo scripts module can import helpers cleanly.
SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

from run_stage1_exhaustive import (  # noqa: E402
    INK,
    OUT_JSON,
    OUT_PLOTS,
    _eval_pair,
    _generate_figures,
    _positions,
    _save_json,
)

from spm.config import CorpusConfig, MarkerConfig, MarkerType, ModelConfig, TrainConfig  # noqa: E402
from spm.corpus import generate_corpus  # noqa: E402
from spm.interpret import causal_activation_patching  # noqa: E402
from spm.train import (  # noqa: E402
    eval_position_nll,
    finetune_overwrite,
    train_minigpt,
    train_with_snapshots,
)

matplotlib.use("Agg")


def _print_edge_cases(results: dict[str, Any]) -> None:
    ec = results.get("edge_cases", {})
    print("=== SAVED EDGE CASES ===", flush=True)
    if "random_slot_d0.20" in ec:
        v = ec["random_slot_d0.20"]
        print(
            f"random_slot_d0.20 nll_d={v['anchor_nll_delta']:+.3f} "
            f"pi={v['passivity']['passivity_flag_pi']} "
            f"ex_pre={v['excess_pre_target']['max_excess_selectivity']:+.3f}",
            flush=True,
        )
    for grp in ("redundant_embedding_d0.05", "weight_decay", "dropout"):
        if grp in ec:
            for k, v in ec[grp].items():
                print(
                    f"  {grp}/{k}: nll_d={v['anchor_nll_delta']:+.3f} "
                    f"grad_r={v['passivity']['grad_ratio_vs_noise']:.2f} "
                    f"pi={v['passivity']['passivity_flag_pi']} "
                    f"ex_pre={v['excess_pre_target']['max_excess_selectivity']:+.3f}",
                    flush=True,
                )


def main() -> None:
    t0 = time.perf_counter()
    results: dict[str, Any] = json.loads(OUT_JSON.read_text(encoding="utf-8"))
    _print_edge_cases(results)

    c_cfg = CorpusConfig(seq_len=64, n_train=1024, n_val=192, n_probe=160, seed=0)
    clean_corpus = generate_corpus(c_cfg, MarkerConfig(marker_type=MarkerType.CLEAN, seed=0))
    vocab_size = clean_corpus.vocab.size
    m_tiny = ModelConfig.tiny_2l(vocab_size=vocab_size, max_seq_len=64)
    anchor_ids = tuple(
        clean_corpus.vocab.require_id(w) for w in ("eigenvalue", "glacier", "ribosome")
    )
    non_anc = clean_corpus.vocab.non_anchor_neutral_ids(set(anchor_ids))[:12]
    max_steps = 250

    tok05_corp = generate_corpus(
        c_cfg, MarkerConfig(MarkerType.TOKEN_BASELINE, density=0.05, seed=2)
    )
    s05_corp = generate_corpus(
        c_cfg, MarkerConfig(MarkerType.STRUCTURAL_COOCCUR, density=0.05, seed=2)
    )
    s20_corp = generate_corpus(
        c_cfg, MarkerConfig(MarkerType.STRUCTURAL_COOCCUR, density=0.20, seed=2)
    )
    syn20_corp = generate_corpus(
        c_cfg, MarkerConfig(MarkerType.NULLSPACE_SYNONYM_SWAP, density=0.20, seed=5)
    )
    pmi2_corp = generate_corpus(
        c_cfg,
        MarkerConfig(MarkerType.STRUCTURAL_PMI_SWEEP, density=0.20, pmi_nats=2.0, seed=3),
    )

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
    results["architecture_matrix"] = {}
    for arch_name, m_cfg in arch_presets.items():
        steps_a = 180 if m_cfg.d_model >= 128 or m_cfg.n_layers >= 6 else max_steps
        print(f"  -> {arch_name} ({steps_a} steps)...", flush=True)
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

    print("[7/8] Recording training-step marker trajectories...", flush=True)
    snap_steps = (0, 25, 50, 100, 175, 250)
    _, clean_snaps = train_with_snapshots(
        m_tiny, TrainConfig(batch_size=32, max_steps=max_steps, seed=0), clean_corpus, snap_steps
    )
    results["training_trajectory"] = {}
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

    print("[8/8] Running Section 7.4 post-training overwrite tests...", flush=True)
    clean_s0 = train_minigpt(
        m_tiny, TrainConfig(batch_size=32, max_steps=max_steps, seed=0), clean_corpus
    )
    ow_steps = (0, 20, 60, 120)
    results["post_training_overwrite"] = {}
    for label, corp in (
        ("token_baseline_d0.05", tok05_corp),
        ("structural_cooccur_d0.05", s05_corp),
        ("structural_cooccur_d0.20", s20_corp),
        ("pmi_2.0", pmi2_corp),
    ):
        base_tr = train_minigpt(
            m_tiny,
            TrainConfig(batch_size=32, max_steps=max_steps, seed=0),
            corp,
            clean_reference_train_ids=clean_corpus.train_ids,
        )
        pos = _positions(corp.marker_config.marker_type, 64)
        tgt = tuple(p for p in pos if p >= 1)
        nll_c = eval_position_nll(clean_s0.model, corp.probe_marked_ids, tgt)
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

    results["meta"]["stages_6_8_wall_seconds"] = time.perf_counter() - t0
    _save_json(results)
    _generate_figures(results)

    # Extra quick sanity print: architecture matrix summary.
    fig, ax = plt.subplots(figsize=(7.2, 3.8))
    archs = list(results["architecture_matrix"].keys())
    x = np.arange(len(archs))
    s20_nll = [results["architecture_matrix"][a]["struct_d0.20"]["anchor_nll_delta"] for a in archs]
    s20_cka = [
        float(
            np.mean(
                [
                    g["cka_marked"]
                    for g in results["architecture_matrix"][a]["struct_d0.20"]["geometry"]
                ]
            )
        )
        for a in archs
    ]
    ax.bar(x, s20_nll, color="#2B5C8A", alpha=0.88)
    ax.set_xticks(x)
    ax.set_xticklabels(archs, fontsize=8.5, color=INK)
    ax.set_ylabel("Anchor NLL delta (nats)")
    ax.set_title("Architecture width vs depth: struct_d0.20", fontsize=10, color=INK)
    ax.grid(axis="y", color="#F1F1F1")
    for i, cka_val in enumerate(s20_cka):
        ax.text(i, s20_nll[i] - 0.12, f"CKA={cka_val:.3f}", ha="center", va="top", fontsize=7.5)
    fig.tight_layout()
    fig.savefig(OUT_PLOTS / "fig5_architecture_matrix.png", dpi=180)
    plt.close(fig)
    _ = asdict
    print(
        f"All 8 stages complete! Saved {OUT_JSON} and 5 figures in {time.perf_counter() - t0:.1f}s"
    )


if __name__ == "__main__":
    main()
