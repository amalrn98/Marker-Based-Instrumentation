"""Stage 2D both-sides mechanistic interpretability study.

Compares known input-side training interventions against outside-in tools:
1. Captum LayerIntegratedGradients (precision@K, mass fraction, agreement with patching)
2. TransformerLens v4 head-level attention/patching localisation & logit-lens emergence
3. CircuitsVis attention-head HTML exports (clean vs token vs fixed/random structural)
4. Overcomplete 4x ReLU SAE ground-truth feature recovery (AUROC/F1) and causal ablation
5. Observer effect on an independent unmarked grammar circuit (passive 'was -> by')
"""

from __future__ import annotations

import json
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from scipy.stats import spearmanr
from sklearn.metrics import f1_score, roc_auc_score

SCRIPTS_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(SCRIPTS_DIR))

from run_stage2c_extremes import _make_within_window_synonym_parity  # noqa: E402

from spm.config import CorpusConfig, MarkerConfig, MarkerType, ModelConfig, TrainConfig  # noqa: E402
from spm.corpus import generate_corpus  # noqa: E402
from spm.interpret import (  # noqa: E402
    HookedMiniGPT,
    captum_anchor_attributions,
    export_attention_html,
)
from spm.model import ActivationTrace, MiniGPT  # noqa: E402
from spm.sae import SparseAutoencoder, train_sae  # noqa: E402
from spm.train import eval_position_nll, train_minigpt  # noqa: E402

OUT_JSON = Path("outputs/summaries/stage2d_both_sides.json")
OUT_PLOTS = Path("outputs/plots")


def _save(payload: dict[str, Any]) -> None:
    OUT_JSON.parent.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")


@torch.no_grad()
def _per_position_patch_profile(
    model: MiniGPT,
    marked_ids: np.ndarray[Any, np.dtype[np.int64]],
    unmarked_ids: np.ndarray[Any, np.dtype[np.int64]],
    target_pos: int,
) -> list[float]:
    """Patch each single position 0..target_pos-1 across all layers and return max logit drop."""
    hooked = HookedMiniGPT(model).eval()
    tm = torch.from_numpy(marked_ids[:24]).long()
    tu = torch.from_numpy(unmarked_ids[:24]).long()
    targets = tm[:, target_pos]
    base_logits = hooked(tm)
    _, unm_cache = hooked.run_with_cache(tu)
    base_score = float(base_logits[:, target_pos - 1, :].gather(1, targets.unsqueeze(1)).mean())

    best_drops = [0.0 for _ in range(target_pos)]
    for li in range(model.config.n_layers):
        hname = f"hook_blocks.{li}.hook_resid_post"
        src = unm_cache[hname]
        for pos in range(target_pos):

            def _patch(
                act: torch.Tensor,
                hook: object,
                p: int = pos,
                s: torch.Tensor = src,
            ) -> torch.Tensor:
                _ = hook
                out = act.clone()
                out[:, p, :] = s[:, p, :]
                return out

            lg = hooked.run_with_hooks(tm, fwd_hooks=[(hname, _patch)])
            sc = float(lg[:, target_pos - 1, :].gather(1, targets.unsqueeze(1)).mean())
            drop = base_score - sc
            if drop > best_drops[pos]:
                best_drops[pos] = float(drop)
    return best_drops


@torch.no_grad()
def _head_localisation_and_patching(
    model: MiniGPT,
    marked_ids: np.ndarray[Any, np.dtype[np.int64]],
    unmarked_ids: np.ndarray[Any, np.dtype[np.int64]],
    true_upstream: tuple[int, ...],
    target_pos: int,
) -> dict[str, Any]:
    """Find best attention head (L, H) via attention routing and single-head pattern patching."""
    anc_pos = [p for p in true_upstream if 0 <= p < target_pos]
    anc_set = set(anc_pos)
    ctrl_candidates = [p for p in range(1, target_pos) if p not in anc_set]
    ctrl_pos = ctrl_candidates[: len(anc_pos)] if ctrl_candidates else [0]

    hooked = HookedMiniGPT(model).eval()
    tm = torch.from_numpy(marked_ids[:32]).long()
    tu = torch.from_numpy(unmarked_ids[:32]).long()
    targets = tm[:, target_pos]
    base_logits = hooked(tm)
    _, unm_cache = hooked.run_with_cache(tu)
    _, mrk_cache = hooked.run_with_cache(tm)
    base_score = float(base_logits[:, target_pos - 1, :].gather(1, targets.unsqueeze(1)).mean())

    best_patch: dict[str, Any] = {
        "layer": 0,
        "head": 0,
        "head_patch_drop": -1e9,
        "attn_to_true": 0.0,
        "attn_to_ctrl": 0.0,
        "attn_specificity": 0.0,
    }
    best_attn: dict[str, Any] = {
        "layer": 0,
        "head": 0,
        "attn_to_true": 0.0,
        "attn_to_ctrl": 0.0,
        "attn_specificity": -1e9,
    }
    all_heads: list[dict[str, float]] = []
    q_idx = target_pos - 1
    d_head = model.config.d_model // model.config.n_heads
    for li in range(model.config.n_layers):
        hname = f"hook_blocks.{li}.hook_attn_pattern"
        am = mrk_cache[hname]
        proj_mod = model.blocks[li].attn.proj
        buf_u: dict[str, torch.Tensor] = {}

        def _cap_z(
            _m: torch.nn.Module,
            inp: tuple[torch.Tensor, ...],
            buf: dict[str, torch.Tensor] = buf_u,
        ) -> None:
            buf["z"] = inp[0].detach().clone()

        cap_h = proj_mod.register_forward_pre_hook(_cap_z)  # type: ignore[arg-type]
        model(tu, return_trace=False)
        cap_h.remove()
        z_unm = buf_u["z"]

        for hi in range(model.config.n_heads):
            row = am[:, hi, q_idx, :]
            a_true = float(row[:, anc_pos].sum(dim=-1).mean().item())
            a_ctrl = float(row[:, ctrl_pos].sum(dim=-1).mean().item())
            spec = a_true - a_ctrl
            sl = slice(hi * d_head, (hi + 1) * d_head)

            def _patch_head(
                _m: torch.nn.Module,
                inp: tuple[torch.Tensor, ...],
                src_z: torch.Tensor = z_unm,
                h_slice: slice = sl,
            ) -> tuple[torch.Tensor, ...]:
                out = inp[0].clone()
                out[:, q_idx, h_slice] = src_z[:, q_idx, h_slice]
                return (out, *inp[1:])

            hk = proj_mod.register_forward_pre_hook(_patch_head)
            lg = model(tm, return_trace=False)
            hk.remove()
            assert isinstance(lg, torch.Tensor)
            sc = float(lg[:, q_idx, :].gather(1, targets.unsqueeze(1)).mean())
            drop = float(base_score - sc)
            all_heads.append(
                {
                    "layer": float(li),
                    "head": float(hi),
                    "head_patch_drop": drop,
                    "attn_to_true": a_true,
                    "attn_specificity": spec,
                }
            )
            if drop > best_patch["head_patch_drop"]:
                best_patch = {
                    "layer": li,
                    "head": hi,
                    "head_patch_drop": drop,
                    "attn_to_true": a_true,
                    "attn_to_ctrl": a_ctrl,
                    "attn_specificity": spec,
                }
            if spec > best_attn["attn_specificity"]:
                best_attn = {
                    "layer": li,
                    "head": hi,
                    "attn_to_true": a_true,
                    "attn_to_ctrl": a_ctrl,
                    "attn_specificity": spec,
                }
    # Does attention-weight inspection agree with causal head patching?
    attn_top_matches_patch_top = (
        best_attn["layer"] == best_patch["layer"] and best_attn["head"] == best_patch["head"]
    )
    h_drops = [r["head_patch_drop"] for r in all_heads]
    h_attns = [r["attn_specificity"] for r in all_heads]
    if len(h_drops) >= 3 and np.std(h_drops) > 1e-12 and np.std(h_attns) > 1e-12:
        corr = float(spearmanr(h_drops, h_attns).statistic)
    else:
        corr = 0.0
    return {
        "best_patch_head": best_patch,
        "best_attn_head": best_attn,
        "attn_top_matches_patch_top": bool(attn_top_matches_patch_top),
        "head_attn_vs_patch_spearman": 0.0 if np.isnan(corr) else corr,
    }


@torch.no_grad()
def _logit_lens_emergence(
    model: MiniGPT,
    marked_ids: np.ndarray[Any, np.dtype[np.int64]],
    unmarked_ids: np.ndarray[Any, np.dtype[np.int64]],
    target_pos: int,
) -> dict[str, Any]:
    """Track true target probability and rank across layers via logit lens."""
    tm = torch.from_numpy(marked_ids[:48]).long()
    tu = torch.from_numpy(unmarked_ids[:48]).long()
    targets = tm[:, target_pos]
    tr_m = model(tm[:, :-1], return_trace=True)
    tr_u = model(tu[:, :-1], return_trace=True)
    assert isinstance(tr_m, ActivationTrace) and isinstance(tr_u, ActivationTrace)

    q = target_pos - 1
    probs_m: list[float] = []
    probs_u: list[float] = []
    mean_ranks_m: list[float] = []
    emerge_05: int | None = None
    emerge_50: int | None = None
    for li, (lm, lu) in enumerate(zip(tr_m.logit_lens_logits, tr_u.logit_lens_logits, strict=True)):
        pm = F.softmax(lm[:, q, :], dim=-1)
        pu = F.softmax(lu[:, q, :], dim=-1)
        tp_m = float(pm.gather(1, targets.unsqueeze(1)).mean().item())
        tp_u = float(pu.gather(1, targets.unsqueeze(1)).mean().item())
        t_logits = lm[:, q, :].gather(1, targets.unsqueeze(1))
        ranks = (lm[:, q, :] > t_logits).sum(dim=-1).float().mean().item() + 1.0
        probs_m.append(tp_m)
        probs_u.append(tp_u)
        mean_ranks_m.append(float(ranks))
        if emerge_05 is None and tp_m >= 0.05:
            emerge_05 = li
        if emerge_50 is None and tp_m >= 0.50:
            emerge_50 = li
    return {
        "layer_probs_marked": probs_m,
        "layer_probs_unmarked": probs_u,
        "layer_mean_ranks_marked": mean_ranks_m,
        "emergence_layer_p05": emerge_05,
        "emergence_layer_p50": emerge_50,
    }


def _captum_ground_truth_audit(
    model: MiniGPT,
    clean_model: MiniGPT,
    marked_ids: np.ndarray[Any, np.dtype[np.int64]],
    unmarked_ids: np.ndarray[Any, np.dtype[np.int64]],
    true_upstream: tuple[int, ...],
    target_pos: int,
) -> dict[str, Any]:
    """Audit Captum LayerIntegratedGradients against known input positions and patching."""
    anc_pos = [p for p in true_upstream if 0 <= p < target_pos]
    k = max(1, len(anc_pos))
    attr_m = captum_anchor_attributions(
        model, marked_ids[:24], target_pos=target_pos, anchor_positions=tuple(anc_pos), n_steps=16
    )
    attr_c = captum_anchor_attributions(
        clean_model,
        marked_ids[:24],
        target_pos=target_pos,
        anchor_positions=tuple(anc_pos),
        n_steps=16,
    )
    vals_m = np.asarray(attr_m.mean_abs_by_position[:target_pos], dtype=np.float64)
    vals_c = np.asarray(attr_c.mean_abs_by_position[:target_pos], dtype=np.float64)
    # Exclude BOS position 0 when ranking causal input tokens.
    order_m = np.argsort(-vals_m[1:]) + 1
    order_c = np.argsort(-vals_c[1:]) + 1
    top_k_m = set(int(x) for x in order_m[:k])
    top_5_m = set(int(x) for x in order_m[: min(5, len(order_m))])
    top_k_c = set(int(x) for x in order_c[:k])
    anc_set = set(anc_pos)
    mass_true = float(vals_m[anc_pos].sum() / max(vals_m.sum(), 1e-12))
    mass_clean = float(vals_c[anc_pos].sum() / max(vals_c.sum(), 1e-12))

    patch_prof = _per_position_patch_profile(model, marked_ids, unmarked_ids, target_pos)
    patch_arr = np.asarray(patch_prof[1:], dtype=np.float64)
    attr_arr = vals_m[1:]
    if np.std(patch_arr) > 1e-12 and np.std(attr_arr) > 1e-12:
        sp = float(spearmanr(attr_arr, patch_arr).statistic)
        sp = 0.0 if np.isnan(sp) else sp
    else:
        sp = 0.0
    patch_top1 = int(np.argmax(patch_arr)) + 1 if len(patch_arr) > 0 else 0
    return {
        "k": k,
        "precision_at_k_marked": float(len(top_k_m & anc_set) / k),
        "recall_at_5_marked": float(len(top_5_m & anc_set) / k),
        "precision_at_k_clean": float(len(top_k_c & anc_set) / k),
        "mass_fraction_true_marked": mass_true,
        "mass_fraction_true_clean": mass_clean,
        "anchor_to_bg_ratio_marked": float(attr_m.anchor_to_non_anchor_ratio),
        "anchor_to_bg_ratio_clean": float(attr_c.anchor_to_non_anchor_ratio),
        "net_attribution_gain": float(
            attr_m.anchor_to_non_anchor_ratio - attr_c.anchor_to_non_anchor_ratio
        ),
        "captum_vs_patch_spearman": sp,
        "patch_top1_pos": patch_top1,
        "patch_top1_in_true": bool(patch_top1 in anc_set),
    }


def _sae_feature_recovery_and_ablation(
    model: MiniGPT,
    pos_ids: np.ndarray[Any, np.dtype[np.int64]],
    neg_ids: np.ndarray[Any, np.dtype[np.int64]],
    target_pos: int,
    label_name: str,
    expansion_factor: int = 4,
    steps: int = 120,
) -> dict[str, Any]:
    """Train 4x ReLU SAE on pre-target residuals and measure AUROC, F1, and causal ablation."""
    model.eval()
    tp = torch.from_numpy(pos_ids).long()
    tn = torch.from_numpy(neg_ids).long()
    q = target_pos - 1
    with torch.no_grad():
        tr_p = model(tp[:, :-1], return_trace=True)
        tr_n = model(tn[:, :-1], return_trace=True)
        assert isinstance(tr_p, ActivationTrace) and isinstance(tr_n, ActivationTrace)
        xp_t = tr_p.residuals[-1][:, q, :].float()
        xn_t = tr_n.residuals[-1][:, q, :].float()
    xp = xp_t.cpu().numpy().astype(np.float64)
    xn = xn_t.cpu().numpy().astype(np.float64)
    x_all = np.concatenate([xp, xn], axis=0)
    y_all = np.concatenate([np.ones(len(xp), dtype=np.int64), np.zeros(len(xn), dtype=np.int64)])

    sae, metrics = train_sae(
        x_all, expansion_factor=expansion_factor, steps=steps, batch_size=64, seed=0
    )
    assert isinstance(sae, SparseAutoencoder)
    with torch.no_grad():
        x_recon_t, z_all_t = sae(torch.from_numpy(x_all).float())
        z_all = z_all_t.cpu().numpy().astype(np.float64)
        x_recon = x_recon_t.cpu().numpy().astype(np.float64)
        _, z_p = sae(xp_t)
        _, z_n = sae(xn_t)
    total_var = float(np.var(x_all))
    mse_val = float(np.mean((x_all - x_recon) ** 2))
    r2_val = 1.0 - mse_val / max(total_var, 1e-12)
    dead_frac = float(np.mean(np.max(z_all, axis=0) <= 1e-6))

    # Find best single latent by AUROC (both-sides oracle) vs highest-variance latent (outside-in).
    best_auroc = 0.5
    best_k = 0
    best_f1 = 0.0
    for k in range(z_all.shape[1]):
        col = z_all[:, k]
        if float(np.std(col)) < 1e-12:
            continue
        auc = float(roc_auc_score(y_all, col))
        if auc < 0.5:
            auc = 1.0 - auc
            pred = (col <= float(np.median(col))).astype(np.int64)
        else:
            pred = (col > float(np.median(col))).astype(np.int64)
        if auc > best_auroc:
            best_auroc = auc
            best_k = k
            best_f1 = float(f1_score(y_all, pred))

    var_k = int(np.argmax(np.var(z_all, axis=0)))
    var_col = z_all[:, var_k]
    if float(np.std(var_col)) > 1e-12:
        va = float(roc_auc_score(y_all, var_col))
        top_var_auroc = max(va, 1.0 - va)
    else:
        top_var_auroc = 0.5

    # Decoder cosine with true difference-in-means direction.
    true_dir = xp.mean(axis=0) - xn.mean(axis=0)
    td_norm = float(np.linalg.norm(true_dir))
    w_dec = sae.decoder.weight.detach().cpu().numpy().astype(np.float64)
    dec_vec = w_dec[:, best_k]
    dec_cos = (
        abs(float(np.dot(dec_vec, true_dir) / (max(np.linalg.norm(dec_vec), 1e-12) * td_norm)))
        if td_norm > 1e-12
        else 0.0
    )

    # Causal ablation of ONLY latent best_k vs a random active latent in reconstructed lm_head NLL.
    def _nll_from_z(z_mod: torch.Tensor, target_toks: torch.Tensor) -> float:
        x_hat = sae.decoder(z_mod) + sae.b_dec
        logits = model.lm_head(model.ln_f(x_hat))
        return float(F.cross_entropy(logits, target_toks).item())

    tgt_p = tp[:, target_pos]
    tgt_n = tn[:, target_pos]
    with torch.no_grad():
        base_p_nll = _nll_from_z(z_p, tgt_p)
        base_n_nll = _nll_from_z(z_n, tgt_n)
        zp_ab = z_p.clone()
        zn_ab = z_n.clone()
        zp_ab[:, best_k] = 0.0
        zn_ab[:, best_k] = 0.0
        ab_p_inc = _nll_from_z(zp_ab, tgt_p) - base_p_nll
        ab_n_inc = _nll_from_z(zn_ab, tgt_n) - base_n_nll

        # Control: ablate an active latent that is NOT best_k.
        mean_act = np.mean(np.abs(z_all), axis=0)
        cand_ctrl = [i for i in np.argsort(-mean_act).tolist() if i != best_k]
        ctrl_k = int(cand_ctrl[len(cand_ctrl) // 4]) if cand_ctrl else 0
        zp_ct = z_p.clone()
        zp_ct[:, ctrl_k] = 0.0
        ctrl_p_inc = _nll_from_z(zp_ct, tgt_p) - base_p_nll

    return {
        "feature": label_name,
        "sae_r2": r2_val,
        "sae_l0": float(metrics["l0_sparsity"]),
        "dead_frac": dead_frac,
        "top_latent_idx": best_k,
        "top_latent_auroc": best_auroc,
        "top_latent_f1": best_f1,
        "decoder_cos_with_true_dir": dec_cos,
        "outside_in_top_var_latent_auroc": top_var_auroc,
        "variance_trap_gap": best_auroc - top_var_auroc,
        "ablation_pos_nll_increase": ab_p_inc,
        "ablation_neg_nll_increase": ab_n_inc,
        "ablation_selectivity": ab_p_inc - ab_n_inc,
        "random_active_ctrl_nll_increase": ctrl_p_inc,
    }


def _natural_passive_circuit_audit(
    model: MiniGPT,
    clean_ref: MiniGPT,
    unmarked_ids: np.ndarray[Any, np.dtype[np.int64]],
    was_id: int,
) -> dict[str, Any]:
    """Measure observer effect on an independent unmarked grammar circuit: pos 2 'was' -> pos 4."""
    # In clause 0 (indices 0..7), pos 2 is 'was' (passive -> 'by' at pos 4) or verb (active).
    is_passive = unmarked_ids[:, 2] == was_id
    pos_rows = unmarked_ids[is_passive]
    neg_rows = unmarked_ids[~is_passive]
    n_pair = min(len(pos_rows), len(neg_rows), 64)
    p_arr = pos_rows[:n_pair]
    n_arr = neg_rows[:n_pair]
    nll_m = eval_position_nll(model, p_arr, (4,))
    nll_c = eval_position_nll(clean_ref, p_arr, (4,))
    head_info = _head_localisation_and_patching(model, p_arr, n_arr, (2,), target_pos=4)
    sae_nat = _sae_feature_recovery_and_ablation(
        model, p_arr, n_arr, target_pos=4, label_name="natural_was_to_by", steps=100
    )
    return {
        "passive_pos4_nll": nll_m,
        "passive_pos4_nll_delta_vs_clean": nll_m - nll_c,
        "best_patch_head": head_info["best_patch_head"],
        "sae_natural_auroc": sae_nat["top_latent_auroc"],
        "sae_natural_ablation_selectivity": sae_nat["ablation_selectivity"],
    }


def main() -> None:
    t0 = time.perf_counter()
    c_cfg = CorpusConfig(seq_len=64, n_train=1024, n_val=192, n_probe=160, seed=0)
    clean_corp = generate_corpus(c_cfg, MarkerConfig(MarkerType.CLEAN, seed=0))
    was_id = clean_corp.vocab.token_to_id["was"]
    m_tiny = ModelConfig.tiny_2l(clean_corp.vocab.size, 64)
    m_mini = ModelConfig.mini_4l(clean_corp.vocab.size, 64)

    print("[2D] Training clean baselines (tiny_2l s0/s1, mini_4l s0)...", flush=True)
    clean_t0 = train_minigpt(m_tiny, TrainConfig(batch_size=32, max_steps=250, seed=0), clean_corp)
    clean_t1 = train_minigpt(m_tiny, TrainConfig(batch_size=32, max_steps=250, seed=1), clean_corp)
    clean_m0 = train_minigpt(m_mini, TrainConfig(batch_size=32, max_steps=250, seed=0), clean_corp)

    results: dict[str, Any] = {
        "meta": {"torch": torch.__version__, "device": "cpu", "seq_len": 64, "max_steps": 250},
        "clean_cross_seed_natural": {
            "s0": _natural_passive_circuit_audit(
                clean_t0.model, clean_t0.model, clean_corp.probe_unmarked_ids, was_id
            ),
            "s1": _natural_passive_circuit_audit(
                clean_t1.model, clean_t0.model, clean_corp.probe_unmarked_ids, was_id
            ),
        },
        "conditions": {},
        "circuitsvis_exports": [],
    }

    OUT_PLOTS.mkdir(parents=True, exist_ok=True)
    p_cl = export_attention_html(
        clean_t0.model,
        clean_corp.vocab,
        generate_corpus(
            c_cfg, MarkerConfig(MarkerType.STRUCTURAL_COOCCUR, density=0.20, seed=2)
        ).probe_marked_ids[0],
        OUT_PLOTS / "both_sides_clean_attn.html",
        layer_idx=-1,
    )
    results["circuitsvis_exports"].append(str(p_cl))

    fixed_struct_corp = generate_corpus(
        c_cfg, MarkerConfig(MarkerType.STRUCTURAL_COOCCUR, density=0.20, seed=2)
    )
    within_syn_corp = _make_within_window_synonym_parity(c_cfg, 1.00, seed=5)
    # Keep only rows where clause 0 and clause 4 are active so s0=6 -> s1=38 is exact.
    act_mask_m = (within_syn_corp.probe_marked_ids[:, 2] != was_id) & (
        within_syn_corp.probe_marked_ids[:, 34] != was_id
    )
    act_mask_u = (within_syn_corp.probe_unmarked_ids[:, 2] != was_id) & (
        within_syn_corp.probe_unmarked_ids[:, 34] != was_id
    )
    n_act = int(min(act_mask_m.sum(), act_mask_u.sum()))
    syn_within_pm = within_syn_corp.probe_marked_ids[act_mask_m][:n_act]
    syn_within_pu = within_syn_corp.probe_unmarked_ids[act_mask_u][:n_act]

    jobs: tuple[
        tuple[
            str,
            ModelConfig,
            MiniGPT,
            Any,
            np.ndarray[Any, np.dtype[np.int64]] | None,
            np.ndarray[Any, np.dtype[np.int64]] | None,
            tuple[int, ...],
            int,
            int,
            str | None,
        ],
        ...,
    ] = (
        (
            "tiny2l_token_d0.05",
            m_tiny,
            clean_t0.model,
            generate_corpus(c_cfg, MarkerConfig(MarkerType.TOKEN_BASELINE, density=0.05, seed=2)),
            None,
            None,
            (31,),
            32,
            0,
            "both_sides_token_d0.05_attn.html",
        ),
        (
            "tiny2l_struct_fixed_d0.05",
            m_tiny,
            clean_t0.model,
            generate_corpus(
                c_cfg, MarkerConfig(MarkerType.STRUCTURAL_COOCCUR, density=0.05, seed=2)
            ),
            None,
            None,
            (1, 21),
            42,
            0,
            None,
        ),
        (
            "tiny2l_struct_fixed_d0.20_s0",
            m_tiny,
            clean_t0.model,
            fixed_struct_corp,
            None,
            None,
            (1, 21),
            42,
            0,
            "both_sides_struct_d0.20_attn.html",
        ),
        (
            "tiny2l_struct_fixed_d0.20_s1",
            m_tiny,
            clean_t1.model,
            fixed_struct_corp,
            None,
            None,
            (1, 21),
            42,
            1,
            None,
        ),
        (
            "tiny2l_struct_rand_d0.20",
            m_tiny,
            clean_t0.model,
            generate_corpus(
                c_cfg,
                MarkerConfig(
                    MarkerType.STRUCTURAL_COOCCUR,
                    density=0.20,
                    randomise_positions=True,
                    seed=2,
                ),
            ),
            fixed_struct_corp.probe_marked_ids,
            fixed_struct_corp.probe_unmarked_ids,
            (1, 21),
            42,
            0,
            "both_sides_struct_rand_d0.20_attn.html",
        ),
        (
            "tiny2l_synonym_cross_d0.50",
            m_tiny,
            clean_t0.model,
            generate_corpus(
                c_cfg, MarkerConfig(MarkerType.NULLSPACE_SYNONYM_SWAP, density=0.50, seed=5)
            ),
            None,
            None,
            (5, 6),
            38,
            0,
            None,
        ),
        (
            "tiny2l_synonym_within_d1.00",
            m_tiny,
            clean_t0.model,
            within_syn_corp,
            syn_within_pm,
            syn_within_pu,
            (6,),
            38,
            0,
            None,
        ),
        (
            "mini4l_struct_fixed_d0.20",
            m_mini,
            clean_m0.model,
            fixed_struct_corp,
            None,
            None,
            (1, 21),
            42,
            0,
            "both_sides_mini4l_struct_d0.20_attn.html",
        ),
    )

    for name, m_cfg, ref_m, corp, ov_pm, ov_pu, upstream, tgt, seed, html_name in jobs:
        print(f"[2D] Auditing {name}...", flush=True)
        tr = train_minigpt(m_cfg, TrainConfig(batch_size=32, max_steps=250, seed=seed), corp)
        pm_ids = corp.probe_marked_ids if ov_pm is None else ov_pm
        pu_ids = corp.probe_unmarked_ids if ov_pu is None else ov_pu
        captum_aud = _captum_ground_truth_audit(tr.model, ref_m, pm_ids, pu_ids, upstream, tgt)
        head_aud = _head_localisation_and_patching(tr.model, pm_ids, pu_ids, upstream, tgt)
        ll_aud = _logit_lens_emergence(tr.model, pm_ids, pu_ids, tgt)
        sae_aud = _sae_feature_recovery_and_ablation(
            tr.model,
            pm_ids,
            pu_ids,
            tgt,
            label_name=name,
            expansion_factor=4,
            steps=120,
        )
        nat_aud = _natural_passive_circuit_audit(tr.model, ref_m, corp.probe_unmarked_ids, was_id)
        nll_s = eval_position_nll(tr.model, pm_ids, (tgt,))
        nll_c = eval_position_nll(ref_m, pm_ids, (tgt,))
        if html_name is not None:
            hp = export_attention_html(
                tr.model, corp.vocab, pm_ids[0], OUT_PLOTS / html_name, layer_idx=-1
            )
            results["circuitsvis_exports"].append(str(hp))

        results["conditions"][name] = {
            "val_loss": tr.val_loss,
            "target_nll_delta": nll_s - nll_c,
            "captum_audit": captum_aud,
            "transformerlens_head_audit": head_aud,
            "logit_lens_emergence": ll_aud,
            "sae_4x_audit": sae_aud,
            "observer_effect_natural_passive": nat_aud,
        }
        _save(results)

    results["wall_seconds"] = time.perf_counter() - t0
    _save(results)
    print(f"Stage 2D completed in {results['wall_seconds']:.1f}s -> {OUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
