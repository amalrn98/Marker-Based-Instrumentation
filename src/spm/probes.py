"""Probing, invariant geometry, and passivity flag evaluation suite."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
import torch
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import StandardScaler

from spm.model import ActivationTrace, MiniGPT
from spm.stats import (
    TOSTResult,
    benjamini_hochberg_fdr,
    linear_cka,
    permutation_test_accuracy,
    procrustes_residual,
    rsa_spearman,
    selectivity_score,
)

FloatArray = npt.NDArray[np.float64]
IntArray = npt.NDArray[np.int64]


@dataclass(frozen=True)
class ProbeLayerResult:
    """Per-layer linear probe result with control task and FDR adjustment."""

    layer: int
    accuracy: float
    control_accuracy: float
    selectivity: float
    perm_p_value: float
    fdr_q_value: float
    fdr_rejected: bool


@dataclass(frozen=True)
class CrossModelGeometryLayer:
    """Per-layer representation-invariant geometry between two models."""

    layer: int
    cka_marked: float
    cka_unmarked: float
    rsa_anchors: float
    rsa_non_anchors: float
    procrustes_anchor_residual: float
    mean_residual_drift_l2: float


@dataclass(frozen=True)
class PassivityResult:
    """Empirical evaluation of the operationalised passivity flag pi (Section 4.5)."""

    grad_within_noise: bool
    tost_equivalent: bool
    anchor_loss_no_drop: bool
    passivity_flag_pi: bool
    grad_ratio_vs_noise: float
    anchor_loss_delta: float


@torch.no_grad()
def extract_pooled_residuals(
    model: MiniGPT,
    seq_ids: IntArray,
    positions: tuple[int, ...] | None = None,
    batch_size: int = 64,
    device: str = "cpu",
) -> list[FloatArray]:
    """Extract per-layer pooled residual vectors (N, d_model) for layers 0..L."""
    was_training = model.training
    model.eval()
    n_layers_plus = model.config.n_layers + 1
    chunks: list[list[FloatArray]] = [[] for _ in range(n_layers_plus)]
    try:
        tensor = torch.from_numpy(seq_ids).to(dtype=torch.long, device=device)
        for start in range(0, tensor.size(0), batch_size):
            batch = tensor[start : start + batch_size]
            trace = model(batch, return_trace=True)
            assert isinstance(trace, ActivationTrace)
            for layer_idx, resid in enumerate(trace.residuals):
                if positions is not None:
                    sel = resid[:, list(positions), :].mean(dim=1)
                else:
                    sel = resid[:, 1:-1, :].mean(dim=1)
                chunks[layer_idx].append(sel.cpu().numpy().astype(np.float64))
    finally:
        model.train(was_training)
    return [np.concatenate(parts, axis=0) for parts in chunks]


@torch.no_grad()
def extract_token_centroids(
    model: MiniGPT,
    seq_ids: IntArray,
    token_ids: tuple[int, ...],
    batch_size: int = 64,
    device: str = "cpu",
) -> list[FloatArray]:
    """Extract mean residual vector per requested token ID at each layer 0..L."""
    was_training = model.training
    model.eval()
    n_layers_plus = model.config.n_layers + 1
    d_model = model.config.d_model
    sums = [np.zeros((len(token_ids), d_model), dtype=np.float64) for _ in range(n_layers_plus)]
    counts = np.zeros(len(token_ids), dtype=np.int64)
    try:
        tensor = torch.from_numpy(seq_ids).to(dtype=torch.long, device=device)
        tok_list = list(token_ids)
        for start in range(0, tensor.size(0), batch_size):
            batch = tensor[start : start + batch_size]
            trace = model(batch, return_trace=True)
            assert isinstance(trace, ActivationTrace)
            for r_idx, tid in enumerate(tok_list):
                mask = batch == tid
                c_hit = int(mask.sum().item())
                if c_hit == 0:
                    continue
                counts[r_idx] += c_hit
                for layer_idx, resid in enumerate(trace.residuals):
                    sums[layer_idx][r_idx] += (
                        resid[mask].sum(dim=0).cpu().numpy().astype(np.float64)
                    )
    finally:
        model.train(was_training)

    centroids: list[FloatArray] = []
    for layer_idx in range(n_layers_plus):
        mat = np.zeros((len(token_ids), d_model), dtype=np.float64)
        for r_idx in range(len(token_ids)):
            if counts[r_idx] > 0:
                mat[r_idx] = sums[layer_idx][r_idx] / counts[r_idx]
        centroids.append(mat)
    return centroids


def _cv_logistic_predictions(
    x: FloatArray,
    y: IntArray,
    n_splits: int = 5,
    seed: int = 0,
    alpha: float = 1.0,
) -> IntArray:
    """Return out-of-fold predictions from a standardised L2 logistic probe."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    preds = np.empty_like(y)
    for train_idx, test_idx in skf.split(x, y):
        scaler = StandardScaler()
        x_tr = scaler.fit_transform(x[train_idx])
        x_te = scaler.transform(x[test_idx])
        clf = LogisticRegression(alpha=alpha, max_iter=500, random_state=seed)
        clf.fit(x_tr, y[train_idx])
        preds[test_idx] = clf.predict(x_te)
    return preds


def run_binary_probe_suite(
    acts_pos_by_layer: list[FloatArray],
    acts_neg_by_layer: list[FloatArray],
    n_permutations: int = 200,
    seed: int = 0,
    alpha: float = 0.05,
    probe_reg_alpha: float = 1.0,
) -> list[ProbeLayerResult]:
    """Run CV linear probes with control-task selectivity, permutation tests, and BH FDR."""
    if len(acts_pos_by_layer) != len(acts_neg_by_layer):
        raise ValueError("acts_pos_by_layer and acts_neg_by_layer must have equal length")

    rng = np.random.default_rng(seed + 999)
    raw_rows: list[tuple[int, float, float, float, float]] = []
    for layer_idx, (pos, neg) in enumerate(zip(acts_pos_by_layer, acts_neg_by_layer, strict=True)):
        x = np.concatenate([pos, neg], axis=0)
        y = np.concatenate(
            [np.ones(pos.shape[0], dtype=np.int64), np.zeros(neg.shape[0], dtype=np.int64)]
        )
        preds = _cv_logistic_predictions(
            x,
            y,
            n_splits=5,
            seed=seed + layer_idx,
            alpha=probe_reg_alpha,
        )
        perm_res = permutation_test_accuracy(
            y,
            preds,
            n_permutations=n_permutations,
            seed=seed + layer_idx,
        )

        # Hewitt & Liang (2019) style random-label control task with identical probe capacity
        y_ctrl = rng.permutation(y)
        ctrl_preds = _cv_logistic_predictions(
            x,
            y_ctrl,
            n_splits=5,
            seed=seed + 100 + layer_idx,
            alpha=probe_reg_alpha,
        )
        ctrl_acc = float((ctrl_preds == y_ctrl).mean())
        sel = selectivity_score(perm_res.observed_accuracy, ctrl_acc)
        raw_rows.append((layer_idx, perm_res.observed_accuracy, ctrl_acc, sel, perm_res.p_value))

    p_vals = [row[4] for row in raw_rows]
    q_vals, rejected = benjamini_hochberg_fdr(p_vals, alpha=alpha)
    return [
        ProbeLayerResult(
            layer=row[0],
            accuracy=row[1],
            control_accuracy=row[2],
            selectivity=row[3],
            perm_p_value=row[4],
            fdr_q_value=float(q_vals[i]),
            fdr_rejected=bool(rejected[i]),
        )
        for i, row in enumerate(raw_rows)
    ]


def excess_probe_summary(
    within_sigma: list[ProbeLayerResult],
    within_clean: list[ProbeLayerResult],
) -> dict[str, list[float] | float]:
    """Compute excess accuracy and selectivity of M^sigma over M^empty per layer."""
    if len(within_sigma) != len(within_clean):
        raise ValueError("within_sigma and within_clean must have equal layer count")
    excess_acc = [
        float(s.accuracy - c.accuracy) for s, c in zip(within_sigma, within_clean, strict=True)
    ]
    excess_sel = [
        float(s.selectivity - c.selectivity)
        for s, c in zip(within_sigma, within_clean, strict=True)
    ]
    return {
        "excess_accuracy_by_layer": excess_acc,
        "excess_selectivity_by_layer": excess_sel,
        "max_excess_accuracy": float(max(excess_acc)) if excess_acc else 0.0,
        "max_excess_selectivity": float(max(excess_sel)) if excess_sel else 0.0,
    }


def extract_pre_target_residuals(
    model: MiniGPT,
    seq_ids: IntArray,
    target_pos: int,
    batch_size: int = 64,
    device: str = "cpu",
) -> list[FloatArray]:
    """Extract residual vectors strictly at target_pos - 1 (no direct target token leakage)."""
    if target_pos < 1 or target_pos >= seq_ids.shape[1]:
        raise ValueError(f"target_pos {target_pos} must lie in [1, seq_len - 1]")
    return extract_pooled_residuals(
        model,
        seq_ids,
        positions=(target_pos - 1,),
        batch_size=batch_size,
        device=device,
    )


def _mean_pairwise_cosine(mat: FloatArray) -> FloatArray:
    """Return upper-triangle pairwise cosine similarities for row vectors."""
    norms = np.linalg.norm(mat, axis=1, keepdims=True)
    safe = mat / np.where(norms > 1e-12, norms, 1.0)
    sim = safe @ safe.T
    tri = np.triu_indices(mat.shape[0], k=1)
    return np.asarray(sim[tri], dtype=np.float64)


def anchor_pair_cosine_shift(
    model_a: MiniGPT,
    model_b: MiniGPT,
    seq_ids: IntArray,
    anchor_ids: tuple[int, ...],
    non_anchor_ids: tuple[int, ...],
    device: str = "cpu",
) -> list[dict[str, float]]:
    """Compare absolute pairwise cosine geometry shift on anchors versus non-anchors."""
    a_anc = extract_token_centroids(model_a, seq_ids, anchor_ids, device=device)
    b_anc = extract_token_centroids(model_b, seq_ids, anchor_ids, device=device)
    a_non = extract_token_centroids(model_a, seq_ids, non_anchor_ids, device=device)
    b_non = extract_token_centroids(model_b, seq_ids, non_anchor_ids, device=device)
    out: list[dict[str, float]] = []
    for layer_idx in range(len(a_anc)):
        anc_diff = float(
            np.abs(
                _mean_pairwise_cosine(a_anc[layer_idx]) - _mean_pairwise_cosine(b_anc[layer_idx])
            ).mean()
        )
        non_diff = float(
            np.abs(
                _mean_pairwise_cosine(a_non[layer_idx]) - _mean_pairwise_cosine(b_non[layer_idx])
            ).mean()
        )
        out.append(
            {
                "layer": float(layer_idx),
                "anchor_cosine_shift": anc_diff,
                "non_anchor_cosine_shift": non_diff,
                "anchor_to_non_anchor_ratio": anc_diff / max(non_diff, 1e-12),
            }
        )
    return out


def evaluate_cross_model_geometry(
    model_a: MiniGPT,
    model_b: MiniGPT,
    probe_marked_ids: IntArray,
    probe_unmarked_ids: IntArray,
    anchor_ids: tuple[int, ...],
    non_anchor_ids: tuple[int, ...],
    device: str = "cpu",
) -> list[CrossModelGeometryLayer]:
    """Compute invariant cross-model geometry metrics (CKA, RSA, Procrustes) per layer."""
    a_marked = extract_pooled_residuals(model_a, probe_marked_ids, device=device)
    b_marked = extract_pooled_residuals(model_b, probe_marked_ids, device=device)
    a_unmarked = extract_pooled_residuals(model_a, probe_unmarked_ids, device=device)
    b_unmarked = extract_pooled_residuals(model_b, probe_unmarked_ids, device=device)

    combined_probe = np.concatenate([probe_marked_ids, probe_unmarked_ids], axis=0)
    rsa_ids = tuple(dict.fromkeys([*anchor_ids, *non_anchor_ids[:9]]))
    a_anc = extract_token_centroids(model_a, combined_probe, anchor_ids, device=device)
    b_anc = extract_token_centroids(model_b, combined_probe, anchor_ids, device=device)
    a_rsa = extract_token_centroids(model_a, combined_probe, rsa_ids, device=device)
    b_rsa = extract_token_centroids(model_b, combined_probe, rsa_ids, device=device)
    a_non = extract_token_centroids(model_a, combined_probe, non_anchor_ids, device=device)
    b_non = extract_token_centroids(model_b, combined_probe, non_anchor_ids, device=device)

    def _safe_rsa(mat_a: FloatArray, mat_b: FloatArray) -> float:
        valid = (np.linalg.norm(mat_a, axis=1) > 1e-12) & (np.linalg.norm(mat_b, axis=1) > 1e-12)
        if int(valid.sum()) < 3:
            return 0.0
        return rsa_spearman(mat_a[valid], mat_b[valid])

    rows: list[CrossModelGeometryLayer] = []
    for layer_idx in range(len(a_marked)):
        cka_m = linear_cka(a_marked[layer_idx], b_marked[layer_idx])
        cka_u = linear_cka(a_unmarked[layer_idx], b_unmarked[layer_idx])
        rsa_anc = _safe_rsa(a_rsa[layer_idx], b_rsa[layer_idx]) if len(rsa_ids) >= 3 else 0.0
        rsa_non = _safe_rsa(a_non[layer_idx], b_non[layer_idx]) if len(non_anchor_ids) >= 3 else 0.0
        proc_res = procrustes_residual(
            a_anc[layer_idx],
            b_anc[layer_idx],
            a_non[layer_idx],
            b_non[layer_idx],
        )
        drift_l2 = float(np.linalg.norm(a_marked[layer_idx] - b_marked[layer_idx], axis=1).mean())
        rows.append(
            CrossModelGeometryLayer(
                layer=layer_idx,
                cka_marked=cka_m,
                cka_unmarked=cka_u,
                rsa_anchors=rsa_anc,
                rsa_non_anchors=rsa_non,
                procrustes_anchor_residual=proc_res,
                mean_residual_drift_l2=drift_l2,
            )
        )
    return rows


def evaluate_passivity_flag(
    grad_l2_diff: float,
    clean_grad_noise_l2: float,
    tost_res: TOSTResult,
    anchor_loss_sigma: float,
    anchor_loss_clean: float,
    grad_ratio_tol: float = 1.25,
    anchor_drop_tol: float = 0.05,
) -> PassivityResult:
    """Evaluate operational passivity flag pi from gradient, loss, and anchor NLL checks."""
    denom = max(clean_grad_noise_l2, 1e-12)
    grad_ratio = grad_l2_diff / denom
    # If clean noise is effectively zero (same split), fall back to tiny absolute floor.
    if clean_grad_noise_l2 < 1e-9:
        grad_within_noise = grad_l2_diff < 1e-6
    else:
        grad_within_noise = grad_ratio <= grad_ratio_tol

    anchor_delta = anchor_loss_sigma - anchor_loss_clean
    anchor_no_drop = anchor_delta >= -anchor_drop_tol
    pi_flag = bool(grad_within_noise and tost_res.equivalent and anchor_no_drop)
    return PassivityResult(
        grad_within_noise=grad_within_noise,
        tost_equivalent=tost_res.equivalent,
        anchor_loss_no_drop=anchor_no_drop,
        passivity_flag_pi=pi_flag,
        grad_ratio_vs_noise=float(grad_ratio),
        anchor_loss_delta=float(anchor_delta),
    )
