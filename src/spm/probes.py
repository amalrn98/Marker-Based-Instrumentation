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
    tok_to_row = {tid: idx for idx, tid in enumerate(token_ids)}
    try:
        tensor = torch.from_numpy(seq_ids).to(dtype=torch.long, device=device)
        for start in range(0, tensor.size(0), batch_size):
            batch = tensor[start : start + batch_size]
            trace = model(batch, return_trace=True)
            assert isinstance(trace, ActivationTrace)
            batch_np = batch.cpu().numpy()
            for row_i in range(batch_np.shape[0]):
                for pos_j in range(batch_np.shape[1]):
                    tid = int(batch_np[row_i, pos_j])
                    if tid in tok_to_row:
                        r_idx = tok_to_row[tid]
                        counts[r_idx] += 1
                        for layer_idx, resid in enumerate(trace.residuals):
                            sums[layer_idx][r_idx] += (
                                resid[row_i, pos_j].cpu().numpy().astype(np.float64)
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
) -> IntArray:
    """Return out-of-fold predictions from a standardised L2 logistic probe."""
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    preds = np.empty_like(y)
    for train_idx, test_idx in skf.split(x, y):
        scaler = StandardScaler()
        x_tr = scaler.fit_transform(x[train_idx])
        x_te = scaler.transform(x[test_idx])
        clf = LogisticRegression(alpha=1.0, max_iter=500, random_state=seed)
        clf.fit(x_tr, y[train_idx])
        preds[test_idx] = clf.predict(x_te)
    return preds


def run_binary_probe_suite(
    acts_pos_by_layer: list[FloatArray],
    acts_neg_by_layer: list[FloatArray],
    n_permutations: int = 200,
    seed: int = 0,
    alpha: float = 0.05,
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
        preds = _cv_logistic_predictions(x, y, n_splits=5, seed=seed + layer_idx)
        perm_res = permutation_test_accuracy(
            y,
            preds,
            n_permutations=n_permutations,
            seed=seed + layer_idx,
        )

        # Hewitt & Liang (2019) style random-label control task with identical probe capacity
        y_ctrl = rng.permutation(y)
        ctrl_preds = _cv_logistic_predictions(x, y_ctrl, n_splits=5, seed=seed + 100 + layer_idx)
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
    a_anc = extract_token_centroids(model_a, combined_probe, anchor_ids, device=device)
    b_anc = extract_token_centroids(model_b, combined_probe, anchor_ids, device=device)
    a_non = extract_token_centroids(model_a, combined_probe, non_anchor_ids, device=device)
    b_non = extract_token_centroids(model_b, combined_probe, non_anchor_ids, device=device)

    rows: list[CrossModelGeometryLayer] = []
    for layer_idx in range(len(a_marked)):
        cka_m = linear_cka(a_marked[layer_idx], b_marked[layer_idx])
        cka_u = linear_cka(a_unmarked[layer_idx], b_unmarked[layer_idx])
        rsa_anc = rsa_spearman(a_anc[layer_idx], b_anc[layer_idx]) if len(anchor_ids) >= 3 else 0.0
        rsa_non = (
            rsa_spearman(a_non[layer_idx], b_non[layer_idx]) if len(non_anchor_ids) >= 3 else 0.0
        )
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
