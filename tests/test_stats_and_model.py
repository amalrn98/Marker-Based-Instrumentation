"""Unit tests for statistical gates, invariant geometry, and MiniGPT traces."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from spm.config import ModelConfig
from spm.model import ActivationTrace, MiniGPT, gradient_delta_metrics, next_token_loss
from spm.stats import (
    benjamini_hochberg_fdr,
    linear_cka,
    permutation_test_accuracy,
    procrustes_residual,
    profile_divergence,
    rsa_spearman,
    selectivity_score,
    tost_equivalence_test,
)


def test_tost_detects_equivalence_and_non_equivalence() -> None:
    rng = np.random.default_rng(0)
    near_zero = rng.normal(loc=0.001, scale=0.004, size=30)
    res_eq = tost_equivalence_test(near_zero, margin=0.02)
    assert res_eq.equivalent is True
    assert res_eq.p_tost < 0.05

    shifted = rng.normal(loc=0.06, scale=0.005, size=30)
    res_neq = tost_equivalence_test(shifted, margin=0.02)
    assert res_neq.equivalent is False
    assert res_neq.p_tost > 0.05


def test_bh_fdr_adjusts_pvalues() -> None:
    q, rej = benjamini_hochberg_fdr([0.001, 0.02, 0.04, 0.50], alpha=0.05)
    assert q.shape == (4,)
    assert bool(rej[0]) is True
    assert bool(rej[3]) is False


def test_permutation_test_and_selectivity() -> None:
    y_true = np.array([0] * 25 + [1] * 25)
    perfect = permutation_test_accuracy(y_true, y_true, n_permutations=200, seed=1)
    assert perfect.observed_accuracy == 1.0
    assert perfect.p_value < 0.02
    assert selectivity_score(0.9, 0.55) == pytest.approx(0.35)


def test_cka_rsa_and_procrustes_invariance_to_rotation() -> None:
    rng = np.random.default_rng(42)
    x = rng.normal(size=(20, 8))
    q, _ = np.linalg.qr(rng.normal(size=(8, 8)))
    y_rot = x @ q + 3.5

    assert linear_cka(x, y_rot) == pytest.approx(1.0, abs=1e-6)
    assert rsa_spearman(x - x.mean(0), (x - x.mean(0)) @ q) == pytest.approx(1.0, abs=1e-6)

    fit_x, fit_y = x[:14], y_rot[:14]
    anc_x, anc_y = x[14:], y_rot[14:]
    assert procrustes_residual(anc_x, anc_y, fit_x, fit_y) == pytest.approx(0.0, abs=1e-6)

    # Perturbed anchors break Procrustes residual.
    anc_y_shifted = anc_y.copy()
    anc_y_shifted[0, 0] += 5.0
    assert procrustes_residual(anc_x, anc_y_shifted, fit_x, fit_y) > 0.5


def test_profile_divergence_distinguishes_opposite_curves() -> None:
    res = profile_divergence([0.1, 0.3, 0.6, 0.9], [0.9, 0.6, 0.3, 0.1])
    assert res.spearman_r == pytest.approx(-1.0)
    assert res.js_divergence > 0.05
    assert res.slope_diff > 1.0


def test_minigpt_trace_loss_and_gradient_delta() -> None:
    torch.manual_seed(0)
    cfg = ModelConfig.tiny_2l(vocab_size=64, max_seq_len=16)
    model = MiniGPT(cfg)
    assert model.parameter_count() > 0

    clean = torch.randint(0, 64, (4, 16))
    marked = clean.clone()
    marked[:, 4] = 7
    marked[:, 10] = 9

    trace = model(clean, return_trace=True)
    assert isinstance(trace, ActivationTrace)
    assert len(trace.residuals) == cfg.n_layers + 1
    assert len(trace.attentions) == cfg.n_layers
    assert len(trace.logit_lens_logits) == cfg.n_layers + 1
    assert trace.logits.shape == (4, 16, 64)

    loss = next_token_loss(model, clean)
    assert torch.isfinite(loss)

    same_delta = gradient_delta_metrics(model, clean, clean)
    assert same_delta["grad_l2_diff"] == pytest.approx(0.0, abs=1e-7)
    assert same_delta["grad_cosine"] == pytest.approx(1.0, abs=1e-5)

    diff_delta = gradient_delta_metrics(model, clean, marked)
    assert diff_delta["grad_l2_diff"] > 0.0
