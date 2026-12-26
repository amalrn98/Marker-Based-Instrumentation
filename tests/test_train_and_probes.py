"""Integration tests for training loop, selective probes, geometry, and passivity flag."""

from __future__ import annotations

import numpy as np

from spm.config import CorpusConfig, MarkerConfig, MarkerType, ModelConfig, TrainConfig
from spm.corpus import generate_corpus
from spm.probes import (
    anchor_pair_cosine_shift,
    evaluate_cross_model_geometry,
    evaluate_passivity_flag,
    excess_probe_summary,
    extract_pooled_residuals,
    extract_pre_target_residuals,
    run_binary_probe_suite,
)
from spm.stats import tost_equivalence_test
from spm.train import (
    eval_position_nll,
    finetune_overwrite,
    train_minigpt,
    train_with_snapshots,
)


def test_train_and_probe_pipeline_end_to_end() -> None:
    c_cfg = CorpusConfig(seq_len=32, n_train=64, n_val=16, n_probe=20, seed=0)
    clean_corpus = generate_corpus(c_cfg, MarkerConfig(marker_type=MarkerType.CLEAN, seed=0))
    pos_corpus = generate_corpus(
        c_cfg,
        MarkerConfig(marker_type=MarkerType.HIGH_DENSITY_POSITIVE, density=0.50, seed=1),
    )

    m_cfg = ModelConfig.tiny_2l(vocab_size=clean_corpus.vocab.size, max_seq_len=32)
    t_cfg_a = TrainConfig(batch_size=16, max_steps=15, seed=0)
    t_cfg_b = TrainConfig(batch_size=16, max_steps=15, seed=1)

    res_clean_0 = train_minigpt(m_cfg, t_cfg_a, clean_corpus, grad_sample_size=32)
    res_clean_1 = train_minigpt(m_cfg, t_cfg_b, clean_corpus, grad_sample_size=32)
    res_pos = train_minigpt(
        m_cfg,
        t_cfg_a,
        pos_corpus,
        clean_reference_train_ids=clean_corpus.train_ids,
        grad_sample_size=32,
    )

    assert res_clean_0.val_ppl > 1.0
    assert len(res_clean_0.val_seq_losses) == 16
    assert "step_100" in res_pos.gradient_snapshots
    assert res_pos.gradient_snapshots["step_100"]["grad_l2_diff"] > 0.0

    # Anchor conditional NLL helper works on valid target indices.
    nll_pos = eval_position_nll(res_pos.model, pos_corpus.probe_marked_ids, (10, 21))
    nll_clean = eval_position_nll(res_clean_0.model, pos_corpus.probe_marked_ids, (10, 21))
    assert nll_pos > 0.0 and nll_clean > 0.0

    # Passivity flag fails when gradient delta is huge and loss shifts.
    diffs = np.asarray(res_pos.val_seq_losses) - np.asarray(res_clean_0.val_seq_losses)
    tost = tost_equivalence_test(diffs, margin=0.02)
    pi = evaluate_passivity_flag(
        grad_l2_diff=10.0,
        clean_grad_noise_l2=1.0,
        tost_res=tost,
        anchor_loss_sigma=1.0,
        anchor_loss_clean=2.0,
    )
    assert pi.grad_within_noise is False
    assert pi.anchor_loss_no_drop is False
    assert pi.passivity_flag_pi is False

    # Cross-model geometry metrics return one record per layer (0..L).
    anchor_ids = tuple(
        clean_corpus.vocab.require_id(w) for w in pos_corpus.marker_config.anchor_words
    )
    non_anc = clean_corpus.vocab.non_anchor_neutral_ids(set(anchor_ids))[:8]
    geom = evaluate_cross_model_geometry(
        res_clean_0.model,
        res_clean_1.model,
        pos_corpus.probe_marked_ids,
        pos_corpus.probe_unmarked_ids,
        anchor_ids,
        non_anc,
    )
    assert len(geom) == m_cfg.n_layers + 1
    assert all(0.0 <= g.cka_unmarked <= 1.0 for g in geom)

    cos_shift = anchor_pair_cosine_shift(
        res_pos.model,
        res_clean_0.model,
        pos_corpus.probe_marked_ids,
        anchor_ids,
        non_anc,
    )
    assert len(cos_shift) == m_cfg.n_layers + 1

    # Binary probe suite returns FDR-adjusted entries and excess selectivity.
    acts_m = extract_pooled_residuals(res_pos.model, pos_corpus.probe_marked_ids)
    acts_u = extract_pooled_residuals(res_pos.model, pos_corpus.probe_unmarked_ids)
    c_acts_m = extract_pooled_residuals(res_clean_0.model, pos_corpus.probe_marked_ids)
    c_acts_u = extract_pooled_residuals(res_clean_0.model, pos_corpus.probe_unmarked_ids)
    probe_res = run_binary_probe_suite(
        acts_m, acts_u, n_permutations=40, seed=0, probe_reg_alpha=10.0
    )
    probe_clean = run_binary_probe_suite(
        c_acts_m, c_acts_u, n_permutations=40, seed=0, probe_reg_alpha=10.0
    )
    assert len(probe_res) == m_cfg.n_layers + 1
    assert all(0.0 <= r.fdr_q_value <= 1.0 for r in probe_res)
    excess = excess_probe_summary(probe_res, probe_clean)
    assert "max_excess_selectivity" in excess

    pre_m = extract_pre_target_residuals(res_pos.model, pos_corpus.probe_marked_ids, target_pos=21)
    assert len(pre_m) == m_cfg.n_layers + 1

    # Trajectory snapshots and post-training overwrite work deterministically.
    _, snaps = train_with_snapshots(m_cfg, t_cfg_a, pos_corpus, snapshot_steps=(0, 5, 15))
    assert set(snaps.keys()) == {0, 5, 15}
    ft = finetune_overwrite(res_pos.model, clean_corpus.train_ids, steps=5, batch_size=16)
    assert eval_position_nll(ft, pos_corpus.probe_marked_ids, (21,)) > 0.0


def test_safe_rsa_skips_zero_norm_centroids() -> None:
    """Natural-language probe subsets may omit anchor tokens, producing zero-norm centroids."""
    c_cfg = CorpusConfig(seq_len=32, n_train=32, n_val=16, n_probe=16, seed=0)
    clean_corpus = generate_corpus(c_cfg, MarkerConfig(marker_type=MarkerType.CLEAN, seed=0))
    m_cfg = ModelConfig.tiny_2l(vocab_size=clean_corpus.vocab.size, max_seq_len=32)
    t_cfg = TrainConfig(batch_size=16, max_steps=5, seed=0)
    res = train_minigpt(m_cfg, t_cfg, clean_corpus, grad_sample_size=16)
    # Include reserved marker IDs that never occur in the clean corpus.
    absent_ids = clean_corpus.vocab.reserved_marker_ids
    non_anc = clean_corpus.vocab.non_anchor_neutral_ids(set())[:6]
    geom = evaluate_cross_model_geometry(
        res.model,
        res.model,
        clean_corpus.probe_unmarked_ids,
        clean_corpus.probe_unmarked_ids,
        absent_ids,
        non_anc,
    )
    assert len(geom) == m_cfg.n_layers + 1
    assert all(np.isfinite(g.rsa_anchors) and np.isfinite(g.rsa_non_anchors) for g in geom)
